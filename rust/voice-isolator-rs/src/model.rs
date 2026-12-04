//! The isolator's network (`model.py`: `VoiceIsolatorNetwork`): a band-split
//! dual-path network over the 48 kHz STFT. Band tokens [batch, bands,
//! frames, width] pass blocks of time attention (rotary positions, exclusive
//! self attention) then band attention, and dual-path Mamba (along time,
//! then across bands); per-band heads predict a bounded complex mask and a
//! bounded residual per bin.

use anyhow::{bail, Result};
use realfft::num_complex::Complex32;

use crate::backend::{mat, Device, Gemm, MambaDims, Mask, QkvSplit, Tensor};
use crate::bands::{BandWeights, PackedBands};
use crate::config::{band_edges, window_samples, BlockType, Config};
use crate::dsp::{self, Fft};
use crate::weights::{read_checkpoint, WeightStore};

pub use crate::bands::LN_EPS;
/// Upper bound on one attention score buffer, in floats.
const SCORE_BUDGET: usize = 1 << 27;
/// From this many scores per (row, head) the values product of an attention
/// runs one (row, head) at a time (lever `values_singles`).
const VALUES_SINGLES_FROM: usize = 1 << 16;

pub struct Linear {
    /// The weight: [out, inp] as the checkpoint has it, or [inp, out] when
    /// `transposed`.
    pub w: Tensor,
    pub b: Option<Tensor>,
    pub out: usize,
    pub inp: usize,
    /// hipBLAS runs a small product faster from an [inp, out] weight when
    /// the layer does not widen (out <= inp): measured 10 against 20 us for
    /// 512 -> 512 with one frame, the reverse for layers that widen.
    pub transposed: bool,
}

pub struct Norm {
    pub w: Tensor,
    pub b: Tensor,
}

pub struct TimeBlock {
    pub norm1: Norm,
    pub qkv: Linear,
    pub proj: Linear,
    pub norm2: Norm,
    pub ffn1: Linear,
    pub ffn2: Linear,
    pub exclusive: bool,
    pub window: usize,
}

pub struct BandBlock {
    pub norm1: Norm,
    pub in_proj: Linear,
    pub out_proj: Linear,
    pub norm2: Norm,
    pub linear1: Linear,
    pub linear2: Linear,
    pub exclusive: bool,
}

pub struct MambaLayer {
    pub in_proj: Linear,
    pub conv_w: Tensor,
    pub conv_b: Tensor,
    pub x_proj: Linear,
    pub dt_w: Tensor,
    pub dt_b: Tensor,
    /// `-exp(A_log)` [inner, states]
    pub a: Tensor,
    pub d: Tensor,
    pub out_proj: Linear,
}

/// The carried state of one Mamba layer: the conv tail and the scan state.
pub struct MambaState {
    pub tail: Tensor,
    pub ssm: Tensor,
}

pub struct BiMamba {
    pub forward: MambaLayer,
    pub backward: Option<MambaLayer>,
    pub output_proj: Linear,
    pub norm: Norm,
    pub causal: bool,
}

#[allow(clippy::large_enum_variant)]
pub enum Block {
    Attention { time: TimeBlock, band: BandBlock },
    Mamba { time: BiMamba, freq: BiMamba },
}

pub struct Network {
    pub config: Config,
    pub edges: Vec<(usize, usize)>,
    pub device: Device,
    pub fft: Fft,
    /// The per-band encoders and decoder heads, stacked (`bands.rs`).
    packed: PackedBands,
    lookahead_embedding: Option<Vec<Vec<f32>>>,
    lookahead_row: Option<Tensor>,
    mode_film: Option<Vec<Vec<f32>>>,
    film_rows: Option<Vec<(Tensor, Tensor)>>,
    pub lookahead_index: usize,
    pub blocks: Vec<Block>,
    dec_scale: Tensor,
    dec_shift: Tensor,
}

/// Cosine and sine tables [positions, head_dim / 2] of rotary positions,
/// in float32 as `model.rope_tables`.
pub fn rope_tables(positions: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| 10000f32.powf(-(i as f32) / half as f32))
        .collect();
    let mut cos = Vec::with_capacity(positions * half);
    let mut sin = Vec::with_capacity(positions * half);
    for p in 0..positions {
        for &f in &inv {
            let angle = p as f32 * f;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

impl Network {
    pub fn load(path: &str, device: Device) -> Result<Network> {
        let ckpt = read_checkpoint(path)?;
        let config = Config::from_json(&ckpt.architecture)?;
        let mut store = WeightStore::new(path, ckpt.tensors);
        let net = Network::build(config, &mut store, device)?;
        store.finish()?;
        Ok(net)
    }

    fn build(config: Config, s: &mut WeightStore, device: Device) -> Result<Network> {
        let w = config.width;
        let inner = config.inner();
        let edges = band_edges(&config);
        let dev = &device;
        let up = |t: crate::weights::HostTensor| dev.upload(&t.data);
        let norm = |s: &mut WeightStore, name: &str, n: usize| Norm {
            w: up(s.take(&format!("{name}.weight"), &[n])),
            b: up(s.take(&format!("{name}.bias"), &[n])),
        };
        let linear =
            |s: &mut WeightStore, wname: &str, bname: Option<&str>, out: usize, inp: usize| {
                let weight = s.take(wname, &[out, inp]).data;
                let transposed =
                    dev.is_gpu() && crate::backend::levers::get().weight_layout && out <= inp;
                let stored = if transposed {
                    let mut t = vec![0f32; weight.len()];
                    for o in 0..out {
                        for i in 0..inp {
                            t[i * out + o] = weight[o * inp + i];
                        }
                    }
                    t
                } else {
                    weight
                };
                Linear {
                    w: dev.upload(&stored),
                    b: bname.map(|b| dev.upload(&s.take(b, &[out]).data)),
                    out,
                    inp,
                    transposed,
                }
            };
        let lin = |s: &mut WeightStore, name: &str, out: usize, inp: usize| {
            linear(
                s,
                &format!("{name}.weight"),
                Some(&format!("{name}.bias")),
                out,
                inp,
            )
        };

        let band_weights: Vec<BandWeights> = edges
            .iter()
            .enumerate()
            .map(|(k, &(a, b))| {
                let (n, head) = (2 * (b - a), format!("denoise_decoder.heads.{k}"));
                BandWeights {
                    enc_norm_w: s.take(&format!("encoders.{k}.0.weight"), &[n]),
                    enc_norm_b: s.take(&format!("encoders.{k}.0.bias"), &[n]),
                    enc_w: s.take(&format!("encoders.{k}.1.weight"), &[w, n]),
                    enc_b: s.take(&format!("encoders.{k}.1.bias"), &[w]),
                    head_norm_w: s.take(&format!("{head}.0.weight"), &[w]),
                    head_norm_b: s.take(&format!("{head}.0.bias"), &[w]),
                    head_w: s.take(&format!("{head}.1.weight"), &[w, w]),
                    head_b: s.take(&format!("{head}.1.bias"), &[w]),
                    out_w: s.take(&format!("{head}.3.weight"), &[2 * n, w]),
                    out_b: s.take(&format!("{head}.3.bias"), &[2 * n]),
                }
            })
            .collect();
        let be = s.take("band_embedding", &[edges.len(), w]);
        let packed = PackedBands::new(dev, &edges, w, &be.data, band_weights);
        let choices = &config.lookahead_frames_choices;
        let positions = choices.len() + usize::from(config.dual_mode);
        let lookahead_embedding = if choices.is_empty() {
            None
        } else {
            Some(
                s.take("lookahead_embedding.weight", &[positions, w])
                    .data
                    .chunks(w)
                    .map(|r| r.to_vec())
                    .collect(),
            )
        };
        let mode_film = if config.mode_film {
            let n = 2 * config.block_types.len() * w;
            Some(
                s.take("mode_film.weight", &[positions, n])
                    .data
                    .chunks(n)
                    .map(|r| r.to_vec())
                    .collect(),
            )
        } else {
            None
        };
        let k = config.mamba_conv;
        let (ns, dt) = (config.mamba_state, config.dt_rank());
        let mamba = |s: &mut WeightStore, name: &str| -> MambaLayer {
            let a_log = s.take(&format!("{name}.A_log"), &[inner, ns]);
            let a: Vec<f32> = a_log.data.iter().map(|v| -v.exp()).collect();
            MambaLayer {
                in_proj: linear(s, &format!("{name}.in_proj.weight"), None, 2 * inner, w),
                conv_w: up(s.take(&format!("{name}.conv1d.weight"), &[inner, 1, k])),
                conv_b: up(s.take(&format!("{name}.conv1d.bias"), &[inner])),
                x_proj: linear(
                    s,
                    &format!("{name}.x_proj.weight"),
                    None,
                    dt + 2 * ns,
                    inner,
                ),
                dt_w: up(s.take(&format!("{name}.dt_proj.weight"), &[inner, dt])),
                dt_b: up(s.take(&format!("{name}.dt_proj.bias"), &[inner])),
                a: dev.upload(&a),
                d: up(s.take(&format!("{name}.D"), &[inner])),
                out_proj: linear(s, &format!("{name}.out_proj.weight"), None, w, inner),
            }
        };
        let mut blocks = vec![];
        for (i, kind) in config.block_types.iter().enumerate() {
            let p = format!("blocks.{i}");
            blocks.push(match kind {
                BlockType::Transformer => {
                    let t = format!("{p}.time_transformer");
                    let b = format!("{p}.band_transformer");
                    Block::Attention {
                        time: TimeBlock {
                            norm1: norm(s, &format!("{t}.norm1"), w),
                            qkv: lin(s, &format!("{t}.attn.qkv"), 3 * w, w),
                            proj: lin(s, &format!("{t}.attn.proj"), w, w),
                            norm2: norm(s, &format!("{t}.norm2"), w),
                            ffn1: lin(s, &format!("{t}.ffn.0"), 4 * w, w),
                            ffn2: lin(s, &format!("{t}.ffn.3"), w, 4 * w),
                            exclusive: config.exclusive_time(),
                            window: config.attention_window_frames,
                        },
                        band: BandBlock {
                            norm1: norm(s, &format!("{b}.norm1"), w),
                            in_proj: linear(
                                s,
                                &format!("{b}.self_attn.in_proj_weight"),
                                Some(&format!("{b}.self_attn.in_proj_bias")),
                                3 * w,
                                w,
                            ),
                            out_proj: lin(s, &format!("{b}.self_attn.out_proj"), w, w),
                            norm2: norm(s, &format!("{b}.norm2"), w),
                            linear1: lin(s, &format!("{b}.linear1"), 4 * w, w),
                            linear2: lin(s, &format!("{b}.linear2"), w, 4 * w),
                            exclusive: config.exclusive_band(),
                        },
                    }
                }
                BlockType::Mamba => {
                    let bi = |s: &mut WeightStore, name: &str, causal: bool| BiMamba {
                        forward: mamba(s, &format!("{name}.forward_blocks")),
                        backward: if causal {
                            None
                        } else {
                            Some(mamba(s, &format!("{name}.backward_blocks")))
                        },
                        output_proj: lin(
                            s,
                            &format!("{name}.output_proj"),
                            w,
                            if causal { w } else { 2 * w },
                        ),
                        norm: norm(s, &format!("{name}.norm"), w),
                        causal,
                    };
                    let time = bi(s, &format!("{p}.time_mamba"), config.causal);
                    let freq = bi(s, &format!("{p}.freq_mamba"), false);
                    Block::Mamba { time, freq }
                }
            });
        }
        let cw = s.take("denoise_decoder.condition.weight", &[2 * w, 2]);
        let cb = s.take("denoise_decoder.condition.bias", &[2 * w]);
        // condition(controls = [1, 0]) chunked into scale and shift
        let cond: Vec<f32> = (0..2 * w)
            .map(|i| cw.data[2 * i] * 1.0 + cw.data[2 * i + 1] * 0.0 + cb.data[i])
            .collect();
        let default_index = if choices.is_empty() {
            0
        } else if config.dual_mode {
            choices.len()
        } else {
            choices
                .iter()
                .position(|&c| c == config.lookahead_frames)
                .unwrap_or(0)
        };
        let fft = Fft::new(config.n_fft);
        let mut net = Network {
            dec_scale: dev.upload(&cond[..w]),
            dec_shift: dev.upload(&cond[w..]),
            edges,
            fft,
            packed,
            lookahead_embedding,
            lookahead_row: None,
            mode_film,
            film_rows: None,
            lookahead_index: default_index,
            blocks,
            device,
            config,
        };
        net.set_index(default_index);
        Ok(net)
    }

    fn set_index(&mut self, index: usize) {
        self.lookahead_index = index;
        self.lookahead_row = self
            .lookahead_embedding
            .as_ref()
            .map(|e| self.device.upload(&e[index]));
        let w = self.config.width;
        self.film_rows = self.mode_film.as_ref().map(|f| {
            f[index]
                .chunks(2 * w)
                .map(|pair| {
                    (
                        self.device.upload(&pair[..w]),
                        self.device.upload(&pair[w..]),
                    )
                })
                .collect()
        });
    }

    pub fn bands(&self) -> usize {
        self.edges.len()
    }

    /// Whether every frame sees its whole chunk now.
    pub fn offline(&self) -> bool {
        if self.config.dual_mode {
            return self.lookahead_index == self.config.lookahead_frames_choices.len();
        }
        !self.config.causal
    }

    /// The look-ahead in force, zero offline.
    pub fn lookahead_frames(&self) -> usize {
        if self.config.lookahead_frames_choices.is_empty() {
            return self.config.lookahead_frames;
        }
        if self.offline() {
            return 0;
        }
        self.config.lookahead_frames_choices[self.lookahead_index]
    }

    /// Moves to the trained streaming position with this look-ahead.
    pub fn set_lookahead(&mut self, frames: usize) -> Result<usize> {
        let choices = self.config.lookahead_frames_choices.clone();
        if choices.is_empty() {
            if frames != self.config.lookahead_frames || !self.config.causal {
                bail!("This checkpoint has no streaming positions to choose from.");
            }
            return Ok(frames);
        }
        match choices.iter().position(|&c| c == frames) {
            Some(i) => {
                self.set_index(i);
                Ok(frames)
            }
            None => bail!("Look-ahead {frames} is not among the trained positions {choices:?}."),
        }
    }

    /// Returns a dual-mode checkpoint to its two-sided mode.
    pub fn set_offline(&mut self) -> Result<()> {
        if !self.config.dual_mode {
            bail!("Only a dual-mode checkpoint switches between offline and streaming.");
        }
        self.set_index(self.config.lookahead_frames_choices.len());
        Ok(())
    }

    pub fn linear(&self, x: &Tensor, rows: usize, l: &Linear) -> Tensor {
        if !l.transposed {
            return self
                .device
                .linear(x, rows, &l.w, l.out, l.inp, l.b.as_ref());
        }
        let dev = &self.device;
        let mut out = dev.empty(rows * l.out);
        let g = Gemm {
            trans_b: false,
            ..Gemm::nt(rows, l.out, l.inp)
        };
        dev.gemm(g, mat(x, 0, l.inp), mat(&l.w, 0, l.out), &mut out, 0, l.out);
        if let Some(b) = &l.b {
            dev.add_bias(&mut out, 0, rows, l.out, l.out, b);
        }
        out
    }

    pub fn norm(&self, x: &Tensor, rows: usize, n: &Norm, cols: usize) -> Tensor {
        let mut out = self.device.empty(rows * cols);
        self.device
            .layernorm(x, 0, &mut out, 0, rows, cols, &n.w, &n.b, LN_EPS);
        out
    }

    /// Band tokens [batch, bands, frames, width] of frame-major spectra
    /// (`spectra[clip][frame][bin]`).
    pub fn encode(&self, spectra: &[Vec<Vec<Complex32>>]) -> Tensor {
        self.packed
            .encode(&self.device, spectra, self.lookahead_row.as_ref())
    }

    /// The decoder's output, host-side `[clip][frame][bin * 4]`.
    pub fn decode(&self, mut features: Tensor, batch: usize, frames: usize) -> Vec<Vec<Vec<f32>>> {
        let rows = batch * self.bands() * frames;
        self.device.film(
            &mut features,
            rows,
            self.config.width,
            &self.dec_scale,
            0,
            &self.dec_shift,
            0,
        );
        self.packed.decode(&self.device, features, batch, frames)
    }

    /// Multi-head attention over `qkv` [rows, frames, 3 * width] whose keys
    /// are the same new frames (the offline path and the band attention).
    /// Returns the heads merged, [rows, frames, width].
    pub fn self_attention(
        &self,
        qkv: &Tensor,
        rows: usize,
        frames: usize,
        rope: bool,
        mask: Mask,
        exclusive: bool,
    ) -> Tensor {
        let dev = &self.device;
        let (h, d) = (self.config.num_heads, self.config.head_dim());
        let n = rows * h * frames * d;
        let mut q = dev.empty(n);
        let mut k = dev.empty(n);
        let mut v = dev.empty(n);
        let (cos, sin) = if rope {
            let (c, s) = rope_tables(frames, d);
            (dev.upload(&c), dev.upload(&s))
        } else {
            (dev.zeros(1), dev.zeros(1))
        };
        let split = QkvSplit {
            rows,
            frames,
            heads: h,
            head_dim: d,
            capacity: frames,
            slot0: 0,
            rope,
        };
        dev.split_qkv(qkv, 0, split, &mut q, &mut k, &mut v, 0, &cos, &sin);
        let mut o = dev.empty(n);
        self.attend(
            &q,
            &k,
            &v,
            &mut o,
            rows * h,
            frames,
            frames,
            0,
            frames,
            mask,
        );
        if exclusive {
            dev.exclusive(&mut o, rows * h, frames, d, &v, 0, frames, 0);
        }
        dev.merge_heads(&o, rows, h, frames, d)
    }

    /// `o = softmax(q k^T / sqrt(d) + mask) v` for `bh` (row, head) pairs:
    /// queries [bh, tq, d]; keys and values [bh, capacity, d] from slot
    /// `first`, `tk` of them. Runs in chunks bounding the score buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        o: &mut Tensor,
        bh: usize,
        tq: usize,
        tk: usize,
        first: usize,
        capacity: usize,
        mask: Mask,
    ) {
        let dev = &self.device;
        let d = self.config.head_dim();
        let scale = 1.0 / (d as f32).sqrt();
        let chunk = (SCORE_BUDGET / (tq * tk).max(1)).clamp(1, bh);
        let mut scores = dev.empty(chunk * tq * tk);
        let mut start = 0;
        while start < bh {
            let count = chunk.min(bh - start);
            let g = Gemm {
                trans_b: true,
                m: tq,
                n: tk,
                k: d,
                alpha: scale,
                beta: 0.0,
                batch: count,
                stride_a: tq * d,
                stride_b: capacity * d,
                stride_c: tq * tk,
            };
            dev.gemm(
                g,
                mat(q, start * tq * d, d),
                mat(k, (start * capacity + first) * d, d),
                &mut scores,
                0,
                tk,
            );
            dev.masked_softmax(&mut scores, count, tq, tk, mask);
            let g = Gemm {
                trans_b: false,
                m: tq,
                n: d,
                k: tk,
                alpha: 1.0,
                beta: 0.0,
                batch: count,
                stride_a: tq * tk,
                stride_b: capacity * d,
                stride_c: tq * d,
            };
            if crate::backend::levers::get().values_singles && tq * tk >= VALUES_SINGLES_FROM {
                // hipBLAS runs this shape (long k, short n) far slower batched
                // than one product at a time once the matrices are large
                let single = Gemm { batch: 1, ..g };
                for i in 0..count {
                    dev.gemm(
                        single,
                        mat(&scores, i * tq * tk, tk),
                        mat(v, ((start + i) * capacity + first) * d, d),
                        o,
                        (start + i) * tq * d,
                        d,
                    );
                }
            } else {
                dev.gemm(
                    g,
                    mat(&scores, 0, tk),
                    mat(v, (start * capacity + first) * d, d),
                    o,
                    start * tq * d,
                    d,
                );
            }
            start += count;
        }
    }

    /// The time block after its attention output `attn` [rows * frames, width].
    pub fn time_tail(&self, t: &TimeBlock, x: &mut Tensor, attn: &Tensor, rows: usize) {
        let dev = &self.device;
        let w = self.config.width;
        let y = self.linear(attn, rows, &t.proj);
        dev.add(x, 0, &y, 0, rows * w);
        let h2 = self.norm(x, rows, &t.norm2, w);
        let mut f = self.linear(&h2, rows, &t.ffn1);
        dev.gelu(&mut f, 0, rows * 4 * w);
        let f2 = self.linear(&f, rows, &t.ffn2);
        dev.add(x, 0, &f2, 0, rows * w);
    }

    /// The band transformer over [rows, bands, width].
    pub fn band_block(&self, b: &BandBlock, x: &mut Tensor, rows: usize) {
        let dev = &self.device;
        let (w, bands) = (self.config.width, self.bands());
        let tokens = rows * bands;
        let h = self.norm(x, tokens, &b.norm1, w);
        let qkv = self.linear(&h, tokens, &b.in_proj);
        let mask = Mask {
            causal: false,
            q_offset: 0,
            window: 0,
        };
        let o = self.self_attention(&qkv, rows, bands, false, mask, b.exclusive);
        let y = self.linear(&o, tokens, &b.out_proj);
        dev.add(x, 0, &y, 0, tokens * w);
        let h2 = self.norm(x, tokens, &b.norm2, w);
        let mut f = self.linear(&h2, tokens, &b.linear1);
        dev.gelu(&mut f, 0, tokens * 4 * w);
        let f2 = self.linear(&f, tokens, &b.linear2);
        dev.add(x, 0, &f2, 0, tokens * w);
    }

    pub fn mamba_dims(&self, rows: usize, frames: usize) -> MambaDims {
        MambaDims {
            rows,
            frames,
            inner: self.config.inner(),
            kernel: self.config.mamba_conv,
            states: self.config.mamba_state,
            dt_rank: self.config.dt_rank(),
        }
    }

    /// One selective state-space layer over [rows, frames, width].
    pub fn mamba(
        &self,
        m: &MambaLayer,
        x: &Tensor,
        rows: usize,
        frames: usize,
        state: Option<&MambaState>,
    ) -> (Tensor, MambaState) {
        let dev = &self.device;
        let dims = self.mamba_dims(rows, frames);
        let n = rows * frames;
        let xz = self.linear(x, n, &m.in_proj);
        let (u, tail) = dev.conv_silu(&xz, dims, state.map(|s| &s.tail), &m.conv_w, &m.conv_b);
        let xp = self.linear(&u, n, &m.x_proj);
        let mut delta = dev.empty(n * dims.inner);
        let ld = dims.dt_rank + 2 * dims.states;
        dev.gemm(
            Gemm::nt(n, dims.inner, dims.dt_rank),
            mat(&xp, 0, ld),
            mat(&m.dt_w, 0, dims.dt_rank),
            &mut delta,
            0,
            dims.inner,
        );
        dev.softplus_bias(&mut delta, n, dims.inner, &m.dt_b);
        let (y, ssm) = dev.scan(
            &u,
            &delta,
            &m.a,
            &xp,
            &m.d,
            &xz,
            state.map(|s| &s.ssm),
            dims,
        );
        (self.linear(&y, n, &m.out_proj), MambaState { tail, ssm })
    }

    /// `norm(output_proj(...))` of a bidirectional Mamba given its forward
    /// output (already plus the input) and, two-sided, its backward one.
    pub fn bimamba_out(
        &self,
        bm: &BiMamba,
        forward: &Tensor,
        backward: Option<&Tensor>,
        rows: usize,
    ) -> Tensor {
        let dev = &self.device;
        let w = self.config.width;
        let ld = bm.output_proj.inp;
        let mut out = dev.empty(rows * w);
        // the halves of the weight that meet the forward and the backward
        // output: columns [0, w) and [w, 2w) of [out, inp], or rows of [inp, out]
        let transposed = bm.output_proj.transposed;
        let half = |second: bool| match (transposed, second) {
            (false, false) => mat(&bm.output_proj.w, 0, ld),
            (false, true) => mat(&bm.output_proj.w, w, ld),
            (true, false) => mat(&bm.output_proj.w, 0, w),
            (true, true) => mat(&bm.output_proj.w, w * w, w),
        };
        let product = Gemm {
            trans_b: !transposed,
            ..Gemm::nt(rows, w, w)
        };
        dev.gemm(product, mat(forward, 0, w), half(false), &mut out, 0, w);
        if let Some(bk) = backward {
            let g = Gemm {
                beta: 1.0,
                ..product
            };
            dev.gemm(g, mat(bk, 0, w), half(true), &mut out, 0, w);
        }
        if let Some(b) = &bm.output_proj.b {
            dev.add_bias(&mut out, 0, rows, w, w, b);
        }
        self.norm(&out, rows, &bm.norm, w)
    }

    /// `BidirectionalMamba.forward` over [rows, frames, width].
    pub fn bimamba(
        &self,
        bm: &BiMamba,
        x: &Tensor,
        rows: usize,
        frames: usize,
        causal: bool,
    ) -> Tensor {
        let dev = &self.device;
        let n = rows * frames * self.config.width;
        let (mut f, _) = self.mamba(&bm.forward, x, rows, frames, None);
        dev.add(&mut f, 0, x, 0, n);
        if bm.causal || causal {
            return self.bimamba_out(bm, &f, None, rows * frames);
        }
        let flipped = dev.flip_time(x, rows, frames, self.config.width);
        let (bk, _) = self.mamba(bm.backward.as_ref().unwrap(), &flipped, rows, frames, None);
        let mut back = dev.flip_time(&bk, rows, frames, self.config.width);
        dev.add(&mut back, 0, x, 0, n);
        self.bimamba_out(bm, &f, Some(&back), rows * frames)
    }

    /// The frequency half of a dual-path Mamba block, from time-major
    /// features [batch, bands, frames, width]; returns the same layout.
    pub fn freq_half(&self, freq: &BiMamba, time: Tensor, batch: usize, frames: usize) -> Tensor {
        let dev = &self.device;
        let (bands, w) = (self.bands(), self.config.width);
        let mut fr = dev.transpose12(&time, batch, bands, frames, w);
        let y = self.bimamba(freq, &fr, batch * frames, bands, false);
        dev.add(&mut fr, 0, &y, 0, batch * frames * bands * w);
        dev.transpose12(&fr, batch, frames, bands, w)
    }

    /// The band half of a dual-path attention block, from time-major features.
    pub fn band_half(&self, band: &BandBlock, time: Tensor, batch: usize, frames: usize) -> Tensor {
        let dev = &self.device;
        let (bands, w) = (self.bands(), self.config.width);
        let mut x = dev.transpose12(&time, batch, bands, frames, w);
        self.band_block(band, &mut x, batch * frames);
        dev.transpose12(&x, batch, frames, bands, w)
    }

    pub fn apply_film(&self, features: &mut Tensor, index: usize, rows: usize) {
        if let Some(rows_film) = &self.film_rows {
            let (s, t) = &rows_film[index];
            self.device
                .film(features, rows, self.config.width, s, 0, t, 0);
        }
    }

    /// Backbone features [batch, bands, frames, width] (`features`).
    pub fn backbone(&self, mut x: Tensor, batch: usize, frames: usize) -> Tensor {
        let dev = &self.device;
        let causal = !self.offline();
        let (bands, w) = (self.bands(), self.config.width);
        let rows = batch * bands;
        for (index, block) in self.blocks.iter().enumerate() {
            x = match block {
                Block::Attention { time, band } => {
                    let h = self.norm(&x, rows * frames, &time.norm1, w);
                    let qkv = self.linear(&h, rows * frames, &time.qkv);
                    let window = if causal && 0 < time.window && time.window < frames {
                        time.window
                    } else {
                        0
                    };
                    let mask = Mask {
                        causal,
                        q_offset: 0,
                        window,
                    };
                    let o = self.self_attention(&qkv, rows, frames, true, mask, time.exclusive);
                    self.time_tail(time, &mut x, &o, rows * frames);
                    self.band_half(band, x, batch, frames)
                }
                Block::Mamba { time, freq } => {
                    let y = self.bimamba(time, &x, rows, frames, causal);
                    dev.add(&mut x, 0, &y, 0, rows * frames * w);
                    self.freq_half(freq, x, batch, frames)
                }
            };
            self.apply_film(&mut x, index, rows * frames);
        }
        x
    }

    /// Isolates equally long clips at the model rate (`forward`).
    pub fn forward(&self, audio: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let n = audio[0].len();
        if n == 0 || audio.iter().any(|a| a.len() != n) {
            bail!("Expected nonempty floating-point mono audio [batch, samples].");
        }
        let hop = self.config.hop_length;
        let spectra: Vec<Vec<Vec<Complex32>>> =
            audio.iter().map(|a| dsp::stft(&self.fft, a, hop)).collect();
        let frames = spectra[0].len();
        let features = self.encode(&spectra);
        let features = self.backbone(features, audio.len(), frames);
        let mut raw = self.decode(features, audio.len(), frames);
        let la = self.lookahead_frames();
        if !self.offline() && la > 0 {
            for clip in raw.iter_mut() {
                let total = clip.len();
                *clip = (0..total)
                    .map(|t| clip[(t + la).min(total - 1)].clone())
                    .collect();
            }
        }
        let bound = self.config.correction_bound;
        Ok(audio
            .iter()
            .zip(&spectra)
            .zip(&raw)
            .map(|((a, s), r)| {
                let corrected: Vec<Vec<Complex32>> = s
                    .iter()
                    .zip(r)
                    .map(|(sf, rf)| dsp::correction(rf, sf, bound))
                    .collect();
                let delta = dsp::istft(&self.fft, &corrected, hop, n);
                a.iter().zip(&delta).map(|(x, d)| x + d).collect()
            })
            .collect())
    }

    /// Isolates clips of any length in overlapping windows (`enhance`).
    pub fn enhance(
        &self,
        audio: &[Vec<f32>],
        chunk_seconds: Option<f64>,
        overlap_seconds: Option<f64>,
    ) -> Result<Vec<Vec<f32>>> {
        let all = self.enhance_observed(audio, chunk_seconds, overlap_seconds, &mut |_| true)?;
        Ok(all.expect("an observer that never stops"))
    }

    /// `enhance`, telling `observe` how much of the audio is done (0 to 1)
    /// after each window, and stopping when it returns false: then `None`.
    /// The windows and the sums are `enhance`'s, so the output is the same.
    pub fn enhance_observed(
        &self,
        audio: &[Vec<f32>],
        chunk_seconds: Option<f64>,
        overlap_seconds: Option<f64>,
        observe: &mut dyn FnMut(f64) -> bool,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let (chunk, overlap) = window_samples(
            chunk_seconds.unwrap_or(self.config.chunk_seconds),
            overlap_seconds.unwrap_or(self.config.overlap_seconds),
            self.config.sample_rate,
            self.config.hop_length,
        )?;
        let n = audio[0].len();
        if n <= chunk {
            let out = self.forward(audio)?;
            return Ok(observe(1.0).then_some(out));
        }
        let mut out = vec![vec![0f32; n]; audio.len()];
        let mut weight = vec![0f32; n];
        let mut starts: Vec<usize> = (0..n - chunk).step_by(chunk - overlap).collect();
        starts.push(n - chunk);
        for (index, &start) in starts.iter().enumerate() {
            let end = start + chunk;
            let mut w = vec![1f32; chunk];
            if index > 0 {
                let fade_in = starts[index - 1] + chunk - overlap - start;
                w[..fade_in].iter_mut().for_each(|v| *v = 0.0);
                if overlap > 0 {
                    for (i, v) in linspace(0.0, 1.0, overlap).into_iter().enumerate() {
                        w[fade_in + i] = v;
                    }
                }
            }
            if overlap > 0 && end < n {
                for (i, v) in linspace(1.0, 0.0, overlap).into_iter().enumerate() {
                    w[chunk - overlap + i] = v;
                }
            }
            let pieces: Vec<Vec<f32>> = audio.iter().map(|a| a[start..end].to_vec()).collect();
            let y = self.forward(&pieces)?;
            for (o, yc) in out.iter_mut().zip(&y) {
                for i in 0..chunk {
                    o[start + i] += yc[i] * w[i];
                }
            }
            for i in 0..chunk {
                weight[start + i] += w[i];
            }
            if !observe((index + 1) as f64 / starts.len() as f64) {
                return Ok(None);
            }
        }
        for o in out.iter_mut() {
            for (v, wt) in o.iter_mut().zip(&weight) {
                *v /= wt.max(1e-6);
            }
        }
        Ok(Some(out))
    }
}

/// `torch.linspace(start, end, steps)` in float32.
pub fn linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    let half = steps / 2;
    // torch fills the first half from the start and the second from the end
    (0..steps)
        .map(|i| {
            if i < half {
                start + step * i as f32
            } else {
                end - step * (steps - 1 - i) as f32
            }
        })
        .collect()
}
