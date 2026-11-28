//! DeepFilterNet3's three networks, written out for this crate's backends so
//! that they can run on a GPU (Schroeter et al., 2023; MIT or Apache-2.0;
//! the weights are the ones of the published ONNX files).
//!
//! The authors' library runs the networks with `tract`, on the CPU
//! (`dfn.rs`). Here the same three graphs are evaluated a frame at a time:
//!
//! - the **encoder** takes the frame's 32 band energies and its 96 lowest
//!   complex bins (each with the two frames before it) and gives an embedding
//!   and an estimate of the local signal-to-noise ratio;
//! - the **ERB decoder** turns the embedding into a gain per band;
//! - the **DF decoder** turns it into the coefficients of a five-tap filter
//!   per low bin (deep filtering).
//!
//! Everything is causal: a convolution reaches into the past only, and the
//! look-ahead is the caller's, who applies a frame's gains and filter to the
//! spectrum of two frames earlier. A decoder that the caller skips for a
//! frame (the signal-to-noise estimate decides) keeps its state as it was,
//! as the authors' library does.
//!
//! The layers and their order were read off the published graphs; the test
//! in `tests/dfn.rs` compares the audio this gives with the authors' library.

use std::collections::HashMap;
use std::io::Read;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};

use crate::backend::{Device, DfnAct, DfnConv, Tensor};
use crate::onnx::{self, Initializer};

/// Bands of the gain mask.
pub const ERB: usize = 32;
/// Bins the deep filter covers.
pub const DF_BINS: usize = 96;
/// Taps of the deep filter.
pub const DF_ORDER: usize = 5;
/// Frames a first-layer convolution sees: the current one and two before.
pub const INPUT_FRAMES: usize = 3;
const CH: usize = 64;
const HIDDEN: usize = 256;
const EMB: usize = 512;
/// Frames the DF decoder's convolution over time sees.
const DF_FRAMES: usize = 5;
/// The encoder's estimate is a sigmoid scaled to [-15, 35] dB.
const LSNR_SCALE: f32 = 50.0;
const LSNR_OFFSET: f32 = -15.0;

struct Conv {
    w: Tensor,
    b: Option<Tensor>,
    s: DfnConv,
}

/// A GRU layer: the two affine halves with their weights stored
/// [inputs, 3 * HIDDEN] (see `kernels.hip`), gates in the order update,
/// reset, new.
struct Gru {
    w: Tensor,
    wb: Tensor,
    r: Tensor,
    rb: Tensor,
    inp: usize,
}

struct Grouped {
    w: Tensor,
    groups: usize,
    inp: usize,
    out: usize,
    act: DfnAct,
}

/// The tensors of one ONNX file, by name.
struct Source<'a> {
    file: &'static str,
    tensors: &'a HashMap<String, Initializer>,
}

impl Source<'_> {
    fn get(&self, name: &str, dims: &[usize]) -> Result<&[f32]> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("{} has no tensor {name:?}", self.file))?;
        if t.dims != dims {
            bail!(
                "{}: tensor {name:?} is {:?}, expected {dims:?}",
                self.file,
                t.dims
            );
        }
        Ok(&t.data)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, dev: &Device, weight: &str, bias: Option<&str>, s: DfnConv) -> Result<Conv> {
        Ok(Conv {
            w: dev.upload(self.get(weight, &[s.out, s.inp_g, s.kt, s.kf])?),
            b: match bias {
                Some(b) => Some(dev.upload(self.get(b, &[s.out])?)),
                None => None,
            },
            s,
        })
    }

    fn grouped(
        &self,
        dev: &Device,
        weight: &str,
        groups: usize,
        inp: usize,
        out: usize,
        act: DfnAct,
    ) -> Result<Grouped> {
        Ok(Grouped {
            w: dev.upload(self.get(weight, &[groups, inp, out])?),
            groups,
            inp,
            out,
            act,
        })
    }

    /// An ONNX GRU node's W [1, 3H, inp], R [1, 3H, H] and B [1, 6H].
    fn gru(&self, dev: &Device, w: &str, r: &str, b: &str, inp: usize) -> Result<Gru> {
        let gates = 3 * HIDDEN;
        let transposed = |x: &[f32], cols: usize| -> Vec<f32> {
            let mut out = vec![0f32; x.len()];
            for row in 0..gates {
                for col in 0..cols {
                    out[col * gates + row] = x[row * cols + col];
                }
            }
            out
        };
        let bias = self.get(b, &[1, 2 * gates])?;
        Ok(Gru {
            w: dev.upload(&transposed(self.get(w, &[1, gates, inp])?, inp)),
            r: dev.upload(&transposed(self.get(r, &[1, gates, HIDDEN])?, HIDDEN)),
            wb: dev.upload(&bias[..gates]),
            rb: dev.upload(&bias[gates..]),
            inp,
        })
    }
}

/// A convolution over frequency only: `kf` taps, on frames of `fin` bins.
fn over_frequency(
    out: usize,
    inp_g: usize,
    groups: usize,
    kf: usize,
    stride: usize,
    fin: usize,
    act: DfnAct,
) -> DfnConv {
    DfnConv {
        out,
        inp_g,
        groups,
        kt: 1,
        kf,
        stride,
        fin,
        act,
    }
}

/// Each of a frame's channels on its own: three taps over frequency.
fn depthwise(stride: usize, fin: usize) -> DfnConv {
    over_frequency(CH, 1, CH, 3, stride, fin, DfnAct::None)
}

/// Every channel from every channel, bin by bin.
fn pointwise(fin: usize) -> DfnConv {
    over_frequency(CH, CH, 1, 1, 1, fin, DfnAct::Relu)
}

/// A gain and an offset per channel.
fn per_channel(fin: usize) -> DfnConv {
    over_frequency(CH, 1, CH, 1, 1, fin, DfnAct::Relu)
}

/// The layers of the three networks, on a device; streams share them.
pub struct Weights {
    dev: Device,
    // encoder
    erb_conv0: Conv,
    erb_conv: [(Conv, Conv); 3],
    df_conv0: (Conv, Conv),
    df_conv1: (Conv, Conv),
    df_fc_emb: Grouped,
    enc_in: Grouped,
    enc_gru: Gru,
    enc_out: Grouped,
    lsnr_w: Tensor,
    lsnr_b: Tensor,
    // ERB decoder
    erb_in: Grouped,
    erb_gru: [Gru; 2],
    erb_out: Grouped,
    /// conv3p, conv2p, conv1p, conv0p: the encoder's maps on their way in.
    pathway: [Conv; 4],
    convt3: (Conv, Conv),
    convt2: (Tensor, Conv),
    convt1: (Tensor, Conv),
    conv0_out: Conv,
    // DF decoder
    df_in: Grouped,
    df_gru: [Gru; 2],
    df_skip: Grouped,
    df_convp: (Conv, Conv),
    df_out: Grouped,
}

/// A model archive (`*_onnx.tar.gz`): its settings and its three graphs.
pub struct Archive {
    /// The text of `config.ini`.
    pub config: String,
    enc: HashMap<String, Initializer>,
    erb_dec: HashMap<String, Initializer>,
    df_dec: HashMap<String, Initializer>,
}

impl Archive {
    pub fn read(bytes: &[u8]) -> Result<Archive> {
        const GRAPHS: [&str; 3] = ["enc.onnx", "erb_dec.onnx", "df_dec.onnx"];
        let mut graphs: [Option<HashMap<String, Initializer>>; 3] = [None, None, None];
        let mut config = None;
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(bytes));
        for entry in tar.entries().context("the model archive is not a tar.gz")? {
            let mut entry = entry.context("the model archive is damaged")?;
            let Some(name) = entry
                .path()?
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
            else {
                continue;
            };
            let mut content = vec![];
            if name == "config.ini" {
                entry.read_to_end(&mut content)?;
                config = Some(String::from_utf8_lossy(&content).into_owned());
            } else if let Some(slot) = GRAPHS.iter().position(|g| *g == name) {
                entry.read_to_end(&mut content)?;
                graphs[slot] = Some(onnx::tensors(&content).with_context(|| name.clone())?);
            }
        }
        let ([Some(enc), Some(erb_dec), Some(df_dec)], Some(config)) = (graphs, config) else {
            bail!("the model archive lacks config.ini, enc.onnx, erb_dec.onnx or df_dec.onnx");
        };
        Ok(Archive {
            config,
            enc,
            erb_dec,
            df_dec,
        })
    }
}

impl Weights {
    /// The layers of a DeepFilterNet3 archive, uploaded to `dev`. A model of
    /// another shape is an error: each tensor's dimensions are checked.
    pub fn new(archive: &Archive, dev: Device) -> Result<Weights> {
        let (enc, erb, df) = (
            Source {
                file: "enc.onnx",
                tensors: &archive.enc,
            },
            Source {
                file: "erb_dec.onnx",
                tensors: &archive.erb_dec,
            },
            Source {
                file: "df_dec.onnx",
                tensors: &archive.df_dec,
            },
        );
        let d = &dev;
        let first = |inp_g: usize, groups: usize, fin: usize, act: DfnAct| DfnConv {
            out: CH,
            inp_g,
            groups,
            kt: INPUT_FRAMES,
            kf: 3,
            stride: 1,
            fin,
            act,
        };
        let separable =
            |s: &Source, names: [&str; 3], stride: usize, fin: usize| -> Result<(Conv, Conv)> {
                let down = depthwise(stride, fin);
                Ok((
                    s.conv(d, names[0], None, down)?,
                    s.conv(d, names[1], Some(names[2]), pointwise(down.fout()))?,
                ))
            };
        let emb_gru = |s: &Source, first: usize| -> Result<Gru> {
            s.gru(
                d,
                &format!("/emb_gru/Constant_{first}_output_0"),
                &format!("/emb_gru/Constant_{}_output_0", first + 1),
                &format!("/emb_gru/Constant_{}_output_0", first + 2),
                HIDDEN,
            )
        };
        let weights = Weights {
            erb_conv0: enc.conv(
                d,
                "onnx::Conv_282",
                Some("onnx::Conv_283"),
                first(1, 1, ERB, DfnAct::Relu),
            )?,
            erb_conv: [
                separable(
                    &enc,
                    ["erb_conv1.0.weight", "onnx::Conv_285", "onnx::Conv_286"],
                    2,
                    ERB,
                )?,
                separable(
                    &enc,
                    ["erb_conv2.0.weight", "onnx::Conv_288", "onnx::Conv_289"],
                    2,
                    ERB / 2,
                )?,
                separable(
                    &enc,
                    ["erb_conv3.0.weight", "onnx::Conv_291", "onnx::Conv_292"],
                    1,
                    ERB / 4,
                )?,
            ],
            df_conv0: (
                enc.conv(
                    d,
                    "df_conv0.1.weight",
                    None,
                    first(1, 2, DF_BINS, DfnAct::None),
                )?,
                enc.conv(
                    d,
                    "onnx::Conv_294",
                    Some("onnx::Conv_295"),
                    pointwise(DF_BINS),
                )?,
            ),
            df_conv1: separable(
                &enc,
                ["df_conv1.0.weight", "onnx::Conv_297", "onnx::Conv_298"],
                2,
                DF_BINS,
            )?,
            df_fc_emb: enc.grouped(d, "df_fc_emb.0.weight", 32, 96, 16, DfnAct::Relu)?,
            enc_in: enc.grouped(d, "emb_gru.linear_in.0.weight", 16, 32, 16, DfnAct::Relu)?,
            enc_gru: emb_gru(&enc, 3)?,
            enc_out: enc.grouped(d, "emb_gru.linear_out.0.weight", 16, 16, 32, DfnAct::Relu)?,
            lsnr_w: d.upload(enc.get("onnx::MatMul_337", &[EMB, 1])?),
            lsnr_b: d.upload(enc.get("lsnr_fc.0.bias", &[1])?),

            erb_in: erb.grouped(d, "emb_gru.linear_in.0.weight", 16, 32, 16, DfnAct::Relu)?,
            erb_gru: [emb_gru(&erb, 3)?, emb_gru(&erb, 9)?],
            erb_out: erb.grouped(d, "emb_gru.linear_out.0.weight", 16, 16, 32, DfnAct::Relu)?,
            pathway: [
                erb.conv(
                    d,
                    "onnx::Conv_288",
                    Some("onnx::Conv_289"),
                    per_channel(ERB / 4),
                )?,
                erb.conv(
                    d,
                    "onnx::Conv_294",
                    Some("onnx::Conv_295"),
                    per_channel(ERB / 4),
                )?,
                erb.conv(
                    d,
                    "onnx::Conv_300",
                    Some("onnx::Conv_301"),
                    per_channel(ERB / 2),
                )?,
                erb.conv(
                    d,
                    "onnx::Conv_306",
                    Some("onnx::Conv_307"),
                    per_channel(ERB),
                )?,
            ],
            convt3: separable(
                &erb,
                ["convt3.0.weight", "onnx::Conv_291", "onnx::Conv_292"],
                1,
                ERB / 4,
            )?,
            convt2: (
                d.upload(erb.get("convt2.0.weight", &[CH, 1, 1, 3])?),
                erb.conv(
                    d,
                    "onnx::Conv_297",
                    Some("onnx::Conv_298"),
                    pointwise(ERB / 2),
                )?,
            ),
            convt1: (
                d.upload(erb.get("convt1.0.weight", &[CH, 1, 1, 3])?),
                erb.conv(d, "onnx::Conv_303", Some("onnx::Conv_304"), pointwise(ERB))?,
            ),
            conv0_out: erb.conv(
                d,
                "onnx::Conv_309",
                Some("onnx::Conv_310"),
                over_frequency(1, CH, 1, 3, 1, ERB, DfnAct::Sigmoid),
            )?,

            df_in: df.grouped(d, "df_gru.linear_in.0.weight", 8, 64, 32, DfnAct::Relu)?,
            df_gru: [
                df.gru(d, "onnx::GRU_291", "onnx::GRU_292", "onnx::GRU_293", HIDDEN)?,
                df.gru(d, "onnx::GRU_311", "onnx::GRU_312", "onnx::GRU_313", HIDDEN)?,
            ],
            df_skip: df.grouped(d, "df_skip.weight", 16, 32, 16, DfnAct::None)?,
            df_convp: (
                df.conv(
                    d,
                    "df_convp.1.weight",
                    None,
                    DfnConv {
                        out: 2 * DF_ORDER,
                        inp_g: CH / 2,
                        groups: 2,
                        kt: DF_FRAMES,
                        kf: 1,
                        stride: 1,
                        fin: DF_BINS,
                        act: DfnAct::None,
                    },
                )?,
                df.conv(
                    d,
                    "onnx::Conv_268",
                    Some("onnx::Conv_269"),
                    over_frequency(2 * DF_ORDER, 2 * DF_ORDER, 1, 1, 1, DF_BINS, DfnAct::Relu),
                )?,
            ),
            df_out: df.grouped(d, "df_out.0.weight", 16, 16, 60, DfnAct::Tanh)?,
            dev,
        };
        Ok(weights)
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    fn conv(&self, c: &Conv, x: &Tensor, t0: usize) -> Tensor {
        let mut y = self.dev.empty(c.s.out * c.s.fout());
        self.dev
            .dfn_conv(x, 0, t0, &c.w, c.b.as_ref(), c.s, &mut y, 0);
        y
    }

    /// A depthwise convolution, then a pointwise one.
    fn separable(&self, pair: &(Conv, Conv), x: &Tensor) -> Tensor {
        self.conv(&pair.1, &self.conv(&pair.0, x, 0), 0)
    }

    /// A transposed convolution that doubles the bins, then a pointwise one.
    fn widened(&self, pair: &(Tensor, Conv), x: &Tensor, fin: usize) -> Tensor {
        let mut wide = self.dev.empty(CH * 2 * fin);
        self.dev.dfn_convt(x, &pair.0, CH, fin, &mut wide);
        self.conv(&pair.1, &wide, 0)
    }

    fn grouped(&self, l: &Grouped, x: &Tensor) -> Tensor {
        let mut y = self.dev.empty(l.groups * l.out);
        self.dev
            .dfn_grouped(x, 0, &l.w, l.groups, l.inp, l.out, l.act, &mut y, 0);
        y
    }

    /// [a, b] to [b, a].
    fn swap(&self, x: &Tensor, a: usize, b: usize) -> Tensor {
        let mut y = self.dev.empty(a * b);
        self.dev.dfn_swap(x, a, b, &mut y);
        y
    }

    /// One step of a GRU layer: `h` from itself and `x`.
    fn gru(&self, layer: &Gru, x: &Tensor, h: &mut Tensor) {
        let gates = 3 * HIDDEN;
        let (mut gx, mut gh) = (self.dev.empty(gates), self.dev.empty(gates));
        self.dev
            .dfn_affine(x, 0, &layer.w, &layer.wb, layer.inp, gates, &mut gx, 0);
        self.dev
            .dfn_affine(h, 0, &layer.r, &layer.rb, HIDDEN, gates, &mut gh, 0);
        self.dev.dfn_gru_cell(&gx, &gh, h, HIDDEN);
    }
}

/// What the networks gave for a frame.
pub struct Frame {
    /// The local signal-to-noise estimate, in dB.
    pub lsnr: f32,
    /// A gain per band, when the first stage applies.
    pub gains: Option<Vec<f32>>,
    /// The deep filter, [DF_BINS, DF_ORDER, 2] (real, imaginary), when the
    /// second stage applies.
    pub coefs: Option<Vec<f32>>,
}

/// Which stages a frame goes through, decided from the encoder's estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stages {
    /// Run the ERB decoder and apply its gains.
    pub gains: bool,
    /// Apply zero gains instead: nothing but noise.
    pub silence: bool,
    /// Run the DF decoder and apply its filter.
    pub filter: bool,
}

/// The networks with the state of one stream.
pub struct Net {
    w: Arc<Weights>,
    /// The hidden vectors of the five GRU layers: the encoder's, the ERB
    /// decoder's two, the DF decoder's two.
    h: [Tensor; 5],
    /// The last `DF_FRAMES` maps the DF decoder was given, as a ring.
    df_history: Tensor,
    df_newest: usize,
}

impl Net {
    pub fn new(w: Arc<Weights>) -> Net {
        let dev = &w.dev;
        Net {
            h: std::array::from_fn(|_| dev.zeros(HIDDEN)),
            df_history: dev.zeros(DF_FRAMES * CH * DF_BINS),
            df_newest: DF_FRAMES - 1,
            w,
        }
    }

    /// The networks on one frame. `erb` is the band energies of the last
    /// `INPUT_FRAMES` frames, oldest first ([frames, ERB]); `spec` their
    /// low bins ([frames, 2, DF_BINS]: real parts, then imaginary).
    /// `stages` decides from the signal-to-noise estimate what else runs.
    pub fn frame(
        &mut self,
        erb: &[f32],
        spec: &[f32],
        stages: impl Fn(f32) -> Stages,
    ) -> Result<Frame> {
        if erb.len() != INPUT_FRAMES * ERB || spec.len() != INPUT_FRAMES * 2 * DF_BINS {
            bail!("a frame's features have the wrong size");
        }
        let w = self.w.clone();
        let dev = &w.dev;

        // ---- encoder
        let (erb_in, spec_in) = (dev.upload(erb), dev.upload(spec));
        let e0 = w.conv(&w.erb_conv0, &erb_in, 0);
        let e1 = w.separable(&w.erb_conv[0], &e0);
        let e2 = w.separable(&w.erb_conv[1], &e1);
        let e3 = w.separable(&w.erb_conv[2], &e2);
        let c0 = w.separable(&w.df_conv0, &spec_in);
        let c1 = w.separable(&w.df_conv1, &c0);
        // [channels, bins] to [bins, channels], the order the linear layers take
        let c1 = w.swap(&c1, CH, DF_BINS / 2);
        let cemb = w.grouped(&w.df_fc_emb, &c1);
        let mut combined = w.swap(&e3, CH, ERB / 4);
        dev.add(&mut combined, 0, &cemb, 0, EMB);
        let x = w.grouped(&w.enc_in, &combined);
        w.gru(&w.enc_gru, &x, &mut self.h[0]);
        let emb = w.grouped(&w.enc_out, &self.h[0]);
        let mut lsnr = dev.empty(1);
        dev.dfn_affine(&emb, 0, &w.lsnr_w, &w.lsnr_b, EMB, 1, &mut lsnr, 0);
        let lsnr = dev.download(&lsnr)[0];
        let lsnr = LSNR_SCALE / (1.0 + (-lsnr).exp()) + LSNR_OFFSET;
        let run = stages(lsnr);

        // ---- ERB decoder: a gain per band
        let mut out = dev.empty(ERB + DF_BINS * 2 * DF_ORDER);
        if run.gains {
            let x = w.grouped(&w.erb_in, &emb);
            let (first, second) = self.h[1..3].split_at_mut(1);
            w.gru(&w.erb_gru[0], &x, &mut first[0]);
            w.gru(&w.erb_gru[1], &first[0], &mut second[0]);
            let d = w.grouped(&w.erb_out, &second[0]);
            let d = w.swap(&d, ERB / 4, CH);
            // up the pyramid: each of the encoder's maps through its own
            // gain, plus what came from below, then widened
            let mut p3 = w.conv(&w.pathway[0], &e3, 0);
            dev.add(&mut p3, 0, &d, 0, CH * ERB / 4);
            let u3 = w.separable(&w.convt3, &p3);
            let mut p2 = w.conv(&w.pathway[1], &e2, 0);
            dev.add(&mut p2, 0, &u3, 0, CH * ERB / 4);
            let u2 = w.widened(&w.convt2, &p2, ERB / 4);
            let mut p1 = w.conv(&w.pathway[2], &e1, 0);
            dev.add(&mut p1, 0, &u2, 0, CH * ERB / 2);
            let u1 = w.widened(&w.convt1, &p1, ERB / 2);
            let mut p0 = w.conv(&w.pathway[3], &e0, 0);
            dev.add(&mut p0, 0, &u1, 0, CH * ERB);
            let c = &w.conv0_out;
            dev.dfn_conv(&p0, 0, 0, &c.w, c.b.as_ref(), c.s, &mut out, 0);
        }

        // ---- DF decoder: the filter of each low bin
        if run.filter {
            // its convolution over time sees the last maps it was given
            self.df_newest = (self.df_newest + 1) % DF_FRAMES;
            let map = CH * DF_BINS;
            dev.copy(&mut self.df_history, self.df_newest * map, &c0, 0, map);
            let x = w.grouped(&w.df_in, &emb);
            let (first, second) = self.h[3..5].split_at_mut(1);
            w.gru(&w.df_gru[0], &x, &mut first[0]);
            w.gru(&w.df_gru[1], &first[0], &mut second[0]);
            let mut c = w.grouped(&w.df_skip, &emb);
            dev.add(&mut c, 0, &second[0], 0, HIDDEN);
            let oldest = (self.df_newest + 1) % DF_FRAMES;
            let path = w.conv(&w.df_convp.0, &self.df_history, oldest);
            let path = w.conv(&w.df_convp.1, &path, 0);
            let path = w.swap(&path, 2 * DF_ORDER, DF_BINS);
            let l = &w.df_out;
            dev.dfn_grouped(&c, 0, &l.w, l.groups, l.inp, l.out, l.act, &mut out, ERB);
            dev.add(&mut out, ERB, &path, 0, DF_BINS * 2 * DF_ORDER);
        }

        let (gains, coefs) = if run.gains || run.filter {
            let host = dev.download(&out);
            (
                run.gains.then(|| host[..ERB].to_vec()),
                run.filter.then(|| host[ERB..].to_vec()),
            )
        } else {
            (None, None)
        };
        Ok(Frame {
            lsnr,
            gains: gains.or_else(|| run.silence.then(|| vec![0.0; ERB])),
            coefs,
        })
    }
}
