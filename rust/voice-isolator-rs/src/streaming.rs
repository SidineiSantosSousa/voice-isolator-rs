//! Streaming inference (`streaming.py`: `Stream`): the isolated voice leaves
//! as the audio arrives.
//!
//! Samples are pushed in pieces of any size. Every block of new frames runs
//! once with the state carried (time attention over a sliding cache of past
//! keys, the time Mamba's recurrence, the STFT's overlap-add), and output
//! samples are released as soon as every frame that touches them has been
//! synthesized. With `window_frames` and `crossfade_frames` set, the time
//! attention never looks back across a window boundary: a second lane starts
//! before each boundary with the Mamba states cloned and the attention empty,
//! the two decoder outputs blend over the crossfade, and the new lane carries
//! on. See the Python module's docstring for the full semantics, which this
//! port keeps.

use anyhow::{bail, Result};
use realfft::num_complex::Complex32;

use crate::backend::{Mask, QkvSplit, Tensor};
use crate::dsp;
use crate::model::{rope_tables, Block, MambaState, Network};

struct AttentionState {
    buffers: Option<(Tensor, Tensor)>,
    end: usize,
}

enum LaneState {
    Attention(AttentionState),
    Mamba(Option<MambaState>),
}

pub struct Stream<'a> {
    net: &'a Network,
    block_frames: usize,
    cache_frames: usize,
    lookahead: usize,
    n_fft: usize,
    hop: usize,
    states: Vec<LaneState>,
    states_b: Option<Vec<LaneState>>,
    spare: Vec<Option<(Tensor, Tensor)>>,
    window_frames: Option<usize>,
    crossfade_frames: Option<usize>,
    pub boundaries: Vec<usize>,
    capacity: usize,
    cos: Tensor,
    sin: Tensor,
    clips: Option<usize>,
    audio: Vec<Vec<f32>>,
    audio_base: usize,
    frames: usize,
    emitted: usize,
    raw: Vec<Vec<Vec<f32>>>,
    spectra: Vec<Vec<Vec<Complex32>>>,
    pending_base: usize,
    ola: Vec<Vec<f32>>,
    envelope: Vec<Vec<f32>>,
    ola_base: usize,
    released: usize,
    closed: bool,
    limits: Option<Vec<usize>>,
}

fn fresh_states(net: &Network) -> Vec<LaneState> {
    net.blocks
        .iter()
        .map(|b| match b {
            Block::Attention { .. } => LaneState::Attention(AttentionState {
                buffers: None,
                end: 0,
            }),
            Block::Mamba { .. } => LaneState::Mamba(None),
        })
        .collect()
}

impl<'a> Stream<'a> {
    pub fn new(
        net: &'a Network,
        block_frames: usize,
        cache_frames: Option<usize>,
        lengths: Option<Vec<usize>>,
        window_frames: Option<usize>,
        crossfade_frames: Option<usize>,
    ) -> Result<Stream<'a>> {
        if net.offline() {
            bail!("Streaming needs the model at a streaming position: call set_lookahead first (or load with mode='streaming').");
        }
        if block_frames < 1 {
            bail!("Process at least one frame per block.");
        }
        let c = &net.config;
        let default_cache = if c.attention_window_frames > 0 {
            c.attention_window_frames
        } else {
            ((c.chunk_seconds * c.sample_rate as f64 / c.hop_length as f64).round_ties_even()
                as usize)
                .max(1)
        };
        let cache_frames = cache_frames.filter(|&f| f > 0).unwrap_or(default_cache);
        if window_frames.is_some() != crossfade_frames.is_some() {
            bail!("window_frames and crossfade_frames go together.");
        }
        if let (Some(w), Some(x)) = (window_frames, crossfade_frames) {
            if !(0 < x && x < w) {
                bail!("crossfade_frames must be positive and shorter than window_frames.");
            }
        }
        let lane = window_frames.map(|w| w + crossfade_frames.unwrap());
        let capacity = match lane {
            Some(l) if l <= cache_frames + block_frames => l,
            _ => cache_frames + (cache_frames / 2).max(block_frames),
        };
        let (cos, sin) = rope_tables(capacity, c.head_dim());
        let dev = &net.device;
        let blocks = net.blocks.len();
        Ok(Stream {
            block_frames,
            cache_frames,
            lookahead: net.lookahead_frames(),
            n_fft: c.n_fft,
            hop: c.hop_length,
            states: fresh_states(net),
            states_b: None,
            spare: (0..blocks).map(|_| None).collect(),
            window_frames,
            crossfade_frames,
            boundaries: vec![],
            capacity,
            cos: dev.upload(&cos),
            sin: dev.upload(&sin),
            clips: None,
            audio: vec![],
            audio_base: 0,
            frames: 0,
            emitted: 0,
            raw: vec![],
            spectra: vec![],
            pending_base: 0,
            ola: vec![],
            envelope: vec![],
            ola_base: 0,
            released: 0,
            closed: false,
            limits: lengths.map(|l| l.iter().map(|n| n / c.hop_length + 1).collect()),
            net,
        })
    }

    /// Input samples that must follow an output sample before its release.
    pub fn latency_samples(&self) -> usize {
        self.n_fft + self.hop * self.lookahead
    }

    fn analyze(&self, first: usize, count: usize) -> Vec<Vec<Vec<Complex32>>> {
        let total = self.audio_base + self.audio[0].len();
        (0..count)
            .map(|f| {
                let start = ((first + f) * self.hop) as isize - (self.n_fft / 2) as isize;
                self.audio
                    .iter()
                    .map(|clip| {
                        let segment: Vec<f32> = (0..self.n_fft as isize)
                            .map(|j| {
                                let i = start + j;
                                if i >= self.audio_base as isize && i < total as isize {
                                    clip[i as usize - self.audio_base]
                                } else {
                                    0.0
                                }
                            })
                            .collect();
                        self.net.fft.analyze(&segment)
                    })
                    .collect()
            })
            .collect()
    }

    fn clone_states(&self, states: &[LaneState]) -> Vec<LaneState> {
        let dev = &self.net.device;
        states
            .iter()
            .map(|s| match s {
                LaneState::Mamba(m) => LaneState::Mamba(m.as_ref().map(|m| MambaState {
                    tail: dev.clone_tensor(&m.tail),
                    ssm: dev.clone_tensor(&m.ssm),
                })),
                LaneState::Attention(_) => LaneState::Attention(AttentionState {
                    buffers: None,
                    end: 0,
                }),
            })
            .collect()
    }

    /// One lane's attention for its new frames; returns [rows, frames, width].
    fn attend_lane(
        &self,
        st: &mut AttentionState,
        qkv: &Tensor,
        qoff: usize,
        rows: usize,
        frames: usize,
        exclusive: bool,
    ) -> Tensor {
        let net = self.net;
        let dev = &net.device;
        let (h, d) = (net.config.num_heads, net.config.head_dim());
        let cap = self.capacity;
        if st.end + frames > cap {
            let keep = st.end.min(self.cache_frames);
            let shift = st.end - keep;
            if let Some((k, v)) = st.buffers.as_mut() {
                dev.compact(
                    k,
                    rows * h,
                    cap,
                    d,
                    shift,
                    keep,
                    Some((&self.cos, &self.sin)),
                );
                dev.compact(v, rows * h, cap, d, shift, keep, None);
            }
            st.end = keep;
        }
        // buffers of another size (never the case after `reserve`, which
        // sizes them for the accepted clip count) must not reach the kernels
        let wanted = rows * h * cap * d;
        if st
            .buffers
            .as_ref()
            .is_some_and(|b| b.0.len != wanted || b.1.len != wanted)
        {
            assert_eq!(
                st.end, 0,
                "attention buffers of the wrong size hold a lane's past"
            );
            st.buffers = None;
        }
        if st.buffers.is_none() {
            // a lane reads only the slots it has written, so nothing is zeroed
            st.buffers = Some((dev.empty(rows * h * cap * d), dev.empty(rows * h * cap * d)));
        }
        let (keys, values) = st.buffers.as_mut().unwrap();
        let first = st.end;
        let mut q = dev.empty(rows * h * frames * d);
        let split = QkvSplit {
            rows,
            frames,
            heads: h,
            head_dim: d,
            capacity: cap,
            slot0: first,
            rope: true,
        };
        dev.split_qkv(
            qkv, qoff, split, &mut q, keys, values, 0, &self.cos, &self.sin,
        );
        st.end = first + frames;
        let past = first.min(self.cache_frames);
        let mut o = dev.empty(rows * h * frames * d);
        let mask = Mask {
            causal: true,
            q_offset: past,
            window: net.config.attention_window_frames,
        };
        net.attend(
            &q,
            keys,
            values,
            &mut o,
            rows * h,
            frames,
            past + frames,
            first - past,
            cap,
            mask,
        );
        if exclusive {
            dev.exclusive(&mut o, rows * h, frames, d, values, 0, cap, first);
        }
        dev.merge_heads(&o, rows, h, frames, d)
    }

    /// The blocks over the new frames for each lane's states, the lanes
    /// stacked into one batch: [lanes * clips, bands, frames, width].
    fn backbone(
        &self,
        features: Tensor,
        clips: usize,
        frames: usize,
        lanes: &mut [Vec<LaneState>],
    ) -> Tensor {
        let net = self.net;
        let dev = &net.device;
        let (bands, w) = (net.bands(), net.config.width);
        let r = clips * bands;
        let n_lanes = lanes.len();
        let rows_all = n_lanes * r;
        let per_lane = r * frames * w;
        let mut x = if n_lanes == 1 {
            features
        } else {
            let mut x = dev.empty(n_lanes * per_lane);
            for l in 0..n_lanes {
                dev.copy(&mut x, l * per_lane, &features, 0, per_lane);
            }
            x
        };
        for (index, block) in net.blocks.iter().enumerate() {
            x = match block {
                Block::Attention { time, band } => {
                    let h = net.norm(&x, rows_all * frames, &time.norm1, w);
                    let qkv = net.linear(&h, rows_all * frames, &time.qkv);
                    let mut attn = dev.empty(rows_all * frames * w);
                    for (l, lane) in lanes.iter_mut().enumerate() {
                        let LaneState::Attention(st) = &mut lane[index] else {
                            unreachable!()
                        };
                        let o = self.attend_lane(
                            st,
                            &qkv,
                            l * r * frames * 3 * w,
                            r,
                            frames,
                            time.exclusive,
                        );
                        dev.copy(&mut attn, l * per_lane, &o, 0, per_lane);
                    }
                    net.time_tail(time, &mut x, &attn, rows_all * frames);
                    net.band_half(band, x, n_lanes * clips, frames)
                }
                Block::Mamba { time, freq } => {
                    let dims = net.mamba_dims(r, frames);
                    let tail_n = r * dims.inner * (dims.kernel - 1);
                    let ssm_n = r * dims.inner * dims.states;
                    let carried: Option<MambaState> = {
                        let have: Vec<&MambaState> = lanes
                            .iter()
                            .filter_map(|lane| match &lane[index] {
                                LaneState::Mamba(m) => m.as_ref(),
                                _ => None,
                            })
                            .collect();
                        if have.len() < n_lanes {
                            None
                        } else if n_lanes == 1 {
                            Some(MambaState {
                                tail: dev.clone_tensor(&have[0].tail),
                                ssm: dev.clone_tensor(&have[0].ssm),
                            })
                        } else {
                            let mut tail = dev.empty(n_lanes * tail_n);
                            let mut ssm = dev.empty(n_lanes * ssm_n);
                            for (l, m) in have.iter().enumerate() {
                                dev.copy(&mut tail, l * tail_n, &m.tail, 0, tail_n);
                                dev.copy(&mut ssm, l * ssm_n, &m.ssm, 0, ssm_n);
                            }
                            Some(MambaState { tail, ssm })
                        }
                    };
                    let (mut fwd, out_state) =
                        net.mamba(&time.forward, &x, rows_all, frames, carried.as_ref());
                    for (l, lane) in lanes.iter_mut().enumerate() {
                        let mut tail = dev.empty(tail_n);
                        let mut ssm = dev.empty(ssm_n);
                        dev.copy(&mut tail, 0, &out_state.tail, l * tail_n, tail_n);
                        dev.copy(&mut ssm, 0, &out_state.ssm, l * ssm_n, ssm_n);
                        lane[index] = LaneState::Mamba(Some(MambaState { tail, ssm }));
                    }
                    dev.add(&mut fwd, 0, &x, 0, rows_all * frames * w);
                    let y = net.bimamba_out(time, &fwd, None, rows_all * frames);
                    dev.add(&mut x, 0, &y, 0, rows_all * frames * w);
                    net.freq_half(freq, x, n_lanes * clips, frames)
                }
            };
            net.apply_film(&mut x, index, rows_all * frames);
        }
        x
    }

    fn next_cut(&self) -> usize {
        match (self.window_frames, self.crossfade_frames) {
            (Some(w), Some(x)) => {
                let start = self.frames - self.frames % w;
                let crossfade_start = start + w - x;
                if self.frames < crossfade_start {
                    crossfade_start
                } else {
                    start + w
                }
            }
            _ => self.frames + self.block_frames,
        }
    }

    /// The backbone and decoder over spectra [frames][clips][bins]; returns
    /// the raw decoder output [frames][clips][bins * 4].
    fn run_block(&mut self, spectra: &[Vec<Vec<Complex32>>]) -> Result<Vec<Vec<Vec<f32>>>> {
        let net = self.net;
        let clips = spectra[0].len();
        let frames = spectra.len();
        let by_clip: Vec<Vec<Vec<Complex32>>> = (0..clips)
            .map(|c| spectra.iter().map(|f| f[c].clone()).collect())
            .collect();
        let features = net.encode(&by_clip);
        let raw = match (self.window_frames, self.crossfade_frames) {
            (None, _) | (_, None) => {
                let mut lanes = vec![std::mem::take(&mut self.states)];
                let out = self.backbone(features, clips, frames, &mut lanes);
                self.states = lanes.pop().unwrap();
                net.decode(out, clips, frames)
            }
            (Some(wf), Some(xf)) => self.windowed(features, clips, frames, wf, xf)?,
        };
        Ok((0..frames)
            .map(|f| raw.iter().map(|clip| clip[f].clone()).collect())
            .collect())
    }

    fn windowed(
        &mut self,
        features: Tensor,
        clips: usize,
        frames: usize,
        wf: usize,
        xf: usize,
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let net = self.net;
        let first = self.frames % wf;
        let crossfade_start = wf - xf;
        if first + frames > wf || (first < crossfade_start && crossfade_start < first + frames) {
            bail!("a block crossed a crossfade start or a window boundary");
        }
        if first >= crossfade_start && self.states_b.is_none() {
            let mut b = self.clone_states(&self.states);
            for (state, spare) in b.iter_mut().zip(self.spare.iter_mut()) {
                if let (LaneState::Attention(st), Some(buf)) = (state, spare.take()) {
                    st.buffers = Some(buf);
                }
            }
            self.states_b = Some(b);
        }
        if first < crossfade_start {
            let mut lanes = vec![std::mem::take(&mut self.states)];
            let out = self.backbone(features, clips, frames, &mut lanes);
            self.states = lanes.pop().unwrap();
            return Ok(net.decode(out, clips, frames));
        }
        let mut lanes = vec![
            std::mem::take(&mut self.states),
            self.states_b.take().unwrap(),
        ];
        let out = self.backbone(features, clips, frames, &mut lanes);
        let lane_b = lanes.pop().unwrap();
        self.states = lanes.pop().unwrap();
        self.states_b = Some(lane_b);
        let both = net.decode(out, 2 * clips, frames);
        let (raw_a, raw_b) = both.split_at(clips);
        let blended: Vec<Vec<Vec<f32>>> = raw_a
            .iter()
            .zip(raw_b)
            .map(|(ca, cb)| {
                ca.iter()
                    .zip(cb)
                    .enumerate()
                    .map(|(i, (fa, fb))| {
                        let weight = (((first + i) as f32 - crossfade_start as f32 + 1.0)
                            / xf as f32)
                            .clamp(0.0, 1.0);
                        fa.iter()
                            .zip(fb)
                            .map(|(a, b)| a * (1.0 - weight) + b * weight)
                            .collect()
                    })
                    .collect()
            })
            .collect();
        if first + frames == wf {
            self.boundaries.push(self.frames + frames);
            let old = std::mem::replace(&mut self.states, self.states_b.take().unwrap());
            self.spare = old
                .into_iter()
                .map(|s| match s {
                    LaneState::Attention(a) => a.buffers,
                    LaneState::Mamba(_) => None,
                })
                .collect();
        }
        Ok(blended)
    }

    /// Synthesizes the next frame from the decoder's output read `lookahead`
    /// frames later; the last computed frame serves every frame beyond it,
    /// and a clip's own last frame once the clip has ended.
    fn synthesize(&mut self) {
        let index = self.emitted;
        let clips = self.audio.len();
        let window = &self.net.fft.window;
        let spectrum_frame = &self.spectra[index - self.pending_base];
        let start = index * self.hop - self.ola_base;
        let needed = start + self.n_fft;
        for clip in 0..clips {
            let limit = self.limits.as_ref().map(|l| l[clip]);
            let last = limit.map_or(self.frames, |l| self.frames.min(l)) as isize - 1;
            let source = if (index as isize) <= last {
                ((index + self.lookahead) as isize).min(last) as usize
            } else {
                index
            };
            let raw = &self.raw[source - self.pending_base][clip];
            let delta =
                dsp::correction(raw, &spectrum_frame[clip], self.net.config.correction_bound);
            let frame = self.net.fft.synthesize(&delta);
            let active = limit.map_or(1.0, |l| if index < l { 1.0 } else { 0.0 });
            if needed > self.ola[clip].len() {
                self.ola[clip].resize(needed, 0.0);
                self.envelope[clip].resize(needed, 0.0);
            }
            for j in 0..self.n_fft {
                self.ola[clip][start + j] += frame[j] * active;
                self.envelope[clip][start + j] += window[j] * window[j] * active;
            }
        }
        self.emitted += 1;
    }

    fn advance(&mut self, limit: usize) -> Result<()> {
        while self.frames < limit {
            let count = self
                .block_frames
                .min(limit - self.frames)
                .min(self.next_cut() - self.frames);
            let spectra = self.analyze(self.frames, count);
            let raw = self.run_block(&spectra)?;
            self.raw.extend(raw);
            self.spectra.extend(spectra);
            self.frames += count;
        }
        while self.emitted + self.lookahead < self.frames {
            self.synthesize();
        }
        self.trim();
        Ok(())
    }

    fn trim(&mut self) {
        let drop = self.emitted - self.pending_base;
        self.raw.drain(..drop.min(self.raw.len()));
        self.spectra.drain(..drop.min(self.spectra.len()));
        self.pending_base = self.emitted;
        if self.released > self.ola_base {
            let keep_from = self.released - self.ola_base;
            for (o, e) in self.ola.iter_mut().zip(self.envelope.iter_mut()) {
                o.drain(..keep_from.min(o.len()));
                e.drain(..keep_from.min(e.len()));
            }
            self.ola_base = self.released;
        }
        let needed_from = self
            .released
            .min((self.frames * self.hop).saturating_sub(self.n_fft / 2));
        if needed_from > self.audio_base {
            let drop_audio = needed_from - self.audio_base;
            for a in self.audio.iter_mut() {
                a.drain(..drop_audio.min(a.len()));
            }
            self.audio_base = needed_from;
        }
    }

    /// Output samples [released, upto): input plus synthesized change.
    fn release(&mut self, upto: isize) -> Vec<Vec<f32>> {
        let total = self.audio_base + self.audio.first().map_or(0, |a| a.len());
        let start = self.released;
        let stop = upto.min(total as isize);
        if stop <= start as isize {
            return vec![vec![]; self.audio.len()];
        }
        let stop = stop as usize;
        let offset = (self.n_fft / 2) as isize - self.ola_base as isize;
        let out = (0..self.audio.len())
            .map(|clip| {
                (start..stop)
                    .map(|i| {
                        let k = (i as isize + offset) as usize;
                        let env = self.envelope[clip].get(k).copied().unwrap_or(0.0);
                        let ola = self.ola[clip].get(k).copied().unwrap_or(0.0);
                        self.audio[clip][i - self.audio_base] + ola / env.max(1e-11)
                    })
                    .collect()
            })
            .collect();
        self.released = stop;
        out
    }

    /// Allocates the attention buffers of the first lane and, with windows,
    /// the spare pair the second lane will take, so that no block of the
    /// session pays for a large allocation.
    fn reserve(&mut self, clips: usize) {
        let net = self.net;
        let n = clips * net.bands() * net.config.num_heads * self.capacity * net.config.head_dim();
        let pair = || Some((net.device.empty(n), net.device.empty(n)));
        for (state, spare) in self.states.iter_mut().zip(self.spare.iter_mut()) {
            if let LaneState::Attention(st) = state {
                if st.buffers.is_none() {
                    st.buffers = pair();
                }
                if self.window_frames.is_some() && spare.is_none() {
                    *spare = pair();
                }
            }
        }
    }

    fn accept(&mut self, samples: &[Vec<f32>]) -> Result<()> {
        if samples.is_empty() {
            bail!("Push at least one clip.");
        }
        match self.clips {
            None => {
                if let Some(l) = &self.limits {
                    if l.len() != samples.len() {
                        bail!("lengths names every clip of the batch.");
                    }
                }
                // only now is the clip count known to be the session's: the
                // buffers are never sized for a batch that was refused
                self.reserve(samples.len());
                self.clips = Some(samples.len());
                self.audio = vec![vec![]; samples.len()];
                self.ola = vec![vec![0.0; self.n_fft]; samples.len()];
                self.envelope = vec![vec![0.0; self.n_fft]; samples.len()];
            }
            Some(c) if c != samples.len() => {
                bail!("Every push of a session has the same rank and batch.")
            }
            _ => {}
        }
        if samples.iter().any(|s| s.len() != samples[0].len()) {
            bail!("Every clip of a push holds the same number of samples.");
        }
        for (a, s) in self.audio.iter_mut().zip(samples) {
            a.extend_from_slice(s);
        }
        Ok(())
    }

    /// Feeds new samples of every clip; returns the output samples that became final.
    pub fn push(&mut self, samples: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if self.closed {
            bail!("The stream was flushed.");
        }
        self.accept(samples)?;
        let total = (self.audio_base + self.audio[0].len()) as i64;
        let computable = (total - (self.n_fft / 2) as i64).div_euclid(self.hop as i64) + 1;
        self.advance(computable.max(0) as usize)?;
        let out = self.release((self.emitted * self.hop) as isize - (self.n_fft / 2) as isize);
        self.trim();
        Ok(out)
    }

    /// Feeds new samples of one clip.
    pub fn push_mono(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        Ok(self.push(&[samples.to_vec()])?.remove(0))
    }

    /// Ends the stream and returns every remaining output sample.
    pub fn flush(&mut self) -> Result<Vec<Vec<f32>>> {
        if self.closed || self.clips.is_none() {
            self.closed = true;
            return Ok(vec![vec![]; self.audio.len()]);
        }
        self.closed = true;
        let total = self.audio_base + self.audio[0].len();
        self.advance(total / self.hop + 1)?;
        while self.emitted < self.frames {
            self.synthesize();
        }
        Ok(self.release(total as isize))
    }

    pub fn flush_mono(&mut self) -> Result<Vec<f32>> {
        Ok(self.flush()?.into_iter().next().unwrap_or_default())
    }
}
