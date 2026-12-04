//! `VoiceIsolator`, the public inference API, offline or streaming
//! (`isolator.py`).

use anyhow::{bail, Result};

use crate::audio::{fit_length, SR};
use crate::backend::Device;
use crate::config::window_samples;
use crate::model::Network;
use crate::registry;
use crate::resample::resample;
use crate::streaming::Stream;

pub const STREAM_PIECE_SECONDS: f64 = 0.5;
pub const STREAM_WINDOW_FRAMES: usize = 600;
pub const STREAM_CROSSFADE_FRAMES: usize = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Offline,
    Streaming,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Mode> {
        match s {
            "offline" => Ok(Mode::Offline),
            "streaming" => Ok(Mode::Streaming),
            _ => bail!("mode must be one of (offline, streaming), got {s:?}."),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Offline => "offline",
            Mode::Streaming => "streaming",
        }
    }
}

/// How a `VoiceIsolator` is loaded; `Default` matches the Python defaults.
#[derive(Clone, Debug)]
pub struct Options {
    pub device: Option<String>,
    pub precision: String,
    pub mode: Mode,
    pub lookahead_frames: usize,
    pub block_frames: usize,
    pub cache_frames: Option<usize>,
    pub window_frames: Option<usize>,
    pub crossfade_frames: Option<usize>,
    pub offline_passes: Option<usize>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            device: None,
            precision: "auto".into(),
            mode: Mode::Offline,
            lookahead_frames: 0,
            block_frames: 4,
            cache_frames: None,
            window_frames: None,
            crossfade_frames: None,
            offline_passes: None,
        }
    }
}

/// Resolves the stream's windowing: None takes the default, 0 turns it off.
fn windows(
    window: Option<usize>,
    crossfade: Option<usize>,
    default: (usize, usize),
) -> Result<(Option<usize>, Option<usize>)> {
    let window = window.unwrap_or(default.0);
    if window == 0 {
        return Ok((None, None));
    }
    let crossfade = crossfade.unwrap_or(default.1);
    if !(0 < crossfade && crossfade < window) {
        bail!("crossfade_frames must be positive and shorter than window_frames.");
    }
    Ok((Some(window), Some(crossfade)))
}

pub struct VoiceIsolator {
    pub model: Network,
    pub mode: Mode,
    pub lookahead: usize,
    pub offline_passes: usize,
    pub block_frames: usize,
    pub cache_frames: Option<usize>,
    pub window_frames: Option<usize>,
    pub crossfade_frames: Option<usize>,
}

impl VoiceIsolator {
    /// Loads the Hub repository id (the mode picks its checkpoint), a
    /// registry name, an `hf://` spec or a local `.safetensors` file.
    pub fn load(model: &str, opts: Options) -> Result<VoiceIsolator> {
        VoiceIsolator::load_cancellable(model, opts, None)
    }

    /// `load`, with a flag that ends a model download in progress when it
    /// is set (a front end closing while the first run fetches the weights).
    pub fn load_cancellable(
        model: &str,
        opts: Options,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<VoiceIsolator> {
        if !["auto", "fp32"].contains(&opts.precision.as_str()) {
            if ["fp16", "bf16"].contains(&opts.precision.as_str()) {
                bail!("precision {} is not implemented by the Rust port: it runs float32 (auto or fp32).", opts.precision);
            }
            bail!(
                "precision must be 'auto' or one of [bf16, fp16, fp32], got {:?}",
                opts.precision
            );
        }
        // VOICE_ISOLATOR_TIMING=1 prints where the start-up time goes
        let timing = std::env::var_os("VOICE_ISOLATOR_TIMING").is_some();
        let t = std::time::Instant::now();
        let (device, path, t_device, t_resolve);
        if crate::backend::levers::get().overlap_startup {
            // The processor is prepared here while another thread finds and
            // verifies the model file: neither needs the other. The device's
            // error is reported first, as when they ran in turn, and a device
            // that fails stops a download that had started.
            use std::sync::atomic::{AtomicBool, Ordering};
            let stop = AtomicBool::new(false);
            let mode = opts.mode.name();
            let (dev, found, ready) = std::thread::scope(|s| {
                let finder = s.spawn(|| registry::resolve_cancellable(model, mode, Some(&stop)));
                let dev = Device::parse(opts.device.as_deref());
                let ready = t.elapsed();
                if dev.is_err() {
                    stop.store(true, Ordering::Relaxed);
                }
                while !finder.is_finished() {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        stop.store(true, Ordering::Relaxed);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                (dev, finder.join(), ready)
            });
            t_device = ready;
            device = dev?;
            path = match found {
                Ok(p) => p?,
                Err(panic) => std::panic::resume_unwind(panic),
            };
            t_resolve = t.elapsed();
        } else {
            device = Device::parse(opts.device.as_deref())?;
            t_device = t.elapsed();
            path = registry::resolve_cancellable(model, opts.mode.name(), cancel)?;
            t_resolve = t.elapsed();
        }
        let net = Network::load(&path, device)?;
        if timing {
            eprintln!(
                "start-up: processor {:.0} ms, model file {:.0} ms, weights {:.0} ms",
                1000.0 * t_device.as_secs_f64(),
                1000.0 * t_resolve.saturating_sub(t_device).as_secs_f64(),
                1000.0 * (t.elapsed() - t_resolve).as_secs_f64()
            );
        }
        VoiceIsolator::from_network(net, opts)
    }

    pub fn from_network(model: Network, opts: Options) -> Result<VoiceIsolator> {
        let config = model.config.clone();
        let offline_passes = match opts.offline_passes {
            None => config.offline_passes,
            Some(0) => bail!("offline_passes must be a whole number of passes, at least 1, got 0."),
            Some(p) if p > 1 && (config.causal || opts.mode == Mode::Streaming) => {
                bail!("offline_passes above 1 applies to the offline mode of a two-sided or dual-mode checkpoint.")
            }
            Some(p) => p,
        };
        if opts.block_frames < 1 {
            bail!("block_frames must be at least 1.");
        }
        if opts.cache_frames == Some(0) {
            bail!("cache_frames must be at least 1.");
        }
        let (window_frames, crossfade_frames) = windows(
            opts.window_frames,
            opts.crossfade_frames,
            (STREAM_WINDOW_FRAMES, STREAM_CROSSFADE_FRAMES),
        )?;
        let mut vi = VoiceIsolator {
            model,
            mode: Mode::Offline,
            lookahead: 0,
            offline_passes,
            block_frames: opts.block_frames,
            cache_frames: opts.cache_frames,
            window_frames,
            crossfade_frames,
        };
        vi.set_lookahead(opts.lookahead_frames)?;
        vi.set_mode(opts.mode)?;
        Ok(vi)
    }

    pub fn sample_rate(&self) -> usize {
        self.model.config.sample_rate
    }

    pub fn frame_seconds(&self) -> f64 {
        self.model.config.hop_length as f64 / self.sample_rate() as f64
    }

    /// The look-ahead positions, in frames, the checkpoint trained at.
    pub fn lookahead_choices(&self) -> Vec<usize> {
        let c = &self.model.config;
        if !c.lookahead_frames_choices.is_empty() {
            return c.lookahead_frames_choices.clone();
        }
        if c.causal {
            vec![c.lookahead_frames]
        } else {
            vec![]
        }
    }

    pub fn set_mode(&mut self, mode: Mode) -> Result<()> {
        let c = self.model.config.clone();
        match mode {
            Mode::Offline => {
                if c.dual_mode {
                    self.model.set_offline()?;
                } else if c.causal {
                    bail!("This checkpoint only streams; load it with mode='streaming'.");
                }
            }
            Mode::Streaming => {
                if self.lookahead_choices().is_empty() {
                    bail!("This checkpoint has no streaming mode: it was trained offline only.");
                }
                self.model.set_lookahead(self.lookahead)?;
            }
        }
        self.mode = mode;
        Ok(())
    }

    pub fn set_lookahead(&mut self, frames: usize) -> Result<()> {
        let choices = self.lookahead_choices();
        if !choices.is_empty() && !choices.contains(&frames) {
            bail!(
                "lookahead_frames must be one of {choices:?} ({} ms each), got {frames}.",
                self.frame_seconds() * 1000.0
            );
        }
        self.lookahead = frames;
        if self.mode == Mode::Streaming {
            self.model.set_lookahead(frames)?;
        }
        Ok(())
    }

    /// The streaming mode's algorithmic latency in samples.
    pub fn latency_samples(&self) -> usize {
        let c = &self.model.config;
        c.n_fft + c.hop_length * self.lookahead
    }

    /// Starts a streaming session; None keeps the isolator's settings, a
    /// window of 0 turns the windows off.
    pub fn stream(
        &self,
        block_frames: Option<usize>,
        cache_frames: Option<usize>,
        lengths: Option<Vec<usize>>,
        window_frames: Option<usize>,
        crossfade_frames: Option<usize>,
    ) -> Result<Stream<'_>> {
        if self.mode != Mode::Streaming {
            bail!("stream() needs mode='streaming'; set the isolator's mode first.");
        }
        let (window, crossfade) = windows(
            window_frames,
            crossfade_frames,
            (
                self.window_frames.unwrap_or(0),
                self.crossfade_frames.unwrap_or(STREAM_CROSSFADE_FRAMES),
            ),
        )?;
        Stream::new(
            &self.model,
            // 0 means "the isolator's own", as Python's `or`
            block_frames.filter(|&b| b > 0).unwrap_or(self.block_frames),
            cache_frames.filter(|&c| c > 0).or(self.cache_frames),
            lengths,
            window,
            crossfade,
        )
    }

    /// Runs two short throwaway sessions over silence so that the first
    /// blocks of a real one do not pay for device allocations and kernel
    /// start-up: one with tiny windows, which goes through single-lane and
    /// two-lane blocks, and one with the session's own settings, which leaves
    /// its attention buffers in the device's pool. Streaming mode only.
    pub fn warm_up(&self) -> Result<()> {
        if self.mode != Mode::Streaming {
            return Ok(());
        }
        let c = &self.model.config;
        let mut lanes = Stream::new(
            &self.model,
            self.block_frames,
            self.cache_frames,
            None,
            Some(8),
            Some(4),
        )?;
        lanes.push_mono(&vec![0.0; c.hop_length * 24])?;
        lanes.flush_mono()?;
        let mut session = self.stream(None, None, None, None, None)?;
        session.push_mono(&vec![0.0; c.n_fft + c.hop_length * self.block_frames])?;
        session.flush_mono()?;
        self.model.device.synchronize();
        Ok(())
    }

    fn stream_render(
        &self,
        inp: &[Vec<f32>],
        lengths: Option<Vec<usize>>,
    ) -> Result<Vec<Vec<f32>>> {
        let mut session = self.stream(None, None, lengths, None, None)?;
        let piece = (STREAM_PIECE_SECONDS * self.sample_rate() as f64) as usize;
        let n = inp[0].len();
        let mut out = vec![vec![]; inp.len()];
        let mut i = 0;
        while i < n {
            let end = (i + piece).min(n);
            let pieces: Vec<Vec<f32>> = inp.iter().map(|c| c[i..end].to_vec()).collect();
            for (o, p) in out.iter_mut().zip(session.push(&pieces)?) {
                o.extend(p);
            }
            i = end;
        }
        for (o, p) in out.iter_mut().zip(session.flush()?) {
            o.extend(p);
        }
        Ok(out)
    }

    fn separate(
        &self,
        inp: &[Vec<f32>],
        chunk: Option<f64>,
        overlap: Option<f64>,
        lengths: Option<Vec<usize>>,
    ) -> Result<Vec<Vec<f32>>> {
        if self.mode == Mode::Streaming {
            return self.stream_render(inp, lengths);
        }
        let mut out = self.model.enhance(inp, chunk, overlap)?;
        for _ in 1..self.offline_passes {
            out = self.model.enhance(&out, chunk, overlap)?;
        }
        Ok(out)
    }

    fn check_windows(&self, chunk: Option<f64>, overlap: Option<f64>) -> Result<()> {
        window_samples(
            chunk.unwrap_or(1.0),
            overlap.unwrap_or(0.0),
            SR,
            self.model.config.hop_length,
        )?;
        Ok(())
    }

    fn prepare(&self, audio: &[f32], sample_rate: usize) -> Result<Vec<f32>> {
        if audio.is_empty() {
            bail!("The audio is empty: there is nothing to isolate.");
        }
        if audio.iter().any(|v| !v.is_finite()) {
            bail!("The audio contains NaN or infinite samples.");
        }
        Ok(resample(audio, sample_rate, self.sample_rate()))
    }

    fn finish(
        &self,
        y: &[f32],
        prepared_len: usize,
        n_in: usize,
        sample_rate: usize,
        output_sample_rate: Option<usize>,
    ) -> Vec<f32> {
        let y = fit_length(y, prepared_len);
        let out_sr = output_sample_rate.filter(|&r| r > 0).unwrap_or(sample_rate);
        let y = resample(&y, self.sample_rate(), out_sr);
        if out_sr == sample_rate {
            fit_length(&y, n_in)
        } else {
            y
        }
    }

    /// Isolates the voice of a mono clip, at the input rate unless overridden.
    pub fn isolate(
        &self,
        audio: &[f32],
        sample_rate: usize,
        output_sample_rate: Option<usize>,
        chunk_seconds: Option<f64>,
        overlap_seconds: Option<f64>,
    ) -> Result<Vec<f32>> {
        self.check_windows(chunk_seconds, overlap_seconds)?;
        let a = self.prepare(audio, sample_rate)?;
        let y = self.separate(
            std::slice::from_ref(&a),
            chunk_seconds,
            overlap_seconds,
            None,
        )?;
        Ok(self.finish(&y[0], a.len(), audio.len(), sample_rate, output_sample_rate))
    }

    /// `isolate` for one clip in the offline mode, telling `observe` how much
    /// is done (0 to 1) as the model goes through the clip, window by
    /// window, and stopping when it returns false: then `None`. Each pass of
    /// `offline_passes` is its share of the whole. The output is `isolate`'s.
    pub fn isolate_observed(
        &self,
        audio: &[f32],
        sample_rate: usize,
        output_sample_rate: Option<usize>,
        observe: &mut dyn FnMut(f64) -> bool,
    ) -> Result<Option<Vec<f32>>> {
        if self.mode != Mode::Offline {
            bail!("isolate_observed is for the offline mode.");
        }
        let a = self.prepare(audio, sample_rate)?;
        let passes = self.offline_passes.max(1);
        let mut y: Option<Vec<Vec<f32>>> = None;
        for pass in 0..passes {
            let input = y.as_deref().unwrap_or(std::slice::from_ref(&a));
            let mut share = |done: f64| observe((pass as f64 + done) / passes as f64);
            match self.model.enhance_observed(input, None, None, &mut share)? {
                Some(out) => y = Some(out),
                None => return Ok(None),
            }
        }
        let y = y.expect("at least one pass");
        Ok(Some(self.finish(
            &y[0],
            a.len(),
            audio.len(),
            sample_rate,
            output_sample_rate,
        )))
    }

    /// Isolates several clips, one pass per group of equal lengths offline;
    /// streaming, up to 16 clips of similar length in lockstep.
    pub fn isolate_many(
        &self,
        clips: &[Vec<f32>],
        sample_rate: usize,
        output_sample_rate: Option<usize>,
        chunk_seconds: Option<f64>,
        overlap_seconds: Option<f64>,
    ) -> Result<Vec<Vec<f32>>> {
        self.check_windows(chunk_seconds, overlap_seconds)?;
        let prepared: Vec<Vec<f32>> = clips
            .iter()
            .map(|c| self.prepare(c, sample_rate))
            .collect::<Result<_>>()?;
        let mut out = vec![vec![]; clips.len()];
        let batches: Vec<Vec<usize>> = if self.mode == Mode::Streaming {
            let mut order: Vec<usize> = (0..prepared.len()).collect();
            order.sort_by_key(|&i| std::cmp::Reverse(prepared[i].len()));
            order.chunks(16).map(|c| c.to_vec()).collect()
        } else {
            let mut groups: Vec<(usize, Vec<usize>)> = vec![];
            for (i, p) in prepared.iter().enumerate() {
                match groups.iter_mut().find(|(n, _)| *n == p.len()) {
                    Some((_, g)) => g.push(i),
                    None => groups.push((p.len(), vec![i])),
                }
            }
            groups.into_iter().map(|(_, g)| g).collect()
        };
        for idx in batches {
            let longest = idx.iter().map(|&i| prepared[i].len()).max().unwrap();
            let inp: Vec<Vec<f32>> = idx
                .iter()
                .map(|&i| fit_length(&prepared[i], longest))
                .collect();
            let lengths: Vec<usize> = idx.iter().map(|&i| prepared[i].len()).collect();
            let y = self.separate(&inp, chunk_seconds, overlap_seconds, Some(lengths))?;
            for (j, &i) in idx.iter().enumerate() {
                out[i] = self.finish(
                    &y[j],
                    prepared[i].len(),
                    clips[i].len(),
                    sample_rate,
                    output_sample_rate,
                );
            }
        }
        Ok(out)
    }
}
