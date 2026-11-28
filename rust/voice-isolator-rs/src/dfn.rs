//! DeepFilterNet3, a light full-band noise suppressor (Schroeter et al.,
//! 2023; MIT or Apache-2.0).
//!
//! It works at 48 kHz like the Voice Isolator, with about two million
//! parameters, and runs in two ways:
//!
//! - on the **CPU**, through its authors' own Rust library (`deep_filter`,
//!   which runs the model with `tract`): one core is many times faster than
//!   real time;
//! - on a **GPU**, with the networks of `dfn_net.rs` and the same library's
//!   transform, features and band gains around them. The steps are those of
//!   the library's `DfTract::process`, in the same order.
//!
//! Either way a frame is 10 ms and a sample comes out 30 ms after it went in.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use df::tract::{DfParams, DfTract, RuntimeParams};
use df::{Complex32, DFState};
use ndarray::Array2;

use crate::backend::Device;
use crate::dfn_net::{self, Archive, Net, Stages, Weights};
use crate::registry;

/// Below this estimate of the signal-to-noise ratio a frame is only noise
/// and is silenced; above `GAINS_ONLY_DB` the deep filter is skipped, and
/// above `CLEAN_DB` the frame passes untouched. The library's defaults.
const NOISE_ONLY_DB: f32 = -10.0;
const GAINS_ONLY_DB: f32 = 20.0;
const CLEAN_DB: f32 = 30.0;
/// A frame whose mean square is below this is not processed at all, and is
/// reported with the lowest estimate there is.
const SILENCE: f32 = 1e-7;
const LSNR_OF_SILENCE: f32 = -15.0;

fn stages(lsnr: f32) -> Stages {
    let (gains, silence, filter) = if lsnr < NOISE_ONLY_DB {
        (false, true, false)
    } else if lsnr > CLEAN_DB {
        (false, false, false)
    } else if lsnr > GAINS_ONLY_DB {
        (true, false, false)
    } else {
        (true, false, true)
    };
    Stages {
        gains,
        silence,
        filter,
    }
}

/// What `config.ini` of a model archive says about its signal processing.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Config {
    sr: usize,
    fft: usize,
    hop: usize,
    min_nb_erb_freqs: usize,
    /// Frames the model looks ahead.
    lookahead: usize,
    /// The smoothing factor of the features' running normalisation.
    alpha: f32,
}

impl Config {
    fn parse(text: &str) -> Result<Config> {
        let mut section = String::new();
        let mut values = std::collections::HashMap::new();
        for line in text.lines().map(str::trim) {
            if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                section = name.trim().to_string();
            } else if let Some((key, value)) = line.split_once('=') {
                values.insert((section.clone(), key.trim().to_string()), value.trim());
            }
        }
        let text_of = |section: &str, key: &str| -> Result<&str> {
            values
                .get(&(section.to_string(), key.to_string()))
                .copied()
                .ok_or_else(|| anyhow!("the model's config.ini has no {key} in [{section}]"))
        };
        let number = |section: &str, key: &str| -> Result<usize> {
            let text = text_of(section, key)?;
            text.parse()
                .map_err(|_| anyhow!("{key} = {text} in the model's config.ini is not a number"))
        };
        // the two the authors moved between sections over the versions
        let either = |key: &str| number("df", key).or_else(|_| number("deepfilternet", key));
        let model = text_of("train", "model")?;
        let shape = [
            number("df", "nb_erb")?,
            number("df", "nb_df")?,
            either("df_order")?,
            number("deepfilternet", "conv_lookahead")?,
        ];
        let written_for = [
            dfn_net::ERB,
            dfn_net::DF_BINS,
            dfn_net::DF_ORDER,
            dfn_net::INPUT_FRAMES - 1,
        ];
        if model != "deepfilternet3" || shape != written_for {
            bail!(
                "the GPU path is written for DeepFilterNet3 (bands, bins, taps, look-ahead \
                 {written_for:?}); this archive is {model} with {shape:?}"
            );
        }
        let (sr, hop) = (number("df", "sr")?, number("df", "hop_size")?);
        let tau: f32 = text_of("df", "norm_tau")?
            .parse()
            .map_err(|_| anyhow!("norm_tau in the model's config.ini is not a number"))?;
        Ok(Config {
            sr,
            fft: number("df", "fft_size")?,
            hop,
            min_nb_erb_freqs: number("df", "min_nb_erb_freqs")?,
            lookahead: shape[3].max(either("df_lookahead")?),
            alpha: norm_alpha(sr, hop, tau),
        })
    }
}

/// The library's `calc_norm_alpha`: exp(-hop / (sr * tau)) rounded to the
/// fewest decimals, three or more, that keep it below one.
fn norm_alpha(sr: usize, hop: usize, tau: f32) -> f32 {
    let alpha = f32::exp(-(hop as f32 / sr as f32) / tau);
    let mut precision = 3;
    loop {
        let scale = 10i32.pow(precision) as f32;
        let rounded = (alpha * scale).round() / scale;
        if rounded < 1.0 {
            return rounded;
        }
        precision += 1;
    }
}

enum Model {
    /// The authors' library, on the CPU.
    Library(Box<DfTract>),
    /// This crate's networks on a device.
    Own(Arc<Weights>, Config),
}

/// The DeepFilterNet3 model, loaded and ready to be copied into streams.
pub struct DeepFilter {
    model: Model,
}

impl DeepFilter {
    /// The published model (downloaded on first use, checksum verified), for
    /// `device`: the authors' library on the CPU, this crate's networks on a
    /// GPU.
    pub fn load(device: &Device, cancel: Option<&AtomicBool>) -> Result<DeepFilter> {
        let path = registry::resolve_external("deepfilternet3", cancel)?;
        if device.is_gpu() {
            DeepFilter::with_own_networks(&path, device.clone())
        } else {
            DeepFilter::from_file(&path)
        }
    }

    /// A model archive run by the authors' library, on the CPU.
    pub fn from_file(path: &str) -> Result<DeepFilter> {
        let params = DfParams::new(PathBuf::from(path))
            .with_context(|| format!("{path} is not a DeepFilterNet model archive"))?;
        let model = DfTract::new(params, &RuntimeParams::default_with_ch(1))
            .context("the DeepFilterNet model could not be prepared")?;
        Ok(DeepFilter {
            model: Model::Library(Box::new(model)),
        })
    }

    /// A DeepFilterNet3 archive run by this crate's networks on `device`
    /// (a GPU; the CPU too, which is how the tests check them).
    pub fn with_own_networks(path: &str, device: Device) -> Result<DeepFilter> {
        let bytes = std::fs::read(path).with_context(|| format!("cannot read {path}"))?;
        let archive = Archive::read(&bytes)
            .with_context(|| format!("{path} is not a DeepFilterNet model archive"))?;
        let config = Config::parse(&archive.config).with_context(|| path.to_string())?;
        let weights = Weights::new(&archive, device).with_context(|| path.to_string())?;
        Ok(DeepFilter {
            model: Model::Own(Arc::new(weights), config),
        })
    }

    pub fn sample_rate(&self) -> usize {
        match &self.model {
            Model::Library(m) => m.sr,
            Model::Own(_, c) => c.sr,
        }
    }

    /// Samples per step of the model.
    pub fn hop(&self) -> usize {
        match &self.model {
            Model::Library(m) => m.hop_size,
            Model::Own(_, c) => c.hop,
        }
    }

    /// The device its networks run on.
    pub fn device(&self) -> Device {
        match &self.model {
            Model::Library(_) => Device::Cpu,
            Model::Own(w, _) => w.device().clone(),
        }
    }

    /// A stream of mono audio at `sample_rate()` with its own state.
    pub fn stream(&self) -> Stream {
        let (hop, latency) = match &self.model {
            Model::Library(m) => (
                m.hop_size,
                m.fft_size - m.hop_size + m.lookahead * m.hop_size,
            ),
            Model::Own(_, c) => (c.hop, c.fft - c.hop + c.lookahead * c.hop),
        };
        Stream {
            runner: match &self.model {
                Model::Library(m) => Runner::Library(m.clone()),
                Model::Own(w, c) => Runner::Own(Box::new(Own::new(w.clone(), *c))),
            },
            hop,
            latency,
            pending: vec![],
            lsnr: LSNR_OF_SILENCE,
        }
    }
}

enum Runner {
    Library(Box<DfTract>),
    Own(Box<Own>),
}

pub struct Stream {
    runner: Runner,
    hop: usize,
    latency: usize,
    /// Samples that do not yet fill a step.
    pending: Vec<f32>,
    lsnr: f32,
}

impl Stream {
    /// The model's estimate of the signal-to-noise ratio of the last frame
    /// it was given, in dB (-15 to 35).
    pub fn lsnr(&self) -> f32 {
        self.lsnr
    }

    /// A sample comes out this long after it went in: the transform's
    /// overlap and the frames the model looks ahead.
    pub fn latency_samples(&self) -> usize {
        self.latency
    }

    /// Takes samples and returns the samples ready so far: as many as went
    /// in, in whole steps (the rest waits for the next call).
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let hop = self.hop;
        self.pending.extend_from_slice(samples);
        let steps = self.pending.len() / hop;
        let mut out = Vec::with_capacity(steps * hop);
        match &mut self.runner {
            Runner::Library(model) => {
                let mut clean = Array2::<f32>::zeros((1, hop));
                for step in self.pending[..steps * hop].chunks_exact(hop) {
                    let noisy = Array2::from_shape_vec((1, hop), step.to_vec())?;
                    self.lsnr = model.process(noisy.view(), clean.view_mut())?;
                    out.extend(clean.iter().copied());
                }
            }
            Runner::Own(own) => {
                let mut clean = vec![0f32; hop];
                for step in self.pending[..steps * hop].chunks_exact(hop) {
                    self.lsnr = own.step(step, &mut clean)?;
                    out.extend_from_slice(&clean);
                }
            }
        }
        self.pending.drain(..steps * hop);
        Ok(out)
    }
}

/// The library's processing of a stream with this crate's networks in the
/// place of its three `tract` models.
struct Own {
    net: Net,
    dsp: DFState,
    alpha: f32,
    /// The last spectra, oldest first: the one two frames back takes the
    /// frame's gains (the networks saw two frames ahead of it).
    spectra: VecDeque<Vec<Complex32>>,
    /// The last `DF_ORDER` spectra as they came in: what the deep filter
    /// combines.
    noisy: VecDeque<Vec<Complex32>>,
    /// The features of the last `INPUT_FRAMES` frames, oldest first.
    erb: Vec<f32>,
    low_bins: Vec<f32>,
}

impl Own {
    fn new(weights: Arc<Weights>, c: Config) -> Own {
        let mut dsp = DFState::new(c.sr, c.fft, c.hop, dfn_net::ERB, c.min_nb_erb_freqs);
        dsp.init_norm_states(dfn_net::DF_BINS);
        let silent = vec![Complex32::default(); c.fft / 2 + 1];
        Own {
            net: Net::new(weights),
            dsp,
            alpha: c.alpha,
            spectra: std::iter::repeat_n(silent.clone(), dfn_net::DF_ORDER + c.lookahead).collect(),
            noisy: std::iter::repeat_n(silent, dfn_net::DF_ORDER.max(c.lookahead)).collect(),
            erb: vec![0.0; dfn_net::INPUT_FRAMES * dfn_net::ERB],
            low_bins: vec![0.0; dfn_net::INPUT_FRAMES * 2 * dfn_net::DF_BINS],
        }
    }

    /// One hop of samples in, one out; returns the signal-to-noise estimate.
    fn step(&mut self, input: &[f32], output: &mut [f32]) -> Result<f32> {
        use dfn_net::{DF_BINS, DF_ORDER, ERB};
        let energy = input.iter().map(|x| x * x).sum::<f32>() / input.len() as f32;
        if energy < SILENCE {
            // as the library does: silence out, and nothing advances
            output.fill(0.0);
            return Ok(LSNR_OF_SILENCE);
        }
        let mut spectrum = self.spectra.pop_front().expect("a fixed, non-zero length");
        self.dsp.analysis(input, &mut spectrum);
        let mut noisy = self.noisy.pop_front().expect("a fixed, non-zero length");
        noisy.copy_from_slice(&spectrum);

        // the features: the bands' levels, and the low bins normalised
        self.erb.copy_within(ERB.., 0);
        let newest = self.erb.len() - ERB;
        self.dsp
            .feat_erb(&spectrum, self.alpha, &mut self.erb[newest..]);
        let mut low = [Complex32::default(); DF_BINS];
        self.dsp
            .feat_cplx(&spectrum[..DF_BINS], self.alpha, &mut low);
        self.low_bins.copy_within(2 * DF_BINS.., 0);
        let newest = self.low_bins.len() - 2 * DF_BINS;
        for (bin, value) in low.iter().enumerate() {
            self.low_bins[newest + bin] = value.re;
            self.low_bins[newest + DF_BINS + bin] = value.im;
        }
        self.spectra.push_back(spectrum);
        self.noisy.push_back(noisy);

        let frame = self.net.frame(&self.erb, &self.low_bins, stages)?;

        // the gains go on the spectrum the networks have seen past
        let target = &mut self.spectra[DF_ORDER - 1];
        if let Some(gains) = &frame.gains {
            self.dsp.apply_mask(target, gains);
        }
        let mut enhanced = target.clone();
        // and the deep filter replaces its low bins: each a combination of
        // that bin in the last frames as they came in
        if let Some(coefs) = &frame.coefs {
            enhanced[..DF_BINS].fill(Complex32::default());
            for (tap, spectrum) in self.noisy.iter().take(DF_ORDER).enumerate() {
                for (bin, out) in enhanced[..DF_BINS].iter_mut().enumerate() {
                    let at = (bin * DF_ORDER + tap) * 2;
                    *out += spectrum[bin] * Complex32::new(coefs[at], coefs[at + 1]);
                }
            }
        }
        self.dsp.synthesis(&mut enhanced, output);
        Ok(frame.lsnr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PUBLISHED: &str = "[train]\nmodel = deepfilternet3\n[df]\nsr = 48000\nfft_size = 960\n\
        hop_size = 480\nnb_erb = 32\nnb_df = 96\nnorm_tau = 1\nmin_nb_erb_freqs = 2\n\
        df_order = 5\ndf_lookahead = 2\n[deepfilternet]\nconv_lookahead = 2\n";

    #[test]
    fn the_published_settings_are_read() {
        let c = Config::parse(PUBLISHED).unwrap();

        assert_eq!((c.sr, c.fft, c.hop, c.lookahead), (48000, 960, 480, 2));
        assert_eq!(c.min_nb_erb_freqs, 2);
        // exp(-0.01) = 0.99005 rounds to 0.99
        assert_eq!(c.alpha, 0.99);
    }

    #[test]
    fn a_model_of_another_shape_is_refused() {
        let other = PUBLISHED.replace("nb_df = 96", "nb_df = 128");
        assert!(Config::parse(&other).is_err());
        let older = PUBLISHED.replace("deepfilternet3", "deepfilternet2");
        assert!(Config::parse(&older).is_err());
        assert!(Config::parse("[df]\nsr = 48000\n").is_err());
    }

    #[test]
    fn the_estimate_picks_the_stages_as_the_library_does() {
        let s = |gains, silence, filter| Stages {
            gains,
            silence,
            filter,
        };
        assert_eq!(stages(-12.0), s(false, true, false));
        assert_eq!(stages(5.0), s(true, false, true));
        assert_eq!(stages(25.0), s(true, false, false));
        assert_eq!(stages(33.0), s(false, false, false));
    }
}
