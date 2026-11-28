//! The models a live session can run, behind one interface.
//!
//! The Voice Isolator is the reason this crate exists; it needs a fast GPU
//! in real time. The two light engines are other projects' noise suppressors,
//! hundreds of times cheaper, for a machine or a moment where that GPU is
//! not to be used: DTLN and DeepFilterNet3, on the CPU or on any GPU (an
//! integrated one included).

use std::sync::atomic::AtomicBool;

use anyhow::{bail, Result};

use crate::backend::Device;
use crate::dfn::{self, DeepFilter};
use crate::dtln::{self, Dtln};
use crate::isolator::{Mode, Options, VoiceIsolator};
use crate::registry;
use crate::streaming;
use crate::windowed::{self, Windowed};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineKind {
    /// Inworld Voice Isolator: 48 kHz, the best isolation, a fast GPU.
    #[default]
    VoiceIsolator,
    /// DTLN: 16 kHz noise suppression, any processor.
    Dtln,
    /// DeepFilterNet3: 48 kHz noise suppression, on the CPU or a GPU.
    DeepFilterNet,
}

impl EngineKind {
    pub const ALL: [EngineKind; 3] = [
        EngineKind::VoiceIsolator,
        EngineKind::Dtln,
        EngineKind::DeepFilterNet,
    ];

    pub fn name(self) -> &'static str {
        match self {
            EngineKind::VoiceIsolator => "voice-isolator",
            EngineKind::Dtln => "dtln",
            EngineKind::DeepFilterNet => "deepfilternet",
        }
    }

    pub fn parse(name: &str) -> Option<EngineKind> {
        EngineKind::ALL.into_iter().find(|k| k.name() == name)
    }

    /// Whether `auto` means the CPU for this engine: DeepFilterNet3 costs a
    /// few percent of one core there, less than driving a GPU does, so a GPU
    /// is used only when it is asked for by name.
    pub fn prefers_cpu(self) -> bool {
        matches!(self, EngineKind::DeepFilterNet)
    }
}

/// What a session asks of its engine.
#[derive(Clone, Debug)]
pub struct EngineOptions {
    pub kind: EngineKind,
    /// `cpu`, `rocm:N` or `auto` (for DeepFilterNet, `auto` is the CPU).
    pub device: Option<String>,
    /// The Voice Isolator's own settings; the light engines have none.
    pub model: String,
    pub lookahead_frames: usize,
    pub block_frames: usize,
    /// The Voice Isolator's offline model over a sliding window, instead of
    /// its realtime model as a stream: the best isolation, a long delay.
    pub offline_windows: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        EngineOptions {
            kind: EngineKind::default(),
            device: None,
            model: registry::REPO_ID.to_string(),
            lookahead_frames: 0,
            block_frames: Options::default().block_frames,
            offline_windows: false,
        }
    }
}

pub enum Engine {
    VoiceIsolator(Box<VoiceIsolator>),
    /// The Voice Isolator's offline model over a sliding window.
    Windowed(Box<Windowed>),
    Dtln(Dtln),
    DeepFilterNet(Box<DeepFilter>),
}

/// One stream of mono audio at the engine's sample rate.
pub enum Stream<'a> {
    VoiceIsolator(Box<streaming::Stream<'a>>),
    Windowed(Box<windowed::Stream<'a>>),
    Dtln(dtln::Stream),
    DeepFilterNet(Box<dfn::Stream>),
}

impl Engine {
    /// Loads the engine's model (downloaded on first use); `cancel` ends a
    /// download in progress.
    pub fn load(opts: &EngineOptions, cancel: Option<&AtomicBool>) -> Result<Engine> {
        if opts.offline_windows && opts.kind != EngineKind::VoiceIsolator {
            bail!(
                "the offline model over a sliding window is the Voice Isolator's; {} has one model",
                opts.kind.name()
            );
        }
        Ok(match opts.kind {
            EngineKind::VoiceIsolator if opts.offline_windows => {
                let model = VoiceIsolator::load_cancellable(
                    &opts.model,
                    Options {
                        device: opts.device.clone(),
                        mode: Mode::Offline,
                        ..Options::default()
                    },
                    cancel,
                )?;
                Engine::Windowed(Box::new(Windowed::new(model, windowed::LIVE)?))
            }
            EngineKind::VoiceIsolator => {
                Engine::VoiceIsolator(Box::new(VoiceIsolator::load_cancellable(
                    &opts.model,
                    Options {
                        device: opts.device.clone(),
                        mode: Mode::Streaming,
                        lookahead_frames: opts.lookahead_frames,
                        block_frames: opts.block_frames,
                        ..Options::default()
                    },
                    cancel,
                )?))
            }
            EngineKind::Dtln => {
                Engine::Dtln(Dtln::load(Device::parse(opts.device.as_deref())?, cancel)?)
            }
            EngineKind::DeepFilterNet => {
                let spec = opts.device.as_deref();
                let auto = spec.is_none_or(|s| s.eq_ignore_ascii_case("auto"));
                let device = if auto && opts.kind.prefers_cpu() {
                    Device::Cpu
                } else {
                    Device::parse(spec)?
                };
                Engine::DeepFilterNet(Box::new(DeepFilter::load(&device, cancel)?))
            }
        })
    }

    pub fn kind(&self) -> EngineKind {
        match self {
            Engine::VoiceIsolator(_) | Engine::Windowed(_) => EngineKind::VoiceIsolator,
            Engine::Dtln(_) => EngineKind::Dtln,
            Engine::DeepFilterNet(_) => EngineKind::DeepFilterNet,
        }
    }

    pub fn sample_rate(&self) -> usize {
        match self {
            Engine::VoiceIsolator(vi) => vi.sample_rate(),
            Engine::Windowed(w) => w.sample_rate(),
            Engine::Dtln(_) => dtln::SAMPLE_RATE,
            Engine::DeepFilterNet(d) => d.sample_rate(),
        }
    }

    /// Samples in one step of the model: audio is processed in whole steps.
    pub fn frame_samples(&self) -> usize {
        match self {
            Engine::VoiceIsolator(vi) => vi.model.config.hop_length,
            Engine::Windowed(w) => w.model.model.config.hop_length,
            Engine::Dtln(_) => dtln::SHIFT,
            Engine::DeepFilterNet(d) => d.hop(),
        }
    }

    /// The most steps a live session hands over at a time.
    pub fn max_chunk_frames(&self) -> usize {
        match self {
            Engine::VoiceIsolator(vi) => vi.block_frames.max(1),
            // a render gives a step, so a step is what is handed over
            Engine::Windowed(w) => (w.step() / self.frame_samples()).max(1),
            // 80 ms: beyond that a chunk only adds delay
            Engine::Dtln(_) | Engine::DeepFilterNet(_) => {
                (self.sample_rate() * 80 / 1000) / self.frame_samples()
            }
        }
    }

    /// The model and the processor it runs on, for a status line.
    pub fn processor(&self) -> String {
        match self {
            Engine::VoiceIsolator(vi) => vi.model.device.describe(),
            Engine::Windowed(w) => format!(
                "{}, offline model over {:.1} s windows",
                w.model.model.device.describe(),
                w.window() as f64 / w.sample_rate() as f64
            ),
            Engine::Dtln(d) => match &d.device {
                Device::Cpu => "cpu, one thread (DTLN)".to_string(),
                gpu => format!("{}, DTLN", gpu.describe()),
            },
            Engine::DeepFilterNet(d) => match d.device() {
                Device::Cpu => "cpu, one thread (DeepFilterNet3)".to_string(),
                gpu => format!("{}, DeepFilterNet3", gpu.describe()),
            },
        }
    }

    /// Pays the one-time costs of a first run before audio is flowing.
    pub fn warm_up(&self) -> Result<()> {
        match self {
            Engine::VoiceIsolator(vi) => vi.warm_up(),
            Engine::Windowed(w) => w.warm_up(),
            Engine::Dtln(_) | Engine::DeepFilterNet(_) => {
                // a quiet tone, not silence: DeepFilterNet skips silent frames
                // and would leave its networks cold
                let rate = self.sample_rate() as f32;
                let tone: Vec<f32> = (0..4 * self.frame_samples())
                    .map(|i| 0.05 * (std::f32::consts::TAU * 440.0 * i as f32 / rate).sin())
                    .collect();
                let mut s = self.stream()?;
                s.push_mono(&tone)?;
                Ok(())
            }
        }
    }

    pub fn stream(&self) -> Result<Stream<'_>> {
        Ok(match self {
            Engine::VoiceIsolator(vi) => {
                Stream::VoiceIsolator(Box::new(vi.stream(None, None, None, None, None)?))
            }
            Engine::Windowed(w) => Stream::Windowed(Box::new(w.stream())),
            Engine::Dtln(d) => Stream::Dtln(d.stream()),
            Engine::DeepFilterNet(d) => Stream::DeepFilterNet(Box::new(d.stream())),
        })
    }
}

impl Stream<'_> {
    /// How long after going in a sample comes out, in samples of the engine,
    /// not counting the wait for a whole chunk.
    pub fn latency_samples(&self) -> usize {
        match self {
            Stream::VoiceIsolator(s) => s.latency_samples(),
            Stream::Windowed(s) => s.latency_samples(),
            Stream::Dtln(s) => s.latency_samples(),
            Stream::DeepFilterNet(s) => s.latency_samples(),
        }
    }

    /// Samples that come out before the voice of the first sample that went
    /// in. The Voice Isolator's stream holds samples back until their
    /// latency of input has followed, so what comes out lines up with what
    /// went in; the others give a sample out for each sample in, and are
    /// late by their latency in the output itself.
    pub fn lead_samples(&self) -> usize {
        match self {
            Stream::VoiceIsolator(_) => 0,
            _ => self.latency_samples(),
        }
    }

    pub fn push_mono(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        match self {
            Stream::VoiceIsolator(s) => s.push_mono(samples),
            Stream::Windowed(s) => s.push(samples),
            Stream::Dtln(s) => s.push(samples),
            Stream::DeepFilterNet(s) => s.push(samples),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_are_named_and_found_by_name() {
        for kind in EngineKind::ALL {
            assert_eq!(EngineKind::parse(kind.name()), Some(kind));
        }
        assert_eq!(EngineKind::parse("rnnoise"), None);
        assert!(EngineKind::DeepFilterNet.prefers_cpu() && !EngineKind::Dtln.prefers_cpu());
    }
}
