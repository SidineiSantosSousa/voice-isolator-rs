//! The models a live session can run, behind one interface.
//!
//! The Voice Isolator is the reason this crate exists; it needs a fast GPU
//! in real time. The two light engines are other projects' noise suppressors,
//! hundreds of times cheaper, for a machine or a moment where that GPU is
//! not to be used: DTLN on any processor (an integrated GPU included) and
//! DeepFilterNet3 on the CPU.

use std::sync::atomic::AtomicBool;

use anyhow::Result;

use crate::backend::Device;
use crate::dfn::{self, DeepFilter};
use crate::dtln::{self, Dtln};
use crate::isolator::{Mode, Options, VoiceIsolator};
use crate::registry;
use crate::streaming;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineKind {
    /// Inworld Voice Isolator: 48 kHz, the best isolation, a fast GPU.
    #[default]
    VoiceIsolator,
    /// DTLN: 16 kHz noise suppression, any processor.
    Dtln,
    /// DeepFilterNet3: 48 kHz noise suppression, CPU only.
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

    /// Whether the engine can run on a GPU (`--device rocm:N`).
    pub fn runs_on_gpu(self) -> bool {
        !matches!(self, EngineKind::DeepFilterNet)
    }
}

/// What a session asks of its engine.
#[derive(Clone, Debug)]
pub struct EngineOptions {
    pub kind: EngineKind,
    /// `cpu`, `rocm:N` or `auto`; DeepFilterNet runs on the CPU whatever it says.
    pub device: Option<String>,
    /// The Voice Isolator's own settings; the light engines have none.
    pub model: String,
    pub lookahead_frames: usize,
    pub block_frames: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        EngineOptions {
            kind: EngineKind::default(),
            device: None,
            model: registry::REPO_ID.to_string(),
            lookahead_frames: 0,
            block_frames: Options::default().block_frames,
        }
    }
}

pub enum Engine {
    VoiceIsolator(Box<VoiceIsolator>),
    Dtln(Dtln),
    DeepFilterNet(Box<DeepFilter>),
}

/// One stream of mono audio at the engine's sample rate.
pub enum Stream<'a> {
    VoiceIsolator(Box<streaming::Stream<'a>>),
    Dtln(dtln::Stream),
    DeepFilterNet(Box<dfn::Stream>),
}

impl Engine {
    /// Loads the engine's model (downloaded on first use); `cancel` ends a
    /// download in progress.
    pub fn load(opts: &EngineOptions, cancel: Option<&AtomicBool>) -> Result<Engine> {
        Ok(match opts.kind {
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
            EngineKind::DeepFilterNet => Engine::DeepFilterNet(Box::new(DeepFilter::load(cancel)?)),
        })
    }

    pub fn kind(&self) -> EngineKind {
        match self {
            Engine::VoiceIsolator(_) => EngineKind::VoiceIsolator,
            Engine::Dtln(_) => EngineKind::Dtln,
            Engine::DeepFilterNet(_) => EngineKind::DeepFilterNet,
        }
    }

    pub fn sample_rate(&self) -> usize {
        match self {
            Engine::VoiceIsolator(vi) => vi.sample_rate(),
            Engine::Dtln(_) => dtln::SAMPLE_RATE,
            Engine::DeepFilterNet(d) => d.sample_rate(),
        }
    }

    /// Samples in one step of the model: audio is processed in whole steps.
    pub fn frame_samples(&self) -> usize {
        match self {
            Engine::VoiceIsolator(vi) => vi.model.config.hop_length,
            Engine::Dtln(_) => dtln::SHIFT,
            Engine::DeepFilterNet(d) => d.hop(),
        }
    }

    /// The most steps a live session hands over at a time.
    pub fn max_chunk_frames(&self) -> usize {
        match self {
            Engine::VoiceIsolator(vi) => vi.block_frames.max(1),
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
            Engine::Dtln(d) => match &d.device {
                Device::Cpu => "cpu, one thread (DTLN)".to_string(),
                gpu => format!("{}, DTLN", gpu.describe()),
            },
            Engine::DeepFilterNet(_) => "cpu, one thread (DeepFilterNet3)".to_string(),
        }
    }

    /// Pays the one-time costs of a first run before audio is flowing.
    pub fn warm_up(&self) -> Result<()> {
        match self {
            Engine::VoiceIsolator(vi) => vi.warm_up(),
            Engine::Dtln(_) | Engine::DeepFilterNet(_) => {
                let mut s = self.stream()?;
                s.push_mono(&vec![0.0; 4 * self.frame_samples()])?;
                Ok(())
            }
        }
    }

    pub fn stream(&self) -> Result<Stream<'_>> {
        Ok(match self {
            Engine::VoiceIsolator(vi) => {
                Stream::VoiceIsolator(Box::new(vi.stream(None, None, None, None, None)?))
            }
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
            Stream::Dtln(s) => s.latency_samples(),
            Stream::DeepFilterNet(s) => s.latency_samples(),
        }
    }

    pub fn push_mono(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        match self {
            Stream::VoiceIsolator(s) => s.push_mono(samples),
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
        assert!(EngineKind::Dtln.runs_on_gpu() && !EngineKind::DeepFilterNet.runs_on_gpu());
    }
}
