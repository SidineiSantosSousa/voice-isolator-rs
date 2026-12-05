//! Inworld Voice Isolator in Rust: 48 kHz voice isolation, offline or
//! streaming, on the CPU or an AMD GPU through ROCm/HIP.
//!
//! ```no_run
//! use voice_isolator::{audio, isolator::{Options, VoiceIsolator}};
//! let vi = VoiceIsolator::load("inworld/voice-isolator", Options::default())?;
//! let (wav, sr) = audio::load_audio("sample_14.wav")?;
//! let voice = vi.isolate(&wav, sr, None, None, None)?;
//! audio::save_audio("sample_14_clean.wav", &voice, sr, audio::Subtype::Float)?;
//! # Ok::<(), anyhow::Error>(())
//! ```

pub mod audio;
pub mod backend;
pub mod bands;
pub mod config;
pub mod dfn;
pub mod dfn_net;
pub mod dsp;
pub mod dtln;
pub mod engine;
pub mod interp;
pub mod isolator;
pub mod live;
pub mod model;
pub mod onnx;
mod opus_dec;
pub mod registry;
pub mod resample;
pub mod session;
pub mod streaming;
pub mod weights;
pub mod windowed;
#[cfg(windows)]
pub mod winmic;

pub use isolator::{Mode, Options, VoiceIsolator};
