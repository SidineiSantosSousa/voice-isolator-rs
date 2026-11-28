//! DeepFilterNet3, a light full-band noise suppressor (Schroeter et al.,
//! 2023; MIT or Apache-2.0), through its authors' own Rust library
//! (`deep_filter`, which runs the model with `tract`).
//!
//! It works at 48 kHz like the Voice Isolator, with about two million
//! parameters, and runs on the CPU only: one core is many times faster than
//! real time, so it needs no GPU at all.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result};
use df::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::Array2;

use crate::registry;

/// The DeepFilterNet3 model, loaded and ready to be copied into streams.
pub struct DeepFilter {
    model: DfTract,
}

impl DeepFilter {
    /// The published model (downloaded on first use, checksum verified).
    pub fn load(cancel: Option<&AtomicBool>) -> Result<DeepFilter> {
        let path = registry::resolve_external("deepfilternet3", cancel)?;
        DeepFilter::from_file(&path)
    }

    pub fn from_file(path: &str) -> Result<DeepFilter> {
        let params = DfParams::new(PathBuf::from(path))
            .with_context(|| format!("{path} is not a DeepFilterNet model archive"))?;
        let model = DfTract::new(params, &RuntimeParams::default_with_ch(1))
            .context("the DeepFilterNet model could not be prepared")?;
        Ok(DeepFilter { model })
    }

    pub fn sample_rate(&self) -> usize {
        self.model.sr
    }

    /// Samples per step of the model.
    pub fn hop(&self) -> usize {
        self.model.hop_size
    }

    /// A stream of mono audio at `sample_rate()` with its own state.
    pub fn stream(&self) -> Stream {
        Stream {
            model: self.model.clone(),
            pending: vec![],
        }
    }
}

pub struct Stream {
    model: DfTract,
    /// Samples that do not yet fill a step.
    pending: Vec<f32>,
}

impl Stream {
    /// A sample comes out this long after it went in: the transform's
    /// overlap and the frames the model looks ahead.
    pub fn latency_samples(&self) -> usize {
        let m = &self.model;
        m.fft_size - m.hop_size + m.lookahead * m.hop_size
    }

    /// Takes samples and returns the samples ready so far: as many as went
    /// in, in whole steps (the rest waits for the next call).
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let hop = self.model.hop_size;
        self.pending.extend_from_slice(samples);
        let steps = self.pending.len() / hop;
        let mut out = Vec::with_capacity(steps * hop);
        let mut clean = Array2::<f32>::zeros((1, hop));
        for step in self.pending[..steps * hop].chunks_exact(hop) {
            let noisy = Array2::from_shape_vec((1, hop), step.to_vec())?;
            self.model.process(noisy.view(), clean.view_mut())?;
            out.extend(clean.iter().copied());
        }
        self.pending.drain(..steps * hop);
        Ok(out)
    }
}
