//! DTLN, a light noise suppressor (Westhausen and Meyer, "Dual-Signal
//! Transformation LSTM Network for Real-Time Noise Suppression", 2020; MIT
//! licence, weights from github.com/breizhn/DTLN).
//!
//! It is about a million parameters at 16 kHz: a few hundred times less
//! arithmetic than the Voice Isolator, which is what lets it run on an
//! integrated GPU or a fraction of a CPU core. The price is the band (the
//! output stops at 8 kHz) and the quality on anything harder than steady
//! noise.
//!
//! One step takes a block of 512 samples that advances by 128 (8 ms):
//!
//! 1. spectrum of the block; two LSTM layers over its magnitude give a mask
//!    per bin; the masked spectrum goes back to a block of samples;
//! 2. a learned transform of that block (512 -> 256), normalised; two LSTM
//!    layers give a mask over those 256 features; the masked features go
//!    back to a block (256 -> 512), and the blocks are overlap-added.
//!
//! The network is written out here, once for the CPU and once as kernels for
//! a HIP GPU, and checked against the published ONNX graphs run by another
//! library (`tests/dtln.rs`).

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::backend::hip::{Hip, KernelArg as A};
use crate::backend::{Device, Tensor};
use crate::onnx::{self, Initializer};
use crate::registry;

pub const SAMPLE_RATE: usize = 16_000;
/// Samples in a block, and by how many it advances.
pub const BLOCK: usize = 512;
pub const SHIFT: usize = 128;
const BINS: usize = BLOCK / 2 + 1;
const HIDDEN: usize = 128;
const FEATURES: usize = 256;
const GATES: usize = 4 * HIDDEN;
/// `InstantLayerNormalization` of the reference implementation.
const NORM_EPS: f32 = 1e-7;

/// An LSTM layer with its gates in the order input, forget, cell, output:
/// `w` is [4 * HIDDEN, inp], `r` is [4 * HIDDEN, HIDDEN], one bias.
struct Lstm {
    w: Vec<f32>,
    r: Vec<f32>,
    b: Vec<f32>,
    inp: usize,
}

/// The weights of both stages, every matrix as [outputs, inputs].
pub struct Weights {
    lstm: [Lstm; 4],
    mask_w: Vec<f32>,
    mask_b: Vec<f32>,
    encoder: Vec<f32>,
    norm_gain: Vec<f32>,
    norm_bias: Vec<f32>,
    feature_w: Vec<f32>,
    feature_b: Vec<f32>,
    decoder: Vec<f32>,
}

fn tensor<'a>(
    all: &'a HashMap<String, Initializer>,
    name: &str,
    dims: &[usize],
) -> Result<&'a [f32]> {
    let t = all
        .get(name)
        .ok_or_else(|| anyhow!("the model has no tensor {name:?}"))?;
    if t.dims != dims {
        bail!("tensor {name:?} is {:?}, expected {dims:?}", t.dims);
    }
    Ok(&t.data)
}

/// [rows, cols] to [cols, rows].
fn transposed(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}

/// The gate blocks of an ONNX LSTM (input, output, forget, cell), each
/// `HIDDEN` rows of `row` values, in this module's order.
fn onnx_gates(x: &[f32], row: usize) -> Vec<f32> {
    let block = HIDDEN * row;
    [0, 2, 3, 1]
        .iter()
        .flat_map(|&g| x[g * block..(g + 1) * block].iter().copied())
        .collect()
}

impl Weights {
    /// From the two published files, `model_1.onnx` and `model_2.onnx`.
    pub fn from_onnx(stage1: &[u8], stage2: &[u8]) -> Result<Weights> {
        let a = onnx::initializers(stage1).context("model_1.onnx")?;
        let b = onnx::initializers(stage2).context("model_2.onnx")?;
        // stage 1 holds ONNX LSTM nodes: W and R as [1, 4H, inputs], and the
        // two biases of a gate one after the other
        let onnx_lstm = |name: &str, inp: usize| -> Result<Lstm> {
            let w = tensor(&a, &format!("{name}_W"), &[1, GATES, inp])?;
            let r = tensor(&a, &format!("{name}_R"), &[1, GATES, HIDDEN])?;
            let bias = tensor(&a, &format!("{name}_B"), &[1, 2 * GATES])?;
            let sum: Vec<f32> = (0..GATES).map(|i| bias[i] + bias[GATES + i]).collect();
            Ok(Lstm {
                w: onnx_gates(w, inp),
                r: onnx_gates(r, HIDDEN),
                b: onnx_gates(&sum, 1),
                inp,
            })
        };
        // stage 2 holds the layers as plain products: [inputs, 4H] kernels
        // with the gates already in this module's order
        let keras_lstm = |name: &str, inp: usize| -> Result<Lstm> {
            let p = format!("model_2/{name}");
            let w = tensor(
                &b,
                &format!("{p}/MatMul/ReadVariableOp/resource:0"),
                &[inp, GATES],
            )?;
            let r = tensor(
                &b,
                &format!("{p}/MatMul_1/ReadVariableOp/resource:0"),
                &[HIDDEN, GATES],
            )?;
            let bias = tensor(
                &b,
                &format!("{p}/BiasAdd/ReadVariableOp/resource:0"),
                &[GATES],
            )?;
            Ok(Lstm {
                w: transposed(w, inp, GATES),
                r: transposed(r, HIDDEN, GATES),
                b: bias.to_vec(),
                inp,
            })
        };
        let norm = "model_2/instant_layer_normalization_1";
        Ok(Weights {
            lstm: [
                onnx_lstm("lstm_4", BINS)?,
                onnx_lstm("lstm_5", HIDDEN)?,
                keras_lstm("lstm_6", FEATURES)?,
                keras_lstm("lstm_7", HIDDEN)?,
            ],
            mask_w: transposed(
                tensor(&a, "dense_2/kernel:0", &[HIDDEN, BINS])?,
                HIDDEN,
                BINS,
            ),
            mask_b: tensor(&a, "dense_2/bias:0", &[BINS])?.to_vec(),
            encoder: tensor(&b, "conv1d_2/kernel:0", &[FEATURES, BLOCK, 1])?.to_vec(),
            norm_gain: tensor(
                &b,
                &format!("{norm}/mul/ReadVariableOp/resource:0"),
                &[FEATURES],
            )?
            .to_vec(),
            norm_bias: tensor(
                &b,
                &format!("{norm}/add_1/ReadVariableOp/resource:0"),
                &[FEATURES],
            )?
            .to_vec(),
            feature_w: transposed(
                tensor(
                    &b,
                    "model_2/dense_3/Tensordot/Reshape_1:0",
                    &[HIDDEN, FEATURES],
                )?,
                HIDDEN,
                FEATURES,
            ),
            feature_b: tensor(
                &b,
                "model_2/dense_3/BiasAdd/ReadVariableOp/resource:0",
                &[FEATURES],
            )?
            .to_vec(),
            decoder: tensor(&b, "conv1d_3/kernel:0", &[BLOCK, FEATURES, 1])?.to_vec(),
        })
    }
}

/// A dot product in eight partial sums, which the compiler turns into
/// vector instructions (a single running sum must be added in order).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let (head_a, tail_a) = a.as_chunks::<8>();
    let (head_b, tail_b) = b.as_chunks::<8>();
    for (x, y) in head_a.iter().zip(head_b) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    let rest: f32 = tail_a.iter().zip(tail_b).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + rest
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// The network over blocks: `windows` is one block of `BLOCK` samples per
/// step, and the result one block per step, to be overlap-added. The LSTM
/// state carries from one call to the next.
trait Core {
    fn run(&mut self, windows: &[f32]) -> Result<Vec<f32>>;
}

struct CpuCore {
    w: Arc<Weights>,
    /// [layer, HIDDEN] each.
    h: Vec<f32>,
    c: Vec<f32>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
}

impl CpuCore {
    fn new(w: Arc<Weights>) -> CpuCore {
        let mut planner = RealFftPlanner::<f32>::new();
        CpuCore {
            w,
            h: vec![0.0; 4 * HIDDEN],
            c: vec![0.0; 4 * HIDDEN],
            forward: planner.plan_fft_forward(BLOCK),
            inverse: planner.plan_fft_inverse(BLOCK),
        }
    }

    /// One step of layer `layer` on input `x`; returns its new output.
    fn lstm(&mut self, layer: usize, x: &[f32]) -> Vec<f32> {
        let l = &self.w.lstm[layer];
        let h = &mut self.h[layer * HIDDEN..(layer + 1) * HIDDEN];
        let c = &mut self.c[layer * HIDDEN..(layer + 1) * HIDDEN];
        let z: Vec<f32> = (0..GATES)
            .map(|o| {
                l.b[o]
                    + dot(&l.w[o * l.inp..(o + 1) * l.inp], x)
                    + dot(&l.r[o * HIDDEN..(o + 1) * HIDDEN], h)
            })
            .collect();
        for u in 0..HIDDEN {
            let (i, f) = (sigmoid(z[u]), sigmoid(z[HIDDEN + u]));
            let (g, o) = (z[2 * HIDDEN + u].tanh(), sigmoid(z[3 * HIDDEN + u]));
            c[u] = f * c[u] + i * g;
            h[u] = o * c[u].tanh();
        }
        h.to_vec()
    }
}

impl Core for CpuCore {
    fn run(&mut self, windows: &[f32]) -> Result<Vec<f32>> {
        let w = self.w.clone();
        let mut out = Vec::with_capacity(windows.len());
        let mut spectrum = vec![Complex32::new(0.0, 0.0); BINS];
        let mut block = vec![0f32; BLOCK];
        for window in windows.as_chunks::<BLOCK>().0 {
            // stage 1: a mask over the magnitude spectrum
            block.copy_from_slice(window);
            self.forward
                .process(&mut block, &mut spectrum)
                .map_err(|e| anyhow!("{e}"))?;
            let magnitude: Vec<f32> = spectrum.iter().map(|v| v.norm()).collect();
            let first = self.lstm(0, &magnitude);
            let second = self.lstm(1, &first);
            for (k, v) in spectrum.iter_mut().enumerate() {
                *v *= sigmoid(w.mask_b[k] + dot(&w.mask_w[k * HIDDEN..(k + 1) * HIDDEN], &second));
            }
            // the two ends of a real signal's spectrum are real
            spectrum[0].im = 0.0;
            spectrum[BINS - 1].im = 0.0;
            self.inverse
                .process(&mut spectrum, &mut block)
                .map_err(|e| anyhow!("{e}"))?;
            for v in &mut block {
                *v /= BLOCK as f32;
            }
            // stage 2: a mask over learned features of the cleaned block
            let features: Vec<f32> = (0..FEATURES)
                .map(|o| dot(&w.encoder[o * BLOCK..(o + 1) * BLOCK], &block))
                .collect();
            let mean = features.iter().sum::<f32>() / FEATURES as f32;
            let variance = features
                .iter()
                .map(|v| (v - mean) * (v - mean))
                .sum::<f32>()
                / FEATURES as f32;
            let scale = 1.0 / (variance + NORM_EPS).sqrt();
            let normed: Vec<f32> = (0..FEATURES)
                .map(|i| (features[i] - mean) * scale * w.norm_gain[i] + w.norm_bias[i])
                .collect();
            let third = self.lstm(2, &normed);
            let fourth = self.lstm(3, &third);
            let masked: Vec<f32> = (0..FEATURES)
                .map(|o| {
                    features[o]
                        * sigmoid(
                            w.feature_b[o]
                                + dot(&w.feature_w[o * HIDDEN..(o + 1) * HIDDEN], &fourth),
                        )
                })
                .collect();
            out.extend(
                (0..BLOCK).map(|o| dot(&w.decoder[o * FEATURES..(o + 1) * FEATURES], &masked)),
            );
        }
        Ok(out)
    }
}

/// The same network as kernels (`kernels.hip`: `dtln_*`). Everything of a
/// step stays on the device, the transform included: a call uploads its
/// blocks once, queues thirteen small kernels per step and downloads the
/// result once, so a chunk of several steps costs one round trip.
struct HipCore {
    hip: Arc<Hip>,
    dev: Device,
    // every matrix as [inputs, outputs]: see `kernels.hip`
    lstm: Vec<(Tensor, Tensor, Tensor, usize)>,
    mask_w: Tensor,
    mask_b: Tensor,
    encoder: Tensor,
    norm_gain: Tensor,
    norm_bias: Tensor,
    feature_w: Tensor,
    feature_b: Tensor,
    decoder: Tensor,
    /// cos and sin of 2 pi i / BLOCK, one after the other.
    table: Tensor,
    h: Tensor,
    c: Tensor,
    gates: Tensor,
    magnitude: Tensor,
    spectrum: Tensor,
    mask: Tensor,
    block: Tensor,
    features: Tensor,
    normed: Tensor,
    masked: Tensor,
}

impl HipCore {
    fn new(w: &Weights, hip: Arc<Hip>) -> HipCore {
        let dev = Device::Hip(hip.clone());
        let table: Vec<f32> = (0..2 * BLOCK)
            .map(|i| {
                let angle = 2.0 * std::f64::consts::PI * (i % BLOCK) as f64 / BLOCK as f64;
                (if i < BLOCK { angle.cos() } else { angle.sin() }) as f32
            })
            .collect();
        HipCore {
            lstm: w
                .lstm
                .iter()
                .map(|l| {
                    (
                        dev.upload(&transposed(&l.w, GATES, l.inp)),
                        dev.upload(&transposed(&l.r, GATES, HIDDEN)),
                        dev.upload(&l.b),
                        l.inp,
                    )
                })
                .collect(),
            mask_w: dev.upload(&transposed(&w.mask_w, BINS, HIDDEN)),
            mask_b: dev.upload(&w.mask_b),
            encoder: dev.upload(&transposed(&w.encoder, FEATURES, BLOCK)),
            norm_gain: dev.upload(&w.norm_gain),
            norm_bias: dev.upload(&w.norm_bias),
            feature_w: dev.upload(&transposed(&w.feature_w, FEATURES, HIDDEN)),
            feature_b: dev.upload(&w.feature_b),
            decoder: dev.upload(&transposed(&w.decoder, BLOCK, FEATURES)),
            table: dev.upload(&table),
            h: dev.zeros(4 * HIDDEN),
            c: dev.zeros(4 * HIDDEN),
            gates: dev.zeros(GATES),
            magnitude: dev.zeros(BINS),
            spectrum: dev.zeros(2 * BINS),
            mask: dev.zeros(BINS),
            block: dev.zeros(BLOCK),
            features: dev.zeros(FEATURES),
            normed: dev.zeros(FEATURES),
            masked: dev.zeros(FEATURES),
            hip,
            dev,
        }
    }

    /// One step of layer `layer` on `x[xoff..]`: its output is `h[layer]`.
    fn lstm(&self, layer: usize, x: &Tensor, xoff: usize) {
        let (w, r, b, inp) = &self.lstm[layer];
        let state = layer * HIDDEN;
        self.hip.kernel(
            "dtln_gates",
            GATES,
            &[
                A::Tensor(w),
                A::Tensor(x),
                A::Offset(xoff),
                A::Int(*inp),
                A::Tensor(r),
                A::Tensor(&self.h),
                A::Offset(state),
                A::Tensor(b),
                A::Tensor(&self.gates),
                A::Int(HIDDEN),
            ],
        );
        self.hip.kernel(
            "dtln_cell",
            HIDDEN,
            &[
                A::Tensor(&self.gates),
                A::Tensor(&self.h),
                A::Tensor(&self.c),
                A::Offset(state),
                A::Int(HIDDEN),
            ],
        );
    }
}

impl Core for HipCore {
    fn run(&mut self, windows: &[f32]) -> Result<Vec<f32>> {
        let steps = windows.len() / BLOCK;
        if steps == 0 {
            return Ok(vec![]);
        }
        let k = |name: &str, items: usize, args: &[A]| self.hip.kernel(name, items, args);
        let input = self.dev.upload(&windows[..steps * BLOCK]);
        let output = self.dev.empty(steps * BLOCK);
        for step in 0..steps {
            k(
                "dtln_spectrum",
                BINS,
                &[
                    A::Tensor(&input),
                    A::Offset(step * BLOCK),
                    A::Tensor(&self.table),
                    A::Tensor(&self.magnitude),
                    A::Tensor(&self.spectrum),
                ],
            );
            self.lstm(0, &self.magnitude, 0);
            self.lstm(1, &self.h, 0);
            k(
                "dtln_dense",
                BINS,
                &[
                    A::Tensor(&self.mask_w),
                    A::Tensor(&self.mask_b),
                    A::Tensor(&self.h),
                    A::Offset(HIDDEN),
                    A::Null,
                    A::Tensor(&self.mask),
                    A::Int(BINS),
                    A::Int(HIDDEN),
                ],
            );
            k(
                "dtln_synth",
                BLOCK,
                &[
                    A::Tensor(&self.spectrum),
                    A::Tensor(&self.mask),
                    A::Tensor(&self.table),
                    A::Tensor(&self.block),
                ],
            );
            k(
                "dtln_linear",
                FEATURES,
                &[
                    A::Tensor(&self.encoder),
                    A::Tensor(&self.block),
                    A::Tensor(&self.features),
                    A::Offset(0),
                    A::Int(FEATURES),
                    A::Int(BLOCK),
                ],
            );
            k(
                "dtln_norm",
                FEATURES,
                &[
                    A::Tensor(&self.features),
                    A::Tensor(&self.norm_gain),
                    A::Tensor(&self.norm_bias),
                    A::Tensor(&self.normed),
                    A::Int(FEATURES),
                    A::Float(NORM_EPS),
                ],
            );
            self.lstm(2, &self.normed, 0);
            self.lstm(3, &self.h, 2 * HIDDEN);
            k(
                "dtln_dense",
                FEATURES,
                &[
                    A::Tensor(&self.feature_w),
                    A::Tensor(&self.feature_b),
                    A::Tensor(&self.h),
                    A::Offset(3 * HIDDEN),
                    A::Tensor(&self.features),
                    A::Tensor(&self.masked),
                    A::Int(FEATURES),
                    A::Int(HIDDEN),
                ],
            );
            k(
                "dtln_linear",
                BLOCK,
                &[
                    A::Tensor(&self.decoder),
                    A::Tensor(&self.masked),
                    A::Tensor(&output),
                    A::Offset(step * BLOCK),
                    A::Int(BLOCK),
                    A::Int(FEATURES),
                ],
            );
        }
        Ok(self.dev.download(&output))
    }
}

/// The DTLN model on a processor.
pub struct Dtln {
    weights: Arc<Weights>,
    pub device: Device,
}

impl Dtln {
    /// The published weights (downloaded on first use, checksum verified).
    pub fn load(device: Device, cancel: Option<&AtomicBool>) -> Result<Dtln> {
        let first = registry::resolve_external("dtln-stage-1", cancel)?;
        let second = registry::resolve_external("dtln-stage-2", cancel)?;
        Dtln::from_files(&first, &second, device)
    }

    pub fn from_files(stage1: &str, stage2: &str, device: Device) -> Result<Dtln> {
        let a = std::fs::read(stage1).with_context(|| stage1.to_string())?;
        let b = std::fs::read(stage2).with_context(|| stage2.to_string())?;
        Ok(Dtln {
            weights: Arc::new(Weights::from_onnx(&a, &b)?),
            device,
        })
    }

    /// A stream of 16 kHz mono audio with its own state.
    pub fn stream(&self) -> Stream {
        let core: Box<dyn Core> = match &self.device {
            Device::Cpu => Box::new(CpuCore::new(self.weights.clone())),
            Device::Hip(h) => Box::new(HipCore::new(&self.weights, h.clone())),
        };
        Stream {
            core,
            window: vec![0.0; BLOCK],
            pending: vec![],
            tail: vec![0.0; BLOCK],
        }
    }
}

pub struct Stream {
    core: Box<dyn Core>,
    /// The last `BLOCK` samples heard.
    window: Vec<f32>,
    /// Samples that do not yet fill a step.
    pending: Vec<f32>,
    /// The overlap of the blocks already produced.
    tail: Vec<f32>,
}

impl Stream {
    /// A sample comes out this long after it went in, once its step is
    /// complete: the block less its advance.
    pub fn latency_samples(&self) -> usize {
        BLOCK - SHIFT
    }

    /// Takes 16 kHz samples and returns the samples ready so far: as many as
    /// went in, in whole steps of `SHIFT` (the rest waits for the next call).
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        self.pending.extend_from_slice(samples);
        let steps = self.pending.len() / SHIFT;
        let mut windows = Vec::with_capacity(steps * BLOCK);
        for hop in self.pending[..steps * SHIFT].as_chunks::<SHIFT>().0 {
            self.window.copy_within(SHIFT.., 0);
            self.window[BLOCK - SHIFT..].copy_from_slice(hop);
            windows.extend_from_slice(&self.window);
        }
        self.pending.drain(..steps * SHIFT);
        let blocks = self.core.run(&windows)?;
        let mut out = Vec::with_capacity(steps * SHIFT);
        for block in blocks.as_chunks::<BLOCK>().0 {
            self.tail.copy_within(SHIFT.., 0);
            self.tail[BLOCK - SHIFT..].fill(0.0);
            for (t, b) in self.tail.iter_mut().zip(block) {
                *t += b;
            }
            out.extend_from_slice(&self.tail[..SHIFT]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gates_and_matrices_are_put_in_this_modules_order() {
        // four gate blocks of HIDDEN rows of two values: i, o, f, c
        let x: Vec<f32> = (0..4)
            .flat_map(|gate| std::iter::repeat_n(gate as f32, HIDDEN * 2))
            .collect();
        let y = onnx_gates(&x, 2);
        let gate = |g: usize| y[g * HIDDEN * 2];
        assert_eq!((gate(0), gate(1), gate(2), gate(3)), (0.0, 2.0, 3.0, 1.0));

        assert_eq!(
            transposed(&[1., 2., 3., 4., 5., 6.], 2, 3),
            vec![1., 4., 2., 5., 3., 6.]
        );
    }
}
