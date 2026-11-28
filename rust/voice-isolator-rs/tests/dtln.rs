//! The DTLN engine against its published ONNX graphs.
//!
//! `src/dtln.rs` writes the network out by hand. Here the two graphs are run
//! as they are by another library (tract), in the loop of the reference
//! implementation's `real_time_processing_onnx.py`, and the two outputs must
//! agree; then the GPU kernels must agree with the CPU.
//!
//! The model files are the ones the engine downloads on first use; when they
//! are not in the cache yet the tests report `SKIP` instead of fetching them.

use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;
use tract_onnx::prelude::*;
use voice_isolator::backend::Device;
use voice_isolator::dtln::{Dtln, BLOCK, SHIFT};
use voice_isolator::registry;

const TOLERANCE: f32 = 1e-4;

fn model_files() -> Option<(String, String)> {
    let a = registry::external_cached("dtln-stage-1");
    let b = registry::external_cached("dtln-stage-2");
    match (a, b) {
        (Some(a), Some(b)) => Some((a, b)),
        _ => {
            eprintln!("SKIP: the DTLN model files are not in the cache (run a DTLN session once)");
            None
        }
    }
}

/// Two seconds that exercise the network: tones that come and go over noise.
fn signal() -> Vec<f32> {
    let mut seed = 0x2545_f491u32;
    (0..32_000)
        .map(|n| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let noise = (seed as f32 / u32::MAX as f32 - 0.5) * 0.1;
            let t = n as f32 / 16_000.0;
            let voice = (2.0 * std::f32::consts::PI * (180.0 + 60.0 * t) * t).sin()
                * (2.0 * std::f32::consts::PI * 3.0 * t).sin().max(0.0)
                * 0.4;
            voice + noise
        })
        .collect()
}

fn runnable(path: &str) -> TractResult<TypedRunnableModel<TypedModel>> {
    let mut model = tract_onnx::onnx().model_for_path(path)?;
    // the second file declares its outputs with a batch of unknown size,
    // against inputs of a fixed one: let the shapes be worked out instead
    for i in 0..model.outputs.len() {
        model.set_output_fact(i, InferenceFact::default())?;
    }
    model.into_optimized()?.into_runnable()
}

/// The reference loop: the graphs as published, a block at a time.
fn reference(stage1: &str, stage2: &str, x: &[f32]) -> TractResult<Vec<f32>> {
    let (first, second) = (runnable(stage1)?, runnable(stage2)?);
    let mut planner = RealFftPlanner::<f32>::new();
    let (forward, inverse) = (
        planner.plan_fft_forward(BLOCK),
        planner.plan_fft_inverse(BLOCK),
    );
    let mut state1: Tensor = tract_ndarray::Array4::<f32>::zeros((1, 2, 128, 2)).into();
    let mut state2: Tensor = tract_ndarray::Array4::<f32>::zeros((1, 2, 128, 2)).into();
    let (mut window, mut tail) = (vec![0f32; BLOCK], vec![0f32; BLOCK]);
    let mut spectrum = vec![Complex32::new(0.0, 0.0); BLOCK / 2 + 1];
    let mut out = vec![];
    for hop in x.as_chunks::<SHIFT>().0 {
        window.copy_within(SHIFT.., 0);
        window[BLOCK - SHIFT..].copy_from_slice(hop);
        let mut block = window.clone();
        forward.process(&mut block, &mut spectrum).unwrap();
        let magnitude: Vec<f32> = spectrum.iter().map(|v| v.norm()).collect();
        let input: Tensor =
            tract_ndarray::Array3::from_shape_vec((1, 1, BLOCK / 2 + 1), magnitude)?.into();
        let result = first.run(tvec!(input.into(), state1.clone().into()))?;
        let mask = result[0]
            .to_array_view::<f32>()?
            .iter()
            .copied()
            .collect::<Vec<f32>>();
        state1 = result[1].clone().into_tensor();
        for (v, m) in spectrum.iter_mut().zip(&mask) {
            *v *= *m;
        }
        spectrum[0].im = 0.0;
        spectrum[BLOCK / 2].im = 0.0;
        inverse.process(&mut spectrum, &mut block).unwrap();
        let estimate: Vec<f32> = block.iter().map(|v| v / BLOCK as f32).collect();
        let input: Tensor = tract_ndarray::Array3::from_shape_vec((1, 1, BLOCK), estimate)?.into();
        let result = second.run(tvec!(input.into(), state2.clone().into()))?;
        let decoded = result[0]
            .to_array_view::<f32>()?
            .iter()
            .copied()
            .collect::<Vec<f32>>();
        state2 = result[1].clone().into_tensor();
        tail.copy_within(SHIFT.., 0);
        tail[BLOCK - SHIFT..].fill(0.0);
        for (t, d) in tail.iter_mut().zip(&decoded) {
            *t += d;
        }
        out.extend_from_slice(&tail[..SHIFT]);
    }
    Ok(out)
}

fn max_abs_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

#[test]
fn the_cpu_engine_matches_the_published_graphs() {
    let Some((a, b)) = model_files() else { return };
    let x = signal();
    let want = reference(&a, &b, &x).expect("tract runs the published graphs");

    let dtln = Dtln::from_files(&a, &b, Device::Cpu).unwrap();
    let mut stream = dtln.stream();
    // uneven pieces: a step must not depend on how the audio arrives
    let mut got = vec![];
    for piece in x.chunks(700) {
        got.extend(stream.push(piece).unwrap());
    }

    let n = got.len();
    assert_eq!(n, x.len() / SHIFT * SHIFT);
    let diff = max_abs_difference(&got, &want[..n]);
    eprintln!(
        "dtln cpu against the graphs: max abs difference {diff:.2e}, output peak {:.3}",
        peak(&got)
    );
    // the network did something: the output is neither silence nor the input
    assert!(peak(&got) > 0.01 && max_abs_difference(&got, &x[..n]) > 0.01);
    assert!(diff < TOLERANCE, "max abs difference {diff}");
}

#[test]
fn the_gpu_kernels_match_the_cpu() {
    let Some((a, b)) = model_files() else { return };
    let gpu = match Device::parse(Some(
        &std::env::var("VOICE_ISOLATOR_TEST_GPU").unwrap_or("rocm:0".into()),
    )) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("SKIP: no HIP GPU ({e:#})");
            return;
        }
    };
    let x = signal();
    let mut cpu = Dtln::from_files(&a, &b, Device::Cpu).unwrap().stream();
    let want = cpu.push(&x).unwrap();

    let dtln = Dtln::from_files(&a, &b, gpu).unwrap();
    let mut stream = dtln.stream();
    let mut got = vec![];
    for piece in x.chunks(5 * SHIFT) {
        got.extend(stream.push(piece).unwrap());
    }

    let diff = max_abs_difference(&got, &want);
    eprintln!(
        "dtln {} against the cpu: max abs difference {diff:.2e}",
        dtln.device.describe()
    );
    assert!(diff < TOLERANCE, "max abs difference {diff}");
}
