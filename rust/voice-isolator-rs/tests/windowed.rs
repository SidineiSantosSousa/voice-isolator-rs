//! The offline model over a sliding window (`src/windowed.rs`), with the
//! released checkpoint: what a live session's `max-quality` setting plays.
//!
//! The stream must give the offline model's voice: its output, moved back by
//! the look-ahead, is compared with the render of the whole clip. The two are
//! not the same render (a window sees less than the clip), so the test is on
//! how close they are, not on equality.
//!
//! The checkpoint must sit in the repository's `models/` folder; without it
//! the test reports `SKIP`. `VOICE_ISOLATOR_TEST_DEVICE` picks the device
//! (`cpu` by default, `rocm` for the GPU).

use std::path::{Path, PathBuf};

use voice_isolator::audio;
use voice_isolator::isolator::{Mode, Options, VoiceIsolator};
use voice_isolator::windowed::{Shape, Windowed};

const RATE: usize = 48_000;
/// A short window, so that three seconds cross many seams.
const SHAPE: Shape = Shape {
    past: 0.6,
    ahead: 0.3,
    step: 0.3,
};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn offline_model() -> Option<VoiceIsolator> {
    let model = repo().join("models").join("denoiser.safetensors");
    if !model.is_file() {
        eprintln!("SKIP: {} is not available", model.display());
        return None;
    }
    let options = Options {
        device: Some(std::env::var("VOICE_ISOLATOR_TEST_DEVICE").unwrap_or_else(|_| "cpu".into())),
        mode: Mode::Offline,
        ..Options::default()
    };
    Some(VoiceIsolator::load(model.to_str().unwrap(), options).unwrap())
}

/// The signal-to-distortion ratio of `estimate` against `target`, in dB.
fn sdr(estimate: &[f32], target: &[f32]) -> f64 {
    let (mut signal, mut error) = (0f64, 0f64);
    for (e, t) in estimate.iter().zip(target) {
        signal += (*t as f64).powi(2);
        error += (*e as f64 - *t as f64).powi(2);
    }
    10.0 * (signal / error.max(1e-20)).log10()
}

#[test]
fn the_stream_gives_the_offline_models_voice_the_look_ahead_later() {
    let Some(model) = offline_model() else { return };
    let input = repo()
        .join("tests")
        .join("fixtures")
        .join("offline_3s")
        .join("input.wav");
    let (x, sr) = audio::load_audio(input.to_str().unwrap()).unwrap();
    assert_eq!(sr, RATE);
    let whole = model.isolate(&x, RATE, None, None, None).unwrap();
    let windowed = Windowed::new(model, SHAPE).unwrap();
    let (step, ahead) = (
        (SHAPE.step * RATE as f64) as usize,
        (SHAPE.ahead * RATE as f64) as usize,
    );
    assert_eq!(windowed.step(), step);

    let mut stream = windowed.stream();
    let mut out = vec![];
    for piece in x.chunks(7_001) {
        out.extend(stream.push(piece).unwrap());
    }

    // whole steps, each sample the look-ahead late
    assert_eq!(stream.latency_samples(), ahead);
    assert_eq!(out.len(), x.len() / step * step);
    let aligned = &out[ahead..];
    let close = sdr(aligned, &whole[..aligned.len()]);
    // and it is the model's voice, not the input: the noise is gone
    let untouched = sdr(&x[..aligned.len()], &whole[..aligned.len()]);
    eprintln!(
        "windows of {:.1} s against the whole clip: {close:.1} dB (the noisy input: {untouched:.1} dB)",
        windowed.window() as f64 / RATE as f64
    );
    assert!(
        close > 25.0,
        "only {close:.1} dB from the whole-clip render"
    );
    assert!(close > untouched + 6.0);
}
