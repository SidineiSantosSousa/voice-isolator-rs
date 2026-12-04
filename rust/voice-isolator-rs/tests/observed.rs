//! The offline model with an observer (`VoiceIsolator::isolate_observed`),
//! which the window uses to show progress and to stop, against `isolate`:
//! the same samples, bit for bit, progress that rises to 1, and a stop that
//! stops.
//!
//! The checkpoint must sit in the repository's `models/` folder; without it
//! the test reports `SKIP`. `VOICE_ISOLATOR_TEST_DEVICE` picks the device
//! (`cpu` by default, `rocm` for the GPU).

use std::path::{Path, PathBuf};

use voice_isolator::audio;
use voice_isolator::isolator::{Mode, Options, VoiceIsolator};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn model(passes: Option<usize>) -> Option<VoiceIsolator> {
    let model = repo().join("models").join("denoiser.safetensors");
    if !model.is_file() {
        eprintln!("SKIP: {} is not available", model.display());
        return None;
    }
    let options = Options {
        device: Some(std::env::var("VOICE_ISOLATOR_TEST_DEVICE").unwrap_or_else(|_| "cpu".into())),
        mode: Mode::Offline,
        offline_passes: passes,
        ..Options::default()
    };
    Some(VoiceIsolator::load(model.to_str().unwrap(), options).unwrap())
}

/// The 11 s fixture: longer than one window of the model, so it is cut
/// into several and the observer is called several times.
fn clip() -> (Vec<f32>, usize) {
    let input = repo()
        .join("tests")
        .join("fixtures")
        .join("offline_11s")
        .join("input.wav");
    audio::load_audio(input.to_str().unwrap()).unwrap()
}

#[test]
fn the_observed_render_is_the_render_and_its_progress_rises_to_one() {
    let Some(vi) = model(None) else { return };
    let (x, sr) = clip();
    let want = vi.isolate(&x, sr, None, None, None).unwrap();

    let mut seen = vec![];
    let got = vi
        .isolate_observed(&x, sr, None, &mut |done| {
            seen.push(done);
            true
        })
        .unwrap()
        .expect("never asked to stop");

    assert_eq!(got.len(), want.len());
    assert!(got
        .iter()
        .zip(&want)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(seen.len() >= 2, "one call per window: {seen:?}");
    assert!(seen.windows(2).all(|w| w[0] < w[1]), "{seen:?}");
    assert_eq!(*seen.last().unwrap(), 1.0);
}

#[test]
fn a_stop_is_heard_at_the_next_window() {
    let Some(vi) = model(None) else { return };
    let (x, sr) = clip();
    let mut calls = 0;
    let got = vi
        .isolate_observed(&x, sr, None, &mut |_| {
            calls += 1;
            false
        })
        .unwrap();
    assert!(got.is_none());
    assert_eq!(calls, 1);
}

#[test]
fn two_passes_share_the_progress() {
    let Some(vi) = model(Some(2)) else { return };
    let (x, sr) = clip();
    let want = vi.isolate(&x, sr, None, None, None).unwrap();
    let mut seen = vec![];
    let got = vi
        .isolate_observed(&x, sr, None, &mut |done| {
            seen.push(done);
            true
        })
        .unwrap()
        .unwrap();
    assert!(got
        .iter()
        .zip(&want)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    // the first pass ends half-way
    assert!(
        seen.contains(&0.5) && *seen.last().unwrap() == 1.0,
        "{seen:?}"
    );
    assert!(seen.windows(2).all(|w| w[0] < w[1]), "{seen:?}");
}
