//! Several clips at once give what each gives alone (`isolate_many`):
//! offline in one batch per group of equal lengths, and streaming in
//! lockstep with per-clip lengths, across window boundaries (two lanes).
//! The goldens run one clip at a time, so this is what exercises the batch
//! axis of the packed band layers and of the stream.
//!
//! Needs the released checkpoints in the repository's `models/` folder;
//! `VOICE_ISOLATOR_TEST_DEVICE` picks the device (`cpu` by default).

use std::path::{Path, PathBuf};

use voice_isolator::audio;
use voice_isolator::isolator::{Mode, Options, VoiceIsolator};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn load(file: &str, mode: Mode) -> Option<VoiceIsolator> {
    let model = repo().join("models").join(file);
    if !model.is_file() {
        eprintln!("SKIP: {} is not available", model.display());
        return None;
    }
    let options = Options {
        device: Some(std::env::var("VOICE_ISOLATOR_TEST_DEVICE").unwrap_or_else(|_| "cpu".into())),
        mode,
        lookahead_frames: if mode == Mode::Streaming { 2 } else { 0 },
        // short windows, so that the clips cross crossfades and boundaries
        window_frames: Some(40),
        crossfade_frames: Some(16),
        ..Options::default()
    };
    Some(VoiceIsolator::load(model.to_str().unwrap(), options).unwrap())
}

fn clips() -> Vec<Vec<f32>> {
    let input = repo()
        .join("tests")
        .join("fixtures")
        .join("offline_3s")
        .join("input.wav");
    let (x, sr) = audio::load_audio(input.to_str().unwrap()).unwrap();
    assert_eq!(sr, 48000);
    // two of one length (one offline batch) and a shorter one
    vec![
        x[..60000].to_vec(),
        x[30000..80000].to_vec(),
        x[70000..130000].to_vec(),
    ]
}

fn compare(vi: &VoiceIsolator, what: &str) {
    let clips = clips();
    let together = vi.isolate_many(&clips, 48000, None, None, None).unwrap();
    assert_eq!(together.len(), clips.len());
    for (i, (clip, many)) in clips.iter().zip(&together).enumerate() {
        let alone = vi.isolate(clip, 48000, None, None, None).unwrap();
        assert_eq!(many.len(), clip.len(), "{what}: clip {i} changed length");
        assert_eq!(alone.len(), clip.len());
        let err = alone
            .iter()
            .zip(many)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let changed = alone
            .iter()
            .zip(clip)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("{what}: clip {i}: batch against alone, max abs difference {err:.2e} (the model changes the clip by {changed:.2e})");
        assert!(changed > 1e-3, "{what}: the model left clip {i} untouched");
        assert!(err <= 2e-5, "{what}: clip {i} differs in a batch by {err}");
    }
}

#[test]
fn offline_batch_matches_single_clips() {
    if let Some(vi) = load("denoiser.safetensors", Mode::Offline) {
        compare(&vi, "offline");
    }
}

#[test]
fn streaming_batch_matches_single_clips() {
    if let Some(vi) = load("denoiser_realtime.safetensors", Mode::Streaming) {
        compare(&vi, "streaming");
    }
}
