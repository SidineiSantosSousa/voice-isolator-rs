//! Golden parity against the independent training reference
//! (`tests/inworld/voice_isolation/test_golden.py`): every fixture under
//! `tests/fixtures/` is rendered with its `meta.json` settings and compared
//! sample for sample with `expected.npy` within the recorded tolerance.
//!
//! The released checkpoints must sit in the repository's `models/` folder
//! (or `VOICE_ISOLATION_GOLDEN_MODEL` names one); a fixture whose model is
//! absent is reported as skipped. `VOICE_ISOLATOR_TEST_DEVICE` picks the
//! device (`cpu` by default, `rocm` for the GPU).

use std::path::{Path, PathBuf};

use serde_json::Value;
use voice_isolator::audio;
use voice_isolator::isolator::{Mode, Options, VoiceIsolator};
use voice_isolator::registry::sha256_file;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn device() -> String {
    std::env::var("VOICE_ISOLATOR_TEST_DEVICE").unwrap_or_else(|_| "cpu".into())
}

/// Renders one fixture; None when its model is not on disk.
fn render(name: &str) -> Option<(Vec<f32>, Vec<f32>, f32)> {
    let dir = repo().join("tests").join("fixtures").join(name);
    let meta: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
    let model = std::env::var("VOICE_ISOLATION_GOLDEN_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| repo().join(meta["model"].as_str().unwrap()));
    if !model.is_file() {
        eprintln!(
            "SKIP {name}: golden model checkpoint not available ({})",
            model.display()
        );
        return None;
    }
    let model = model.to_string_lossy().into_owned();
    if let Some(want) = meta["model_sha256"].as_str() {
        let have = sha256_file(&model).unwrap();
        if have != want {
            eprintln!(
                "SKIP {name}: checkpoint on disk ({}) is not the fixtures' model ({})",
                &have[..12],
                &want[..12]
            );
            return None;
        }
    }
    let mode = Mode::parse(meta["mode"].as_str().unwrap_or("offline")).unwrap();
    let vi = VoiceIsolator::load(
        &model,
        Options {
            device: Some(device()),
            precision: meta["precision"].as_str().unwrap_or("fp32").into(),
            mode,
            lookahead_frames: meta["lookahead_frames"].as_u64().unwrap_or(0) as usize,
            ..Options::default()
        },
    )
    .unwrap();
    let (x, sr) = audio::load_audio(dir.join("input.wav").to_str().unwrap()).unwrap();
    let start = std::time::Instant::now();
    let y = match meta.get("runner").filter(|r| r.is_object()) {
        Some(runner) => {
            assert_eq!(sr, vi.sample_rate());
            let get = |k: &str| runner.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
            // a fixture rendered by the plain stream names no window: 0 turns it off
            let mut stream = vi
                .stream(
                    Some(get("block_frames").unwrap_or(4)),
                    get("cache_frames"),
                    None,
                    Some(get("window_frames").unwrap_or(0)),
                    get("crossfade_frames"),
                )
                .unwrap();
            let sizes: Vec<usize> = runner["push"]
                .as_array()
                .map(|a| a.iter().map(|v| v.as_u64().unwrap() as usize).collect())
                .unwrap_or(vec![1920]);
            let (mut out, mut pos, mut index) = (vec![], 0, 0);
            while pos < x.len() {
                let step = sizes[index % sizes.len()];
                out.extend(
                    stream
                        .push_mono(&x[pos..(pos + step).min(x.len())])
                        .unwrap(),
                );
                pos += step;
                index += 1;
            }
            out.extend(stream.flush_mono().unwrap());
            out
        }
        None => vi
            .isolate(
                &x,
                sr,
                Some(48000),
                meta["chunk_seconds"].as_f64(),
                meta["overlap_seconds"].as_f64(),
            )
            .unwrap(),
    };
    eprintln!(
        "{name}: {:.2} s of audio in {:.2} s on {}",
        x.len() as f64 / sr as f64,
        start.elapsed().as_secs_f64(),
        vi.model.device.describe()
    );
    let expected = audio::read_npy_f32(dir.join("expected.npy").to_str().unwrap()).unwrap();
    Some((
        y,
        expected,
        meta["tolerance"].as_f64().unwrap_or(1e-4) as f32,
    ))
}

fn check(name: &str) {
    let Some((y, expected, tolerance)) = render(name) else {
        return;
    };
    assert_eq!(
        y.len(),
        expected.len(),
        "{} samples, expected {}",
        y.len(),
        expected.len()
    );
    let err = y
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("{name}: max abs error {err:.3e} (tolerance {tolerance:.0e})");
    assert!(err <= tolerance, "{name}: max abs error {err}");
}

#[test]
fn golden_offline_3s() {
    check("offline_3s");
}

#[test]
fn golden_offline_11s() {
    check("offline_11s");
}

#[test]
fn golden_realtime_stream_3s() {
    check("realtime_stream_3s");
}

#[test]
fn golden_realtime_stream_11s() {
    check("realtime_stream_11s");
}

#[test]
fn reference_rejects_silence_and_half_level() {
    for name in [
        "offline_3s",
        "offline_11s",
        "realtime_stream_3s",
        "realtime_stream_11s",
    ] {
        let dir = repo().join("tests").join("fixtures").join(name);
        let expected = audio::read_npy_f32(dir.join("expected.npy").to_str().unwrap()).unwrap();
        let peak = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(peak > 1e-4 && 0.5 * peak > 1e-4);
    }
}
