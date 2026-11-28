//! DeepFilterNet3's networks as written in `src/dfn_net.rs`, against the
//! authors' own library.
//!
//! The library (`deep_filter`) runs the published graphs with tract; that is
//! the reference. The same audio goes through this crate's networks on the
//! CPU, a frame at a time, and both the audio and the model's estimate of the
//! signal-to-noise ratio must agree frame by frame; then the GPU kernels must
//! agree with the CPU.
//!
//! The model file is the one the engine downloads on first use; when it is
//! not in the cache yet the tests report `SKIP` instead of fetching it.

use voice_isolator::backend::Device;
use voice_isolator::dfn::DeepFilter;
use voice_isolator::registry;

const RATE: usize = 48_000;
const HOP: usize = 480;
/// On samples within [-1, 1]. The two run the same sums in different orders.
const TOLERANCE: f32 = 1e-4;
/// On the estimate, in dB.
const LSNR_TOLERANCE: f32 = 0.05;

fn model_file() -> Option<String> {
    let found = registry::external_cached("deepfilternet3");
    if found.is_none() {
        eprintln!(
            "SKIP: the DeepFilterNet3 model is not in the cache (run a session with it once)"
        );
    }
    found
}

/// Six seconds that take the model through all it does: a voice-like sound
/// over noise, noise alone, digital silence, and the sound alone.
fn signal() -> Vec<f32> {
    let mut seed = 0x2545_f491u32;
    (0..6 * RATE)
        .map(|n| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let noise = seed as f32 / u32::MAX as f32 - 0.5;
            let t = n as f32 / RATE as f32;
            // harmonics of a gliding pitch, in syllables
            let pitch = 140.0 + 40.0 * (std::f32::consts::TAU * 0.7 * t).sin();
            let syllable = (std::f32::consts::TAU * 2.5 * t).sin().max(0.0);
            let voice: f32 = (1..=12)
                .map(|k| (std::f32::consts::TAU * pitch * k as f32 * t).sin() / k as f32)
                .sum::<f32>()
                * syllable
                * 0.15;
            match t {
                t if t < 2.0 => voice + 0.05 * noise,
                t if t < 3.0 => 0.05 * noise,
                t if t < 3.5 => 0.0,
                t if t < 5.0 => voice + 0.0005 * noise,
                _ => voice + 0.2 * noise,
            }
        })
        .collect()
}

/// The audio and the estimate of each frame, a frame at a time.
fn run(model: &DeepFilter, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut stream = model.stream();
    let (mut audio, mut lsnr) = (vec![], vec![]);
    for frame in x.as_chunks::<HOP>().0 {
        audio.extend(stream.push(frame).unwrap());
        lsnr.push(stream.lsnr());
    }
    (audio, lsnr)
}

fn max_abs_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

#[test]
fn the_networks_match_the_authors_library() {
    let Some(file) = model_file() else { return };
    let x = signal();
    let (want, want_lsnr) = run(&DeepFilter::from_file(&file).unwrap(), &x);

    let own = DeepFilter::with_own_networks(&file, Device::Cpu).unwrap();
    let (got, got_lsnr) = run(&own, &x);

    let diff = max_abs_difference(&got, &want);
    let lsnr_diff = max_abs_difference(&got_lsnr, &want_lsnr);
    // frames that took each path, by the library's thresholds
    let count = |test: fn(f32) -> bool| want_lsnr.iter().filter(|l| test(**l)).count();
    let (silenced, filtered, gains_only, untouched) = (
        count(|l| l < -10.0),
        count(|l| (-10.0..=20.0).contains(&l)),
        count(|l| l > 20.0 && l <= 30.0),
        count(|l| l > 30.0),
    );
    eprintln!(
        "deepfilternet3 against the library: audio {diff:.2e}, estimate {lsnr_diff:.2e} dB; \
         frames silenced {silenced}, gains and filter {filtered}, gains only {gains_only}, \
         untouched {untouched}; peak in {:.3}, out {:.3}",
        peak(&x),
        peak(&want)
    );
    // the signal reaches every path, and the model does something to it
    assert!(silenced > 0 && filtered > 0 && gains_only > 0 && untouched > 0);
    assert!(peak(&want) > 0.01 && max_abs_difference(&want, &x) > 0.01);
    assert!(
        lsnr_diff < LSNR_TOLERANCE,
        "estimates differ by {lsnr_diff} dB"
    );
    assert!(diff < TOLERANCE, "max abs difference {diff}");
}

#[test]
fn pieces_of_any_size_give_the_same_audio() {
    let Some(file) = model_file() else { return };
    let x = &signal()[..2 * RATE];
    let own = DeepFilter::with_own_networks(&file, Device::Cpu).unwrap();
    let (want, _) = run(&own, x);

    let mut stream = own.stream();
    let mut got = vec![];
    for piece in x.chunks(1_111) {
        got.extend(stream.push(piece).unwrap());
    }

    // the last samples short of a frame wait for more
    assert_eq!(got.len(), x.len() / HOP * HOP);
    assert_eq!(got, want[..got.len()]);
    assert_eq!(stream.latency_samples(), 960 - 480 + 2 * 480);
}

#[test]
fn the_gpu_kernels_match_the_cpu() {
    let Some(file) = model_file() else { return };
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
    let cpu = DeepFilter::with_own_networks(&file, Device::Cpu).unwrap();
    let (want, want_lsnr) = run(&cpu, &x);

    let model = DeepFilter::with_own_networks(&file, gpu).unwrap();
    let (got, got_lsnr) = run(&model, &x);

    let diff = max_abs_difference(&got, &want);
    let lsnr_diff = max_abs_difference(&got_lsnr, &want_lsnr);
    eprintln!(
        "deepfilternet3 {} against the cpu: audio {diff:.2e}, estimate {lsnr_diff:.2e} dB",
        model.device().describe()
    );
    assert!(
        lsnr_diff < LSNR_TOLERANCE,
        "estimates differ by {lsnr_diff} dB"
    );
    assert!(diff < TOLERANCE, "max abs difference {diff}");
}
