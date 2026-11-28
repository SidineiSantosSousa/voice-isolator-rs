//! Finds a reference clip inside a recording and says how alike they are:
//! the check that what the live mode played into a cable is what the
//! streaming model renders for the same audio.
//!
//! cargo run --release --example compare_wavs -- <reference.wav> <recording.wav>
//!
//! A two-second piece from the middle of the reference is searched for in
//! the recording (any delay); the normalized correlation at the best
//! position is printed, 1.0 being identical up to level.

use voice_isolator::audio;

fn correlation(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        ab += *x as f64 * *y as f64;
        aa += (*x as f64).powi(2);
        bb += (*y as f64).powi(2);
    }
    if aa == 0.0 || bb == 0.0 {
        0.0
    } else {
        ab / (aa * bb).sqrt()
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (reference, rate) = audio::load_audio(&args[1])?;
    let (recording, recorded_rate) = audio::load_audio(&args[2])?;
    anyhow::ensure!(
        rate == recorded_rate,
        "the two files have different rates ({rate} and {recorded_rate})"
    );
    let length = (2 * rate).min(reference.len() / 2);
    let start = reference.len() / 2 - length / 2;
    let piece = &reference[start..start + length];
    anyhow::ensure!(
        recording.len() > length,
        "the recording is shorter than the piece searched for"
    );
    // a coarse search on every 8th sample, then a fine one around the best position
    let coarse: Vec<f32> = piece.iter().step_by(8).copied().collect();
    let mut best = (0usize, f64::MIN);
    for lag in (0..recording.len() - length).step_by(8) {
        let window: Vec<f32> = recording[lag..lag + length]
            .iter()
            .step_by(8)
            .copied()
            .collect();
        let c = correlation(&coarse, &window);
        if c > best.1 {
            best = (lag, c);
        }
    }
    let mut fine = (best.0, f64::MIN);
    for lag in best.0.saturating_sub(16)..(best.0 + 16).min(recording.len() - length) {
        let c = correlation(piece, &recording[lag..lag + length]);
        if c > fine.1 {
            fine = (lag, c);
        }
    }
    let rms =
        |x: &[f32]| (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
    println!(
        "a {:.1} s piece of the reference is in the recording at {:.3} s: correlation {:.5}, level {:.3} of the reference's",
        length as f64 / rate as f64,
        fine.0 as f64 / rate as f64,
        fine.1,
        rms(&recording[fine.0..fine.0 + length]) / rms(piece).max(1e-12)
    );
    Ok(())
}
