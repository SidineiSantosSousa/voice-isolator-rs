//! Asks what makes the offline model isolate a file better: a second pass
//! over its own output, or other windows (chunk and overlap). The
//! measurement behind the Files page's Quality choice.
//!
//! The mixes are `quality_probe`'s: clean speech (the two LibriSpeech
//! utterances under `demo/examples/sources`) with backgrounds taken from the
//! demo's noisy samples, at 0 and 5 dB, scored against the clean speech
//! with the scale-invariant signal-to-distortion ratio.
//!
//! cargo run --release --example file_quality_probe -- <demo/examples dir> <device>

use std::time::Instant;

use anyhow::Result;
use voice_isolator::audio;
use voice_isolator::isolator::{Options, VoiceIsolator};
use voice_isolator::resample::resample;

const SR: usize = 48_000;

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

/// The scale-invariant signal-to-distortion ratio of `estimate` against
/// `target`, in dB, at the best alignment within 20 ms either way.
fn si_sdr(estimate: &[f32], target: &[f32]) -> f64 {
    let n = estimate.len().min(target.len());
    let reach = 960isize;
    let score = |lag: isize| -> f64 {
        let (mut dot, mut ee, mut tt) = (0f64, 0f64, 0f64);
        for i in reach..n as isize - reach {
            let (e, t) = (
                estimate[(i + lag) as usize] as f64,
                target[i as usize] as f64,
            );
            dot += e * t;
            ee += e * e;
            tt += t * t;
        }
        let projection = dot * dot / tt;
        10.0 * (projection / (ee - projection).max(1e-20)).log10()
    };
    let coarse = (-reach..=reach)
        .step_by(8)
        .max_by(|a, b| score(*a).total_cmp(&score(*b)))
        .unwrap();
    (coarse - 8..=coarse + 8)
        .filter(|l| l.abs() <= reach)
        .map(score)
        .fold(f64::MIN, f64::max)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let device = Some(args[2].clone());
    let load = |passes: usize| {
        VoiceIsolator::load(
            "inworld/voice-isolator",
            Options {
                device: device.clone(),
                offline_passes: Some(passes),
                ..Options::default()
            },
        )
    };
    let one = load(1)?;
    let two = load(2)?;
    let three = load(3)?;

    let mut speech = vec![];
    for name in ["2035-147960-0000.flac", "2277-149896-0032.flac"] {
        let (x, sr) = audio::load_audio(&format!("{dir}/sources/{name}"))?;
        speech.push(resample(&x, sr, SR));
    }
    let mut noises = vec![];
    for name in ["sample_14.wav", "sample_1.wav", "sample_3.wav"] {
        let (x, sr) = audio::load_audio(&format!("{dir}/{name}"))?;
        let x = resample(&x, sr, SR);
        let voice = one.isolate(&x, SR, None, None, None)?;
        noises.push(
            x.iter()
                .zip(&voice)
                .map(|(a, b)| a - b)
                .collect::<Vec<f32>>(),
        );
    }
    // an average of renders: of the mix moved by a few samples (other
    // frames and other chunk edges), and of the mix with its sign turned
    let moved = |mix: &[f32], shift: usize, flip: bool| -> Result<Vec<f32>> {
        let sign = if flip { -1.0 } else { 1.0 };
        let mut x = vec![0f32; shift];
        x.extend(mix.iter().map(|v| v * sign));
        let y = one.isolate(&x, SR, None, None, None)?;
        Ok(y[shift..].iter().map(|v| v * sign).collect())
    };
    let mean = |mix: &[f32], runs: &[(usize, bool)]| -> Result<Vec<f32>> {
        let mut sum = vec![0f32; mix.len()];
        for (shift, flip) in runs {
            let y = moved(mix, *shift, *flip)?;
            for (s, v) in sum.iter_mut().zip(&y) {
                *s += v / runs.len() as f32;
            }
        }
        Ok(sum)
    };
    type Way<'a> = Box<dyn Fn(&[f32]) -> Result<Vec<f32>> + 'a>;
    let plain = |vi: &'_ VoiceIsolator, chunk: Option<f64>, overlap: Option<f64>| -> Way<'_> {
        let vi: *const VoiceIsolator = vi;
        // the models outlive the ways
        Box::new(move |mix| unsafe { &*vi }.isolate(mix, SR, None, chunk, overlap))
    };
    let ways: Vec<(&str, Way)> = vec![
        (
            "one pass, 12 s chunks, 2 s overlap (the default)",
            plain(&one, None, None),
        ),
        ("two passes", plain(&two, None, None)),
        ("three passes", plain(&three, None, None)),
        (
            "one pass, 12 s chunks, 6 s overlap",
            plain(&one, Some(12.0), Some(6.0)),
        ),
        (
            "one pass, 6 s chunks, 2 s overlap",
            plain(&one, Some(6.0), Some(2.0)),
        ),
        (
            "one pass, 30 s chunks, 2 s overlap",
            plain(&one, Some(30.0), Some(2.0)),
        ),
        (
            "mean of 2: as it is and sign turned",
            Box::new(|m| mean(m, &[(0, false), (0, true)])),
        ),
        (
            "mean of 2: as it is and moved 5.5 s",
            Box::new(|m| mean(m, &[(0, false), (264_217, false)])),
        ),
        (
            "mean of 4: moved 0, 2.6, 5.5, 8.3 s",
            Box::new(|m| {
                mean(
                    m,
                    &[
                        (0, false),
                        (124_811, false),
                        (264_217, false),
                        (398_403, false),
                    ],
                )
            }),
        ),
        (
            "mean of 4: moved, two with the sign turned",
            Box::new(|m| {
                mean(
                    m,
                    &[
                        (0, false),
                        (124_811, true),
                        (264_217, false),
                        (398_403, true),
                    ],
                )
            }),
        ),
        (
            "mean of 8: moved, half with the sign turned",
            Box::new(|m| {
                mean(
                    m,
                    &[
                        (0, false),
                        (61_003, true),
                        (124_811, false),
                        (190_027, true),
                        (264_217, false),
                        (331_001, true),
                        (398_403, false),
                        (470_009, true),
                    ],
                )
            }),
        ),
    ];
    let mut totals = vec![0f64; ways.len() + 1];
    let mut spent = vec![0f64; ways.len()];
    let mut worst_gain = vec![f64::MAX; ways.len()];
    let (mut mixes, mut seconds) = (0, 0f64);
    for clean in &speech {
        for noise in &noises {
            for snr_db in [-5.0f64, 0.0, 5.0] {
                let gain = rms(clean) / rms(noise) / 10f64.powf(snr_db / 20.0);
                let mut mix: Vec<f32> = clean
                    .iter()
                    .enumerate()
                    .map(|(i, c)| c + gain as f32 * noise[i % noise.len()])
                    .collect();
                let peak = mix.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = 0.7 / peak;
                mix.iter_mut().for_each(|v| *v *= scale);
                totals[0] += si_sdr(&mix, clean);
                let mut base = 0.0;
                for (i, (_, way)) in ways.iter().enumerate() {
                    let t = Instant::now();
                    let y = way(&mix)?;
                    one.model.device.synchronize();
                    spent[i] += t.elapsed().as_secs_f64();
                    let s = si_sdr(&y, clean);
                    if i == 0 {
                        base = s;
                    }
                    worst_gain[i] = worst_gain[i].min(s - base);
                    totals[i + 1] += s;
                }
                mixes += 1;
                seconds += clean.len() as f64 / SR as f64;
            }
        }
    }
    println!("{mixes} mixes, {seconds:.0} s of audio");
    println!("{:>8.2} dB  noisy input", totals[0] / mixes as f64);
    for (i, (name, ..)) in ways.iter().enumerate() {
        println!(
            "{:>8.2} dB  {name}  ({:.1} s; worst mix against the default {:+.2} dB)",
            totals[i + 1] / mixes as f64,
            spent[i],
            worst_gain[i]
        );
    }
    Ok(())
}
