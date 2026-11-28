//! Asks whether the offline model, run live over a sliding window, isolates
//! better than the realtime model does: the measurement behind the
//! `max-quality` setting of a live session.
//!
//! Clean speech (the two LibriSpeech utterances under `demo/examples/sources`)
//! is mixed with backgrounds taken from the demo's noisy samples (a sample
//! minus the voice the offline model finds in it) at two signal-to-noise
//! ratios. Each mix is then rendered by the realtime model at each
//! look-ahead, by the offline model over the whole clip, and by the offline
//! model over sliding windows (seconds of past, seconds of look-ahead, step),
//! and each render is scored against the clean speech with the
//! scale-invariant signal-to-distortion ratio.
//!
//! cargo run --release --example quality_probe -- <demo/examples dir> <device> [quick | windows]
//!
//! `windows` is the shapes to try instead of the built-in list, in seconds:
//! `past,ahead,step;past,ahead,step`.

use std::time::Instant;

use anyhow::Result;
use voice_isolator::audio;
use voice_isolator::isolator::{Mode, Options, VoiceIsolator};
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
    // a coarse search, then every sample around the best
    let coarse = (-reach..=reach)
        .step_by(8)
        .max_by(|a, b| score(*a).total_cmp(&score(*b)))
        .unwrap();
    (coarse - 8..=coarse + 8)
        .filter(|l| l.abs() <= reach)
        .map(score)
        .fold(f64::MIN, f64::max)
}

/// The offline model over a sliding window: each step of `step` samples is
/// taken from a render of the `past` samples before it, itself and the
/// `ahead` samples after it. Returns the render and the mean seconds a
/// window took.
fn windowed(
    vi: &VoiceIsolator,
    x: &[f32],
    past: usize,
    ahead: usize,
    step: usize,
) -> Result<(Vec<f32>, f64)> {
    let window = past + step + ahead;
    let mut out = vec![0f32; x.len()];
    let (mut spent, mut runs) = (0f64, 0usize);
    let mut at = 0;
    while at < x.len() {
        // the window covers [at - past, at + step + ahead), silence outside the clip
        let mut w = vec![0f32; window];
        for (i, v) in w.iter_mut().enumerate() {
            let source = (at + i) as isize - past as isize;
            if source >= 0 && (source as usize) < x.len() {
                *v = x[source as usize];
            }
        }
        let t = Instant::now();
        let y = vi.isolate(&w, SR, None, None, None)?;
        vi.model.device.synchronize();
        spent += t.elapsed().as_secs_f64();
        runs += 1;
        let take = step.min(x.len() - at);
        out[at..at + take].copy_from_slice(&y[past..past + take]);
        at += step;
    }
    Ok((out, spent / runs as f64))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let device = Some(args[2].clone());
    let quick = args.get(3).is_some_and(|a| a == "quick");
    // or the windows to try, as "past,ahead,step;past,ahead,step" in seconds
    let asked: Vec<(f64, f64, f64)> = args
        .get(3)
        .filter(|a| a.contains(','))
        .map(|a| {
            a.split(';')
                .map(|w| {
                    let v: Vec<f64> = w.split(',').map(|n| n.parse().unwrap_or(0.0)).collect();
                    (v[0], v[1], v[2])
                })
                .collect()
        })
        .unwrap_or_default();
    let offline = VoiceIsolator::load(
        "inworld/voice-isolator",
        Options {
            device: device.clone(),
            ..Options::default()
        },
    )?;
    let mut realtime = VoiceIsolator::load(
        "inworld/voice-isolator",
        Options {
            device,
            mode: Mode::Streaming,
            ..Options::default()
        },
    )?;
    let lookaheads = realtime.lookahead_choices();

    let mut speech = vec![];
    for name in ["2035-147960-0000.flac", "2277-149896-0032.flac"] {
        let (x, sr) = audio::load_audio(&format!("{dir}/sources/{name}"))?;
        speech.push((name, resample(&x, sr, SR)));
    }
    let mut noises = vec![];
    for name in ["sample_14.wav", "sample_1.wav", "sample_3.wav"] {
        let (x, sr) = audio::load_audio(&format!("{dir}/{name}"))?;
        let x = resample(&x, sr, SR);
        let voice = offline.isolate(&x, SR, None, None, None)?;
        let background: Vec<f32> = x.iter().zip(&voice).map(|(a, b)| a - b).collect();
        noises.push((name, background));
    }
    if quick {
        speech.truncate(1);
        noises.truncate(1);
    }

    // seconds of past, of look-ahead, and the step
    let windows: &[(f64, f64, f64)] = if !asked.is_empty() {
        &asked
    } else if quick {
        &[(1.5, 0.5, 0.5)]
    } else {
        &[
            (0.75, 0.25, 0.25),
            (1.5, 0.25, 0.25),
            (1.0, 0.5, 0.5),
            (1.5, 0.5, 0.5),
            (3.0, 0.5, 0.5),
            (2.0, 1.0, 0.5),
            (1.5, 0.1, 0.1),
        ]
    };
    let mut names: Vec<String> = vec!["noisy input".into()];
    names.extend(
        lookaheads
            .iter()
            .map(|l| format!("realtime, {} ms ahead", l * 10)),
    );
    names.push("offline, whole clip".into());
    names.extend(
        windows
            .iter()
            .map(|(p, a, s)| format!("offline windows: past {p} s, ahead {a} s, step {s} s")),
    );
    let mut totals = vec![0f64; names.len()];
    let mut window_seconds = vec![0f64; windows.len()];
    let mut mixes = 0;
    for (speech_name, clean) in &speech {
        for (noise_name, noise) in &noises {
            for snr_db in [0.0f64, 5.0] {
                // the background, looped to the speech's length, at the ratio asked
                let gain = rms(clean) / rms(noise) / 10f64.powf(snr_db / 20.0);
                let mut mix: Vec<f32> = clean
                    .iter()
                    .enumerate()
                    .map(|(i, c)| c + gain as f32 * noise[i % noise.len()])
                    .collect();
                let peak = mix.iter().fold(0f32, |m, v| m.max(v.abs()));
                let scale = 0.7 / peak;
                mix.iter_mut().for_each(|v| *v *= scale);

                let mut scores = vec![si_sdr(&mix, clean)];
                for l in &lookaheads {
                    realtime.set_lookahead(*l)?;
                    scores.push(si_sdr(
                        &realtime.isolate(&mix, SR, None, None, None)?,
                        clean,
                    ));
                }
                scores.push(si_sdr(&offline.isolate(&mix, SR, None, None, None)?, clean));
                for (w, (past, ahead, step)) in windows.iter().enumerate() {
                    let samples = |s: f64| (s * SR as f64) as usize;
                    let (y, seconds) = windowed(
                        &offline,
                        &mix,
                        samples(*past),
                        samples(*ahead),
                        samples(*step),
                    )?;
                    window_seconds[w] += seconds;
                    scores.push(si_sdr(&y, clean));
                }
                println!(
                    "{speech_name} + {noise_name} at {snr_db} dB: {}",
                    scores
                        .iter()
                        .map(|s| format!("{s:.2}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
                for (t, s) in totals.iter_mut().zip(&scores) {
                    *t += s;
                }
                mixes += 1;
            }
        }
    }
    println!(
        "\nmean SI-SDR over {mixes} mixes, on {}:",
        offline.model.device.describe()
    );
    for (i, (name, total)) in names.iter().zip(&totals).enumerate() {
        let cost = i
            .checked_sub(names.len() - windows.len())
            .map(|w| {
                let (seconds, step) = (window_seconds[w] / mixes as f64, windows[w].2);
                format!(
                    "   {:.0} ms a window = {:.0} % load",
                    1000.0 * seconds,
                    100.0 * seconds / step
                )
            })
            .unwrap_or_default();
        println!("{:7.2} dB  {name}{cost}", total / mixes as f64);
    }
    Ok(())
}
