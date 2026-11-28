//! Renders an audio file through one of the live engines, as a stream, and
//! reports how much of real time it took: a way to hear an engine and to
//! time it without a microphone.
//!
//! cargo run --release --example engine_file -- <engine> <device> <in> <out.wav> [chunk ms] [paced]
//!
//! <engine> is voice-isolator, dtln or deepfilternet. "paced" feeds the audio
//! at the pace of a microphone, idle in between, as a live session does.

use std::time::Instant;

use anyhow::{anyhow, Result};
use voice_isolator::audio::{self, Subtype};
use voice_isolator::engine::{Engine, EngineKind, EngineOptions};
use voice_isolator::resample::resample;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        return Err(anyhow!(
            "usage: engine_file <engine> <device> <in> <out.wav> [chunk ms] [paced]"
        ));
    }
    // "max-quality" is the Voice Isolator's offline model over a sliding window
    let offline_windows = args[1] == "max-quality";
    let name = if offline_windows {
        "voice-isolator"
    } else {
        args[1].as_str()
    };
    let kind = EngineKind::parse(name).ok_or_else(|| anyhow!("unknown engine {}", args[1]))?;
    let chunk_ms: f64 = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(40.0);
    let paced = args.get(6).is_some_and(|s| s == "paced");
    let started = Instant::now();
    let engine = Engine::load(
        &EngineOptions {
            kind,
            device: Some(args[2].clone()),
            block_frames: 8,
            offline_windows,
            ..EngineOptions::default()
        },
        None,
    )?;
    engine.warm_up()?;
    let loaded = started.elapsed().as_secs_f64();
    let (wav, sr) = audio::load_audio(&args[3])?;
    let rate = engine.sample_rate();
    let x = resample(&wav, sr, rate);
    let frame = engine.frame_samples();
    let chunk =
        (((chunk_ms / 1000.0 * rate as f64) / frame as f64).round() as usize).max(1) * frame;

    let mut stream = engine.stream()?;
    let mut removed = voice_isolator::live::Removed::new(stream.lead_samples());
    let mut y = Vec::with_capacity(x.len());
    let (mut busy, mut worst, mut fed) = (0f64, 0f64, 0usize);
    let begun = Instant::now();
    for piece in x.chunks(chunk) {
        if paced {
            let due = fed as f64 / rate as f64;
            let now = begun.elapsed().as_secs_f64();
            if due > now {
                std::thread::sleep(std::time::Duration::from_secs_f64(due - now));
            }
        }
        fed += piece.len();
        let t = Instant::now();
        let voice = stream.push_mono(piece)?;
        let dt = t.elapsed().as_secs_f64();
        removed.feed(piece, &voice);
        y.extend(voice);
        busy += dt;
        worst = worst.max(dt);
    }
    // a stream that is late in its output: drop that from the front, pad the end
    let delay = stream.lead_samples().min(y.len());
    let mut aligned = y[delay..].to_vec();
    aligned.resize(x.len(), 0.0);
    audio::save_audio(&args[4], &resample(&aligned, rate, sr), sr, Subtype::Float)?;

    let seconds = x.len() as f64 / rate as f64;
    println!(
        "{} on {}: {seconds:.2} s of audio in {:.0} ms chunks{}: load {:.1}% of real time, worst chunk {:.2} ms, ready in {:.2} s",
        kind.name(),
        engine.processor(),
        1000.0 * chunk as f64 / rate as f64,
        if paced { ", paced" } else { "" },
        100.0 * busy / seconds,
        1000.0 * worst,
        loaded
    );
    // what the engine took out, as a live session's status reports it
    let level = |v: f64| 20.0 * v.max(1e-9).log10();
    let input = (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
    println!(
        "removed {:.1} dB (root mean square; the input is {:.1} dB)",
        level(removed.take_rms() as f64),
        level(input)
    );
    // with VOICE_ISOLATOR_PROFILE set: where the GPU's time went, per call
    for (name, count, time) in voice_isolator::backend::profile::report().iter().take(16) {
        println!(
            "  {:>8.1} us/call  {:>7} calls  {name}",
            1e6 * time.as_secs_f64() / *count as f64,
            count
        );
    }
    Ok(())
}
