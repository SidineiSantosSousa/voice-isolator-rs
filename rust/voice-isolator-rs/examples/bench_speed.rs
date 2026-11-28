//! The Rust side of `rust/benchmark`: renders a file and times it the way
//! the original's `bench/scripts/speedtest.py` does (a first, cold pass, then
//! warm passes and their median), and writes the render as float32 WAV so it
//! can be compared sample by sample with the original's
//! (`rust/benchmark/orig_render.py` is the same program for the Python
//! package).
//!
//! cargo run --release --example bench_speed -- <offline|streaming> <device> <in.wav> <out.wav> [repeat] [push ms]
//!
//! Offline, the whole file goes through `isolate`; streaming, it is pushed
//! through a stream in pieces of `push ms` (default 500) and flushed; with a
//! push of 0 the whole file goes through `isolate` in streaming mode instead.

use std::time::Instant;

use anyhow::{anyhow, Result};
use voice_isolator::audio::{self, Subtype};
use voice_isolator::isolator::{Mode, Options, VoiceIsolator};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        return Err(anyhow!(
            "usage: bench_speed <offline|streaming> <device> <in.wav> <out.wav> [repeat] [push ms]"
        ));
    }
    let mode = Mode::parse(&args[1])?;
    let repeat: usize = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(1);
    let push_ms: f64 = args.get(6).map(|s| s.parse()).transpose()?.unwrap_or(500.0);
    let (x, rate) = audio::load_audio(&args[3])?;

    let started = Instant::now();
    let vi = VoiceIsolator::load(
        "inworld/voice-isolator",
        Options {
            device: Some(args[2].clone()),
            mode,
            ..Options::default()
        },
    )?;
    let loaded = started.elapsed().as_secs_f64();

    let render = || -> Result<Vec<f32>> {
        // a push of 0 ms: the whole file through `isolate` in the stream's mode,
        // which is what the original's speedtest.py times
        if mode == Mode::Offline || push_ms == 0.0 {
            return vi.isolate(&x, rate, Some(rate), None, None);
        }
        let mut stream = vi.stream(None, None, None, None, None)?;
        let step = ((rate as f64 * push_ms / 1000.0) as usize).max(1);
        let mut y = vec![];
        for piece in x.chunks(step) {
            y.extend(stream.push_mono(piece)?);
        }
        y.extend(stream.flush_mono()?);
        Ok(y)
    };

    let mut times = vec![];
    let mut y = vec![];
    for _ in 0..repeat + 1 {
        let begun = Instant::now();
        y = render()?;
        vi.model.device.synchronize();
        times.push(begun.elapsed().as_secs_f64());
    }
    audio::save_audio(&args[4], &y, rate, Subtype::Float)?;
    let first = times[0];
    let mut warm: Vec<f64> = if times.len() > 1 {
        times[1..].to_vec()
    } else {
        times.clone()
    };
    warm.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{{\"system\": \"Rust port, {}\", \"mode\": \"{}\", \"clip_s\": {:.2}, \"load_s\": {:.2}, \"first_s\": {:.3}, \"warm_p50_s\": {:.3}, \"passes\": {}, \"samples_out\": {}}}",
        vi.model.device.describe(),
        mode.name(),
        x.len() as f64 / rate as f64,
        loaded,
        first,
        warm[warm.len() / 2],
        times.len(),
        y.len()
    );
    // with VOICE_ISOLATOR_PROFILE set: where the time went, per operation
    let report = voice_isolator::backend::profile::report();
    let all: f64 = report.iter().map(|r| r.2.as_secs_f64()).sum();
    if !report.is_empty() {
        println!("profiled operations: {:.2} s over all passes", all);
    }
    for (name, count, time) in report.iter().take(24) {
        println!(
            "  {:>5.1}%  {:>8.2} s  {:>8} calls  {:>9.1} us/call  {name}",
            100.0 * time.as_secs_f64() / all,
            time.as_secs_f64(),
            count,
            1e6 * time.as_secs_f64() / *count as f64
        );
    }
    Ok(())
}
