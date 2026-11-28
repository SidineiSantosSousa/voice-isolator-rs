//! Measures the streaming load for a given push size: how much of real time
//! the processor needs when audio arrives in pieces of `push` samples.
//!
//! cargo run --release --example bench_stream -- <wav> <device> <push samples> [lookahead] [block frames]

use std::time::Instant;

use voice_isolator::audio;
use voice_isolator::isolator::{Mode, Options, VoiceIsolator};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (wav, device) = (&args[1], &args[2]);
    let push: usize = args[3].parse()?;
    let lookahead: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let block: usize = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(4);
    // "paced": feed the audio at the speed a microphone would, idle in between
    // "paced-spin": the same, but this thread spins instead of sleeping;
    // "paced-warm": it also runs a tiny kernel every `warm_us` (argument 7,
    // default 1000) so the GPU never goes idle
    let pace = args.get(6).cloned().unwrap_or_default();
    let paced = pace.starts_with("paced");
    let warm_us: u64 = args.get(7).map(|s| s.parse()).transpose()?.unwrap_or(1000);
    let vi = VoiceIsolator::load(
        "inworld/voice-isolator",
        Options {
            device: Some(device.clone()),
            mode: Mode::Streaming,
            lookahead_frames: lookahead,
            block_frames: block,
            ..Options::default()
        },
    )?;
    let (x, sr) = audio::load_audio(wav)?;
    assert_eq!(sr, vi.sample_rate(), "the benchmark wants a 48 kHz file");
    vi.warm_up()?;
    voice_isolator::backend::profile::reset();
    let mut scratch = vi.model.device.upload(&vec![0.5f32; 4096]);
    let mut session = vi.stream(None, None, None, None, None)?;
    let mut worst = 0f64;
    let mut times = vec![];
    let mut spikes = vec![];
    let start = Instant::now();
    let mut fed = 0usize;
    let mut busy = 0f64;
    for piece in x.chunks(push) {
        if paced {
            let due = fed as f64 / sr as f64;
            let now = start.elapsed().as_secs_f64();
            if due > now && pace == "paced" {
                std::thread::sleep(std::time::Duration::from_secs_f64(due - now));
            } else if due > now {
                let mut last = Instant::now();
                while start.elapsed().as_secs_f64() < due {
                    if pace == "paced-warm" && last.elapsed().as_micros() as u64 >= warm_us {
                        vi.model.device.gelu(&mut scratch, 0, 4096);
                        vi.model.device.synchronize();
                        last = Instant::now();
                    }
                    std::hint::spin_loop();
                }
            }
        }
        fed += piece.len();
        let t = Instant::now();
        session.push_mono(piece)?;
        vi.model.device.synchronize();
        let dt = t.elapsed().as_secs_f64();
        worst = worst.max(dt);
        busy += dt;
        if dt > 0.025 {
            spikes.push(format!(
                "push {} (t={:.2}s): {:.0} ms",
                times.len(),
                times.len() as f64 * push as f64 / sr as f64,
                1000.0 * dt
            ));
        }
        times.push(dt);
    }
    session.flush_mono()?;
    println!("spikes over 25 ms: {}", spikes.join("; "));
    let total = if paced {
        busy
    } else {
        start.elapsed().as_secs_f64()
    };
    let audio_s = x.len() as f64 / sr as f64;
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| 1000.0 * times[((times.len() - 1) as f64 * p) as usize];
    println!(
        "{}: push {push} samples ({:.1} ms), block {block}, look-ahead {lookahead}: load {:.0}% of real time; per push median {:.1} ms, p95 {:.1} ms, worst {:.1} ms",
        vi.model.device.describe(),
        1000.0 * push as f64 / sr as f64,
        100.0 * total / audio_s,
        pct(0.5),
        pct(0.95),
        1000.0 * worst
    );
    // one line for the ledger
    println!(
        "{{\"device\":\"{}\",\"push\":{push},\"block\":{block},\"lookahead\":{lookahead},\"paced\":{paced},\"load\":{:.4},\"median_ms\":{:.3},\"p95_ms\":{:.3},\"worst_ms\":{:.3}}}",
        vi.model.device.describe(),
        total / audio_s,
        pct(0.5),
        pct(0.95),
        1000.0 * worst
    );
    let profile = voice_isolator::backend::profile::report();
    if !profile.is_empty() {
        let pushes = times.len() as f64;
        let all: f64 = profile.iter().map(|r| r.2.as_secs_f64()).sum();
        let calls: u64 = profile.iter().map(|r| r.1).sum();
        println!(
            "profile: {:.2} ms and {:.0} calls per push",
            1000.0 * all / pushes,
            calls as f64 / pushes
        );
        for (name, count, time) in profile.iter().take(28) {
            println!(
                "  {:>5.1}%  {:>7.1} us/push  {:>6.1} calls/push  {:>6.1} us/call  {name}",
                100.0 * time.as_secs_f64() / all,
                1e6 * time.as_secs_f64() / pushes,
                *count as f64 / pushes,
                1e6 * time.as_secs_f64() / *count as f64
            );
        }
    }
    Ok(())
}
