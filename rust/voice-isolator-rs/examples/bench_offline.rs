//! Times the offline render of a clip: the model is loaded once, the clip is
//! rendered several times, and the median is reported (the first render,
//! which pays for allocations and kernel start-up, is shown apart).
//!
//! cargo run --release --example bench_offline -- <wav> <device> [renders]

use std::time::Instant;

use voice_isolator::audio;
use voice_isolator::isolator::{Options, VoiceIsolator};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let renders: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(6);
    let vi = VoiceIsolator::load(
        "inworld/voice-isolator",
        Options {
            device: Some(args[2].clone()),
            ..Options::default()
        },
    )?;
    let (x, sr) = audio::load_audio(&args[1])?;
    let seconds = x.len() as f64 / sr as f64;
    let mut times = vec![];
    let mut checksum = 0f64;
    for _ in 0..renders + 1 {
        let t = Instant::now();
        let y = vi.isolate(&x, sr, None, None, None)?;
        vi.model.device.synchronize();
        times.push(t.elapsed().as_secs_f64());
        checksum = y.iter().map(|v| (*v as f64).abs()).sum::<f64>() / y.len() as f64;
    }
    let first = times.remove(0);
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times[times.len() / 2];
    println!(
        "{}: {seconds:.2} s clip: median {:.1} ms over {renders} renders ({:.1}x real time), first {:.1} ms, least {:.1} ms; mean |y| {checksum:.6}",
        vi.model.device.describe(),
        1000.0 * median,
        seconds / median,
        1000.0 * first,
        1000.0 * times[0]
    );
    println!(
        "{{\"device\":\"{}\",\"clip_s\":{seconds:.2},\"median_ms\":{:.2},\"first_ms\":{:.2},\"least_ms\":{:.2},\"levers\":\"{}\"}}",
        vi.model.device.describe(),
        1000.0 * median,
        1000.0 * first,
        1000.0 * times[0],
        voice_isolator::backend::levers::get().describe()
    );
    Ok(())
}
