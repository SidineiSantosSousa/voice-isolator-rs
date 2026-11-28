//! Records an input device for a few seconds and reports what arrived: the
//! check that the live mode's voice really reaches the recording side of a
//! virtual cable.
//!
//! cargo run --release --example record_level -- "<part of the device name>" <seconds> [out.wav]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let wanted = args[1].to_lowercase();
    let seconds: f64 = args[2].parse()?;
    let host = cpal::default_host();
    let device = host
        .input_devices()?
        .find(|d| d.name().is_ok_and(|n| n.to_lowercase().contains(&wanted)))
        .ok_or_else(|| anyhow::anyhow!("no input device matches {wanted:?}"))?;
    let config = device.default_input_config()?;
    let (rate, channels) = (config.sample_rate().0 as usize, config.channels() as usize);
    let samples: Arc<Mutex<Vec<f32>>> = Arc::default();
    let sink = samples.clone();
    let on_error = |e| eprintln!("stream error: {e}");
    let stream =
        match config.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(
                &config.config(),
                move |d: &[f32], _: &cpal::InputCallbackInfo| {
                    sink.lock().unwrap().extend(
                        d.chunks(channels)
                            .map(|f| f.iter().sum::<f32>() / channels as f32),
                    )
                },
                on_error,
                None,
            )?,
            cpal::SampleFormat::I16 => device.build_input_stream(
                &config.config(),
                move |d: &[i16], _: &cpal::InputCallbackInfo| {
                    sink.lock().unwrap().extend(d.chunks(channels).map(|f| {
                        f.iter().map(|&v| v as f32 / 32768.0).sum::<f32>() / channels as f32
                    }))
                },
                on_error,
                None,
            )?,
            other => anyhow::bail!("sample format {other:?} is not supported"),
        };
    stream.play()?;
    std::thread::sleep(Duration::from_secs_f64(seconds));
    drop(stream);
    let x = samples.lock().unwrap().clone();
    let rms = (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt();
    let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let nonzero = x.iter().filter(|v| **v != 0.0).count();
    // how the signal is spread over time: the share of 100 ms windows with any signal
    let window = rate / 10;
    let windows: Vec<bool> = x
        .chunks(window.max(1))
        .map(|w| w.iter().any(|v| *v != 0.0))
        .collect();
    let live = windows.iter().filter(|w| **w).count();
    println!(
        "{}: {:.2} s at {rate} Hz, {channels} ch: rms {rms:.5}, peak {peak:.5}, {:.1}% of samples non-zero, {live}/{} windows of 100 ms carry signal",
        device.name()?,
        x.len() as f64 / rate as f64,
        100.0 * nonzero as f64 / x.len().max(1) as f64,
        windows.len()
    );
    if let Some(path) = args.get(3) {
        voice_isolator::audio::write_wav(path, &x, rate, voice_isolator::audio::Subtype::Float)?;
        println!("saved {path}");
    }
    Ok(())
}
