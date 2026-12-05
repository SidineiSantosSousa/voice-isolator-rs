//! Tries each part of the interpreter on a recording: the stretches of
//! speech the detector cuts, what the recognizer writes for each, its
//! translation, and the voice speaking it; with the time each takes.
//!
//! cargo run --release --example interp_probe -- <pieces dir> <in.wav> <out.wav> [threads] [ja [voice]]
//!
//! With `ja` the English is turned into Japanese and spoken by one of the
//! preset voices; with `ja voices` a sentence is spoken by each of them, and
//! the pitch of each is printed.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use voice_isolator::audio;
use voice_isolator::interp::sherpa::{self, Recognizer, Sherpa, Vad, Voice, RATE};
use voice_isolator::interp::translate::{self, Translator};
use voice_isolator::resample::resample;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let root = Path::new(&args[1]);
    let threads: usize = args.get(4).and_then(|t| t.parse().ok()).unwrap_or(4);
    let lib = root.join("lib");
    let t = Instant::now();
    let sherpa = Sherpa::load(&lib)?;
    println!(
        "sherpa-onnx {} ({:.2} s)",
        sherpa.version(),
        t.elapsed().as_secs_f64()
    );

    let (x, sr) = audio::load_audio(&args[2])?;
    let x = resample(&x, sr, RATE as usize);
    println!("{:.1} s of audio", x.len() as f64 / RATE as f64);

    let t = Instant::now();
    let mut vad = Vad::new(&sherpa, &root.join("vad/silero_vad.onnx"), 0.45, 12.0)?;
    let recognizer = Recognizer::parakeet(&sherpa, &root.join("asr"), threads)?;
    println!(
        "detector and recognizer loaded ({:.2} s)",
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let env = translate::onnxruntime(&lib.join(sherpa::onnxruntime_file()))?;
    let mut translator = Translator::load(&env, &root.join("mt"), threads)?;
    println!("translator loaded ({:.2} s)", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let japanese = args.get(5).is_some_and(|l| l == "ja");
    let preset: usize = args.get(6).and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut second = match japanese {
        true => Some(Translator::load(&env, &root.join("mt-en-ja"), threads)?),
        false => None,
    };
    let voice = match japanese {
        true => Voice::supertonic(&sherpa, &root.join("tts-ja"), threads, "ja")?,
        false => Voice::pocket(&sherpa, &root.join("tts"), threads)?,
    };
    if args.get(6).is_some_and(|v| v == "voices") {
        let text = "おはようございます。今日は新しい翻訳システムを紹介します。";
        for number in 0..voice.voices() {
            let t = Instant::now();
            let spoken = voice.speak(text, &[], RATE, number, &mut |_| true)?;
            println!(
                "voice {number}: {:.0} Hz, {:.1} s of audio in {:.2} s",
                pitch(&spoken, voice.rate() as usize),
                spoken.len() as f64 / voice.rate() as f64,
                t.elapsed().as_secs_f64()
            );
            let name = format!("{}-{number}.wav", args[3].trim_end_matches(".wav"));
            audio::write_wav(&name, &spoken, voice.rate() as usize, audio::Subtype::Pcm16)?;
        }
        return Ok(());
    }
    println!(
        "voice loaded, {} Hz ({:.2} s)",
        voice.rate(),
        t.elapsed().as_secs_f64()
    );

    let reference = &x[..x.len().min(10 * RATE as usize)];
    let mut out: Vec<f32> = vec![];
    let mut segments = vec![];
    for window in x.chunks(512) {
        vad.accept(window);
        while let Some(s) = vad.pop() {
            segments.push(s);
        }
    }
    vad.flush();
    while let Some(s) = vad.pop() {
        segments.push(s);
    }
    for s in segments {
        let seconds = s.samples.len() as f64 / RATE as f64;
        let t = Instant::now();
        let text = recognizer.transcribe(&s.samples, RATE)?;
        let heard = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut translated = translator.translate(&text)?;
        if let Some(second) = &mut second {
            println!("  through: {translated}");
            translated = second.translate(&translated)?;
        }
        let turned = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut first = None;
        let spoken = voice.speak(&translated, reference, RATE, preset, &mut |part| {
            if first.is_none() && !part.is_empty() {
                first = Some(t.elapsed().as_secs_f64());
            }
            true
        })?;
        let said = t.elapsed().as_secs_f64();
        println!(
            "at {:.1} s, {seconds:.1} s of speech\n  heard   ({heard:.2} s): {text}\n  turned  ({turned:.2} s): {translated}\n  spoken  ({said:.2} s, first sound after {:.2} s): {:.1} s of audio",
            s.start as f64 / RATE as f64,
            first.unwrap_or(said),
            spoken.len() as f64 / voice.rate() as f64
        );
        out.extend(&spoken);
        out.extend(std::iter::repeat_n(0.0, voice.rate() as usize / 3));
    }
    audio::write_wav(&args[3], &out, voice.rate() as usize, audio::Subtype::Pcm16)?;
    Ok(())
}

/// The pitch of a voice, in Hz: the median, over its frames of 40 ms, of
/// the lag between 60 and 400 Hz where a frame is most like itself.
fn pitch(x: &[f32], rate: usize) -> f64 {
    let frame = rate / 25;
    let (shortest, longest) = (rate / 400, rate / 60);
    let mut found = vec![];
    for piece in x.chunks(frame) {
        if piece.len() < frame {
            break;
        }
        let energy: f32 = piece.iter().map(|v| v * v).sum();
        if energy / (frame as f32) < 1e-4 {
            continue;
        }
        let mut best = (0.0f32, 0usize);
        for lag in shortest..longest.min(frame / 2) {
            let (mut same, mut a, mut b) = (0.0f32, 0.0f32, 0.0f32);
            for i in 0..frame - lag {
                same += piece[i] * piece[i + lag];
                a += piece[i] * piece[i];
                b += piece[i + lag] * piece[i + lag];
            }
            let like = same / (a * b).sqrt().max(1e-9);
            if like > best.0 {
                best = (like, lag);
            }
        }
        if best.0 > 0.6 {
            found.push(rate as f64 / best.1 as f64);
        }
    }
    found.sort_by(f64::total_cmp);
    found.get(found.len() / 2).copied().unwrap_or(0.0)
}
