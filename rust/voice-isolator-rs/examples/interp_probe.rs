//! Tries each part of the interpreter on a recording: the stretches of
//! speech the detector cuts, what the recognizer writes for each, its
//! translation, and the voice speaking it; with the time each takes.
//!
//! cargo run --release --example interp_probe -- <pieces dir> <in.wav> <out.wav> [threads]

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
    let voice = Voice::pocket(&sherpa, &root.join("tts"), threads)?;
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
        let translated = translator.translate(&text)?;
        let turned = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut first = None;
        let spoken = voice.speak(&translated, reference, RATE, &mut |part| {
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
