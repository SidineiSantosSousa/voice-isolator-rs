//! The interpreter with its real pieces: speech in Portuguese goes in as a
//! live session gives it, speech in English comes out, and is understood
//! when listened to again.
//!
//! The pieces are 680 MB of other projects' models, fetched by the window
//! and never by a test, and the recording is anyone's own: the test runs
//! when both are given, and says so when it is skipped.
//!
//!     VOICE_ISOLATOR_INTERPRETER=<the pieces' folder>
//!     VOICE_ISOLATOR_INTERPRETER_WAV=<some sentences in Portuguese>

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use voice_isolator::audio;
use voice_isolator::interp::sherpa::{Recognizer, Sherpa, RATE};
use voice_isolator::interp::{pieces, Board, Interpreter, Stage};
use voice_isolator::resample::resample;

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

#[test]
fn portuguese_speech_comes_out_as_english_speech() {
    let given = (
        std::env::var_os("VOICE_ISOLATOR_INTERPRETER").map(PathBuf::from),
        std::env::var("VOICE_ISOLATOR_INTERPRETER_WAV").ok(),
    );
    let (Some(folder), Some(wav)) = given else {
        eprintln!(
            "skipped: VOICE_ISOLATOR_INTERPRETER and VOICE_ISOLATOR_INTERPRETER_WAV are not set"
        );
        return;
    };
    assert!(
        pieces::missing(&folder).is_empty(),
        "pieces are missing in {}",
        folder.display()
    );
    // the voice is learnt from this recording, not from an earlier run
    let own_voice = pieces::layout(&folder).own_voice;
    let kept = std::fs::read(&own_voice).ok();
    let _ = std::fs::remove_file(&own_voice);

    let rate = 48_000;
    let (speech, speech_rate) = audio::load_audio(&wav).unwrap();
    let speech = resample(&speech, speech_rate, rate);
    let board = Arc::new(Board::default());
    let mut interpreter = Interpreter::start(folder.clone(), rate, board.clone());

    // until its models are read the session's audio goes through
    let through = vec![0.5f32; 480];
    let began = Instant::now();
    while board.report().stage == Stage::Loading {
        assert_eq!(interpreter.exchange(through.clone()), through);
        assert!(
            began.elapsed() < Duration::from_secs(120),
            "the models took too long"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(
        board.report().stage,
        Stage::Ready,
        "{:?}",
        board.report().stage
    );

    // the recording at the pace of a session ten times as fast as real
    // time, then silence until nothing more is said
    let mut out: Vec<f32> = vec![];
    let mut said: Vec<String> = vec![];
    let mut heard: Vec<String> = vec![];
    let mut note = |board: &Board| {
        let report = board.report();
        if !report.said.is_empty() && said.last() != Some(&report.said) {
            said.push(report.said);
            heard.push(report.heard);
        }
    };
    for chunk in speech.chunks(480) {
        let back = interpreter.exchange(chunk.to_vec());
        assert_eq!(back.len(), chunk.len());
        out.extend(back);
        note(&board);
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut quiet = Instant::now();
    let began = Instant::now();
    while quiet.elapsed() < Duration::from_secs(3) {
        let back = interpreter.exchange(vec![0.0; 480]);
        if back.iter().any(|v| *v != 0.0) {
            quiet = Instant::now();
        }
        out.extend(back);
        note(&board);
        assert!(
            began.elapsed() < Duration::from_secs(180),
            "it never fell silent"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let report = board.report();
    drop(interpreter);
    assert_eq!(board.report().stage, Stage::Off);
    match kept {
        Some(bytes) => std::fs::write(&own_voice, bytes).unwrap(),
        None => {
            let _ = std::fs::remove_file(&own_voice);
        }
    }

    eprintln!("{} sentences, {} dropped", report.sentences, report.dropped);
    for (h, s) in heard.iter().zip(&said) {
        eprintln!("  {h}\n    -> {s}");
    }
    assert!(report.sentences >= 2, "{} sentences", report.sentences);
    assert_eq!(report.dropped, 0);
    assert!(report.voice > 1.0, "the own voice has {} s", report.voice);
    // what was said is another text than what was heard, in Latin letters
    for (h, s) in heard.iter().zip(&said) {
        assert_ne!(h, s);
        assert!(s.is_ascii(), "{s}");
    }

    // what came out is speech, about as long as what went in...
    let spoken = out.iter().filter(|v| v.abs() > 0.01).count() as f64 / rate as f64;
    let seconds = speech.len() as f64 / rate as f64;
    assert!(
        spoken > seconds * 0.15 && spoken < seconds * 2.0,
        "{spoken:.1} s for {seconds:.1} s"
    );
    // ...and it says what the translator wrote: most of its words are heard
    // when the recognizer listens to it
    let library = Sherpa::load(&pieces::layout(&folder).lib).unwrap();
    let recognizer = Recognizer::parakeet(&library, &pieces::layout(&folder).asr, 4).unwrap();
    let again = recognizer
        .transcribe(&resample(&out, rate, RATE as usize), RATE)
        .unwrap();
    eprintln!("heard again: {again}");
    let again = words(&again);
    let wanted: Vec<String> = said.iter().flat_map(|s| words(s)).collect();
    let found = wanted.iter().filter(|w| again.contains(w)).count();
    assert!(
        found * 10 >= wanted.len() * 7,
        "{found} of {} words understood",
        wanted.len()
    );
}
