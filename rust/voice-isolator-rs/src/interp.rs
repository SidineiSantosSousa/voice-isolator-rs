//! The interpreter: what is said into the microphone, spoken again in
//! another language, a sentence at a time.
//!
//! A voice detector cuts the microphone into stretches of speech; a speech
//! recognizer writes each one down; a translator turns the text into
//! English, and a second one, for Japanese, turns the English into it; a
//! voice speaks it: in English with the voice of the person, taken from a
//! few seconds of their own speech, in Japanese with one of the voices the
//! model comes with. Each is a model run on the CPU
//! by ONNX Runtime, through sherpa-onnx (`sherpa`) or directly
//! (`translate`); none is part of the program (`pieces`), and all are
//! loaded when the interpreter is turned on.
//!
//! It stands at the end of a live session: it takes what the session would
//! send (the isolated voice, or the microphone as it came when the session
//! is bypassed) and gives back, sample for sample, the translation being
//! spoken, or silence between two sentences. A sentence is heard about a
//! second after it ends: the silence that ends it, then the three models.

pub mod pieces;
pub mod sherpa;
mod sherpa_sys;
pub mod translate;
pub mod unigram;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, Result};

use crate::resample::{resample, StreamResampler};
use sherpa::{Recognizer, Sherpa, Vad, Voice, RATE};
use translate::Translator;

/// The silence, in seconds, that ends a sentence. Shorter cuts a sentence
/// at a breath; longer makes every translation later by as much.
const SILENCE: f32 = 0.45;
/// A stretch of speech is cut after this long even without a silence.
const LONGEST: f32 = 12.0;
/// The seconds of the person's speech that make their voice.
const VOICE_SECONDS: usize = 8;
/// The seconds of translated speech that may wait to be played: beyond it
/// the person is speaking faster than they are being interpreted, and a
/// sentence is dropped rather than heard half a minute late.
const BACKLOG_SECONDS: usize = 20;
/// The pause after a sentence, in seconds.
const PAUSE: f64 = 0.25;

/// The voices the voice of a language without the person's own comes
/// with (Supertonic 3): five of women, then five of men, by their pitch
/// (199 to 269 Hz, and 93 to 156 Hz, on one sentence).
pub const SPEAKERS: usize = 10;
/// The one taken when none is chosen: the one of the library's example.
pub const DEFAULT_SPEAKER: usize = 6;

/// The language the interpreter speaks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Language {
    /// With the person's own voice.
    #[default]
    English,
    /// Through English, with a preset voice.
    Japanese,
}

impl Language {
    pub const ALL: [Language; 2] = [Language::English, Language::Japanese];

    /// As settings and the command line name it.
    pub fn code(self) -> &'static str {
        match self {
            Language::English => "en",
            Language::Japanese => "ja",
        }
    }

    pub fn parse(code: &str) -> Option<Language> {
        Language::ALL.into_iter().find(|l| l.code() == code)
    }
}

/// Where the interpreter is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Off,
    /// Its models are being read (a few seconds).
    Loading,
    Ready,
    Failed(String),
}

/// What the window shows of it.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub stage: Stage,
    /// The last sentence heard, and what was said for it.
    pub heard: String,
    pub said: String,
    /// The sentences interpreted since it was turned on.
    pub sentences: usize,
    /// Sentences dropped because too much speech was waiting.
    pub dropped: usize,
    /// The seconds of translated speech waiting to be played.
    pub waiting: f32,
    /// The seconds of the person's speech their voice is made of so far.
    pub voice: f32,
}

/// The switch of the interpreter and what it reports: shared by the window
/// (which turns it on and reads it) and the session (which runs it).
#[derive(Debug, Default)]
pub struct Board {
    on: AtomicBool,
    /// The language spoken, as its place in `Language::ALL`.
    to: AtomicU8,
    /// The preset voice, for a language spoken with one.
    speaker: AtomicUsize,
    report: Mutex<Report>,
}

impl Board {
    /// The language to speak: a running interpreter is made again for it.
    pub fn set_to(&self, to: Language) {
        let at = Language::ALL.iter().position(|l| *l == to).unwrap_or(0);
        self.to.store(at as u8, Ordering::Relaxed);
    }

    pub fn to(&self) -> Language {
        let at = self.to.load(Ordering::Relaxed) as usize;
        Language::ALL.get(at).copied().unwrap_or_default()
    }

    /// The preset voice the next sentence is said with.
    pub fn set_speaker(&self, speaker: usize) {
        self.speaker.store(speaker, Ordering::Relaxed);
    }

    pub fn speaker(&self) -> usize {
        self.speaker.load(Ordering::Relaxed)
    }

    pub fn set_on(&self, on: bool) {
        self.on.store(on, Ordering::Relaxed);
    }

    pub fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    pub fn report(&self) -> Report {
        self.report
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn ready(&self) -> bool {
        self.report.lock().unwrap_or_else(|e| e.into_inner()).stage == Stage::Ready
    }

    fn change(&self, change: impl FnOnce(&mut Report)) {
        change(&mut self.report.lock().unwrap_or_else(|e| e.into_inner()));
    }
}

/// The interpreter of one live session.
pub struct Interpreter {
    /// What the session would send, to the thread that interprets it.
    heard: Option<Sender<Vec<f32>>>,
    /// The translation spoken, at the session's rate, waiting to be sent.
    speech: Arc<Mutex<VecDeque<f32>>>,
    board: Arc<Board>,
    rate: usize,
    to: Language,
}

impl Interpreter {
    /// Starts it for a session at `rate`, to speak the language the board
    /// names now: its models are read by its own thread, and until they are
    /// the session sends what it would without it.
    pub fn start(folder: PathBuf, rate: usize, board: Arc<Board>) -> Interpreter {
        let to = board.to();
        let (tx, rx) = mpsc::channel();
        let speech = Arc::new(Mutex::new(VecDeque::new()));
        board.change(|r| {
            *r = Report {
                stage: Stage::Loading,
                ..Report::default()
            }
        });
        let (for_thread, queue) = (board.clone(), speech.clone());
        let spawned = std::thread::Builder::new()
            .name("interpreter".into())
            .spawn(move || {
                if let Err(e) = work(&folder, to, rate, rx, &queue, &for_thread) {
                    for_thread.change(|r| r.stage = Stage::Failed(format!("{e:#}")));
                }
            });
        if let Err(e) = spawned {
            board.change(|r| r.stage = Stage::Failed(e.to_string()));
        }
        Interpreter {
            heard: Some(tx),
            speech,
            board,
            rate,
            to,
        }
    }

    /// The language it was started for.
    pub fn to(&self) -> Language {
        self.to
    }

    /// Takes what the session would send and gives what it sends instead:
    /// as many samples of the translation being spoken, or of silence. Until
    /// the models are read, and if they could not be, the samples go back
    /// as they came.
    pub fn exchange(&mut self, voice: Vec<f32>) -> Vec<f32> {
        if !self.board.ready() {
            return voice;
        }
        let n = voice.len();
        if let Some(heard) = &self.heard {
            let _ = heard.send(voice);
        }
        let mut speech = self.speech.lock().unwrap_or_else(|e| e.into_inner());
        let take = n.min(speech.len());
        let mut out: Vec<f32> = speech.drain(..take).collect();
        out.resize(n, 0.0);
        let waiting = speech.len() as f32 / self.rate as f32;
        drop(speech);
        self.board.change(|r| r.waiting = waiting);
        out
    }
}

impl Drop for Interpreter {
    fn drop(&mut self) {
        // the thread ends when it next looks for audio; it is not waited
        // for, a sentence being spoken may take a second
        self.heard = None;
        self.board.change(|r| r.stage = Stage::Off);
    }
}

/// ONNX Runtime for the translator: one for the life of the program.
fn onnxruntime(file: &Path) -> Result<ort::environment::Environment> {
    static ENVIRONMENT: OnceLock<std::result::Result<ort::environment::Environment, String>> =
        OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| translate::onnxruntime(file).map_err(|e| format!("{e:#}")))
        .clone()
        .map_err(|e| anyhow!(e))
}

/// The threads each model may use: they run one after another, and the
/// session's own model needs the rest.
fn threads() -> usize {
    (num_cpus::get() / 2).clamp(1, 4)
}

/// The person's own voice: the first seconds of their speech, kept for the
/// sessions to come.
struct OwnVoice {
    samples: Vec<f32>,
    /// Enough was heard: it no longer changes.
    whole: bool,
    file: PathBuf,
}

impl OwnVoice {
    fn open(file: &Path) -> OwnVoice {
        let kept = crate::audio::load_audio(&file.to_string_lossy())
            .ok()
            .filter(|(samples, rate)| *rate == RATE as usize && !samples.is_empty())
            .map(|(samples, _)| samples);
        OwnVoice {
            whole: kept.is_some(),
            samples: kept.unwrap_or_default(),
            file: file.to_path_buf(),
        }
    }

    /// Hears a stretch of the person's speech.
    fn learn(&mut self, speech: &[f32]) {
        if self.whole {
            return;
        }
        let room = (VOICE_SECONDS * RATE as usize).saturating_sub(self.samples.len());
        self.samples.extend(&speech[..speech.len().min(room)]);
        if self.samples.len() >= VOICE_SECONDS * RATE as usize {
            self.whole = true;
            let _ = crate::audio::write_wav(
                &self.file.to_string_lossy(),
                &self.samples,
                RATE as usize,
                crate::audio::Subtype::Pcm16,
            );
        }
    }

    fn seconds(&self) -> f32 {
        self.samples.len() as f32 / RATE as f32
    }
}

/// Forgets the voice kept for the interpreter: the next session learns it
/// again.
pub fn forget_own_voice(folder: &Path) -> bool {
    std::fs::remove_file(pieces::layout(folder).own_voice).is_ok()
}

/// Whether a text has something to say (the recognizer writes nothing, or
/// a full stop, for a cough).
fn says_something(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

fn work(
    folder: &Path,
    to: Language,
    rate: usize,
    heard: Receiver<Vec<f32>>,
    speech: &Mutex<VecDeque<f32>>,
    board: &Board,
) -> Result<()> {
    let lacking = pieces::missing(folder, to);
    if let Some(piece) = lacking.first() {
        return Err(anyhow!("the {} is not in {}", piece.name, folder.display()));
    }
    let layout = pieces::layout(folder);
    let threads = threads();
    let library = Sherpa::load(&layout.lib)?;
    let mut detector = Vad::new(&library, &layout.vad, SILENCE, LONGEST)?;
    let recognizer = Recognizer::parakeet(&library, &layout.asr, threads)?;
    let environment = onnxruntime(&layout.lib.join(sherpa::onnxruntime_file()))?;
    let mut translator = Translator::load(&environment, &layout.mt, threads)?;
    // Japanese is reached through English: a second translator, and a
    // voice of the model's own
    let mut second = match to {
        Language::English => None,
        Language::Japanese => Some(Translator::load(&environment, &layout.mt_ja, threads)?),
    };
    let voice = match to {
        Language::English => Voice::pocket(&library, &layout.tts, threads)?,
        Language::Japanese => Voice::supertonic(&library, &layout.tts_ja, threads, to.code())?,
    };
    let mut own = OwnVoice::open(&layout.own_voice);
    let mut to_detector = StreamResampler::new(rate, RATE as usize);
    board.change(|r| {
        r.stage = Stage::Ready;
        r.voice = own.seconds();
    });

    // until the session drops its end
    while let Ok(chunk) = heard.recv() {
        detector.accept(&to_detector.push(&chunk));
        while let Some(stretch) = detector.pop() {
            own.learn(&stretch.samples);
            let text = recognizer.transcribe(&stretch.samples, RATE)?;
            if !says_something(&text) {
                continue;
            }
            let mut said = translator.translate(&text)?;
            if let Some(second) = &mut second {
                said = second.translate(&said)?;
            }
            if !says_something(&said) {
                continue;
            }
            let waiting = speech.lock().unwrap_or_else(|e| e.into_inner()).len();
            if waiting > BACKLOG_SECONDS * rate {
                board.change(|r| {
                    r.dropped += 1;
                    r.heard = text;
                    r.said = String::new();
                });
                continue;
            }
            // with their voice so far (the stretch itself, at the very
            // first), or with the preset voice chosen now
            let spoken = voice.speak(&said, &own.samples, RATE, board.speaker(), &mut |_| true)?;
            let mut at_rate = resample(&spoken, voice.rate() as usize, rate);
            at_rate.extend(std::iter::repeat_n(0.0, (PAUSE * rate as f64) as usize));
            speech
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(at_rate);
            board.change(|r| {
                r.sentences += 1;
                r.heard = text;
                r.said = said;
                r.voice = own.seconds();
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_language_is_named_by_its_code_and_kept_by_the_board() {
        for language in Language::ALL {
            assert_eq!(Language::parse(language.code()), Some(language));
        }
        assert_eq!(Language::parse("xx"), None);
        let board = Board::default();
        assert_eq!((board.to(), board.speaker()), (Language::English, 0));
        board.set_to(Language::Japanese);
        board.set_speaker(7);
        assert_eq!((board.to(), board.speaker()), (Language::Japanese, 7));
        const { assert!(DEFAULT_SPEAKER < SPEAKERS) };
        assert!(says_something("おはようございます。"));
    }

    #[test]
    fn a_cough_is_not_a_sentence() {
        assert!(says_something("Bom dia."));
        assert!(says_something("10"));
        assert!(!says_something(""));
        assert!(!says_something(" . "));
        assert!(!says_something("..."));
    }

    #[test]
    fn until_ready_the_session_sends_what_it_would() {
        // a folder without the pieces: the thread fails, the voice goes on
        let dir = std::env::temp_dir().join(format!("vi-interp-none-{}", std::process::id()));
        let board = Arc::new(Board::default());
        let mut interpreter = Interpreter::start(dir.clone(), 48_000, board.clone());
        let voice = vec![0.25f32; 480];
        assert_eq!(interpreter.exchange(voice.clone()), voice);
        // it says why
        for _ in 0..200 {
            if matches!(board.report().stage, Stage::Failed(_)) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let Stage::Failed(why) = board.report().stage else {
            panic!("the interpreter did not fail without its pieces");
        };
        assert!(why.contains("sherpa-onnx"), "{why}");
        assert_eq!(interpreter.exchange(voice.clone()), voice);
        drop(interpreter);
        assert_eq!(board.report().stage, Stage::Off);
    }

    #[test]
    fn the_own_voice_is_the_first_seconds_heard_and_is_kept() {
        let dir = std::env::temp_dir().join(format!("vi-interp-voice-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("own-voice.wav");
        let _ = std::fs::remove_file(&file);
        let mut own = OwnVoice::open(&file);
        assert!(!own.whole && own.samples.is_empty());
        own.learn(&vec![0.1; 3 * RATE as usize]);
        assert_eq!(
            (own.seconds(), own.whole, file.is_file()),
            (3.0, false, false)
        );
        own.learn(&vec![0.2; 9 * RATE as usize]);
        // filled to its length, kept, and no longer changed
        assert_eq!(
            (own.seconds(), own.whole, file.is_file()),
            (8.0, true, true)
        );
        own.learn(&vec![0.3; RATE as usize]);
        assert_eq!(own.seconds(), 8.0);
        let again = OwnVoice::open(&file);
        assert!(again.whole);
        assert_eq!(again.samples.len(), 8 * RATE as usize);
        assert!(forget_own_voice(&dir));
        assert!(!OwnVoice::open(&file).whole);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
