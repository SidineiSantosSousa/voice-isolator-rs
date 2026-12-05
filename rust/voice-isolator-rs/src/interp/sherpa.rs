//! sherpa-onnx (Apache-2.0), through its C API: the voice detector, the
//! speech recognizer and the voice that speaks, each a model run by the
//! ONNX Runtime the library brings. The library is a DLL beside its
//! `onnxruntime.dll`, loaded when the interpreter is first turned on:
//! nothing of it is linked into the program, which starts and isolates
//! without it.
//!
//! Its structures are generated from its header (`sherpa_sys.rs`): the
//! version here is the header's.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use libloading::Library;

use super::sherpa_sys as sys;

/// The version `sherpa_sys.rs` was generated from. Another one may have
/// moved the fields of a configuration: it is refused.
pub const VERSION: &str = "2.0.3";

#[cfg(windows)]
const LIBRARIES: [&str; 2] = ["onnxruntime.dll", "sherpa-onnx-c-api.dll"];
#[cfg(target_os = "macos")]
const LIBRARIES: [&str; 2] = ["libonnxruntime.dylib", "libsherpa-onnx-c-api.dylib"];
#[cfg(all(unix, not(target_os = "macos")))]
const LIBRARIES: [&str; 2] = ["libonnxruntime.so", "libsherpa-onnx-c-api.so"];

/// The file of the ONNX Runtime the library brings, which the translator
/// uses too.
pub fn onnxruntime_file() -> &'static str {
    LIBRARIES[0]
}

type P = *const c_void;
type Progress = unsafe extern "C" fn(*const f32, i32, f32, *mut c_void) -> i32;

struct Fns {
    version: unsafe extern "C" fn() -> *const c_char,
    vad_new: unsafe extern "C" fn(*const sys::VadModelConfig, f32) -> P,
    vad_free: unsafe extern "C" fn(P),
    vad_accept: unsafe extern "C" fn(P, *const f32, i32),
    vad_empty: unsafe extern "C" fn(P) -> i32,
    vad_detected: unsafe extern "C" fn(P) -> i32,
    vad_pop: unsafe extern "C" fn(P),
    vad_front: unsafe extern "C" fn(P) -> *const sys::SpeechSegment,
    segment_free: unsafe extern "C" fn(*const sys::SpeechSegment),
    vad_reset: unsafe extern "C" fn(P),
    vad_flush: unsafe extern "C" fn(P),
    rec_new: unsafe extern "C" fn(*const sys::OfflineRecognizerConfig) -> P,
    rec_free: unsafe extern "C" fn(P),
    stream_new: unsafe extern "C" fn(P) -> P,
    stream_free: unsafe extern "C" fn(P),
    stream_accept: unsafe extern "C" fn(P, i32, *const f32, i32),
    decode: unsafe extern "C" fn(P, P),
    result: unsafe extern "C" fn(P) -> *const sys::OfflineRecognizerResult,
    result_free: unsafe extern "C" fn(*const sys::OfflineRecognizerResult),
    tts_new: unsafe extern "C" fn(*const sys::OfflineTtsConfig) -> P,
    tts_free: unsafe extern "C" fn(P),
    tts_rate: unsafe extern "C" fn(P) -> i32,
    tts_speakers: unsafe extern "C" fn(P) -> i32,
    tts_generate: unsafe extern "C" fn(
        P,
        *const c_char,
        *const sys::GenerationConfig,
        Option<Progress>,
        *mut c_void,
    ) -> *const sys::GeneratedAudio,
    audio_free: unsafe extern "C" fn(*const sys::GeneratedAudio),
}

/// The library, loaded.
pub struct Sherpa {
    f: Fns,
    // the functions above live in them: dropped last
    _lib: Library,
    _onnxruntime: Library,
}

// SAFETY: the library's functions may be called from any thread; what is
// not shared is each object made by it, owned by one thread at a time
unsafe impl Send for Sherpa {}
unsafe impl Sync for Sherpa {}

macro_rules! sym {
    ($lib:expr, $name:literal) => {
        *$lib
            .get(concat!("SherpaOnnx", $name, "\0").as_bytes())
            .with_context(|| format!("sherpa-onnx has no SherpaOnnx{}", $name))?
    };
}

impl Sherpa {
    /// Loads the library from `dir`, where its files are.
    pub fn load(dir: &Path) -> Result<Arc<Sherpa>> {
        let open = |name: &str| {
            let path = dir.join(name);
            // SAFETY: the library's own initialization, nothing of ours
            unsafe { Library::new(&path) }.with_context(|| format!("loading {}", path.display()))
        };
        // first the one the other needs: found by its name, already loaded
        let onnxruntime = open(LIBRARIES[0])?;
        let lib = open(LIBRARIES[1])?;
        // SAFETY: each symbol has the type its declaration in c-api.h gives
        let f = unsafe {
            Fns {
                version: sym!(lib, "GetVersionStr"),
                vad_new: sym!(lib, "CreateVoiceActivityDetector"),
                vad_free: sym!(lib, "DestroyVoiceActivityDetector"),
                vad_accept: sym!(lib, "VoiceActivityDetectorAcceptWaveform"),
                vad_empty: sym!(lib, "VoiceActivityDetectorEmpty"),
                vad_detected: sym!(lib, "VoiceActivityDetectorDetected"),
                vad_pop: sym!(lib, "VoiceActivityDetectorPop"),
                vad_front: sym!(lib, "VoiceActivityDetectorFront"),
                segment_free: sym!(lib, "DestroySpeechSegment"),
                vad_reset: sym!(lib, "VoiceActivityDetectorReset"),
                vad_flush: sym!(lib, "VoiceActivityDetectorFlush"),
                rec_new: sym!(lib, "CreateOfflineRecognizer"),
                rec_free: sym!(lib, "DestroyOfflineRecognizer"),
                stream_new: sym!(lib, "CreateOfflineStream"),
                stream_free: sym!(lib, "DestroyOfflineStream"),
                stream_accept: sym!(lib, "AcceptWaveformOffline"),
                decode: sym!(lib, "DecodeOfflineStream"),
                result: sym!(lib, "GetOfflineStreamResult"),
                result_free: sym!(lib, "DestroyOfflineRecognizerResult"),
                tts_new: sym!(lib, "CreateOfflineTts"),
                tts_free: sym!(lib, "DestroyOfflineTts"),
                tts_rate: sym!(lib, "OfflineTtsSampleRate"),
                tts_speakers: sym!(lib, "OfflineTtsNumSpeakers"),
                tts_generate: sym!(lib, "OfflineTtsGenerateWithConfig"),
                audio_free: sym!(lib, "DestroyOfflineTtsGeneratedAudio"),
            }
        };
        let sherpa = Sherpa {
            f,
            _lib: lib,
            _onnxruntime: onnxruntime,
        };
        let version = sherpa.version();
        if version != VERSION {
            bail!(
                "sherpa-onnx {version} in {}: this program needs {VERSION}",
                dir.display()
            );
        }
        Ok(Arc::new(sherpa))
    }

    pub fn version(&self) -> String {
        // SAFETY: a static string of the library
        unsafe { CStr::from_ptr((self.f.version)()) }
            .to_string_lossy()
            .into_owned()
    }
}

/// The strings of a configuration, alive until it is used.
#[derive(Default)]
struct Strings(Vec<CString>);

impl Strings {
    fn text(&mut self, text: &str) -> *const c_char {
        self.0.push(CString::new(text).unwrap_or_default());
        self.0.last().unwrap().as_ptr()
    }

    /// A file of a model. The library opens files by their bytes, which on
    /// Windows are read in the system's code page: a path outside ASCII
    /// (a user folder with an accent) is given by its short name.
    fn file(&mut self, dir: &Path, name: &str) -> Result<*const c_char> {
        let path = dir.join(name);
        if !path.is_file() {
            bail!("{} is missing", path.display());
        }
        let text = ascii_path(&path)?;
        Ok(self.text(&text))
    }
}

fn ascii_path(path: &Path) -> Result<String> {
    let text = path.to_string_lossy().into_owned();
    if text.is_ascii() {
        return Ok(text);
    }
    #[cfg(windows)]
    {
        if let Some(short) = short_path(path) {
            if short.is_ascii() {
                return Ok(short);
            }
        }
        bail!(
            "{}: the models of the interpreter need a folder whose path has only unaccented letters",
            path.display()
        );
    }
    #[cfg(not(windows))]
    Ok(text)
}

#[cfg(windows)]
fn short_path(path: &Path) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;
    use windows::core::PCWSTR;
    use windows::Win32::Storage::FileSystem::GetShortPathNameW;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut out = vec![0u16; 1024];
    // SAFETY: a null-terminated path and a buffer of the length given
    let n = unsafe { GetShortPathNameW(PCWSTR(wide.as_ptr()), Some(&mut out)) } as usize;
    (n > 0 && n < out.len()).then(|| String::from_utf16_lossy(&out[..n]))
}

/// A stretch of speech the detector cut: where it starts, in samples from
/// the first one given, and its samples (16 kHz).
pub struct Segment {
    pub start: i64,
    pub samples: Vec<f32>,
}

/// The voice detector (Silero VAD): takes the microphone at 16 kHz and
/// gives the stretches of speech, each once the silence after it is heard.
pub struct Vad {
    sherpa: Arc<Sherpa>,
    p: P,
}

// SAFETY: owned by one thread at a time (no method takes &self from two)
unsafe impl Send for Vad {}

/// The rate the detector and the recognizer take.
pub const RATE: u32 = 16_000;

impl Vad {
    /// `silence`: the seconds of silence that end a stretch; `longest`: the
    /// seconds after which one is cut even without it.
    pub fn new(sherpa: &Arc<Sherpa>, model: &Path, silence: f32, longest: f32) -> Result<Vad> {
        let mut strings = Strings::default();
        let dir = model.parent().unwrap_or(Path::new("."));
        let name = model.file_name().unwrap_or_default().to_string_lossy();
        let mut config: sys::VadModelConfig = sys::zeroed();
        config.silero_vad.model = strings.file(dir, &name)?;
        config.silero_vad.threshold = 0.5;
        config.silero_vad.min_silence_duration = silence;
        config.silero_vad.min_speech_duration = 0.25;
        config.silero_vad.window_size = 512;
        config.silero_vad.max_speech_duration = longest;
        config.sample_rate = RATE as i32;
        config.num_threads = 1;
        config.provider = strings.text("cpu");
        // SAFETY: a whole configuration, its strings alive
        let p = unsafe { (sherpa.f.vad_new)(&config, 60.0) };
        if p.is_null() {
            bail!(
                "the voice detector could not be made from {}",
                model.display()
            );
        }
        Ok(Vad {
            sherpa: sherpa.clone(),
            p,
        })
    }

    /// More of the microphone, at 16 kHz.
    pub fn accept(&mut self, samples: &[f32]) {
        // SAFETY: the samples are read during the call
        unsafe { (self.sherpa.f.vad_accept)(self.p, samples.as_ptr(), samples.len() as i32) }
    }

    /// Whether someone is speaking now.
    pub fn speaking(&self) -> bool {
        // SAFETY: a detector of this library
        unsafe { (self.sherpa.f.vad_detected)(self.p) != 0 }
    }

    /// The next stretch of speech that ended, if one did.
    pub fn pop(&mut self) -> Option<Segment> {
        // SAFETY: front is called when not empty, and its segment copied
        // before it is freed
        unsafe {
            if (self.sherpa.f.vad_empty)(self.p) != 0 {
                return None;
            }
            let front = (self.sherpa.f.vad_front)(self.p);
            let segment = (!front.is_null()).then(|| Segment {
                start: (*front).start,
                samples: std::slice::from_raw_parts((*front).samples, (*front).n.max(0) as usize)
                    .to_vec(),
            });
            if !front.is_null() {
                (self.sherpa.f.segment_free)(front);
            }
            (self.sherpa.f.vad_pop)(self.p);
            segment
        }
    }

    /// Ends the stretch being spoken, as if silence had come.
    pub fn flush(&mut self) {
        // SAFETY: a detector of this library
        unsafe { (self.sherpa.f.vad_flush)(self.p) }
    }

    pub fn reset(&mut self) {
        // SAFETY: a detector of this library
        unsafe { (self.sherpa.f.vad_reset)(self.p) }
    }
}

impl Drop for Vad {
    fn drop(&mut self) {
        // SAFETY: made by vad_new, freed once
        unsafe { (self.sherpa.f.vad_free)(self.p) }
    }
}

/// The speech recognizer: a stretch of speech in, its words out.
pub struct Recognizer {
    sherpa: Arc<Sherpa>,
    p: P,
}

// SAFETY: owned by one thread at a time
unsafe impl Send for Recognizer {}

impl Recognizer {
    /// NVIDIA's Parakeet TDT v3 (25 European languages, the language found
    /// by the model), from the folder of its sherpa-onnx package.
    pub fn parakeet(sherpa: &Arc<Sherpa>, dir: &Path, threads: usize) -> Result<Recognizer> {
        let mut strings = Strings::default();
        let mut config: sys::OfflineRecognizerConfig = sys::zeroed();
        config.feat_config.sample_rate = RATE as i32;
        config.feat_config.feature_dim = 80;
        config.model_config.transducer.encoder = strings.file(dir, "encoder.int8.onnx")?;
        config.model_config.transducer.decoder = strings.file(dir, "decoder.int8.onnx")?;
        config.model_config.transducer.joiner = strings.file(dir, "joiner.int8.onnx")?;
        config.model_config.tokens = strings.file(dir, "tokens.txt")?;
        config.model_config.num_threads = threads.max(1) as i32;
        config.model_config.provider = strings.text("cpu");
        config.model_config.model_type = strings.text("nemo_transducer");
        config.decoding_method = strings.text("greedy_search");
        // SAFETY: a whole configuration, its strings alive
        let p = unsafe { (sherpa.f.rec_new)(&config) };
        if p.is_null() {
            bail!(
                "the speech recognizer could not be made from {}",
                dir.display()
            );
        }
        Ok(Recognizer {
            sherpa: sherpa.clone(),
            p,
        })
    }

    /// The words of a stretch of speech.
    pub fn transcribe(&self, samples: &[f32], rate: u32) -> Result<String> {
        let f = &self.sherpa.f;
        // SAFETY: the stream and its result are made, read and freed here
        unsafe {
            let stream = (f.stream_new)(self.p);
            if stream.is_null() {
                bail!("the speech recognizer gave no stream");
            }
            (f.stream_accept)(stream, rate as i32, samples.as_ptr(), samples.len() as i32);
            (f.decode)(self.p, stream);
            let result = (f.result)(stream);
            let text = if result.is_null() || (*result).text.is_null() {
                None
            } else {
                Some(
                    CStr::from_ptr((*result).text)
                        .to_string_lossy()
                        .trim()
                        .to_string(),
                )
            };
            if !result.is_null() {
                (f.result_free)(result);
            }
            (f.stream_free)(stream);
            text.ok_or_else(|| anyhow!("the speech recognizer gave no result"))
        }
    }
}

impl Drop for Recognizer {
    fn drop(&mut self) {
        // SAFETY: made by rec_new, freed once
        unsafe { (self.sherpa.f.rec_free)(self.p) }
    }
}

/// The voice that speaks a text, as the voice of a recording given with it.
pub struct Voice {
    sherpa: Arc<Sherpa>,
    p: P,
    rate: u32,
    kind: VoiceKind,
}

/// How a voice is told what to sound like.
enum VoiceKind {
    /// By some seconds of anyone's speech.
    Cloning,
    /// By the number of one of its own voices; it speaks the language
    /// named here (`{"lang": "ja"}`).
    Preset { extra: CString, voices: usize },
}

// SAFETY: owned by one thread at a time
unsafe impl Send for Voice {}

/// What a voice's sink hears: the samples so far made. `false` stops it.
struct Sink<'a>(&'a mut dyn FnMut(&[f32]) -> bool);

unsafe extern "C" fn heard(samples: *const f32, n: i32, _done: f32, arg: *mut c_void) -> i32 {
    // SAFETY: `arg` is the Sink given to tts_generate, alive during it; the
    // samples are the library's for the call
    let sink = &mut *(arg as *mut Sink);
    let samples = if samples.is_null() || n <= 0 {
        &[]
    } else {
        std::slice::from_raw_parts(samples, n as usize)
    };
    i32::from((sink.0)(samples))
}

impl Voice {
    /// Kyutai's Pocket TTS (English), from the folder of its sherpa-onnx
    /// package: speaks with the voice of a few seconds of anyone's speech.
    pub fn pocket(sherpa: &Arc<Sherpa>, dir: &Path, threads: usize) -> Result<Voice> {
        let mut strings = Strings::default();
        let mut config: sys::OfflineTtsConfig = sys::zeroed();
        let pocket = &mut config.model.pocket;
        pocket.lm_flow = strings.file(dir, "lm_flow.int8.onnx")?;
        pocket.lm_main = strings.file(dir, "lm_main.int8.onnx")?;
        pocket.encoder = strings.file(dir, "encoder.onnx")?;
        pocket.decoder = strings.file(dir, "decoder.int8.onnx")?;
        pocket.text_conditioner = strings.file(dir, "text_conditioner.onnx")?;
        pocket.vocab_json = strings.file(dir, "vocab.json")?;
        pocket.token_scores_json = strings.file(dir, "token_scores.json")?;
        pocket.voice_embedding_cache_capacity = 4;
        config.model.num_threads = threads.max(1) as i32;
        config.model.provider = strings.text("cpu");
        config.max_num_sentences = 1;
        // SAFETY: a whole configuration, its strings alive
        let p = unsafe { (sherpa.f.tts_new)(&config) };
        if p.is_null() {
            bail!("the voice could not be made from {}", dir.display());
        }
        // SAFETY: a voice of this library
        let rate = unsafe { (sherpa.f.tts_rate)(p) }.max(1) as u32;
        Ok(Voice {
            sherpa: sherpa.clone(),
            p,
            rate,
            kind: VoiceKind::Cloning,
        })
    }

    /// Supertone's Supertonic 3, from the folder of its sherpa-onnx
    /// package: speaks `language` ("ja", "pt", "en"... one of its 31) with
    /// one of its own voices.
    pub fn supertonic(
        sherpa: &Arc<Sherpa>,
        dir: &Path,
        threads: usize,
        language: &str,
    ) -> Result<Voice> {
        let mut strings = Strings::default();
        let mut config: sys::OfflineTtsConfig = sys::zeroed();
        let model = &mut config.model.supertonic;
        model.duration_predictor = strings.file(dir, "duration_predictor.int8.onnx")?;
        model.text_encoder = strings.file(dir, "text_encoder.int8.onnx")?;
        model.vector_estimator = strings.file(dir, "vector_estimator.int8.onnx")?;
        model.vocoder = strings.file(dir, "vocoder.int8.onnx")?;
        model.tts_json = strings.file(dir, "tts.json")?;
        model.unicode_indexer = strings.file(dir, "unicode_indexer.bin")?;
        model.voice_style = strings.file(dir, "voice.bin")?;
        config.model.num_threads = threads.max(1) as i32;
        config.model.provider = strings.text("cpu");
        config.max_num_sentences = 1;
        // SAFETY: a whole configuration, its strings alive
        let p = unsafe { (sherpa.f.tts_new)(&config) };
        if p.is_null() {
            bail!("the voice could not be made from {}", dir.display());
        }
        // SAFETY: a voice of this library
        let (rate, voices) = unsafe { ((sherpa.f.tts_rate)(p), (sherpa.f.tts_speakers)(p)) };
        let language: String = language
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .collect();
        Ok(Voice {
            sherpa: sherpa.clone(),
            p,
            rate: rate.max(1) as u32,
            kind: VoiceKind::Preset {
                extra: CString::new(format!("{{\"lang\": \"{language}\"}}"))?,
                voices: voices.max(1) as usize,
            },
        })
    }

    /// How many voices of its own it has: 0 for one that speaks with the
    /// voice of a reference.
    pub fn voices(&self) -> usize {
        match &self.kind {
            VoiceKind::Cloning => 0,
            VoiceKind::Preset { voices, .. } => *voices,
        }
    }

    /// The rate of what it speaks.
    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// Speaks `text`: with the voice of `reference` (some seconds of
    /// speech, at `reference_rate`) when it is a voice that takes one, with
    /// its own voice number `voice` otherwise. `heard` is given each part
    /// as it is made, and stops the voice by answering `false`; the whole
    /// is returned.
    pub fn speak(
        &self,
        text: &str,
        reference: &[f32],
        reference_rate: u32,
        voice: usize,
        heard_by: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<Vec<f32>> {
        let text = CString::new(text.replace('\0', " "))?;
        // the library reads at most these seconds of the reference
        let cloning = CString::new("{\"max_reference_audio_len\": 10.0, \"seed\": 42}")?;
        let mut config: sys::GenerationConfig = sys::zeroed();
        config.silence_scale = 0.2;
        match &self.kind {
            VoiceKind::Cloning => {
                config.speed = 1.0;
                config.reference_audio = reference.as_ptr();
                config.reference_audio_len = reference.len() as i32;
                config.reference_sample_rate = reference_rate as i32;
                config.extra = cloning.as_ptr();
            }
            VoiceKind::Preset { extra, voices } => {
                // the model's own pace and number of steps
                config.speed = 1.05;
                config.num_steps = 8;
                config.sid = (voice % voices) as i32;
                config.extra = extra.as_ptr();
            }
        }
        let mut sink = Sink(heard_by);
        // SAFETY: the text, the configuration and the sink live through the
        // call; the audio is copied before it is freed
        unsafe {
            let audio = (self.sherpa.f.tts_generate)(
                self.p,
                text.as_ptr(),
                &config,
                Some(heard),
                &mut sink as *mut Sink as *mut c_void,
            );
            if audio.is_null() {
                bail!("the voice gave no audio");
            }
            let samples = if (*audio).samples.is_null() {
                vec![]
            } else {
                std::slice::from_raw_parts((*audio).samples, (*audio).n.max(0) as usize).to_vec()
            };
            (self.sherpa.f.audio_free)(audio);
            Ok(samples)
        }
    }
}

impl Drop for Voice {
    fn drop(&mut self) {
        // SAFETY: made by tts_new, freed once
        unsafe { (self.sherpa.f.tts_free)(self.p) }
    }
}
