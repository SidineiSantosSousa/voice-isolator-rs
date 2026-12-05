//! Isolating the voice of files: the thread that works through the queue
//! the window keeps (`files_page.rs`).
//!
//! One thread takes the files one at a time, with the model the page chose:
//! the offline Voice Isolator (the one made for recordings, the default), or
//! one of the light noise suppressors, DTLN and DeepFilterNet3, run over the
//! file as a stream. The model is loaded on the first file and kept until it
//! has been idle for a few minutes, or another model or processor is asked
//! for. For each file it reads the audio (the audio track of a video too),
//! isolates the voice, and writes the voice, and the background when asked
//! for, as float WAV at the file's own rate: the voice plus the background
//! is the input, sample for sample, as with the command line. It says how
//! far it is as it goes, and stops between two steps when asked. It never
//! touches the live session, which goes on.
//!
//! Nothing is ever overwritten: the names are chosen as the files are
//! written (`naming.rs`), and each is put in place by a hard link, which
//! fails rather than replace a file that appeared meanwhile; the next free
//! name is then taken.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use voice_isolator::audio::{self, Subtype};
use voice_isolator::backend::Device;
use voice_isolator::engine::{Engine, EngineKind, EngineOptions};
use voice_isolator::isolator::{Mode, Options, VoiceIsolator};
use voice_isolator::registry;
use voice_isolator::resample::resample;

use super::naming;

/// A model unused this long is let go, with the memory it holds (on the GPU
/// too); the next file loads it again, in about a second.
const IDLE: Duration = Duration::from_secs(5 * 60);

/// The most samples a WAV file can hold as 32-bit float: its sizes are 32-bit
/// (about 6.2 hours at 48 kHz).
const WAV_LIMIT: usize = (u32::MAX as usize - 64) / 4;

/// Where a file of the queue is.
#[derive(Clone, Debug, PartialEq)]
pub enum JobState {
    Queued,
    /// Its audio is being read and decoded: this fraction of the file.
    Reading(f64),
    /// The model is at this fraction of it, 0 to 1; `seconds` is its length.
    Isolating {
        done: f64,
        seconds: f64,
    },
    /// The outputs are being written.
    Writing,
    Done {
        voice: PathBuf,
        background: Option<PathBuf>,
        /// How long the file took, all of it, and how long its audio is.
        took: f64,
        seconds: f64,
    },
    Failed(String),
    Cancelled,
}

impl JobState {
    pub fn finished(&self) -> bool {
        matches!(
            self,
            JobState::Done { .. } | JobState::Failed(_) | JobState::Cancelled
        )
    }
}

/// A file of the queue.
#[derive(Clone, Debug)]
pub struct Job {
    /// Its number, which the thread's reports name it by.
    pub id: usize,
    pub source: PathBuf,
    pub state: JobState,
}

/// How hard the model works the processor ("GPU use" on the page). A file
/// is isolated in steps (a window of the model, a second of audio for the
/// light ones); between two, the thread rests for as long as the step took,
/// times `rest`. The result is the same, bit for bit: only the time differs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pace {
    /// No rest: done soonest.
    #[default]
    Fastest,
    /// A rest as long as the step: about half the processor.
    Balanced,
    /// A rest three times the step: about a quarter.
    Economy,
}

impl Pace {
    pub const ALL: [Pace; 3] = [Pace::Fastest, Pace::Balanced, Pace::Economy];

    /// The rest after a step, as a multiple of the step's time.
    pub fn rest(self) -> u32 {
        match self {
            Pace::Fastest => 0,
            Pace::Balanced => 1,
            Pace::Economy => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Pace::Fastest => "fastest",
            Pace::Balanced => "balanced",
            Pace::Economy => "economy",
        }
    }

    pub fn parse(name: &str) -> Option<Pace> {
        Pace::ALL.into_iter().find(|p| p.name() == name)
    }

    fn from_u8(v: u8) -> Pace {
        Pace::ALL.get(v as usize).copied().unwrap_or_default()
    }
}

/// What a job asks of the thread.
#[derive(Clone, Debug)]
pub struct Request {
    pub id: usize,
    pub source: PathBuf,
    /// Where to write; `None` is beside the source.
    pub folder: Option<PathBuf>,
    /// Write the background too.
    pub background: bool,
    /// `cpu` or `rocm:N`.
    pub processor: String,
    /// The model to isolate with.
    pub model: EngineKind,
    /// The page's pace (`Pace as u8`), read at each step: a change applies
    /// to the file being isolated.
    pub pace: Arc<AtomicU8>,
}

/// A model the thread holds, with what it was loaded for.
enum Loaded {
    /// The Voice Isolator's offline model, over the whole file.
    Offline(Box<VoiceIsolator>),
    /// A light engine, run over the file as a stream.
    Light(Box<Engine>),
}

impl Loaded {
    /// The model, and where it runs, for the page to say in its language.
    fn place(&self) -> (EngineKind, Place) {
        let (kind, device, threads) = match self {
            Loaded::Offline(vi) => (
                EngineKind::VoiceIsolator,
                vi.model.device.clone(),
                rayon::current_num_threads(),
            ),
            Loaded::Light(engine) => match engine.as_ref() {
                // the light engines run on one thread of the CPU
                Engine::Dtln(d) => (EngineKind::Dtln, d.device.clone(), 1),
                Engine::DeepFilterNet(d) => (EngineKind::DeepFilterNet, d.device(), 1),
                Engine::VoiceIsolator(vi) => {
                    (EngineKind::VoiceIsolator, vi.model.device.clone(), 1)
                }
                Engine::Windowed(w) => (EngineKind::VoiceIsolator, w.model.model.device.clone(), 1),
            },
        };
        let place = match device {
            Device::Cpu => Place::Cpu(threads),
            gpu => Place::Gpu(gpu.describe()),
        };
        (kind, place)
    }
}

/// Where a model runs.
#[derive(Clone, Debug, PartialEq)]
pub enum Place {
    /// On the CPU, with this many threads.
    Cpu(usize),
    /// On a GPU, as it describes itself: "rocm:0 (AMD Radeon RX 7900 XT)".
    Gpu(String),
}

/// What the thread tells the window.
#[derive(Clone, Debug, PartialEq)]
pub enum Report {
    /// A model is being loaded on a processor (the first file, or the model
    /// or the processor changed).
    Loading(EngineKind, String),
    /// It is loaded: which model, and where.
    Loaded(EngineKind, Place),
    /// It was let go after a while unused.
    Unloaded,
    State(usize, JobState),
}

/// The thread, and the means to talk to it.
pub struct Worker {
    requests: Sender<Request>,
    reports: Receiver<Report>,
    /// Asks the thread to stop the file it is on, between two steps.
    cancel: Arc<AtomicBool>,
    /// The job it is on, if any.
    pub current: Option<usize>,
}

impl Worker {
    /// Starts the thread. `wake` is called after every report, for the
    /// window to draw again.
    pub fn start(wake: impl Fn() + Send + 'static) -> Worker {
        let (requests, inbox) = mpsc::channel::<Request>();
        let (outbox, reports) = mpsc::channel::<Report>();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        std::thread::Builder::new()
            .name("file isolation".into())
            .spawn(move || run(inbox, outbox, flag, wake))
            .expect("a thread can be started");
        Worker {
            requests,
            reports,
            cancel,
            current: None,
        }
    }

    /// Hands a job to the thread. One at a time: the window sends the next
    /// when this one is finished, so a cancelled queue needs no draining.
    pub fn send(&mut self, request: Request) {
        self.cancel.store(false, Ordering::Relaxed);
        self.current = Some(request.id);
        // if the thread is gone, the next poll says so
        let _ = self.requests.send(request);
    }

    /// Asks the thread to stop the file it is on.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// What the thread said since the last call. A thread that died says
    /// so as a failure of the job it was on.
    pub fn poll(&mut self) -> Vec<Report> {
        let mut out = vec![];
        loop {
            match self.reports.try_recv() {
                Ok(report) => {
                    if let Report::State(id, state) = &report {
                        if state.finished() && self.current == Some(*id) {
                            self.current = None;
                        }
                    }
                    out.push(report);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if let Some(id) = self.current.take() {
                        out.push(Report::State(
                            id,
                            JobState::Failed("the isolation thread stopped".into()),
                        ));
                    }
                    break;
                }
            }
        }
        out
    }
}

fn run(inbox: Receiver<Request>, outbox: Sender<Report>, cancel: Arc<AtomicBool>, wake: impl Fn()) {
    let tell = |report: Report| {
        let _ = outbox.send(report);
        wake();
    };
    let mut loaded: Option<((EngineKind, String), Loaded)> = None;
    loop {
        let request = match inbox.recv_timeout(IDLE) {
            Ok(request) => request,
            Err(RecvTimeoutError::Timeout) => {
                if loaded.take().is_some() {
                    tell(Report::Unloaded);
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let id = request.id;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            process(&request, &mut loaded, &cancel, &tell)
        }));
        let state = match outcome {
            Ok(Ok(state)) => state,
            Ok(Err(e)) => JobState::Failed(without_path(&format!("{e:#}"), &request.source)),
            // a backend failure panics (a lost GPU, device memory): the
            // model is dropped and loaded again for the next file
            Err(_) => {
                loaded = None;
                tell(Report::Unloaded);
                JobState::Failed("the processor failed while isolating this file".into())
            }
        };
        tell(Report::State(id, state));
    }
}

fn process(
    request: &Request,
    loaded: &mut Option<((EngineKind, String), Loaded)>,
    cancel: &AtomicBool,
    tell: &impl Fn(Report),
) -> Result<JobState> {
    let began = Instant::now();
    let id = request.id;
    let stopped = || cancel.load(Ordering::Relaxed);

    // the audio first: a file that cannot be read needs no model
    tell(Report::State(id, JobState::Reading(0.0)));
    let source = request.source.to_string_lossy().into_owned();
    let mut last = 0.0;
    let read = audio::load_audio_observed(&source, &mut |done| {
        if done - last >= 0.01 {
            last = done;
            tell(Report::State(id, JobState::Reading(done)));
        }
        !stopped()
    })?;
    let Some((x, sr)) = read else {
        return Ok(JobState::Cancelled);
    };
    if x.is_empty() {
        bail!("the file has no audio");
    }
    if x.len() > WAV_LIMIT {
        bail!("the file is too long for a WAV file (more than about 6 hours at 48 kHz)");
    }
    let seconds = x.len() as f64 / sr as f64;

    let key = (request.model, request.processor.clone());
    if loaded.as_ref().is_none_or(|(k, _)| *k != key) {
        // the model held before is let go first: two on one GPU may not fit
        *loaded = None;
        tell(Report::Loading(request.model, request.processor.clone()));
        let model = match load(request.model, &request.processor, cancel) {
            Ok(model) => model,
            // a download or a load stopped by Cancel is not an error;
            // either way no model is loaded, and the page must not go on
            // saying one is being loaded
            Err(e) => {
                tell(Report::Unloaded);
                return if stopped() {
                    Ok(JobState::Cancelled)
                } else {
                    Err(e)
                };
            }
        };
        let (kind, place) = model.place();
        tell(Report::Loaded(kind, place));
        *loaded = Some((key, model));
    }
    let model = &loaded.as_ref().expect("loaded above").1;
    if stopped() {
        return Ok(JobState::Cancelled);
    }

    tell(Report::State(
        id,
        JobState::Isolating { done: 0.0, seconds },
    ));
    let mut last = 0.0;
    let mut step_began = Instant::now();
    let mut observe = |done: f64| {
        if done - last >= 0.01 || done >= 1.0 {
            last = done;
            tell(Report::State(id, JobState::Isolating { done, seconds }));
        }
        // the rest the pace asks for, cut short by a stop
        let rest = Pace::from_u8(request.pace.load(Ordering::Relaxed)).rest();
        if rest > 0 && done < 1.0 {
            let until = Instant::now() + step_began.elapsed() * rest;
            while !stopped() && Instant::now() < until {
                std::thread::sleep((until - Instant::now()).min(Duration::from_millis(50)));
            }
        }
        step_began = Instant::now();
        !stopped()
    };
    let voice = match model {
        Loaded::Offline(vi) => vi.isolate_observed(&x, sr, None, &mut observe)?,
        Loaded::Light(engine) => through_stream(engine, &x, sr, &mut observe)?,
    };
    let Some(voice) = voice else {
        return Ok(JobState::Cancelled);
    };

    tell(Report::State(id, JobState::Writing));
    let background = request.background.then(|| {
        audio::fit_length(&x, voice.len())
            .iter()
            .zip(&voice)
            .map(|(a, v)| a - v)
            .collect::<Vec<f32>>()
    });
    drop(x);
    let (voice_path, background_path) = write(
        &request.source,
        request.folder.as_deref(),
        &voice,
        background.as_deref(),
        sr,
    )?;
    Ok(JobState::Done {
        voice: voice_path,
        background: background_path,
        took: began.elapsed().as_secs_f64(),
        seconds,
    })
}

/// Loads a model for files: the Voice Isolator's offline model (the one
/// made for whole recordings), or a light engine.
fn load(kind: EngineKind, processor: &str, cancel: &AtomicBool) -> Result<Loaded> {
    Ok(match kind {
        EngineKind::VoiceIsolator => Loaded::Offline(Box::new(
            VoiceIsolator::load_cancellable(
                registry::REPO_ID,
                Options {
                    device: Some(processor.to_string()),
                    mode: Mode::Offline,
                    ..Options::default()
                },
                Some(cancel),
            )
            .context("loading the Voice Isolator")?,
        )),
        light => Loaded::Light(Box::new(
            Engine::load(
                &EngineOptions {
                    kind: light,
                    device: Some(processor.to_string()),
                    ..EngineOptions::default()
                },
                Some(cancel),
            )
            .with_context(|| format!("loading {}", super::model_name(light)))?,
        )),
    })
}

/// Runs a whole file through a light engine's stream: at the engine's rate,
/// in pieces of a second (each one a step of the progress, and a point where
/// Cancel is seen), followed by silence enough to bring out the last of the
/// voice, which comes out late by the engine's lead; that lead is taken off
/// the front, and the voice goes back to the file's rate and length.
/// `None` if `observe` said to stop.
fn through_stream(
    engine: &Engine,
    x: &[f32],
    sr: usize,
    observe: &mut dyn FnMut(f64) -> bool,
) -> Result<Option<Vec<f32>>> {
    let rate = engine.sample_rate();
    let input = resample(x, sr, rate);
    let mut stream = engine.stream()?;
    let lead = stream.lead_samples();
    let frame = engine.frame_samples();
    let piece = (rate / frame).max(1) * frame;
    let mut y = Vec::with_capacity(input.len() + lead + 2 * frame);
    for (i, chunk) in input.chunks(piece).enumerate() {
        y.extend(stream.push_mono(chunk)?);
        let done = ((i + 1) * piece).min(input.len()) as f64 / input.len().max(1) as f64;
        if !observe(done) {
            return Ok(None);
        }
    }
    // the tail: what is still inside the engine, its lead and the last
    // partial step
    y.extend(stream.push_mono(&vec![0.0; lead + 2 * frame])?);
    let mut voice: Vec<f32> = y.get(lead..).unwrap_or_default().to_vec();
    voice.resize(input.len(), 0.0);
    let mut voice = resample(&voice, rate, sr);
    voice.resize(x.len(), 0.0);
    Ok(Some(voice))
}

/// An error as the list shows it: without the file's path, which the row
/// already names.
fn without_path(error: &str, source: &Path) -> String {
    let prefix = format!("{}: ", source.display());
    error.strip_prefix(&prefix).unwrap_or(error).to_string()
}

/// Puts a staged file at `dest`, only if nothing is there: a hard link,
/// which fails if `dest` exists; where links cannot be made (FAT drives,
/// some network shares), an empty file made only if none exists, replaced
/// by the staged one. Returns false if `dest` was taken.
fn place(staged: &Path, dest: &Path) -> Result<bool> {
    match std::fs::hard_link(staged, dest) {
        Ok(()) => {
            let _ = std::fs::remove_file(staged);
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(_) => match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dest)
        {
            Ok(reserved) => {
                drop(reserved);
                std::fs::rename(staged, dest)
                    .with_context(|| format!("writing {}", dest.display()))?;
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
            Err(e) => Err(e).with_context(|| format!("writing {}", dest.display())),
        },
    }
}

/// Writes the voice and the background (if any) under the first free pair
/// of names, and returns them. Both or neither: if the second cannot be
/// placed, the first is taken away again.
fn write(
    source: &Path,
    folder: Option<&Path>,
    voice: &[f32],
    background: Option<&[f32]>,
    sr: usize,
) -> Result<(PathBuf, Option<PathBuf>)> {
    let dir = folder
        .map(Path::to_path_buf)
        .or_else(|| source.parent().map(Path::to_path_buf))
        .unwrap_or_default();
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    // staged beside the outputs, so that the link or rename stays on one drive
    let stage = |name: &str, signal: &[f32]| -> Result<PathBuf> {
        let at = audio::staging_path(&dir.join(name).to_string_lossy(), ".partial-")?;
        // a disk that fills up, or a folder that refuses: nothing is left
        if let Err(e) = audio::write_wav(&at, signal, sr, Subtype::Float) {
            let _ = std::fs::remove_file(&at);
            return Err(e.context(format!("writing in {}", dir.display())));
        }
        Ok(PathBuf::from(at))
    };
    let staged_voice = stage("voice.wav", voice)?;
    let staged_background = match background {
        Some(b) => match stage("background.wav", b) {
            Ok(p) => Some(p),
            Err(e) => {
                let _ = std::fs::remove_file(&staged_voice);
                return Err(e);
            }
        },
        None => None,
    };
    let result = (|| {
        // a name taken by the time a file is placed sends both to the next pair
        for _ in 0..1000 {
            let (voice_path, background_path) =
                naming::outputs(source, Some(&dir), background.is_some(), Path::exists);
            if !place(&staged_voice, &voice_path)? {
                continue;
            }
            if let (Some(staged), Some(dest)) = (&staged_background, &background_path) {
                match place(staged, dest) {
                    Ok(true) => {}
                    Ok(false) => {
                        // the voice's staged file went into its place: take it
                        // back and try the next pair
                        std::fs::rename(&voice_path, &staged_voice)
                            .with_context(|| format!("writing {}", voice_path.display()))?;
                        continue;
                    }
                    Err(e) => {
                        let _ = std::fs::remove_file(&voice_path);
                        return Err(e);
                    }
                }
            }
            return Ok((voice_path, background_path));
        }
        bail!("no free name for the outputs of {}", source.display())
    })();
    for staged in [Some(&staged_voice), staged_background.as_ref()]
        .into_iter()
        .flatten()
    {
        let _ = std::fs::remove_file(staged);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vi-gui-files-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn read(path: &Path) -> (Vec<f32>, u32) {
        let r = hound::WavReader::open(path).unwrap();
        let rate = r.spec().sample_rate;
        (r.into_samples::<f32>().map(|s| s.unwrap()).collect(), rate)
    }

    #[test]
    fn voice_and_background_add_up_to_the_input_and_nothing_is_overwritten() {
        let d = dir("pair");
        let source = d.join("talk.mp4");
        std::fs::write(&source, b"source").unwrap();
        // a file already named like the voice output
        std::fs::write(d.join("talk_clean.wav"), b"keep me").unwrap();
        let input = [0.5f32, -0.25, 1.75, 0.0];
        let voice = [0.25f32, -0.25, 1.5, 0.125];
        let background: Vec<f32> = input.iter().zip(&voice).map(|(a, v)| a - v).collect();

        let (v, b) = write(&source, None, &voice, Some(&background), 44_100).unwrap();

        assert_eq!(v, d.join("talk_clean (2).wav"));
        assert_eq!(b, Some(d.join("talk_clean_background (2).wav")));
        assert_eq!(std::fs::read(d.join("talk_clean.wav")).unwrap(), b"keep me");
        let (rv, rate) = read(&v);
        let (rb, _) = read(b.as_ref().unwrap());
        assert_eq!(rate, 44_100);
        // float, unscaled: the two add up to the input exactly
        for ((a, v), b) in input.iter().zip(&rv).zip(&rb) {
            assert_eq!(v + b, *a);
        }
        // nothing staged is left behind
        let left: Vec<_> = std::fs::read_dir(&d)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains("partial"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_name_taken_meanwhile_is_not_replaced() {
        let d = dir("place");
        let staged = d.join("staged.wav");
        std::fs::write(&staged, b"new").unwrap();
        let dest = d.join("out.wav");
        std::fs::write(&dest, b"old").unwrap();
        assert!(!place(&staged, &dest).unwrap());
        assert_eq!(std::fs::read(&dest).unwrap(), b"old");
        std::fs::remove_file(&dest).unwrap();
        assert!(place(&staged, &dest).unwrap());
        assert_eq!(std::fs::read(&dest).unwrap(), b"new");
        assert!(!staged.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_results_can_go_to_a_folder_of_their_own() {
        let d = dir("folder");
        let source = d.join("in").join("nota de voz.ogg");
        let out = d.join("saída");
        let (v, b) = write(&source, Some(&out), &[0.1, 0.2], None, 48_000).unwrap();
        assert_eq!((v, b), (out.join("nota de voz_clean.wav"), None));
        let _ = std::fs::remove_dir_all(&d);
    }
}
