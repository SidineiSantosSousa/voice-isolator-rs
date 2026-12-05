//! The live mode: a microphone goes in, the isolated voice comes out of a
//! playback device as it is spoken, like a noise-suppression driver's panel
//! (input device, output device, processor).
//!
//! The capture callback mixes its device's channels to mono and hands the
//! samples to the processing loop, which resamples them to the model rate,
//! pushes them through a streaming session and resamples the result to the
//! output device's rate; the playback callback drains that.
//!
//! A block of the model costs about the same whatever it holds, so the loop
//! chooses how much audio to process at a time from the load it measures:
//! one frame (10 ms) when the processor is idle, up to the session's block
//! (40 ms) when it is shared, for example with a game on the same GPU.
//!
//! The playback queue has a target depth: playback starts once a cushion is
//! queued, and whatever a stall piles up beyond it is dropped at the moment
//! playback restarts, so the delay does not grow with every hiccup. When the
//! processor cannot keep up, the oldest input is dropped and the status says
//! so. A device that stops (unplugged, reconfigured) ends the session with
//! an error instead of leaving it running in silence.
//!
//! `as_microphone` (Windows) plays into a virtual audio cable and makes the
//! cable's recording side the default microphone until the session ends;
//! see `winmic.rs` for why a cable is needed.
//!
//! The session reports through `LiveEvent`s: the command line prints them
//! and the window (`gui.rs`) shows them.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::engine::Engine;
use crate::resample::StreamResampler;

/// Input waiting beyond one chunk, the playback cushion and this is a stall:
/// everything but the newest chunk is dropped.
const STALL_SECONDS: f64 = 0.05;
/// The playback cushion beyond one chunk of output: the jitter of a chunk's
/// processing time and of the device callbacks.
const CUSHION_SECONDS: f64 = 0.03;
/// Queued playback beyond the cushion plus this is trimmed back to the
/// cushion (the two devices' clocks drift). It exceeds one burst of output
/// plus a device callback, so normal delivery never trims.
const QUEUE_SLACK_SECONDS: f64 = 0.2;
/// A capture device that delivers nothing for this long has stopped.
const INPUT_TIMEOUT: Duration = Duration::from_secs(3);
/// How often the chunk size is reconsidered, and the playback device checked.
const ADAPT_EVERY: Duration = Duration::from_secs(2);
/// Above this share of real time the chunk grows; it shrinks when half the
/// chunk would still stay under `SHRINK_BELOW` twice over.
const GROW_ABOVE: f64 = 0.75;
const SHRINK_BELOW: f64 = 0.30;

/// How a session trades processor use, delay and quality. The model runs
/// once per chunk, and most of a run's cost does not depend on the chunk's
/// length: 10 ms chunks keep a GPU about three times as busy as 40 ms ones.
/// The last two are the Voice Isolator's alone, and spend delay on quality.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuUse {
    /// The smallest chunk the load allows, down to 10 ms: least delay.
    Responsive,
    /// Chunks of 40 ms.
    #[default]
    Balanced,
    /// Chunks of 80 ms: least processor use, most delay.
    Economy,
    /// Chunks of 40 ms and the look-ahead that isolates best: still a delay
    /// a conversation bears.
    Quality,
    /// The offline model over a sliding window (`windowed.rs`): the best
    /// isolation, most of a second of delay.
    MaxQuality,
}

/// The look-ahead of `GpuUse::Quality`, in frames of 10 ms: the one the
/// realtime model was made for. More did not measure better
/// (`examples/quality_probe.rs`).
pub const QUALITY_LOOKAHEAD_FRAMES: usize = 2;

impl GpuUse {
    pub const ALL: [GpuUse; 5] = [
        GpuUse::Responsive,
        GpuUse::Balanced,
        GpuUse::Economy,
        GpuUse::Quality,
        GpuUse::MaxQuality,
    ];

    /// The chunk never goes below this much audio.
    pub fn min_chunk_ms(self) -> f64 {
        match self {
            GpuUse::Responsive => 10.0,
            GpuUse::Balanced | GpuUse::Quality => 40.0,
            GpuUse::Economy => 80.0,
            GpuUse::MaxQuality => 1000.0 * crate::windowed::LIVE.step,
        }
    }

    /// Whether the setting is the Voice Isolator's alone: the light engines
    /// have one model and no look-ahead to choose.
    pub fn needs_voice_isolator(self) -> bool {
        matches!(self, GpuUse::Quality | GpuUse::MaxQuality)
    }

    /// The look-ahead a session runs with when `asked` is what was chosen.
    pub fn lookahead_frames(self, asked: usize) -> usize {
        match self {
            GpuUse::Quality => QUALITY_LOOKAHEAD_FRAMES,
            _ => asked,
        }
    }

    /// Whether the offline model runs, over a sliding window.
    pub fn offline_windows(self) -> bool {
        self == GpuUse::MaxQuality
    }

    /// The `block_frames` (of 10 ms) the Voice Isolator must be loaded with
    /// for these chunks.
    pub fn block_frames(self) -> usize {
        ((self.min_chunk_ms() / 10.0) as usize).max(4)
    }

    pub fn name(self) -> &'static str {
        match self {
            GpuUse::Responsive => "responsive",
            GpuUse::Balanced => "balanced",
            GpuUse::Economy => "economy",
            GpuUse::Quality => "quality",
            GpuUse::MaxQuality => "max-quality",
        }
    }

    pub fn parse(name: &str) -> Option<GpuUse> {
        GpuUse::ALL.into_iter().find(|g| g.name() == name)
    }
}

/// What a running session can be told. The loop reads it as it goes, so
/// nothing here stops or restarts the session.
#[derive(Debug)]
pub struct LiveControls {
    /// The device the output is also played on, to listen to it: `None` for
    /// none, an empty name for the default playback device.
    monitor: Mutex<Option<String>>,
    /// The listening volume, 0 to 1, as the bits of an `f32`.
    monitor_volume: AtomicU32,
    /// Send silence instead of the voice.
    muted: AtomicBool,
    /// Send the microphone as it came, not the voice.
    bypass: AtomicBool,
    /// How much of what the model removes stays removed, 0 to 1, as the
    /// bits of an `f32`.
    intensity: AtomicU32,
    /// The interpreter's switch, and what it reports: when on, what the
    /// session sends is the translation of what is said, spoken.
    pub interpreter: Arc<crate::interp::Board>,
}

impl Default for LiveControls {
    fn default() -> Self {
        LiveControls {
            monitor: Mutex::new(None),
            monitor_volume: AtomicU32::new(1f32.to_bits()),
            muted: AtomicBool::new(false),
            bypass: AtomicBool::new(false),
            intensity: AtomicU32::new(1f32.to_bits()),
            interpreter: Arc::default(),
        }
    }
}

impl LiveControls {
    /// Listen on `device` (a name, or empty for the default playback
    /// device), or stop listening with `None`.
    pub fn set_monitor(&self, device: Option<String>) {
        *self.monitor.lock().unwrap_or_else(|e| e.into_inner()) = device;
    }

    pub fn monitor(&self) -> Option<String> {
        self.monitor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_monitor_volume(&self, volume: f32) {
        self.monitor_volume
            .store(volume.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn monitor_volume(&self) -> f32 {
        f32::from_bits(self.monitor_volume.load(Ordering::Relaxed))
    }

    /// Sends silence instead of the voice, or the voice again. The session
    /// goes on either way, and stays the Windows microphone.
    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::Relaxed);
    }

    pub fn muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }

    /// Sends the microphone without processing, with the delay the voice
    /// has, or the voice again: to hear what the model changes.
    pub fn set_bypass(&self, bypass: bool) {
        self.bypass.store(bypass, Ordering::Relaxed);
    }

    pub fn bypass(&self) -> bool {
        self.bypass.load(Ordering::Relaxed)
    }

    /// How much of what the model removes stays removed: 1 is the voice
    /// alone, 0 the microphone as it came.
    pub fn set_intensity(&self, intensity: f32) {
        self.intensity
            .store(intensity.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn intensity(&self) -> f32 {
        f32::from_bits(self.intensity.load(Ordering::Relaxed))
    }
}

#[derive(Clone, Debug)]
pub struct LiveOptions {
    /// Input device: None or "default", an index of the listing, or part of a name.
    pub input: Option<String>,
    /// Output device, likewise; required unless `as_microphone`.
    pub output: Option<String>,
    /// Play into a virtual cable and make it the default Windows microphone.
    pub as_microphone: bool,
    /// Stop after this many seconds (None: until the stop flag is set).
    pub seconds: Option<f64>,
    /// Audio processed at a time, in ms (None: chosen from the measured load,
    /// never below what `gpu_use` asks for).
    pub chunk_ms: Option<f64>,
    pub gpu_use: GpuUse,
    /// How often a `LiveEvent::Status` is reported.
    pub status_every: Duration,
    /// Feed this audio file, looped and at the pace of real time, instead of
    /// a microphone: a way to try a set-up without speaking.
    pub input_file: Option<String>,
    /// What can be changed while the session runs.
    pub controls: Arc<LiveControls>,
}

impl Default for LiveOptions {
    fn default() -> Self {
        LiveOptions {
            input: None,
            output: None,
            as_microphone: false,
            seconds: None,
            chunk_ms: None,
            gpu_use: GpuUse::default(),
            status_every: Duration::from_secs(5),
            input_file: None,
            controls: Arc::default(),
        }
    }
}

/// What a session runs on, reported once it has opened its devices.
#[derive(Clone, Debug)]
pub struct LiveInfo {
    pub input: String,
    pub input_rate: usize,
    pub input_channels: usize,
    pub output: String,
    pub output_rate: usize,
    pub output_channels: usize,
    pub processor: String,
    /// The window plus the look-ahead; device buffers and the chunk add to it.
    pub algorithmic_latency_ms: f64,
    /// The recording endpoint made the default microphone, if any.
    pub microphone: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Ok,
    /// The processor stalled at times: gaps or trimmed output.
    Uneven,
    /// Input was dropped: the processor is slower than real time.
    TooSlow,
}

/// The session's state over the last reporting interval.
#[derive(Clone, Copy, Debug)]
pub struct LiveStatus {
    /// Processing time over audio time: above 1 is slower than real time.
    pub load: f64,
    pub queue_ms: f64,
    pub chunk_ms: f64,
    pub gaps: usize,
    pub dropped_input_s: f64,
    pub dropped_output_s: f64,
    pub input_peak: f32,
    pub output_peak: f32,
    /// The level (root mean square) of what the engine took out of the
    /// input since the last status: the input minus the voice.
    pub removed_rms: f32,
    /// Listening to the output on a second device: `None` when it was not
    /// asked for, else whether it is playing (the device may be away).
    pub listening: Option<bool>,
    pub verdict: Verdict,
}

/// What an engine takes out of its input: the input minus the voice, sample
/// for sample, as a level. The voice's sample `k` is the input's sample
/// `k - lead`, where `lead` is the stream's `lead_samples`.
///
/// The voice's own level says little about the isolation: its peaks are the
/// voice's, with or without the noise. This is the noise.
pub struct Removed {
    /// Samples of voice still to come before the first that has an input.
    lead: usize,
    /// Input that its voice has not come out for yet.
    waiting: VecDeque<f32>,
    squares: f64,
    count: usize,
}

impl Removed {
    /// For a stream that is `lead` samples late in its output
    /// (`Stream::lead_samples`).
    pub fn new(lead: usize) -> Removed {
        Removed {
            lead,
            waiting: VecDeque::new(),
            squares: 0.0,
            count: 0,
        }
    }

    /// What went into the stream and what came out of that push. Returns,
    /// for each sample of the voice, the sample of input it was made from
    /// (silence for those that come out before the first input's).
    pub fn feed(&mut self, input: &[f32], voice: &[f32]) -> Vec<f32> {
        self.waiting.extend(input);
        let skipped = self.lead.min(voice.len());
        self.lead -= skipped;
        let mut lined_up = vec![0.0; skipped];
        for v in &voice[skipped..] {
            // a stream gives out no more than it took: no input left is silence
            let Some(x) = self.waiting.pop_front() else {
                break;
            };
            self.squares += ((x - v) as f64).powi(2);
            self.count += 1;
            lined_up.push(x);
        }
        lined_up.resize(voice.len(), 0.0);
        lined_up
    }

    /// The level of what was removed since the last call (0 when nothing
    /// came out), and a new start.
    pub fn take_rms(&mut self) -> f32 {
        let rms = if self.count > 0 {
            (self.squares / self.count as f64).sqrt() as f32
        } else {
            0.0
        };
        (self.squares, self.count) = (0.0, 0);
        rms
    }
}

/// What a session sends on, made of the voice and of the input it came
/// from (`Removed::feed`): silence when `muted`; the input when `bypass`;
/// otherwise the voice with part of what was removed put back,
/// `voice + (1 - intensity) * (input - voice)`. At an intensity of 1 it is
/// the voice, sample for sample, and at 0 the input.
pub fn shape(
    voice: Vec<f32>,
    input: Vec<f32>,
    intensity: f32,
    bypass: bool,
    muted: bool,
) -> Vec<f32> {
    if muted {
        return vec![0.0; voice.len()];
    }
    // the two ends are the samples themselves, not a sum that rounds
    if bypass || intensity <= 0.0 {
        return input;
    }
    if intensity >= 1.0 {
        return voice;
    }
    let back = 1.0 - intensity;
    voice
        .iter()
        .zip(&input)
        .map(|(v, x)| v + back * (x - v))
        .collect()
}

pub enum LiveEvent {
    Started(LiveInfo),
    Status(LiveStatus),
}

fn names(devices: &[cpal::Device]) -> Vec<String> {
    devices
        .iter()
        .map(|d| d.name().unwrap_or_else(|_| "?".into()))
        .collect()
}

/// The audio devices as the options name them.
#[derive(Clone, Debug, Default)]
pub struct AudioDevices {
    pub inputs: Vec<String>,
    pub default_input: Option<String>,
    pub outputs: Vec<String>,
    pub default_output: Option<String>,
    /// (playback side, recording side, whether it is a plain cable) of each
    /// virtual cable `as_microphone` can use.
    pub cables: Vec<(String, String, bool)>,
}

pub fn audio_devices() -> Result<AudioDevices> {
    let host = cpal::default_host();
    #[cfg(windows)]
    let cables = crate::winmic::cables()
        .map(|c| {
            c.into_iter()
                .map(|c| (c.render.name, c.capture.name, c.passthrough))
                .collect()
        })
        .unwrap_or_default();
    #[cfg(not(windows))]
    let cables = vec![];
    Ok(AudioDevices {
        inputs: names(&host.input_devices()?.collect::<Vec<_>>()),
        default_input: host.default_input_device().and_then(|d| d.name().ok()),
        outputs: names(&host.output_devices()?.collect::<Vec<_>>()),
        default_output: host.default_output_device().and_then(|d| d.name().ok()),
        cables,
    })
}

/// Prints the audio devices, numbered as `--input-device`/`--output-device` take them.
pub fn list_audio_devices() -> Result<()> {
    let d = audio_devices()?;
    println!("input devices:");
    for (i, n) in d.inputs.iter().enumerate() {
        println!(
            "  {i}: {n}{}",
            if Some(n) == d.default_input.as_ref() {
                " (default)"
            } else {
                ""
            }
        );
    }
    println!("output devices:");
    for (i, n) in d.outputs.iter().enumerate() {
        println!(
            "  {i}: {n}{}",
            if Some(n) == d.default_output.as_ref() {
                " (default)"
            } else {
                ""
            }
        );
    }
    if cfg!(windows) {
        if d.cables.is_empty() {
            println!("virtual cables: none (--as-microphone needs one, for example VB-CABLE)");
        } else {
            println!("virtual cables (--as-microphone):");
            for (render, capture, plain) in &d.cables {
                let kind = if *plain {
                    ""
                } else {
                    " (a mixer: only with --output-device)"
                };
                println!("  play into \"{render}\", recorded as \"{capture}\"{kind}");
            }
        }
    }
    Ok(())
}

/// What a device spec names: nothing or "default", an index, or part of a name.
enum Spec {
    Default,
    Index(usize),
    Name(String),
}

fn parse_spec(spec: Option<&str>) -> Spec {
    let spec = spec.unwrap_or("default").trim();
    if spec.is_empty() || spec.eq_ignore_ascii_case("default") {
        Spec::Default
    } else if let Ok(i) = spec.parse::<usize>() {
        Spec::Index(i)
    } else {
        Spec::Name(spec.to_lowercase())
    }
}

/// The position of the name `wanted` (lower case) names: an exact match
/// first, else the first that contains it.
fn find_name(listed: &[String], wanted: &str) -> Option<usize> {
    listed
        .iter()
        .position(|n| n.to_lowercase() == wanted)
        .or_else(|| {
            listed
                .iter()
                .position(|n| n.to_lowercase().contains(wanted))
        })
}

/// Picks a device by "default", index or (case-insensitive) part of its name.
fn pick(
    devices: Vec<cpal::Device>,
    default: Option<cpal::Device>,
    spec: Option<&str>,
    kind: &str,
) -> Result<cpal::Device> {
    let listed = names(&devices);
    let index = match parse_spec(spec) {
        Spec::Default => {
            return default.ok_or_else(|| anyhow!("there is no default {kind} device"))
        }
        Spec::Index(i) if i < listed.len() => i,
        Spec::Index(i) => bail!("{kind} device {i} does not exist ({} found)", listed.len()),
        Spec::Name(wanted) => match find_name(&listed, &wanted) {
            Some(i) => i,
            None => bail!(
                "no {kind} device matches {wanted:?}; found: {}",
                listed.join("; ")
            ),
        },
    };
    Ok(devices.into_iter().nth(index).unwrap())
}

/// The cable `--as-microphone` plays into: the one `--output-device` names
/// (by index of the output listing or by name), else the only pass-through
/// cable installed.
#[cfg(windows)]
fn choose_cable(
    cables: &[crate::winmic::Cable],
    output: Option<&str>,
    outputs: &[String],
) -> Result<crate::winmic::Cable> {
    const NEED: &str = "Windows only lets a driver create a microphone: install a virtual audio cable (for example VB-CABLE, https://vb-audio.com/Cable/), then run this again. Without one, --output-device plays the isolated voice on any playback device.";
    let render: Vec<String> = cables.iter().map(|c| c.render.name.clone()).collect();
    match parse_spec(output) {
        Spec::Index(i) => {
            let Some(name) = outputs.get(i) else { bail!("output device {i} does not exist ({} found)", outputs.len()) };
            match cables.iter().find(|c| &c.render.name == name) {
                Some(c) => Ok(c.clone()),
                None => bail!("output device {i} ({name}) is not a virtual cable's playback side. {NEED}"),
            }
        }
        Spec::Name(wanted) => match find_name(&render, &wanted) {
            Some(i) => Ok(cables[i].clone()),
            None => bail!("--as-microphone needs a virtual audio cable, and none matches --output-device. {NEED}"),
        },
        Spec::Default => {
            let plain: Vec<&crate::winmic::Cable> = cables.iter().filter(|c| c.passthrough).collect();
            match plain.as_slice() {
                [only] => Ok((*only).clone()),
                [] if cables.is_empty() => bail!("--as-microphone needs a virtual audio cable, and none is installed. {NEED}"),
                [] => bail!(
                    "--as-microphone found only a mixer's endpoints ({}), which are not a plain cable: name one with --output-device to use it anyway, or install VB-CABLE.",
                    render.join("; ")
                ),
                several => match several.iter().find(|c| c.render.name.to_lowercase().starts_with("cable input")) {
                    Some(c) => Ok((*c).clone()),
                    None => bail!("several virtual cables are installed ({}): choose one with --output-device.", render.join("; ")),
                },
            }
        }
    }
}

struct Playback {
    queue: VecDeque<f32>,
    primed: bool,
    /// Whether anything was played yet: what is trimmed before that was
    /// never due, and is not a loss.
    played: bool,
}

/// Fills one playback buffer of `channels` interleaved channels from the queue.
fn fill<T: Copy>(
    out: &mut [T],
    channels: usize,
    shared: &Mutex<Playback>,
    prebuffer: &AtomicUsize,
    underruns: &AtomicUsize,
    callbacks: &AtomicUsize,
    convert: impl Fn(f32) -> T,
) {
    callbacks.fetch_add(1, Ordering::Relaxed);
    let mut p = shared.lock().unwrap_or_else(|e| e.into_inner());
    if !p.primed && p.queue.len() >= prebuffer.load(Ordering::Relaxed) {
        p.primed = true;
        p.played = true;
    }
    for frame in out.chunks_mut(channels) {
        let sample = if p.primed {
            match p.queue.pop_front() {
                Some(s) => s,
                None => {
                    p.primed = false;
                    underruns.fetch_add(1, Ordering::Relaxed);
                    0.0
                }
            }
        } else {
            0.0
        };
        frame.iter_mut().for_each(|v| *v = convert(sample));
    }
}

/// A playback stream of `device` in its default format, fed from `shared`.
#[allow(clippy::too_many_arguments)]
fn playback_stream(
    device: &cpal::Device,
    config: &cpal::SupportedStreamConfig,
    shared: Arc<Mutex<Playback>>,
    prebuffer: Arc<AtomicUsize>,
    underruns: Arc<AtomicUsize>,
    callbacks: Arc<AtomicUsize>,
    on_error: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<cpal::Stream> {
    let channels = config.channels() as usize;
    let (s, u, c, p) = (shared, underruns, callbacks, prebuffer);
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => device.build_output_stream(
            &config.config(),
            move |d: &mut [f32], _: &cpal::OutputCallbackInfo| {
                fill(d, channels, &s, &p, &u, &c, |v| v)
            },
            on_error,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_output_stream(
            &config.config(),
            move |d: &mut [i16], _: &cpal::OutputCallbackInfo| {
                fill(d, channels, &s, &p, &u, &c, |v| {
                    (v.clamp(-1.0, 1.0) * 32767.0) as i16
                })
            },
            on_error,
            None,
        ),
        cpal::SampleFormat::U16 => device.build_output_stream(
            &config.config(),
            move |d: &mut [u16], _: &cpal::OutputCallbackInfo| {
                fill(d, channels, &s, &p, &u, &c, |v| {
                    ((v.clamp(-1.0, 1.0) * 32767.0) + 32768.0) as u16
                })
            },
            on_error,
            None,
        ),
        other => bail!("the device's sample format {other:?} is not supported"),
    }?;
    Ok(stream)
}

/// How often a listening device that is away is looked for again. Looking
/// lists the playback devices, which takes the loop a few milliseconds.
const MONITOR_RETRY: Duration = Duration::from_secs(5);

/// A second playback of the session's output, on a device to listen on. It
/// is a convenience: when its device is away or fails, the session goes on
/// without it and looks for it again every `MONITOR_RETRY`.
struct Monitor {
    /// What was asked for, to notice when another device is.
    spec: String,
    _stream: cpal::Stream,
    shared: Arc<Mutex<Playback>>,
    prebuffer: Arc<AtomicUsize>,
    to_device: StreamResampler,
    rate: usize,
    failed: Arc<AtomicBool>,
}

impl Monitor {
    /// Opens the device `spec` names (empty: the default playback device).
    /// `taken` is the session's own output, which is not listened on twice.
    fn open(spec: &str, taken: &str, model_rate: usize) -> Result<Monitor> {
        let host = cpal::default_host();
        let device = pick(
            host.output_devices()?.collect(),
            host.default_output_device(),
            Some(spec),
            "listening",
        )?;
        let name = device.name().unwrap_or_default();
        if name == taken {
            bail!("the listening device is the session's own output ({name})");
        }
        let config = device
            .default_output_config()
            .context("the listening device offers no playback format")?;
        let rate = config.sample_rate().0 as usize;
        let shared = Arc::new(Mutex::new(Playback {
            queue: VecDeque::new(),
            primed: false,
            played: false,
        }));
        let prebuffer = Arc::new(AtomicUsize::new(0));
        let failed = Arc::new(AtomicBool::new(false));
        let flag = failed.clone();
        let stream = playback_stream(
            &device,
            &config,
            shared.clone(),
            prebuffer.clone(),
            Arc::default(),
            Arc::default(),
            move |_| flag.store(true, Ordering::Relaxed),
        )
        .with_context(|| format!("opening the listening device {name}"))?;
        stream.play()?;
        Ok(Monitor {
            spec: spec.to_string(),
            _stream: stream,
            shared,
            prebuffer,
            to_device: StreamResampler::new(model_rate, rate),
            rate,
            failed,
        })
    }

    /// Queues `voice` (at the model's rate) at `volume`, behind a cushion of
    /// `cushion_seconds`.
    fn play(&mut self, voice: &[f32], volume: f32, cushion_seconds: f64) {
        let prebuffer = (cushion_seconds * self.rate as f64) as usize;
        self.prebuffer.store(prebuffer, Ordering::Relaxed);
        let mut samples = self.to_device.push(voice);
        samples.iter_mut().for_each(|v| *v *= volume);
        let slack = (QUEUE_SLACK_SECONDS * self.rate as f64) as usize;
        let mut p = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        enqueue(&mut p, samples, prebuffer, slack);
    }
}

/// Whether to open the listening device now: it is asked for, it is not
/// open, and either it was never tried or the last try is old enough.
fn monitor_due(wanted: bool, open: bool, last_try: Option<Duration>) -> bool {
    wanted && !open && last_try.is_none_or(|t| t >= MONITOR_RETRY)
}

/// Queues new output, keeping the queue near its target depth. Returns the
/// samples dropped to do so.
fn enqueue(p: &mut Playback, samples: Vec<f32>, prebuffer: usize, slack: usize) -> usize {
    p.queue.extend(samples);
    let len = p.queue.len();
    // Playback is silent (not started, or it ran dry during a stall): what
    // piled up beyond the cushion would stay as delay for good, so only the
    // newest cushion is kept. Otherwise trim only past the high-water mark.
    let limit = if p.primed {
        prebuffer + slack
    } else {
        prebuffer + slack / 4
    };
    if len > limit {
        let extra = len - prebuffer;
        p.queue.drain(..extra);
        // before the first sample is played this is the start-up settling
        // on its cushion (chunks longer than the slack arrive two deep)
        return if p.played { extra } else { 0 };
    }
    0
}

/// The chunk, in frames, to go on with after an interval at `load`: it
/// doubles when the processor is close to falling behind (or did), and
/// halves when half the chunk would still leave room.
fn adapt(frames: usize, min_frames: usize, max_frames: usize, load: f64, dropped: bool) -> usize {
    if (dropped || load > GROW_ABOVE) && frames < max_frames {
        (frames * 2).min(max_frames)
    } else if !dropped && load < SHRINK_BELOW && frames / 2 >= min_frames.max(1) {
        frames / 2
    } else {
        frames
    }
}

/// The input to drop before the next step: when more is waiting than
/// `room` (one chunk plus what the playback cushion absorbs), everything
/// but the newest chunk.
fn stall_excess(pending: usize, chunk: usize, room: usize) -> usize {
    if pending > room {
        pending - chunk
    } else {
        0
    }
}

/// Dropped input with the processor near or past real time is "too slow";
/// dropped input after a single stall, a gap or trimmed output is "uneven".
fn verdict(load: f64, dropped_input: bool, uneven: bool) -> Verdict {
    if dropped_input && load >= 0.95 {
        Verdict::TooSlow
    } else if dropped_input || uneven {
        Verdict::Uneven
    } else {
        Verdict::Ok
    }
}

fn mono<T: Copy>(data: &[T], channels: usize, convert: impl Fn(T) -> f32) -> Vec<f32> {
    data.chunks(channels)
        .map(|f| f.iter().map(|&v| convert(v)).sum::<f32>() / channels as f32)
        .collect()
}

fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// Runs the live session until `stop` is set or `opts.seconds` pass,
/// reporting through `on_event`.
pub fn run(
    engine: &Engine,
    opts: &LiveOptions,
    stop: Arc<AtomicBool>,
    on_event: &mut dyn FnMut(LiveEvent),
) -> Result<()> {
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    // a run that was killed while it held the default microphone left it switched
    #[cfg(windows)]
    if crate::winmic::recover() {
        eprintln!("restored the default microphone a previous session left switched");
    }
    let host = cpal::default_host();
    // the audio comes from a microphone or, to try a set-up, from a file
    let mut file = match &opts.input_file {
        Some(path) => {
            let (samples, rate) = crate::audio::load_audio(path)?;
            if samples.is_empty() {
                bail!("{path} holds no audio");
            }
            Some((samples, rate))
        }
        None => None,
    };
    let input = match file {
        Some(_) => None,
        None => Some(pick(
            host.input_devices()?.collect(),
            host.default_input_device(),
            opts.input.as_deref(),
            "input",
        )?),
    };
    let input_name = match (&opts.input_file, &input) {
        (Some(path), _) => format!("{path} (file, looped)"),
        (None, Some(device)) => device.name().unwrap_or_default(),
        (None, None) => String::new(),
    };
    let outputs: Vec<cpal::Device> = host.output_devices()?.collect();
    let output_names = names(&outputs);

    #[cfg(windows)]
    let cable = if opts.as_microphone {
        let c = choose_cable(
            &crate::winmic::cables()?,
            opts.output.as_deref(),
            &output_names,
        )?;
        if input_name == c.capture.name {
            bail!("the input device is the virtual cable itself ({input_name}): choose your real microphone as the input device.");
        }
        if output_names.iter().filter(|n| **n == c.render.name).count() > 1 {
            bail!("two playback devices are named \"{}\": rename one in the Sound settings so the cable can be told apart.", c.render.name);
        }
        Some(c)
    } else {
        None
    };
    #[cfg(not(windows))]
    if opts.as_microphone {
        bail!("--as-microphone is implemented on Windows only; elsewhere create a virtual sink (PipeWire or PulseAudio null sink) and pass it as --output-device.");
    }
    #[cfg(windows)]
    let output_spec = cable
        .as_ref()
        .map(|c| c.render.name.clone())
        .or_else(|| opts.output.clone());
    #[cfg(not(windows))]
    let output_spec = opts.output.clone();
    let Some(output_spec) = output_spec else {
        bail!("the live mode needs an output device (a name, an index or \"default\") or --as-microphone");
    };
    let output = pick(
        outputs,
        host.default_output_device(),
        Some(&output_spec),
        "output",
    )?;
    let output_name = output.name().unwrap_or_default();

    let in_config = match &input {
        Some(device) => Some(
            device
                .default_input_config()
                .context("the input device offers no capture format")?,
        ),
        None => None,
    };
    let out_config = output
        .default_output_config()
        .context("the output device offers no playback format")?;
    let (in_rate, in_channels) = match (&in_config, &file) {
        (Some(c), _) => (c.sample_rate().0 as usize, c.channels() as usize),
        (None, Some((_, rate))) => (*rate, 1),
        (None, None) => bail!("the live mode has no input"),
    };
    let (out_rate, out_channels) = (
        out_config.sample_rate().0 as usize,
        out_config.channels() as usize,
    );
    let model_rate = engine.sample_rate();
    let hop = engine.frame_samples();

    // how much audio is processed at a time, in frames of the model
    let max_frames = engine.max_chunk_frames().max(1);
    let frame_ms = 1000.0 * hop as f64 / model_rate as f64;
    let pinned = opts
        .chunk_ms
        .map(|ms| ((ms / frame_ms).round() as usize).clamp(1, max_frames));
    let min_frames =
        ((opts.gpu_use.min_chunk_ms() / frame_ms).round() as usize).clamp(1, max_frames);
    let mut chunk_frames = pinned.unwrap_or(2.clamp(min_frames, max_frames));
    let chunk_input = |frames: usize| (frames * hop * in_rate).div_ceil(model_rate);
    let cushion = |frames: usize| {
        ((frames as f64 * frame_ms / 1000.0 + CUSHION_SECONDS) * out_rate as f64) as usize
    };

    // a stream that dies reports here, and the loop ends the session
    let failed: Arc<Mutex<Option<String>>> = Arc::default();
    let on_error = |which: &'static str| {
        let failed = failed.clone();
        move |e: cpal::StreamError| {
            *failed.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(format!("the {which} device stopped: {e}"));
        }
    };

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let mut file_feed = None;
    let capture: Option<cpal::Stream> = if let (Some(input), Some(in_config)) = (&input, &in_config)
    {
        let config = in_config.config();
        let stream = match in_config.sample_format() {
            cpal::SampleFormat::F32 => input.build_input_stream(
                &config,
                move |d: &[f32], _: &cpal::InputCallbackInfo| {
                    let _ = tx.send(mono(d, in_channels, |v| v));
                },
                on_error("input"),
                None,
            ),
            cpal::SampleFormat::I16 => input.build_input_stream(
                &config,
                move |d: &[i16], _: &cpal::InputCallbackInfo| {
                    let _ = tx.send(mono(d, in_channels, |v| v as f32 / 32768.0));
                },
                on_error("input"),
                None,
            ),
            cpal::SampleFormat::U16 => input.build_input_stream(
                &config,
                move |d: &[u16], _: &cpal::InputCallbackInfo| {
                    let _ = tx.send(mono(d, in_channels, |v| (v as f32 - 32768.0) / 32768.0));
                },
                on_error("input"),
                None,
            ),
            other => bail!("the input device's sample format {other:?} is not supported"),
        }
        .with_context(|| format!("opening the input device {input_name}"))?;
        Some(stream)
    } else {
        file_feed = Some(tx);
        None
    };

    let shared = Arc::new(Mutex::new(Playback {
        queue: VecDeque::new(),
        primed: false,
        played: false,
    }));
    let underruns = Arc::new(AtomicUsize::new(0));
    let callbacks = Arc::new(AtomicUsize::new(0));
    let prebuffer = Arc::new(AtomicUsize::new(cushion(chunk_frames)));
    let slack = (QUEUE_SLACK_SECONDS * out_rate as f64) as usize;
    let playback = playback_stream(
        &output,
        &out_config,
        shared.clone(),
        prebuffer.clone(),
        underruns.clone(),
        callbacks.clone(),
        on_error("output"),
    )
    .with_context(|| format!("opening the output device {output_name}"))?;
    // listening to the output on a second device, when the controls ask
    let mut monitor: Option<Monitor> = None;
    let mut monitor_tried: Option<(String, Instant)> = None;
    let output_device_name = output_name.clone();

    // the first blocks of a session pay for allocations and kernel start-up:
    // spend that before any audio is waiting
    engine.warm_up()?;
    let mut session = engine.stream()?;
    let mut removed = Removed::new(session.lead_samples());
    let mut interpreter: Option<crate::interp::Interpreter> = None;
    let mut to_model = StreamResampler::new(in_rate, model_rate);
    let mut to_device = StreamResampler::new(model_rate, out_rate);
    // a stop requested during start-up ends here: the devices close without
    // the default microphone ever having been switched
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }

    // the default microphone changes only once both devices opened, and is
    // put back when this guard drops, however the session ends
    #[cfg(windows)]
    let _microphone = match &cable {
        Some(c) => Some(crate::winmic::DefaultMicrophone::switch_to(&c.capture)?),
        None => None,
    };
    #[cfg(windows)]
    let microphone = cable.as_ref().map(|c| c.capture.name.clone());
    #[cfg(not(windows))]
    let microphone = None;

    let feeding = Arc::new(AtomicBool::new(true));
    match (&capture, file.take(), file_feed.take()) {
        (Some(stream), _, _) => stream.play()?,
        (None, Some((samples, rate)), Some(feed)) => {
            // the file, looped, 10 ms at a time at the pace of real time
            let feeding = feeding.clone();
            std::thread::spawn(move || {
                let step = (rate / 100).max(1);
                let begun = Instant::now();
                let (mut at, mut sent) = (0usize, 0usize);
                while feeding.load(Ordering::Relaxed) {
                    let due = sent as f64 / rate as f64 - begun.elapsed().as_secs_f64();
                    if due > 0.0 {
                        std::thread::sleep(Duration::from_secs_f64(due));
                    }
                    let chunk: Vec<f32> = (0..step)
                        .map(|i| samples[(at + i) % samples.len()])
                        .collect();
                    at = (at + step) % samples.len();
                    sent += step;
                    if feed.send(chunk).is_err() {
                        break;
                    }
                }
            });
        }
        _ => bail!("the live mode has no input"),
    }
    playback.play()?;
    on_event(LiveEvent::Started(LiveInfo {
        input: input_name,
        input_rate: in_rate,
        input_channels: in_channels,
        output: output_name,
        output_rate: out_rate,
        output_channels: out_channels,
        processor: engine.processor(),
        algorithmic_latency_ms: 1000.0 * session.latency_samples() as f64 / model_rate as f64,
        microphone,
    }));

    let started = Instant::now();
    // how much more than one chunk may wait before it counts as a stall
    let stall_room = |frames: usize| {
        2 * chunk_input(frames) + ((CUSHION_SECONDS + STALL_SECONDS) * in_rate as f64) as usize
    };
    let mut pending: Vec<f32> = vec![];
    // totals of the reporting interval, and of the adaptation interval
    let (mut busy, mut heard, mut dropped_in, mut dropped_out, mut gaps) =
        (Duration::ZERO, 0usize, 0usize, 0usize, 0usize);
    let (mut in_peak, mut out_peak) = (0f32, 0f32);
    let mut listening: Option<bool> = None;
    let (mut busy_a, mut heard_a, mut dropped_a) = (Duration::ZERO, 0usize, false);
    let mut last_report = Instant::now();
    let mut last_adapt = Instant::now();
    let mut last_input = Instant::now();
    let mut last_callbacks = 0;
    while !stop.load(Ordering::Relaxed)
        && opts
            .seconds
            .is_none_or(|s| started.elapsed().as_secs_f64() < s)
    {
        if let Some(message) = failed.lock().unwrap_or_else(|e| e.into_inner()).take() {
            bail!(message);
        }
        // wait for audio only while there is not a chunk to work on
        if pending.len() < chunk_input(chunk_frames) {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(c) => {
                    pending.extend(c);
                    last_input = Instant::now();
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if last_input.elapsed() > INPUT_TIMEOUT {
                        bail!(
                            "the input device delivered no audio for {} s",
                            INPUT_TIMEOUT.as_secs()
                        );
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    bail!("the input device stopped delivering audio")
                }
            }
        }
        while let Ok(more) = rx.try_recv() {
            pending.extend(more);
            last_input = Instant::now();
        }
        if pending.len() >= chunk_input(chunk_frames) {
            // after a stall, or when the processor is too slow, the oldest
            // input goes: the delay is back to normal at once, and no time is
            // spent on audio that would arrive too late to be played
            let excess = stall_excess(
                pending.len(),
                chunk_input(chunk_frames),
                stall_room(chunk_frames),
            );
            if excess > 0 {
                pending.drain(..excess);
                dropped_in += excess;
                dropped_a = true;
            }
            // at most one block of the model per step, so that a step never
            // takes much longer than a block and the output arrives evenly
            let take = pending.len().min(chunk_input(max_frames));
            let chunk: Vec<f32> = pending.drain(..take).collect();
            let t = Instant::now();
            let at_model = to_model.push(&chunk);
            let voice = session.push_mono(&at_model)?;
            let lined_up = removed.feed(&at_model, &voice);
            // what is sent on: the voice, or what the controls make of it
            let controls = &opts.controls;
            let sent = shape(
                voice,
                lined_up,
                controls.intensity(),
                controls.bypass(),
                controls.muted(),
            );
            // the interpreter, when on, takes what would be sent and gives
            // the translation spoken instead; it is made when turned on and
            // dropped, with its models, when turned off
            // asked for another language: it is made again, with that
            // language's models
            if interpreter
                .as_ref()
                .is_some_and(|i| i.to() != controls.interpreter.to())
            {
                interpreter = None;
            }
            let mut sent = match (controls.interpreter.on(), &mut interpreter) {
                (true, Some(interpreter)) => interpreter.exchange(sent),
                (true, None) => {
                    interpreter = Some(crate::interp::Interpreter::start(
                        crate::interp::pieces::folder(),
                        model_rate,
                        controls.interpreter.clone(),
                    ));
                    sent
                }
                (false, Some(_)) => {
                    interpreter = None;
                    sent
                }
                (false, None) => sent,
            };
            // Mute silences what the interpreter is saying, too
            if interpreter.is_some() && controls.muted() {
                sent.fill(0.0);
            }
            let at_device = to_device.push(&sent);
            let spent = t.elapsed();
            // the listening device follows the controls: opened when asked
            // for, dropped when not, when another is asked for or when it
            // failed, and looked for again from time to time while away
            let wanted = opts.controls.monitor();
            if monitor.as_ref().is_some_and(|m| {
                wanted.as_deref() != Some(m.spec.as_str()) || m.failed.load(Ordering::Relaxed)
            }) {
                monitor = None;
            }
            if let Some(spec) = &wanted {
                let last_try = monitor_tried
                    .as_ref()
                    .filter(|(tried, _)| tried == spec)
                    .map(|(_, at)| at.elapsed());
                if monitor_due(true, monitor.is_some(), last_try) {
                    monitor_tried = Some((spec.clone(), Instant::now()));
                    monitor = Monitor::open(spec, &output_device_name, model_rate).ok();
                }
            }
            if let Some(m) = &mut monitor {
                let cushion = chunk_frames as f64 * frame_ms / 1000.0 + CUSHION_SECONDS;
                m.play(&sent, opts.controls.monitor_volume(), cushion);
            }
            listening = wanted.map(|_| monitor.is_some());
            busy += spent;
            busy_a += spent;
            heard += chunk.len();
            heard_a += chunk.len();
            in_peak = in_peak.max(peak(&chunk));
            out_peak = out_peak.max(peak(&at_device));
            let mut p = shared.lock().unwrap_or_else(|e| e.into_inner());
            dropped_out += enqueue(&mut p, at_device, prebuffer.load(Ordering::Relaxed), slack);
        }
        if last_adapt.elapsed() >= ADAPT_EVERY {
            let played = callbacks.load(Ordering::Relaxed);
            if played == last_callbacks {
                bail!("the output device stopped asking for audio");
            }
            last_callbacks = played;
            if pinned.is_none() && heard_a > 0 {
                let load = busy_a.as_secs_f64() / (heard_a as f64 / in_rate as f64);
                let next = adapt(chunk_frames, min_frames, max_frames, load, dropped_a);
                if next != chunk_frames {
                    chunk_frames = next;
                    prebuffer.store(cushion(next), Ordering::Relaxed);
                }
            }
            (busy_a, heard_a, dropped_a) = (Duration::ZERO, 0, false);
            last_adapt = Instant::now();
        }
        if last_report.elapsed() >= opts.status_every {
            gaps += underruns.swap(0, Ordering::Relaxed);
            let audio = heard as f64 / in_rate as f64;
            let load = if audio > 0.0 {
                busy.as_secs_f64() / audio
            } else {
                0.0
            };
            let depth = shared.lock().unwrap_or_else(|e| e.into_inner()).queue.len();
            on_event(LiveEvent::Status(LiveStatus {
                load,
                queue_ms: 1000.0 * depth as f64 / out_rate as f64,
                chunk_ms: chunk_frames as f64 * frame_ms,
                gaps,
                dropped_input_s: dropped_in as f64 / in_rate as f64,
                dropped_output_s: dropped_out as f64 / out_rate as f64,
                input_peak: in_peak,
                output_peak: out_peak,
                removed_rms: removed.take_rms(),
                listening,
                verdict: verdict(load, dropped_in > 0, gaps > 0 || dropped_out > 0),
            }));
            (busy, heard, dropped_in, dropped_out, gaps) = (Duration::ZERO, 0, 0, 0, 0);
            (in_peak, out_peak) = (0.0, 0.0);
            last_report = Instant::now();
        }
    }
    feeding.store(false, Ordering::Relaxed);
    drop(capture);
    drop(playback);
    drop(monitor);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn playback(queued: usize, primed: bool) -> Playback {
        Playback {
            queue: std::iter::repeat_n(0.0, queued).collect(),
            primed,
            played: true,
        }
    }

    #[test]
    fn what_was_removed_is_the_input_minus_the_voice_at_the_streams_delay() {
        // a stream three samples late that halves its input
        let x: Vec<f32> = (1..=10).map(|i| i as f32).collect();
        let mut y = vec![0.0; 3];
        y.extend(x.iter().map(|v| v / 2.0));
        let mut removed = Removed::new(3);
        // in pieces that do not line up: 4 in and 2 out, then the rest
        removed.feed(&x[..4], &y[..2]);
        assert_eq!(removed.take_rms(), 0.0);
        removed.feed(&x[4..], &y[2..10]);

        // the voice of inputs 1 to 7 has come out: half of each was removed
        let want = ((1..=7).map(|i| (i as f64 / 2.0).powi(2)).sum::<f64>() / 7.0).sqrt();
        assert!((removed.take_rms() as f64 - want).abs() < 1e-6);
        // a new start, and a stream that changes nothing removes nothing
        assert_eq!(removed.take_rms(), 0.0);
        let mut untouched = Removed::new(0);
        untouched.feed(&x, &x);
        assert_eq!(untouched.take_rms(), 0.0);
    }

    #[test]
    fn a_listening_device_is_opened_when_asked_and_retried_while_away() {
        let (never, recent, old) = (None, Some(Duration::from_secs(1)), Some(MONITOR_RETRY));
        // asked for and never tried, or tried long enough ago
        assert!(monitor_due(true, false, never));
        assert!(monitor_due(true, false, old));
        // not while it is open, not right after a failed try, not unasked
        assert!(!monitor_due(true, true, never));
        assert!(!monitor_due(true, false, recent));
        assert!(!monitor_due(false, false, never));
    }

    #[test]
    fn the_controls_carry_the_listening_device_and_its_volume() {
        let c = LiveControls::default();
        assert_eq!((c.monitor(), c.monitor_volume()), (None, 1.0));
        c.set_monitor(Some(String::new()));
        c.set_monitor_volume(1.7);
        assert_eq!(
            (c.monitor(), c.monitor_volume()),
            (Some(String::new()), 1.0)
        );
        c.set_monitor_volume(0.25);
        c.set_monitor(None);
        assert_eq!((c.monitor(), c.monitor_volume()), (None, 0.25));
        assert!(!c.muted());
        c.set_muted(true);
        assert!(c.muted());
        assert_eq!((c.bypass(), c.intensity()), (false, 1.0));
        c.set_bypass(true);
        c.set_intensity(-0.5);
        assert_eq!((c.bypass(), c.intensity()), (true, 0.0));
    }

    #[test]
    fn at_full_intensity_the_output_is_the_voice_itself() {
        let voice = vec![0.25f32, -0.5, 0.123_456_79, 1e-7, -0.999];
        let input = vec![0.5f32, 0.5, -0.75, 0.3, 0.1];
        // the same samples, bit for bit: what the session sent before
        let out = shape(voice.clone(), input.clone(), 1.0, false, false);
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            voice.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // none of the removal: the input; half of it: half-way
        assert_eq!(
            shape(voice.clone(), input.clone(), 0.0, false, false),
            input
        );
        let half = shape(voice.clone(), input.clone(), 0.5, false, false);
        for ((h, v), x) in half.iter().zip(&voice).zip(&input) {
            assert!((h - (v + x) / 2.0).abs() < 1e-7);
        }
        // a quarter left in: voice + 0.25 * (input - voice)
        let most = shape(vec![0.0, 1.0], vec![1.0, 0.0], 0.75, false, false);
        assert_eq!(most, [0.25, 0.75]);
    }

    #[test]
    fn bypass_sends_the_input_and_mute_sends_silence() {
        let (voice, input) = (vec![0.1f32, 0.2, 0.3], vec![0.5f32, 0.6, 0.7]);
        assert_eq!(shape(voice.clone(), input.clone(), 1.0, true, false), input);
        assert_eq!(shape(voice.clone(), input.clone(), 0.3, true, false), input);
        // mute wins over both
        assert_eq!(
            shape(voice.clone(), input.clone(), 1.0, true, true),
            [0.0; 3]
        );
        assert_eq!(shape(voice, input, 0.5, false, true), [0.0; 3]);
    }

    #[test]
    fn the_input_comes_back_lined_up_with_the_voice() {
        // a stream three samples late: the voice of input k is sample k + 3
        let x: Vec<f32> = (1..=8).map(|i| i as f32).collect();
        let mut removed = Removed::new(3);
        // two samples out, both before the first input's voice
        assert_eq!(removed.feed(&x[..4], &[0.0, 0.0]), [0.0, 0.0]);
        // five more: one of the lead, then the inputs 1 to 4
        assert_eq!(removed.feed(&x[4..], &[0.0; 5]), [0.0, 1.0, 2.0, 3.0, 4.0]);
        // a stream that is not late at all
        let mut removed = Removed::new(0);
        assert_eq!(removed.feed(&x[..3], &[9.0, 9.0, 9.0]), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn a_stall_does_not_become_permanent_delay() {
        // playback ran dry during a 300 ms stall, then 300 ms arrive at once
        let (prebuffer, slack) = (1920, 9600);
        let mut p = playback(0, false);
        let dropped = enqueue(&mut p, vec![0.0; 14400], prebuffer, slack);
        assert_eq!(p.queue.len(), prebuffer);
        assert_eq!(dropped, 14400 - prebuffer);
    }

    #[test]
    fn steady_delivery_is_never_trimmed() {
        let (prebuffer, slack) = (1920, 9600);
        let mut p = playback(prebuffer, true);
        assert_eq!(enqueue(&mut p, vec![0.0; 1920], prebuffer, slack), 0);
        assert_eq!(p.queue.len(), 2 * prebuffer);
        // drift past the high-water mark is trimmed back to the cushion
        let mut p = playback(prebuffer + slack, true);
        assert!(enqueue(&mut p, vec![0.0; 480], prebuffer, slack) > 0);
        assert_eq!(p.queue.len(), prebuffer);
    }

    #[test]
    fn a_start_with_long_chunks_is_not_a_loss() {
        // 250 ms chunks at 48 kHz: the cushion is a chunk and 30 ms, so the
        // queue is two chunks deep before anything plays, and settles on the
        // cushion without that counting as dropped output
        let (prebuffer, slack) = (13_440, 9_600);
        let mut p = Playback {
            queue: VecDeque::new(),
            primed: false,
            played: false,
        };
        assert_eq!(enqueue(&mut p, vec![0.0; 12_000], prebuffer, slack), 0);
        assert_eq!(enqueue(&mut p, vec![0.0; 12_000], prebuffer, slack), 0);
        assert_eq!(p.queue.len(), prebuffer);
    }

    #[test]
    fn a_stall_drops_old_input_and_overload_is_named() {
        // 20 ms chunks at 48 kHz: one chunk is 960 samples, the room 2 * 960 + 80 ms
        let (chunk, room) = (960, 2 * 960 + 3840);
        assert_eq!(stall_excess(960, chunk, room), 0);
        assert_eq!(stall_excess(room, chunk, room), 0);
        // 300 ms piled up during a stall: all but the newest chunk goes
        assert_eq!(stall_excess(14400, chunk, room), 14400 - 960);
        // one stall at a low load is "uneven"; dropping at full load is "too slow"
        assert_eq!(verdict(0.5, true, false), Verdict::Uneven);
        assert_eq!(verdict(1.1, true, false), Verdict::TooSlow);
        assert_eq!(verdict(0.5, false, true), Verdict::Uneven);
        assert_eq!(verdict(0.5, false, false), Verdict::Ok);
    }

    #[test]
    fn the_chunk_follows_the_load() {
        // an idle processor: 20 ms chunks at 25% go down to 10 ms (about 50%), and stay
        assert_eq!(adapt(2, 1, 4, 0.25, false), 1);
        assert_eq!(adapt(1, 1, 4, 0.50, false), 1);
        // a shared processor: 10 ms chunks at 90% go up, 20 ms at 50% stay
        assert_eq!(adapt(1, 1, 4, 0.90, false), 2);
        assert_eq!(adapt(2, 1, 4, 0.50, false), 2);
        // dropped input grows the chunk whatever the average says, up to the block
        assert_eq!(adapt(2, 1, 4, 0.40, true), 4);
        assert_eq!(adapt(4, 1, 4, 1.50, true), 4);
        assert_eq!(adapt(4, 1, 4, 0.20, true), 4);
        assert_eq!(adapt(4, 1, 4, 0.20, false), 2);
        // a floor on the chunk (less processor use) holds at any load, and still grows
        assert_eq!(adapt(4, 4, 8, 0.05, false), 4);
        assert_eq!(adapt(8, 4, 8, 0.05, false), 4);
        assert_eq!(adapt(4, 4, 8, 0.90, false), 8);
        assert_eq!(adapt(8, 8, 8, 0.05, false), 8);
        assert_eq!(GpuUse::parse("economy"), Some(GpuUse::Economy));
        assert_eq!(GpuUse::parse("max-quality"), Some(GpuUse::MaxQuality));
        assert_eq!(GpuUse::parse("fast"), None);
        // the quality settings: a look-ahead of their own, or the other model
        assert_eq!(
            GpuUse::Quality.lookahead_frames(0),
            QUALITY_LOOKAHEAD_FRAMES
        );
        assert_eq!(GpuUse::Balanced.lookahead_frames(4), 4);
        assert!(GpuUse::MaxQuality.offline_windows() && !GpuUse::Quality.offline_windows());
        assert!(
            GpuUse::ALL
                .iter()
                .all(|g| g.needs_voice_isolator()
                    == matches!(g, GpuUse::Quality | GpuUse::MaxQuality))
        );
        assert!(GpuUse::ALL
            .iter()
            .all(|g| g.block_frames() as f64 * 10.0 >= g.min_chunk_ms()));
    }

    #[cfg(windows)]
    #[test]
    fn cable_choice_follows_the_output_spec() {
        use crate::winmic::{Cable, Endpoint};
        let ep = |n: &str| Endpoint {
            id: n.into(),
            name: n.into(),
        };
        let cable = |r: &str, c: &str, passthrough| Cable {
            render: ep(r),
            capture: ep(c),
            passthrough,
        };
        let vb = cable(
            "CABLE Input (VB-Audio Virtual Cable)",
            "CABLE Output (VB-Audio Virtual Cable)",
            true,
        );
        let vm = cable(
            "VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)",
            "VoiceMeeter Output (VB-Audio VoiceMeeter VAIO)",
            false,
        );
        let outputs = vec![
            "Speakers".to_string(),
            vm.render.name.clone(),
            vb.render.name.clone(),
        ];
        let both = [vm.clone(), vb.clone()];
        // no spec: the plain cable, never the mixer that enumerates first
        assert_eq!(
            choose_cable(&both, None, &outputs).unwrap().render.name,
            vb.render.name
        );
        assert_eq!(
            choose_cable(&both, Some("default"), &outputs)
                .unwrap()
                .render
                .name,
            vb.render.name
        );
        // by index of the output listing, and by name (the mixer only when named)
        assert_eq!(
            choose_cable(&both, Some("2"), &outputs)
                .unwrap()
                .render
                .name,
            vb.render.name
        );
        assert!(choose_cable(&both, Some("0"), &outputs).is_err());
        assert_eq!(
            choose_cable(&both, Some("voicemeeter"), &outputs)
                .unwrap()
                .render
                .name,
            vm.render.name
        );
        assert!(choose_cable(&[vm], None, &outputs).is_err());
        assert!(choose_cable(&[], None, &outputs).is_err());
    }
}
