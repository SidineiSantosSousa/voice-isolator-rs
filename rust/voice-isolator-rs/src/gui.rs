//! `voice-isolate-gui`: the live mode in a window, laid out like a
//! noise-suppression panel: input device, output device (or "use as the
//! Windows microphone"), processor, a start/stop button and what the
//! session is doing (levels, load, delay).
//!
//! The window only draws and collects choices; the session itself runs on
//! its own thread (`session.rs`), so closing the window ends it and puts the
//! default microphone back. Labels are in Portuguese or English, after the
//! system's language, with a switch in the corner.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[path = "gui/dialog.rs"]
mod dialog;
#[path = "gui/files.rs"]
mod files;
#[path = "gui/files_page.rs"]
mod files_page;
#[path = "gui/fonts.rs"]
mod fonts;
#[path = "gui/icon.rs"]
mod icon;
#[path = "gui/interpreter.rs"]
mod interpreter;
#[path = "gui/log.rs"]
mod log;
#[path = "gui/naming.rs"]
mod naming;
#[cfg(windows)]
#[path = "gui/notify.rs"]
mod notify;
#[path = "gui/options.rs"]
mod options;
#[cfg(windows)]
#[path = "gui/shell.rs"]
mod shell;
#[path = "gui/startup.rs"]
mod startup;
#[path = "gui/supervise.rs"]
mod supervise;
#[cfg(windows)]
#[path = "gui/win.rs"]
mod win;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, RichText};
use voice_isolator::backend::hip;
use voice_isolator::engine::EngineKind;
use voice_isolator::live::{
    self, AudioDevices, GpuUse, LiveControls, LiveEvent, LiveInfo, LiveOptions, LiveStatus, Verdict,
};
use voice_isolator::registry;
use voice_isolator::session::{LiveSession, SessionMessage, SessionSettings};

use icon::TrayState;
use options::{HotkeyAction, HotkeyError, Options};

const GREEN: Color32 = Color32::from_rgb(70, 190, 110);
const YELLOW: Color32 = Color32::from_rgb(230, 180, 60);
const RED: Color32 = Color32::from_rgb(225, 80, 70);
const LOOKAHEADS: [usize; 3] = [0, 2, 4];

/// Asks the window to draw again; it does nothing while the window is hidden.
type Wake = Arc<dyn Fn() + Send + Sync>;

/// The window's two pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Main,
    /// Isolating the voice of recordings and videos.
    Files,
    Options,
}

/// What the tray shows: its icon, its tooltip and the marks of its menu.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Debug, PartialEq)]
struct TrayView {
    state: TrayState,
    tooltip: String,
    portuguese: bool,
    /// A session is there (starting or running): the menu offers to end it.
    busy: bool,
    muted: bool,
    engine: EngineKind,
}

fn model_name(kind: EngineKind) -> &'static str {
    match kind {
        EngineKind::VoiceIsolator => "Voice Isolator",
        EngineKind::Dtln => "DTLN",
        EngineKind::DeepFilterNet => "DeepFilterNet3",
    }
}

enum Phase {
    Idle,
    /// The model is loading and the devices are opening.
    Starting,
    Running(Box<LiveInfo>),
    Failed(String),
    /// A session is wanted and what is named here is not there yet: it is
    /// looked for again every few seconds.
    Waiting(String),
    /// The session fell and is being brought back: another try is set for
    /// `at`.
    Retrying {
        error: String,
        at: Instant,
    },
}

struct Gui {
    portuguese: bool,
    /// The language of the settings file while a self-check shows another
    /// (`VOICE_ISOLATOR_GUI_SELFCHECK_LANG`): the one saved.
    saved_portuguese: Option<bool>,
    devices: AudioDevices,
    devices_error: Option<String>,
    /// (device spec, label) of each processor.
    processors: Vec<(String, String)>,
    /// The chosen input and output by name; empty for the system default.
    input: String,
    output: String,
    processor: usize,
    as_microphone: bool,
    lookahead: usize,
    gpu_use: GpuUse,
    engine: EngineKind,
    /// Also play the output on `listen_device` (empty: the default playback
    /// device) at `listen_volume`, to hear what applications get.
    listen: bool,
    listen_device: String,
    listen_volume: f32,
    /// What a running session reads as it goes: the listening device.
    controls: Arc<LiveControls>,
    session: Option<LiveSession>,
    phase: Phase,
    status: Option<LiveStatus>,
    /// The meters, falling slowly from their last peak.
    input_level: f32,
    /// The level of what the engine is taking out of the microphone.
    removed_level: f32,
    /// The same, in dB, for the bar's text; None when nothing is removed.
    removed_db: Option<f32>,
    self_check: Option<SelfCheck>,
    /// Since when the processor has been slower than real time, if it is.
    overloaded_since: Option<Instant>,
    /// The model to start again with, once the session being stopped ends.
    switch_to: Option<EngineKind>,
    /// How the program behaves as one that stays running.
    options: Options,
    page: Page,
    /// Send silence instead of the voice, without stopping the session.
    muted: bool,
    /// Asks the window to draw again when the session has news; None in tests.
    wake: Option<Wake>,
    /// Notifications to show, as (title, text): the tray's thread takes them.
    notices: Vec<(String, String)>,
    /// The specs of the processors that are there now; the chosen one stays
    /// in `processors` when it is not.
    available: Vec<String>,
    /// A session is asked for: running, starting, or waiting for a device.
    want_running: bool,
    /// When to try to start again, while waiting.
    next_attempt: Option<Instant>,
    /// The start was asked for by hand: the default microphone is taken as
    /// it is, not compared with the last session's.
    accept_default_input: bool,
    /// The microphone the last session used when the choice was "default".
    last_input: String,
    /// Whether Windows will start the program at sign-in, as the registry
    /// has it, and when that was last read.
    starts_with_windows: bool,
    startup_read: Option<Instant>,
    /// The start asked for by hand has not run yet: if it fails it is
    /// shown, not tried again.
    by_hand: bool,
    /// Failures in a row since a session last ran well.
    failures: usize,
    /// Since when the session has been running.
    running_since: Option<Instant>,
    /// The session fell, was said to, and is not back yet.
    down: bool,
    /// The lagging processor was told about.
    overload_told: bool,
    /// Send the microphone as it came, to hear what the filter changes.
    bypass: bool,
    /// Why each hotkey that is asked for is not in force, if it is not.
    hotkey_errors: [Option<HotkeyError>; 3],
    /// The state last written to the log: a line is written when it changes.
    logged: String,
    /// The state to show for a picture of the documentation, with made-up
    /// devices and no session (`VOICE_ISOLATOR_GUI_SELFCHECK_DEMO`).
    demo: Option<String>,
    /// The Files page: its queue and its choices.
    files: files_page::FileQueue,
    /// A file dialog owned by the window, for the Files page to clone; set
    /// at the first frame, from eframe's `Frame`.
    dialog_parent: Option<rfd::FileDialog>,
    /// Windows fonts added for names in Japanese, Chinese or Korean.
    fonts: fonts::Fallbacks,
    /// The interpreter: its switch and the fetch of its pieces.
    interpreter: interpreter::InterpreterState,
}

fn system_is_portuguese() -> bool {
    #[cfg(windows)]
    {
        // SAFETY: a call without arguments that returns a language id.
        let id = unsafe { windows::Win32::Globalization::GetUserDefaultUILanguage() };
        (id & 0x3ff) == 0x16
    }
    #[cfg(not(windows))]
    {
        std::env::var("LANG").is_ok_and(|l| l.starts_with("pt"))
    }
}

fn processors() -> Vec<(String, String)> {
    let mut list = vec![(
        "cpu".to_string(),
        format!(
            "CPU ({} threads)",
            std::thread::available_parallelism().map_or(1, |n| n.get())
        ),
    )];
    if let Ok(names) = hip::device_names() {
        for (i, n) in names.iter().enumerate() {
            list.push((format!("rocm:{i}"), format!("GPU {i} - {n}")));
        }
    }
    list
}

/// Where a session plays, and whether it becomes the Windows microphone.
/// A self-check fed from a file (`rehearsal`) never does: its audio is a
/// test recording, and applications listening to the microphone must not
/// get it. It plays into the cable and leaves the default microphone alone.
fn session_output(
    rehearsal: bool,
    cable: Option<&str>,
    as_microphone: bool,
    output: &str,
) -> (Option<String>, bool) {
    match (as_microphone, rehearsal, cable) {
        (true, true, Some(render)) => (Some(render.to_string()), false),
        (true, _, _) => (None, true),
        (false, _, _) => (Some(output.to_string()).filter(|s| !s.is_empty()), false),
    }
}

/// A level in [0, 1] in dB, when it is on the meter's scale (above -60 dB).
fn decibels(level: f32) -> Option<f32> {
    let db = 20.0 * level.max(1e-9).log10();
    (db > -60.0).then_some(db)
}

/// A peak in [0, 1] as a meter position: -60 dB to 0 dB.
fn meter(peak: f32) -> f32 {
    if peak <= 0.0 {
        return 0.0;
    }
    ((20.0 * peak.log10() + 60.0) / 60.0).clamp(0.0, 1.0)
}

fn settings_file() -> std::path::PathBuf {
    registry::cache_dir().join("gui-settings.txt")
}

impl Gui {
    fn with(
        devices: AudioDevices,
        devices_error: Option<String>,
        processors: Vec<(String, String)>,
    ) -> Gui {
        // a GPU when there is one; the cable as the microphone when there is one
        let processor = usize::from(processors.len() > 1);
        let cable = devices.cables.iter().any(|c| c.2);
        let files_processor = processors[processor.min(processors.len() - 1)].0.clone();
        Gui {
            files: files_page::FileQueue::new(files_processor),
            dialog_parent: None,
            fonts: fonts::Fallbacks::default(),
            interpreter: interpreter::InterpreterState::default(),
            available: processors.iter().map(|p| p.0.clone()).collect(),
            want_running: false,
            next_attempt: None,
            accept_default_input: false,
            last_input: String::new(),
            starts_with_windows: false,
            startup_read: None,
            by_hand: false,
            failures: 0,
            running_since: None,
            down: false,
            overload_told: false,
            bypass: false,
            hotkey_errors: [None; 3],
            logged: String::new(),
            demo: None,
            portuguese: system_is_portuguese(),
            saved_portuguese: None,
            output: devices.default_output.clone().unwrap_or_default(),
            devices,
            devices_error,
            processors,
            input: String::new(),
            processor,
            as_microphone: cable,
            lookahead: 0,
            gpu_use: GpuUse::default(),
            engine: EngineKind::default(),
            listen: false,
            listen_device: String::new(),
            listen_volume: 1.0,
            controls: Arc::default(),
            session: None,
            phase: Phase::Idle,
            status: None,
            input_level: 0.0,
            removed_level: 0.0,
            removed_db: None,
            self_check: None,
            overloaded_since: None,
            switch_to: None,
            options: Options::default(),
            page: Page::Main,
            muted: false,
            wake: None,
            notices: vec![],
        }
    }

    /// The window for a picture of the documentation: devices with generic
    /// names in place of the machine's, the state `demo` names, the language
    /// `VOICE_ISOLATOR_GUI_SELFCHECK_LANG` says. Nothing is read from the
    /// settings, nothing is saved, and no session is started.
    fn for_a_picture(demo: String) -> Gui {
        const MICROPHONE: &str = "Microphone (Wireless Headset)";
        const CABLE: (&str, &str) = (
            "CABLE Input (VB-Audio Virtual Cable)",
            "CABLE Output (VB-Audio Virtual Cable)",
        );
        let devices = AudioDevices {
            inputs: vec![MICROPHONE.into(), CABLE.1.into()],
            default_input: Some(MICROPHONE.into()),
            outputs: vec![
                "Headphones (Wireless Headset)".into(),
                CABLE.0.into(),
                "Speakers (High Definition Audio)".into(),
            ],
            default_output: Some("Headphones (Wireless Headset)".into()),
            cables: vec![(CABLE.0.into(), CABLE.1.into(), true)],
        };
        let processors = vec![
            ("cpu".to_string(), "CPU (16 threads)".to_string()),
            (
                "rocm:0".to_string(),
                "GPU 0 - AMD Radeon RX 7900 XT".to_string(),
            ),
            (
                "rocm:1".to_string(),
                "GPU 1 - AMD Radeon(TM) Graphics".to_string(),
            ),
        ];
        let mut gui = Gui::with(devices, None, processors);
        gui.portuguese =
            std::env::var("VOICE_ISOLATOR_GUI_SELFCHECK_LANG").is_ok_and(|l| l == "pt");
        gui.self_check = SelfCheck::from_env();
        match demo.as_str() {
            "running" => {
                gui.want_running = true;
                gui.listen = true;
                gui.listen_volume = 0.6;
            }
            "interpreter" => {
                gui.want_running = true;
                gui.interpreter.on = true;
                gui.interpreter.posed = Some(voice_isolator::interp::Report {
                    stage: voice_isolator::interp::Stage::Ready,
                    heard: "Bom dia, pessoal. Podemos começar a reunião?".into(),
                    said: "Good morning, everyone. Can we start the meeting?".into(),
                    sentences: 3,
                    dropped: 0,
                    waiting: 0.0,
                    voice: 8.0,
                });
            }
            "interpreter-ja" => {
                gui.want_running = true;
                gui.interpreter.on = true;
                gui.interpreter.to = voice_isolator::interp::Language::Japanese;
                gui.interpreter.posed = Some(voice_isolator::interp::Report {
                    stage: voice_isolator::interp::Stage::Ready,
                    heard: "Hoje eu quero mostrar como funciona o novo sistema.".into(),
                    said: "今日は、新しいシステムの仕組みをご紹介します。".into(),
                    sentences: 3,
                    dropped: 0,
                    waiting: 0.0,
                    voice: 8.0,
                });
            }
            "waiting" => {
                gui.want_running = true;
                gui.input = MICROPHONE.into();
                gui.devices.inputs.retain(|n| n != MICROPHONE);
                gui.devices.default_input = None;
            }
            "options" => {
                gui.page = Page::Options;
                gui.starts_with_windows = true;
                gui.options.auto_start = true;
                gui.options.hotkeys = ["Ctrl+Alt+L".into(), "Ctrl+Alt+M".into(), String::new()];
            }
            "files" => {
                use files::{Job, JobState};
                gui.page = Page::Files;
                gui.files.model = files_page::ModelState::Loaded(
                    EngineKind::VoiceIsolator,
                    files::Place::Gpu("rocm:0 (AMD Radeon RX 7900 XT)".into()),
                );
                let folder = PathBuf::from("C:/Users/Me/Videos");
                let job = |id, name: &str, state| Job {
                    id,
                    source: folder.join(name),
                    state,
                };
                gui.files.jobs = vec![
                    job(
                        0,
                        "WhatsApp Audio 2026-12-01.ogg",
                        JobState::Done {
                            voice: folder.join("WhatsApp Audio 2026-12-01_clean.wav"),
                            background: None,
                            took: 1.4,
                            seconds: 48.0,
                        },
                    ),
                    job(
                        1,
                        "Meeting recording.mp4",
                        JobState::Isolating {
                            done: 0.62,
                            seconds: 1834.0,
                        },
                    ),
                    job(2, "Podcast episode 12.m4a", JobState::Queued),
                    job(3, "Interview.webm", JobState::Queued),
                ];
            }
            _ => {}
        }
        gui.demo = Some(demo);
        gui
    }

    /// What a picture of the documentation shows of a session: set at every
    /// frame, since nothing is running to report it.
    fn pose(&mut self) {
        match self.demo.as_deref() {
            Some("running" | "interpreter" | "interpreter-ja") => {
                self.phase = Phase::Running(Box::new(LiveInfo {
                    input: "Microphone (Wireless Headset)".into(),
                    input_rate: 48_000,
                    input_channels: 1,
                    output: "CABLE Input (VB-Audio Virtual Cable)".into(),
                    output_rate: 48_000,
                    output_channels: 2,
                    processor: "rocm:0 (AMD Radeon RX 7900 XT)".into(),
                    algorithmic_latency_ms: 43.0,
                    microphone: Some("CABLE Output (VB-Audio Virtual Cable)".into()),
                }));
                self.status = Some(LiveStatus {
                    load: 0.24,
                    queue_ms: 62.0,
                    chunk_ms: 40.0,
                    gaps: 0,
                    dropped_input_s: 0.0,
                    dropped_output_s: 0.0,
                    input_peak: 0.25,
                    output_peak: 0.2,
                    removed_rms: 0.028,
                    listening: Some(true),
                    verdict: Verdict::Ok,
                });
                self.input_level = meter(0.25);
                self.removed_level = meter(0.028);
                self.removed_db = decibels(0.028);
            }
            Some("waiting") => {
                self.phase = Phase::Waiting("Microphone (Wireless Headset)".into());
            }
            _ => {}
        }
    }

    fn new() -> Gui {
        if let Some(demo) = std::env::var("VOICE_ISOLATOR_GUI_SELFCHECK_DEMO")
            .ok()
            .filter(|d| !d.is_empty())
        {
            return Gui::for_a_picture(demo);
        }
        // a session that Windows ended under it (a shutdown, a kill) left the
        // cable as the default microphone: put the real one back before the
        // devices are listed, not only when a session is started
        #[cfg(windows)]
        voice_isolator::winmic::recover();
        let (devices, error) = match live::audio_devices() {
            Ok(d) => (d, None),
            Err(e) => (AudioDevices::default(), Some(format!("{e:#}"))),
        };
        let mut gui = Gui::with(devices, error, processors());
        gui.load_settings();
        gui.self_check = SelfCheck::from_env();
        // the self-check may ask for a language, as the pictures do
        if gui.self_check.is_some() {
            if let Ok(lang) = std::env::var("VOICE_ISOLATOR_GUI_SELFCHECK_LANG") {
                gui.saved_portuguese = Some(gui.portuguese);
                gui.portuguese = lang == "pt";
            }
        }
        // the self-check pictures the page of options when asked to
        if gui.self_check.is_some()
            && std::env::var("VOICE_ISOLATOR_GUI_SELFCHECK_PAGE").is_ok_and(|p| p == "options")
        {
            gui.page = Page::Options;
        }
        // the program may have moved since it was set to start with Windows
        if gui.self_check.is_none() {
            let found = startup::registry::command();
            let wanted = gui.options.start_with_windows;
            if let Some(command) = startup::repair(wanted, &gui.run_command(), found.as_deref()) {
                startup::registry::write_command(&command);
            }
        }
        gui
    }

    fn tr(&self, pt: &'static str, en: &'static str) -> &'static str {
        if self.portuguese {
            pt
        } else {
            en
        }
    }

    fn load_settings(&mut self) {
        if let Ok(text) = std::fs::read_to_string(settings_file()) {
            self.read_settings(&text);
        }
    }

    /// Takes the lines of a settings file. A key that is not known (a file
    /// of a later version) is skipped, and one that is missing (a file of an
    /// earlier version) leaves its default.
    fn read_settings(&mut self, text: &str) {
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match key {
                // a device or a processor that is away now is still the
                // choice: at sign-in a headset, the cable or the GPU's driver
                // may be a moment late
                "input" => self.input = value.to_string(),
                "output" if !value.is_empty() => self.output = value.to_string(),
                "processor" => {
                    self.processor = match self.processors.iter().position(|p| p.0 == value) {
                        Some(i) => i,
                        None => {
                            let name = match value.strip_prefix("rocm:") {
                                Some(index) => format!("GPU {index}"),
                                None => value.to_string(),
                            };
                            self.processors.push((value.to_string(), name));
                            self.processors.len() - 1
                        }
                    };
                }
                "as_microphone" => self.as_microphone = value == "1",
                "last_input" => self.last_input = value.to_string(),
                "lookahead" => {
                    self.lookahead = value
                        .parse()
                        .ok()
                        .filter(|l| LOOKAHEADS.contains(l))
                        .unwrap_or(0)
                }
                "gpu_use" => self.gpu_use = GpuUse::parse(value).unwrap_or_default(),
                "engine" => self.engine = EngineKind::parse(value).unwrap_or_default(),
                "listen" => self.listen = value == "1",
                "interpret" => self.interpreter.on = value == "1",
                "interpret_to" => {
                    if let Some(to) = voice_isolator::interp::Language::parse(value) {
                        self.interpreter.to = to;
                    }
                }
                "interpret_voice" => {
                    if let Some(speaker) = value
                        .parse()
                        .ok()
                        .filter(|s| *s < voice_isolator::interp::SPEAKERS)
                    {
                        self.interpreter.speaker = speaker;
                    }
                }
                // kept even while the device is away: a headset comes back
                "listen_device" => self.listen_device = value.to_string(),
                "listen_volume" => {
                    self.listen_volume = value.parse().map_or(1.0, |v: f32| v.clamp(0.0, 1.0))
                }
                "language" => self.portuguese = value == "pt",
                "files_processor" if !value.is_empty() => self.files.processor = value.to_string(),
                "files_background" => self.files.background = value == "1",
                "files_gpu_use" => {
                    if let Some(pace) = files::Pace::parse(value) {
                        self.files.pace = pace;
                    }
                }
                "files_model" => {
                    if let Some(kind) = EngineKind::parse(value) {
                        self.files.engine = kind;
                    }
                }
                "files_folder" => {
                    self.files.folder = (!value.is_empty()).then(|| PathBuf::from(value))
                }
                "files_last_dir" => {
                    self.files.last_dir = (!value.is_empty()).then(|| PathBuf::from(value))
                }
                _ => {
                    self.options.read(key, value);
                }
            }
        }
    }

    /// The choices and the options as the lines of the settings file.
    fn settings_text(&self) -> String {
        let mut text = format!(
            "input={}\noutput={}\nprocessor={}\nas_microphone={}\nlookahead={}\ngpu_use={}\nengine={}\nlanguage={}\nlisten={}\nlisten_device={}\nlisten_volume={:.2}\nlast_input={}\n",
            self.input,
            self.output,
            self.processors
                .get(self.processor)
                .map_or("cpu", |p| p.0.as_str()),
            u8::from(self.as_microphone),
            self.lookahead,
            self.gpu_use.name(),
            self.engine.name(),
            if self.saved_portuguese.unwrap_or(self.portuguese) {
                "pt"
            } else {
                "en"
            },
            u8::from(self.listen),
            self.listen_device,
            self.listen_volume,
            self.last_input
        );
        text.push_str(&format!(
            "interpret={}\ninterpret_to={}\ninterpret_voice={}\n",
            u8::from(self.interpreter.on),
            self.interpreter.to.code(),
            self.interpreter.speaker
        ));
        text.push_str(&self.options.lines());
        let path_text = |p: &Option<PathBuf>| {
            p.as_ref()
                .map_or(String::new(), |p| p.display().to_string())
        };
        text.push_str(&format!(
            "files_model={}\nfiles_processor={}\nfiles_background={}\nfiles_gpu_use={}\nfiles_folder={}\nfiles_last_dir={}\n",
            self.files.engine.name(),
            self.files.processor,
            u8::from(self.files.background),
            self.files.pace.name(),
            path_text(&self.files.folder),
            path_text(&self.files.last_dir),
        ));
        text
    }

    fn save_settings(&self) {
        // a test never touches the file of the person at the keyboard, nor
        // does a picture of the documentation
        if cfg!(test) || self.demo.is_some() {
            return;
        }
        let text = self.settings_text();
        let path = settings_file();
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(path, text);
    }

    /// The (playback side, recording side) of the cable the microphone option uses.
    fn plain_cable(&self) -> Option<(&str, &str)> {
        let plain: Vec<&(String, String, bool)> =
            self.devices.cables.iter().filter(|c| c.2).collect();
        let chosen = match plain.as_slice() {
            [only] => Some(*only),
            several => several
                .iter()
                .find(|c| c.0.to_lowercase().starts_with("cable input"))
                .copied(),
        };
        chosen.map(|c| (c.0.as_str(), c.1.as_str()))
    }

    /// A session is there or is wanted: the choices are not to be changed.
    fn busy(&self) -> bool {
        self.session.is_some() || self.want_running
    }

    /// The command "start with Windows" puts in the registry for this copy.
    fn run_command(&self) -> String {
        let exe = std::env::current_exe()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        startup::command_line(&exe, self.options.start_minimized)
    }

    /// Reads what Windows will do at sign-in, at most every two seconds: it
    /// can be changed from Settings while the window is open.
    fn read_startup(&mut self) {
        let fresh = self
            .startup_read
            .is_some_and(|at| at.elapsed() < Duration::from_secs(2));
        // a test and the self-check leave the registry alone
        if fresh || cfg!(test) || self.self_check.is_some() {
            return;
        }
        self.starts_with_windows = startup::registry::enabled();
        self.startup_read = Some(Instant::now());
    }

    /// Turns starting with Windows on or off, in the registry.
    fn set_startup(&mut self, on: bool) {
        self.options.start_with_windows = on;
        self.starts_with_windows = on;
        if cfg!(test) || self.self_check.is_some() {
            return;
        }
        if on {
            startup::registry::turn_on(&self.run_command());
        } else {
            startup::registry::turn_off();
        }
        self.startup_read = None;
    }

    fn refresh_devices(&mut self) {
        match live::audio_devices() {
            Ok(d) => {
                self.devices_error = None;
                self.refresh_devices_from(d);
            }
            Err(e) => self.devices_error = Some(format!("{e:#}")),
        }
    }

    /// Takes a new device listing. The choices stay as they are, there or
    /// not: a headset that is off is still the microphone that was chosen.
    fn refresh_devices_from(&mut self, devices: AudioDevices) {
        self.devices = devices;
        if self.output.is_empty() {
            self.output = self.devices.default_output.clone().unwrap_or_default();
        }
    }

    /// A name, marked when what it names is not there.
    fn marked(&self, name: &str, present: bool) -> String {
        if present {
            name.to_string()
        } else {
            format!("{name} ({})", self.tr("indisponível", "unavailable"))
        }
    }

    fn start(&mut self) {
        // a test never opens a microphone or loads a model
        if cfg!(test) {
            self.phase = Phase::Starting;
            return;
        }
        // a setting of the Voice Isolator alone, kept from before another
        // model was chosen (from the tray, where no row corrects it)
        if self.engine != EngineKind::VoiceIsolator && self.gpu_use.needs_voice_isolator() {
            self.gpu_use = GpuUse::default();
        }
        self.save_settings();
        let rehearsal = self
            .self_check
            .as_ref()
            .is_some_and(|c| c.input_file.is_some());
        let (output, as_microphone) = session_output(
            rehearsal,
            self.plain_cable().map(|(render, _)| render),
            self.as_microphone,
            &self.output,
        );
        let settings = SessionSettings {
            model: registry::REPO_ID.to_string(),
            device: self
                .processors
                .get(self.processor)
                .map_or("cpu".to_string(), |p| p.0.clone()),
            lookahead_frames: self.lookahead,
            engine: self.engine,
            live: LiveOptions {
                input: Some(self.input.clone()).filter(|s| !s.is_empty()),
                output,
                as_microphone,
                gpu_use: self.gpu_use,
                input_file: self.self_check.as_ref().and_then(|c| c.input_file.clone()),
                status_every: Duration::from_millis(200),
                controls: self.controls.clone(),
                ..LiveOptions::default()
            },
        };
        let wake = self.wake.clone();
        self.status = None;
        self.overloaded_since = None;
        self.phase = Phase::Starting;
        self.session = Some(LiveSession::start(settings, move || {
            if let Some(wake) = &wake {
                wake()
            }
        }));
    }

    /// Asks for a session, or ends the one there is (or the wait for one).
    fn toggle(&mut self) {
        if self.busy() {
            self.request_stop();
        } else {
            self.request_start(true);
        }
    }

    /// Ends the session and waits for it: when this returns the devices are
    /// closed and the default microphone is the real one again.
    fn end_session(&mut self) {
        // files being isolated stop too: the program is closing. A file being
        // written is finished first, so that no staged copy is left behind
        self.files.cancel_all();
        self.files.settle(Duration::from_secs(20));
        self.session = None;
        self.status = None;
        self.switch_to = None;
        self.want_running = false;
        self.next_attempt = None;
        self.running_since = None;
        self.down = false;
        self.phase = Phase::Idle;
    }

    /// Another model: at once when stopped, by a restart when running.
    fn choose_model(&mut self, kind: EngineKind) {
        if kind == self.engine {
            return;
        }
        if self.busy() {
            self.switch_model(kind);
        } else {
            self.engine = kind;
            self.save_settings();
        }
    }

    /// A choice of the tray's menu, by the id of its item.
    #[cfg_attr(not(windows), allow(dead_code))]
    fn tray_action(&mut self, choice: &str) {
        match choice {
            "toggle" => self.toggle(),
            "mute" => self.muted = !self.muted,
            other => {
                if let Some(kind) = other.strip_prefix("model:").and_then(EngineKind::parse) {
                    self.choose_model(kind);
                }
            }
        }
        self.apply_controls();
    }

    /// What a global hotkey does.
    #[cfg_attr(not(windows), allow(dead_code))]
    fn hotkey(&mut self, action: HotkeyAction) {
        match action {
            HotkeyAction::Toggle => self.toggle(),
            HotkeyAction::Mute => self.muted = !self.muted,
            HotkeyAction::Bypass => self.bypass = !self.bypass,
        }
        self.apply_controls();
    }

    /// What the tray shows now.
    #[cfg_attr(not(windows), allow(dead_code))]
    fn tray_view(&self) -> TrayView {
        let too_slow = self
            .status
            .is_some_and(|s| overloaded(self.overloaded_since, Instant::now(), s.verdict));
        let (state, text) = match &self.phase {
            Phase::Idle => (TrayState::Stopped, self.tr("parado", "stopped")),
            Phase::Starting => (TrayState::Waiting, self.tr("iniciando", "starting")),
            Phase::Waiting(_) => (TrayState::Waiting, self.tr("aguardando", "waiting")),
            Phase::Retrying { .. } => (
                TrayState::Waiting,
                self.tr("tentando de novo", "trying again"),
            ),
            Phase::Failed(_) => (TrayState::Failed, self.tr("erro", "error")),
            Phase::Running(_) if self.muted => (TrayState::Muted, self.tr("mudo", "muted")),
            Phase::Running(_) if self.bypass => (
                TrayState::Running,
                self.tr("ligado, sem filtro (desvio)", "on, unfiltered (bypass)"),
            ),
            Phase::Running(_) if too_slow => {
                (TrayState::Overloaded, self.tr("sobrecarga", "overloaded"))
            }
            Phase::Running(_) => (TrayState::Running, self.tr("ligado", "on")),
        };
        let processor = self
            .processors
            .get(self.processor)
            .map_or("CPU", |p| p.1.as_str());
        let mut tooltip = format!(
            "Voice Isolator: {text}\n{} · {processor}",
            model_name(self.engine)
        );
        if let (Phase::Running(_), Some(s)) = (&self.phase, self.status) {
            tooltip.push_str(&format!(
                " · {} {:.0}%",
                self.tr("carga", "load"),
                100.0 * s.load
            ));
        }
        TrayView {
            state,
            // the tray shows 127 characters at most
            tooltip: tooltip.chars().take(127).collect(),
            portuguese: self.portuguese,
            busy: self.busy(),
            muted: self.muted,
            engine: self.engine,
        }
    }

    /// The window was hidden: says once that the program is still there.
    #[cfg_attr(not(windows), allow(dead_code))]
    fn went_to_tray(&mut self) {
        if !self.options.tray_notice_shown {
            self.options.tray_notice_shown = true;
            self.save_settings();
            self.notices.push((
                "Voice Isolator".to_string(),
                self.tr(
                    "O Voice Isolator continua rodando na bandeja",
                    "Voice Isolator is still running in the tray",
                )
                .to_string(),
            ));
        }
    }

    fn poll(&mut self) {
        // read before the messages are drained: a session that ended with its
        // Finished message still on the way is not misreported below
        let ended = self.session.as_ref().is_some_and(|s| s.finished());
        let messages = self.session.as_ref().map(|s| s.poll()).unwrap_or_default();
        let reported = messages
            .iter()
            .any(|m| matches!(m, SessionMessage::Finished(_)));
        if ended && !reported {
            let error = self.tr(
                "a sessão terminou de forma inesperada",
                "the session ended unexpectedly",
            );
            self.session_fell(error.to_string(), Instant::now());
        }
        for message in messages {
            match message {
                SessionMessage::Event(LiveEvent::Started(info)) => {
                    self.session_started(info, Instant::now())
                }
                SessionMessage::Event(LiveEvent::Status(s)) => {
                    self.input_level = self.input_level.max(meter(s.input_peak));
                    self.removed_level = self.removed_level.max(meter(s.removed_rms));
                    self.removed_db = decibels(s.removed_rms);
                    self.overloaded_since =
                        overload_start(self.overloaded_since, s.load, Instant::now());
                    self.status = Some(s);
                }
                // either way the thread is joined first: the devices are
                // closed and the microphone restored before the window
                // says so
                SessionMessage::Finished(Some(error)) => self.session_fell(error, Instant::now()),
                SessionMessage::Finished(None) => {
                    self.session = None;
                    self.status = None;
                    self.overloaded_since = None;
                    self.running_since = None;
                    // ended to start again with another model: still wanted
                    if self.switch_to.is_none() {
                        self.want_running = false;
                    }
                    self.phase = Phase::Idle;
                }
            }
        }
    }

    /// Tells the session, running or to come, what it reads as it goes:
    /// where to play the output for listening, and whether to send silence.
    /// A self-check fed from a file never listens: its audio is a test
    /// recording, and must not come out of the headset.
    fn apply_controls(&mut self) {
        let interpret = self.interpreter_wanted();
        self.controls.interpreter.set_to(self.interpreter.to);
        self.controls
            .interpreter
            .set_speaker(self.interpreter.speaker);
        self.controls.interpreter.set_on(interpret);
        self.controls.set_muted(self.muted);
        self.controls.set_bypass(self.bypass);
        self.controls.set_intensity(self.options.intensity);
        let rehearsal = self
            .self_check
            .as_ref()
            .is_some_and(|c| c.input_file.is_some());
        self.controls
            .set_monitor((self.listen && !rehearsal).then(|| self.listen_device.clone()));
        self.controls.set_monitor_volume(self.listen_volume);
    }

    /// The row that turns listening on: it works while a session runs.
    fn listening_ui(&mut self, ui: &mut egui::Ui, width: f32) {
        let default_text = self.tr("Usar padrão", "Use default");
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                let on = self.tr("em", "on");
                ui.checkbox(&mut self.listen, on).on_hover_text(self.tr(
                    "Toca também a saída neste dispositivo, para você ouvir o que os aplicativos recebem. Use fones: em caixas de som o microfone capta o próprio som.",
                    "Also plays the output on this device, so that you hear what applications get. Use headphones: with speakers the microphone picks its own sound up.",
                ));
                let shown = if self.listen_device.is_empty() {
                    match &self.devices.default_output {
                        Some(n) => format!("{default_text} ({n})"),
                        None => default_text.to_string(),
                    }
                } else {
                    self.listen_device.clone()
                };
                egui::ComboBox::from_id_salt("listen")
                    .width((width - 60.0).max(120.0))
                    .truncate()
                    .selected_text(shown)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.listen_device, String::new(), default_text);
                        for name in self.devices.outputs.clone() {
                            ui.selectable_value(&mut self.listen_device, name.clone(), name);
                        }
                    });
            });
            if self.listen {
                ui.horizontal(|ui| {
                    ui.small(self.tr("Volume", "Volume"));
                    ui.add(
                        egui::Slider::new(&mut self.listen_volume, 0.0..=1.0)
                            .custom_formatter(|v, _| format!("{:.0}%", 100.0 * v))
                            .custom_parser(|text| {
                                text.trim().trim_end_matches('%').parse::<f64>().ok().map(|v| v / 100.0)
                            }),
                    );
                    // what the session says of it, while one runs
                    match self.status.and_then(|s| s.listening) {
                        Some(true) => ui.small(self.tr("tocando", "playing")),
                        Some(false) => ui.small(
                            RichText::new(self.tr(
                                "dispositivo indisponível",
                                "device unavailable",
                            ))
                            .color(YELLOW),
                        ),
                        None => ui.small(""),
                    };
                });
            }
        });
    }

    /// Stops the running session and starts it again with another model:
    /// `draw` starts the new one once the old one has ended.
    fn switch_model(&mut self, engine: EngineKind) {
        self.switch_to = Some(engine);
        if let Some(session) = &self.session {
            session.stop();
        }
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        let editable = !self.busy();
        let default_text = self.tr("Usar padrão", "Use default");
        let width = (ui.available_width() - 150.0).max(180.0);
        egui::Grid::new("settings")
            .num_columns(2)
            .spacing([12.0, 10.0])
            .show(ui, |ui| {
                ui.label(self.tr("Dispositivo de entrada", "Input device"));
                ui.add_enabled_ui(editable, |ui| {
                    let shown = if self.input.is_empty() {
                        match &self.devices.default_input {
                            Some(n) => format!("{default_text} ({n})"),
                            None => default_text.to_string(),
                        }
                    } else {
                        self.marked(&self.input, self.devices.inputs.contains(&self.input))
                    };
                    egui::ComboBox::from_id_salt("input")
                        .width(width)
                        .selected_text(shown)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.input, String::new(), default_text);
                            for name in self.devices.inputs.clone() {
                                ui.selectable_value(&mut self.input, name.clone(), name);
                            }
                        });
                });
                ui.end_row();

                ui.label(self.tr("Dispositivo de saída", "Output device"));
                let cable = self.plain_cable().map(|(render, _)| render.to_string());
                ui.add_enabled_ui(editable && !self.as_microphone, |ui| {
                    let shown = match (&cable, self.as_microphone) {
                        (Some(render), true) => render.clone(),
                        _ => self.marked(&self.output, self.devices.outputs.contains(&self.output)),
                    };
                    egui::ComboBox::from_id_salt("output")
                        .width(width)
                        .selected_text(shown)
                        .show_ui(ui, |ui| {
                            for name in self.devices.outputs.clone() {
                                ui.selectable_value(&mut self.output, name.clone(), name);
                            }
                        });
                });
                ui.end_row();

                ui.label("");
                let microphone = self.plain_cable().map(|(_, capture)| capture.to_string());
                // without a cable the box can still be cleared, not ticked
                let can_change = microphone.is_some() || self.as_microphone;
                ui.add_enabled_ui(editable && can_change, |ui| {
                    ui.vertical(|ui| {
                        let label = self.tr(
                            "Usar como microfone do Windows",
                            "Use as the Windows microphone",
                        );
                        ui.checkbox(&mut self.as_microphone, label);
                        match &microphone {
                            Some(capture) => ui.small(format!(
                                "{} \"{capture}\"",
                                self.tr("Os aplicativos gravam de", "Applications record from")
                            )),
                            None => ui.small(self.tr(
                                "Requer um cabo de áudio virtual (por exemplo, VB-CABLE)",
                                "Needs a virtual audio cable (for example VB-CABLE)",
                            )),
                        };
                    });
                });
                ui.end_row();

                ui.label(self.tr("Ouvir a saída", "Listen to the output"));
                self.listening_ui(ui, width);
                ui.end_row();

                ui.label(self.tr("Modelo", "Model"));
                ui.add_enabled_ui(editable, |ui| {
                    ui.horizontal(|ui| {
                        for kind in EngineKind::ALL {
                            ui.selectable_value(&mut self.engine, kind, model_name(kind));
                        }
                        ui.small(match self.engine {
                            EngineKind::VoiceIsolator => {
                                self.tr("melhor qualidade, GPU rápida", "best quality, fast GPU")
                            }
                            EngineKind::Dtln => {
                                self.tr("leve, 16 kHz, GPU ou CPU", "light, 16 kHz, GPU or CPU")
                            }
                            EngineKind::DeepFilterNet => self.tr(
                                "leve, 48 kHz, ideal na CPU",
                                "light, 48 kHz, best on the CPU",
                            ),
                        });
                    });
                });
                ui.end_row();

                ui.label(self.tr("Processador", "Processor"));
                ui.add_enabled_ui(editable, |ui| {
                    let shown = self
                        .processors
                        .get(self.processor)
                        .map_or(String::new(), |p| {
                            self.marked(&p.1, self.processor_present())
                        });
                    egui::ComboBox::from_id_salt("processor")
                        .width(width)
                        .selected_text(shown)
                        .show_ui(ui, |ui| {
                            for (i, (_, label)) in self.processors.clone().into_iter().enumerate() {
                                ui.selectable_value(&mut self.processor, i, label);
                            }
                        });
                });
                ui.end_row();

                ui.label(self.tr("Antecipação", "Look-ahead"));
                // the quality settings of the row below choose it themselves
                let chosen_below = self.gpu_use.needs_voice_isolator();
                let lookahead_open =
                    editable && self.engine == EngineKind::VoiceIsolator && !chosen_below;
                ui.add_enabled_ui(lookahead_open, |ui| {
                    ui.horizontal(|ui| {
                        let mut shown = if self.gpu_use.offline_windows() {
                            usize::MAX
                        } else {
                            self.gpu_use.lookahead_frames(self.lookahead)
                        };
                        for frames in LOOKAHEADS {
                            ui.selectable_value(&mut shown, frames, format!("{} ms", frames * 10));
                        }
                        if !chosen_below {
                            self.lookahead = shown;
                        }
                        ui.small(self.tr(
                            "mais = melhor qualidade, mais atraso",
                            "more = better quality, more delay",
                        ));
                    });
                });
                ui.end_row();

                let on_gpu = self
                    .processors
                    .get(self.processor)
                    .is_some_and(|p| p.0 != "cpu");
                ui.label(if on_gpu {
                    self.tr("Uso da GPU", "GPU use")
                } else {
                    self.tr("Uso da CPU", "CPU use")
                });
                // the two that spend delay on quality are the Voice Isolator's
                let voice_isolator = self.engine == EngineKind::VoiceIsolator;
                if !voice_isolator && self.gpu_use.needs_voice_isolator() {
                    self.gpu_use = GpuUse::default();
                }
                ui.add_enabled_ui(editable, |ui| {
                    ui.horizontal(|ui| {
                        for choice in GpuUse::ALL {
                            let label = match choice {
                                GpuUse::Responsive => self.tr("Menor atraso", "Least delay"),
                                GpuUse::Balanced => self.tr("Equilibrado", "Balanced"),
                                GpuUse::Economy => self.tr("Econômico", "Economy"),
                                GpuUse::Quality => self.tr("Qualidade", "Quality"),
                                GpuUse::MaxQuality => self.tr("Máxima", "Max quality"),
                            };
                            ui.add_enabled_ui(
                                voice_isolator || !choice.needs_voice_isolator(),
                                |ui| ui.selectable_value(&mut self.gpu_use, choice, label),
                            );
                        }
                    });
                });
                ui.end_row();

                ui.label("");
                ui.small(match self.gpu_use {
                    GpuUse::Responsive => self.tr(
                        "blocos a partir de 10 ms: menos atraso, mais uso",
                        "chunks from 10 ms: least delay, most use",
                    ),
                    GpuUse::Balanced => self.tr("blocos de 40 ms", "40 ms chunks"),
                    GpuUse::Economy => self.tr(
                        "blocos de 80 ms: menos uso, mais atraso",
                        "80 ms chunks: least use, most delay",
                    ),
                    GpuUse::Quality => self.tr(
                        "20 ms de antecipação: a melhor para uma conversa",
                        "20 ms of look-ahead: the best for a conversation",
                    ),
                    GpuUse::MaxQuality => self.tr(
                        "modelo offline: o melhor isolamento, ~0,8 s de atraso",
                        "offline model: the best isolation, about 0.8 s of delay",
                    ),
                });
                ui.end_row();
            });
    }

    fn status_ui(&mut self, ui: &mut egui::Ui) {
        let (text, color) = match &self.phase {
            Phase::Idle => (
                self.tr("Parado", "Stopped").to_string(),
                ui.visuals().weak_text_color(),
            ),
            Phase::Starting => (
                self.tr(
                    "Carregando o modelo e abrindo os dispositivos…",
                    "Loading the model and opening the devices…",
                )
                .to_string(),
                YELLOW,
            ),
            Phase::Running(info) => match &info.microphone {
                Some(m) => (
                    format!(
                        "{} \"{m}\"",
                        self.tr(
                            "Ativo: o microfone do Windows agora é",
                            "Running: the Windows microphone is now"
                        )
                    ),
                    GREEN,
                ),
                None => (
                    format!(
                        "{} \"{}\"",
                        self.tr("Ativo: tocando em", "Running: playing on"),
                        info.output
                    ),
                    GREEN,
                ),
            },
            Phase::Failed(e) => (format!("{}: {e}", self.tr("Erro", "Error")), RED),
            Phase::Waiting(what) => (
                format!("{} {what}…", self.tr("Aguardando", "Waiting for")),
                YELLOW,
            ),
            Phase::Retrying { error, at } => (
                format!(
                    "{}: {error}. {} {} s…",
                    self.tr("A sessão caiu", "The session fell"),
                    self.tr("Nova tentativa em", "Trying again in"),
                    at.saturating_duration_since(Instant::now()).as_secs() + 1
                ),
                YELLOW,
            ),
        };
        ui.label(RichText::new(text).color(color));
        let Phase::Running(info) = &self.phase else {
            return;
        };
        let info = info.clone();
        ui.add_space(6.0);
        let bar = |ui: &mut egui::Ui, label: &str, value: f32, text: String, color: Color32| {
            ui.horizontal(|ui| {
                ui.add_sized([110.0, 18.0], egui::Label::new(label));
                ui.add(
                    egui::ProgressBar::new(value.clamp(0.0, 1.0))
                        .text(text)
                        .fill(color),
                );
            });
        };
        bar(
            ui,
            self.tr("Microfone", "Microphone"),
            self.input_level,
            String::new(),
            GREEN,
        );
        // not the voice's level, which is the microphone's while someone
        // speaks: what was taken out says what the model is doing
        bar(
            ui,
            self.tr("Ruído removido", "Noise removed"),
            self.removed_level,
            self.removed_db
                .map_or(String::new(), |db| format!("{db:.0} dB")),
            GREEN,
        );
        if let Some(s) = self.status {
            let color = if s.load < 0.7 {
                GREEN
            } else if s.load < 1.0 {
                YELLOW
            } else {
                RED
            };
            bar(
                ui,
                self.tr("Carga", "Load"),
                s.load as f32,
                format!("{:.0}%", 100.0 * s.load),
                color,
            );
            let delay = info.algorithmic_latency_ms + s.chunk_ms + s.queue_ms;
            ui.small(format!(
                "{}: {} · {} ~{delay:.0} ms ({} {:.0} ms)",
                self.tr("Processador", "Processor"),
                info.processor,
                self.tr("atraso", "delay"),
                self.tr("blocos de", "chunks of"),
                s.chunk_ms
            ));
            if overloaded(self.overloaded_since, Instant::now(), s.verdict) {
                // the processor cannot keep up: say so in words, and for the
                // heavy model offer the way out
                let heavy = self.engine == EngineKind::VoiceIsolator;
                ui.add_space(4.0);
                ui.colored_label(
                    RED,
                    if heavy {
                        self.tr(
                            "Este processador não dá conta do modelo Voice Isolator em tempo real: a voz sai cortada.",
                            "This processor cannot run the Voice Isolator model in real time: the voice comes out broken.",
                        )
                    } else {
                        self.tr(
                            "Lento demais para tempo real: escolha um processador mais rápido.",
                            "Too slow for real time: choose a faster processor.",
                        )
                    },
                );
                if heavy {
                    ui.horizontal(|ui| {
                        let label = self.tr(
                            "Trocar para o modelo leve (DTLN)",
                            "Switch to the light model (DTLN)",
                        );
                        if ui.button(label).clicked() {
                            self.switch_model(EngineKind::Dtln);
                        }
                        ui.small(self.tr(
                            "ou pare e escolha uma GPU mais rápida",
                            "or stop and choose a faster GPU",
                        ));
                    });
                }
            } else if s.verdict == Verdict::Uneven {
                ui.colored_label(
                    YELLOW,
                    self.tr(
                        "O processador travou por instantes.",
                        "The processor stalled for a moment.",
                    ),
                );
            }
        }
    }

    /// Drives the self-check: start, wait, take the picture, close.
    fn run_self_check(&mut self, ctx: &egui::Context) {
        let Some(check) = self.self_check.as_mut() else {
            return;
        };
        ctx.request_repaint_after(Duration::from_millis(50));
        let elapsed = check.begun.elapsed().as_secs_f64();
        let start_now = !check.started;
        check.started = true;
        // a picture of the documentation has no session to wait for
        let posed = self.demo.is_some();
        let wait = match (posed, check.press_switch) {
            (true, _) => 1.5,
            (false, true) => 16.0,
            (false, false) => 9.0,
        };
        let files = !check.files.is_empty();
        let files_done = files && elapsed > 2.0 && !self.files.busy() && !self.files.waiting();
        let request_now = !check.requested
            && if files {
                files_done || elapsed > 600.0
            } else {
                elapsed > wait || (elapsed > 1.0 && matches!(self.phase, Phase::Failed(_)))
            };
        let press_now = check.press_switch
            && !check.pressed
            && self.engine == EngineKind::VoiceIsolator
            && self
                .status
                .is_some_and(|s| overloaded(self.overloaded_since, Instant::now(), s.verdict));
        if press_now {
            check.pressed = true;
        }
        if request_now {
            check.requested = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
        }
        let png = check.png.clone();
        let to_isolate = std::mem::take(&mut check.files);
        if start_now && !to_isolate.is_empty() {
            self.page = Page::Files;
            // the model and the processor to check, as the page would choose
            // them (`…_FILES_MODEL`: voice-isolator, dtln, deepfilternet;
            // `…_FILES_PROCESSOR`: cpu, rocm:N)
            if let Some(kind) = std::env::var("VOICE_ISOLATOR_GUI_SELFCHECK_FILES_MODEL")
                .ok()
                .and_then(|v| EngineKind::parse(&v))
            {
                self.files.engine = kind;
            }
            if let Ok(spec) = std::env::var("VOICE_ISOLATOR_GUI_SELFCHECK_FILES_PROCESSOR") {
                self.files.processor = spec;
            }
            self.files.add(to_isolate.clone());
        }
        check.files = to_isolate;
        if start_now && !posed && !files {
            self.start();
        }
        if press_now {
            self.switch_model(EngineKind::Dtln);
        }
        let image = ctx.input(|i| {
            i.raw.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(image) = image {
            let rgba: Vec<u8> = image.pixels.iter().flat_map(|p| p.to_array()).collect();
            let saved = write_png(&png, image.size[0], image.size[1], &rgba);
            eprintln!(
                "self-check: picture {} ({saved:?}); state: {}",
                png,
                match &self.phase {
                    Phase::Idle => "stopped".to_string(),
                    Phase::Starting => "starting".to_string(),
                    Phase::Running(i) => format!("running on {}", i.processor),
                    Phase::Failed(e) => format!("failed: {e}"),
                    Phase::Waiting(what) => format!("waiting for {what}"),
                    Phase::Retrying { error, .. } => format!("fell: {error}"),
                }
            );
            // and what became of each file, when it isolated files
            for job in &self.files.jobs {
                eprintln!(
                    "self-check: file {} -> {:?}",
                    job.source.display(),
                    job.state
                );
            }
            // ends the session and waits: the microphone is back before the window goes
            self.session = None;
            self.self_check = None;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    /// Moves the session's state on: what it reported, and what was asked
    /// to follow it. The window calls this as it draws; the tray's thread
    /// calls it too, so that it also happens while the window is hidden.
    fn tick(&mut self) {
        self.poll();
        // a switch of model asked for while a session ran: start it again
        if self.session.is_none() {
            if let Some(engine) = self.switch_to.take() {
                self.engine = engine;
                self.start();
            }
        }
        let now = Instant::now();
        self.keep_running(now);
        self.drive_files();
        let too_slow = self
            .status
            .is_some_and(|s| overloaded(self.overloaded_since, now, s.verdict));
        self.watch(now, too_slow);
        self.apply_controls();
        // the log has a line for each change of state
        let state = self.state_for_the_log();
        if state != self.logged && self.demo.is_none() {
            log::write(&state);
            self.logged = state;
        }
    }

    /// The session's state in a line, for the log: no countdowns, so that
    /// it changes only when something happened.
    fn state_for_the_log(&self) -> String {
        let processor = self
            .processors
            .get(self.processor)
            .map_or("cpu", |p| p.0.as_str());
        match &self.phase {
            Phase::Idle => "stopped".to_string(),
            Phase::Starting => format!("starting {} on {processor}", self.engine.name()),
            Phase::Running(info) => format!(
                "running {} on {}: {} -> {}",
                self.engine.name(),
                info.processor,
                info.input,
                info.output
            ),
            Phase::Failed(error) => format!("stopped by an error: {error}"),
            Phase::Waiting(what) => format!("waiting for {what}"),
            Phase::Retrying { error, .. } => {
                format!("fell ({error}); trying again, failure {}", self.failures)
            }
        }
    }

    /// The options of this page go back to what they are on a first run.
    /// The devices, the model and the processor are the main page's.
    fn restore_defaults(&mut self) {
        if self.starts_with_windows {
            self.set_startup(false);
        }
        self.options = Options {
            // said once is said
            tray_notice_shown: self.options.tray_notice_shown,
            ..Options::default()
        };
        self.hotkey_errors = [None; 3];
        self.save_settings();
        log::write("the options were restored to their defaults");
    }

    fn draw(&mut self, ctx: &egui::Context) {
        // dropped files are there for one frame: taken before anything else
        self.take_drops(ctx);
        self.tick();
        self.cover_names(ctx);
        // the meters fall back between reports
        self.input_level *= 0.92;
        self.removed_level *= 0.92;
        self.pose();
        egui::CentralPanel::default().show(ctx, |ui| {
            // a window made small scrolls instead of cutting its last rows
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .show(ui, |ui| self.panel(ui));
        });
        self.drop_overlay(ctx);
        if self.session.is_some() {
            ctx.request_repaint_after(Duration::from_millis(50));
        } else if self.files.busy() || self.files.waiting() || self.interpreter.fetching() {
            // progress comes with a wake; this keeps the clock of a long
            // window and the answer of a dialog moving
            ctx.request_repaint_after(Duration::from_millis(250));
        } else if self.want_running {
            // waiting: a countdown and nothing else to draw
            ctx.request_repaint_after(Duration::from_millis(500));
        }
        self.run_self_check(ctx);
    }

    /// The page of options: how the program behaves as one that stays
    /// running, in groups. A change is saved as it is made.
    fn options_ui(&mut self, ui: &mut egui::Ui) {
        let before = self.options.clone();
        ui.add_space(6.0);
        self.startup_options(ui);
        ui.add_space(8.0);
        self.tray_options(ui);
        ui.add_space(8.0);
        self.recovery_options(ui);
        ui.add_space(8.0);
        self.hotkey_options(ui);
        ui.add_space(8.0);
        self.audio_options(ui);
        ui.add_space(10.0);
        ui.separator();
        ui.horizontal(|ui| {
            if ui
                .button(self.tr("Abrir pasta de logs", "Open the log folder"))
                .on_hover_text(self.tr(
                    "O arquivo voice-isolate-gui.log registra cada mudança de estado, com data e hora.",
                    "The file voice-isolate-gui.log has a line for each change of state, with its date and time.",
                ))
                .clicked()
            {
                open_folder(&log::folder());
            }
            if ui
                .button(self.tr("Restaurar padrões", "Restore defaults"))
                .on_hover_text(self.tr(
                    "As opções desta página voltam ao padrão. Dispositivos, modelo e processador não mudam.",
                    "The options of this page go back to their defaults. Devices, model and processor stay.",
                ))
                .clicked()
            {
                self.restore_defaults();
            }
        });
        if self.options != before {
            self.save_settings();
        }
    }

    fn startup_options(&mut self, ui: &mut egui::Ui) {
        ui.strong(self.tr("Inicialização", "Startup"));
        // the box shows what Windows will do, which Settings can change too
        self.read_startup();
        let mut start = self.starts_with_windows;
        let label = self.tr("Iniciar com o Windows", "Start with Windows");
        if ui
            .add_enabled(cfg!(windows), egui::Checkbox::new(&mut start, label))
            .changed()
        {
            self.set_startup(start);
        }
        let label = self.tr(
            "Ao iniciar com o Windows, abrir só na bandeja",
            "When started with Windows, open in the tray only",
        );
        if ui
            .checkbox(&mut self.options.start_minimized, label)
            .changed()
            && self.starts_with_windows
        {
            // the way of starting is part of what the registry holds
            self.set_startup(true);
        }
        let label = self.tr(
            "Ligar automaticamente ao abrir",
            "Turn on automatically when opened",
        );
        ui.checkbox(&mut self.options.auto_start, label);
        ui.small(self.tr(
            "Se o microfone, o cabo ou a GPU ainda não estiverem prontos, o programa espera por eles: não troca por outros.",
            "If the microphone, the cable or the GPU is not ready yet, the program waits for it: it does not take another.",
        ));
    }

    fn tray_options(&mut self, ui: &mut egui::Ui) {
        ui.strong(self.tr("Bandeja", "Tray"));
        ui.horizontal_wrapped(|ui| {
            ui.label(self.tr("Ao fechar a janela:", "When the window is closed:"));
            let (tray, quit) = (
                self.tr("Minimizar para a bandeja", "Minimize to the tray"),
                self.tr("Sair", "Quit"),
            );
            ui.radio_value(&mut self.options.close_to_tray, true, tray);
            ui.radio_value(&mut self.options.close_to_tray, false, quit);
        });
        let label = self.tr(
            "Minimizar para a bandeja ao minimizar",
            "Minimize to the tray when minimized",
        );
        ui.checkbox(&mut self.options.minimize_to_tray, label);
        ui.small(self.tr(
            "Na bandeja a sessão continua, e o microfone do Windows também. \"Sair\", no menu do ícone, encerra tudo.",
            "In the tray the session goes on, and so does the Windows microphone. \"Quit\", in the icon's menu, ends it all.",
        ));
    }

    fn recovery_options(&mut self, ui: &mut egui::Ui) {
        ui.strong(self.tr("Recuperação", "Recovery"));
        let label = self.tr(
            "Reiniciar a sessão se ela cair",
            "Start the session again if it falls",
        );
        ui.checkbox(&mut self.options.auto_restart, label);
        let label = self.tr("Notificar erros", "Notify of errors");
        ui.checkbox(&mut self.options.notify_errors, label);
        ui.small(self.tr(
            "As tentativas esperam 2, 5, 15 e 30 s, depois 1 min, e param no botão Cancelar. Uma notificação na queda e uma na volta.",
            "The tries wait 2, 5, 15 and 30 s, then 1 min, and end with the Cancel button. One notification at the fall and one when it is back.",
        ));
    }

    fn hotkey_options(&mut self, ui: &mut egui::Ui) {
        ui.strong(self.tr("Atalhos", "Hotkeys"));
        let names = [
            self.tr("Ligar/Desligar", "Turn on/off"),
            self.tr("Silenciar", "Mute"),
            self.tr("Desvio", "Bypass"),
        ];
        egui::Grid::new("hotkeys").num_columns(3).show(ui, |ui| {
            for (i, name) in names.into_iter().enumerate() {
                ui.label(name);
                // sized by hand: in a grid a text field is as narrow as its
                // column, and its column as narrow as the field
                ui.add_enabled_ui(cfg!(windows), |ui| {
                    ui.add_sized(
                        [170.0, 20.0],
                        egui::TextEdit::singleline(&mut self.options.hotkeys[i])
                            .hint_text("Ctrl+Alt+M"),
                    );
                });
                match self.hotkey_errors[i] {
                    Some(HotkeyError::Invalid) => ui.colored_label(
                        YELLOW,
                        self.tr("não é uma combinação de teclas", "not a key combination"),
                    ),
                    Some(HotkeyError::Taken) => ui.colored_label(
                        YELLOW,
                        self.tr("em uso por outro programa", "taken by another program"),
                    ),
                    None => ui.label(""),
                };
                ui.end_row();
            }
        });
        ui.small(self.tr(
            "Valem com qualquer programa na frente. Em branco: sem atalho.",
            "They work whatever program is in front. Blank: no hotkey.",
        ));
    }

    fn audio_options(&mut self, ui: &mut egui::Ui) {
        ui.strong(self.tr("Áudio", "Audio"));
        ui.horizontal(|ui| {
            ui.label(self.tr("Intensidade da remoção", "Strength of the removal"));
            ui.add(
                egui::Slider::new(&mut self.options.intensity, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", 100.0 * v))
                    .custom_parser(|text| {
                        text.trim()
                            .trim_end_matches('%')
                            .parse::<f64>()
                            .ok()
                            .map(|v| v / 100.0)
                    }),
            );
        });
        ui.small(self.tr(
            "100%: só a voz, como sempre. Menos: parte do que foi removido volta, o que soa mais natural quando há pouco ruído. Vale na hora, com a sessão rodando.",
            "100%: the voice alone, as always. Less: part of what was removed comes back, which sounds more natural where there is little noise. It takes effect at once, with the session running.",
        ));
        let label = self.tr("Prioridade alta", "High priority");
        ui.add_enabled(
            cfg!(windows),
            egui::Checkbox::new(&mut self.options.high_priority, label),
        )
        .on_hover_text(self.tr(
            "O processo roda com prioridade alta no Windows: o trabalho de outros programas atrasa menos o áudio.",
            "The process runs at a high priority in Windows: other programs' work delays the audio less.",
        ));
        ui.small(self.tr(
            "\"Ouvir a saída\", com o seu volume, fica na página principal.",
            "\"Listen to the output\", with its volume, is on the main page.",
        ));
    }

    /// Everything the window shows, top to bottom.
    fn panel(&mut self, ui: &mut egui::Ui) {
        {
            ui.horizontal(|ui| {
                ui.heading("Voice Isolator");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button(if self.portuguese { "EN" } else { "PT" })
                        .clicked()
                    {
                        self.portuguese = !self.portuguese;
                    }
                    if ui
                        .add_enabled(
                            !self.busy(),
                            egui::Button::new(self.tr("Atualizar dispositivos", "Refresh devices"))
                                .small(),
                        )
                        .clicked()
                    {
                        self.refresh_devices();
                    }
                });
            });
            ui.small(self.tr(
                "Isola a sua voz do ruído ao redor, em tempo real.",
                "Isolates your voice from the noise around it, in real time.",
            ));
            ui.horizontal(|ui| {
                let (main, files, options) = (
                    self.tr("Principal", "Main"),
                    self.tr("Arquivos", "Files"),
                    self.tr("Opções", "Options"),
                );
                ui.selectable_value(&mut self.page, Page::Main, main);
                // the number of files still to do, the font has no bullet
                let left = self
                    .files
                    .jobs
                    .iter()
                    .filter(|j| !j.state.finished())
                    .count();
                let files = if left > 0 {
                    format!("{files} ({left})")
                } else {
                    files.to_string()
                };
                ui.selectable_value(&mut self.page, Page::Files, files);
                ui.selectable_value(&mut self.page, Page::Options, options);
            });
            ui.separator();
            if self.page == Page::Options {
                self.options_ui(ui);
                return;
            }
            if self.page == Page::Files {
                self.files_ui(ui);
                return;
            }
            if let Some(e) = &self.devices_error {
                ui.colored_label(RED, e);
            }
            self.settings_ui(ui);
            ui.add_space(14.0);
            let (label, enabled) = match (&self.phase, self.busy()) {
                (Phase::Starting | Phase::Waiting(_) | Phase::Retrying { .. }, _) => {
                    (self.tr("Cancelar", "Cancel"), true)
                }
                (_, true) => (self.tr("Parar", "Stop"), true),
                (_, false) => (self.tr("Iniciar", "Start"), true),
            };
            // centered and as wide as the window
            let clicked = ui
                .vertical_centered_justified(|ui| {
                    let button = egui::Button::new(RichText::new(label).size(17.0))
                        .min_size(egui::vec2(0.0, 38.0));
                    ui.add_enabled(enabled, button).clicked()
                })
                .inner;
            if clicked {
                self.toggle();
            }
            // both act on a running session at once, without restarting it
            ui.horizontal(|ui| {
                let (mute, bypass) = (
                    self.tr("Silenciar", "Mute"),
                    self.tr("Desvio (sem filtro)", "Bypass (no filter)"),
                );
                ui.toggle_value(&mut self.muted, mute).on_hover_text(self.tr(
                    "Envia silêncio. A sessão continua, e continua sendo o microfone do Windows.",
                    "Sends silence. The session goes on, and stays the Windows microphone.",
                ));
                ui.toggle_value(&mut self.bypass, bypass)
                    .on_hover_text(self.tr(
                        "Envia o microfone sem processamento, com o mesmo atraso: para comparar com e sem o filtro.",
                        "Sends the microphone unprocessed, with the same delay: to compare with and without the filter.",
                    ));
                self.interpreter_switch(ui);
            });
            self.interpreter_ui(ui);
            ui.add_space(12.0);
            ui.separator();
            self.status_ui(ui);
        }
    }
}

/// How long the load must stay above real time before the window says so:
/// a single slow block is not an overloaded processor.
const OVERLOAD_AFTER: Duration = Duration::from_secs(2);

/// Since when the processor has been slower than real time, given the load
/// just reported.
fn overload_start(since: Option<Instant>, load: f64, now: Instant) -> Option<Instant> {
    if load >= 1.0 {
        since.or(Some(now))
    } else {
        None
    }
}

/// Whether to tell the user the processor cannot keep up: the load has been
/// above real time for a while, or the session itself reported it.
fn overloaded(since: Option<Instant>, now: Instant, verdict: Verdict) -> bool {
    verdict == Verdict::TooSlow || since.is_some_and(|t| now.duration_since(t) >= OVERLOAD_AFTER)
}

/// The self-check (`VOICE_ISOLATOR_GUI_SELFCHECK=<png path>`): the window
/// opens without taking the focus, starts a session with the saved choices,
/// saves a picture of itself after a few seconds and closes. It is how the
/// window is checked without a person in front of it.
struct SelfCheck {
    png: String,
    /// An audio file to feed instead of the microphone
    /// (`VOICE_ISOLATOR_GUI_SELFCHECK_INPUT`), so the check does not depend
    /// on someone speaking. Such a session plays into the cable without
    /// becoming the Windows microphone (`session_output`).
    input_file: Option<String>,
    /// Press the "switch to the light model" button when it appears
    /// (`VOICE_ISOLATOR_GUI_SELFCHECK_SWITCH`), and take the picture later.
    press_switch: bool,
    pressed: bool,
    /// Files to isolate on the Files page instead of starting a session
    /// (`VOICE_ISOLATOR_GUI_SELFCHECK_FILES`, separated by `|`); the
    /// picture is taken when they are all finished, or after 10 minutes.
    files: Vec<PathBuf>,
    begun: std::time::Instant,
    started: bool,
    requested: bool,
}

impl SelfCheck {
    fn from_env() -> Option<SelfCheck> {
        let png = std::env::var("VOICE_ISOLATOR_GUI_SELFCHECK")
            .ok()
            .filter(|p| !p.is_empty())?;
        Some(SelfCheck {
            png,
            input_file: std::env::var("VOICE_ISOLATOR_GUI_SELFCHECK_INPUT")
                .ok()
                .filter(|p| !p.is_empty()),
            press_switch: std::env::var_os("VOICE_ISOLATOR_GUI_SELFCHECK_SWITCH").is_some(),
            pressed: false,
            files: std::env::var("VOICE_ISOLATOR_GUI_SELFCHECK_FILES")
                .map(|v| {
                    v.split('|')
                        .filter(|p| !p.is_empty())
                        .map(PathBuf::from)
                        .collect()
                })
                .unwrap_or_default(),
            begun: std::time::Instant::now(),
            started: false,
            requested: false,
        })
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// An uncompressed RGBA PNG (stored deflate blocks): enough for a picture
/// of the window without an image library.
fn write_png(path: &str, width: usize, height: usize, rgba: &[u8]) -> std::io::Result<()> {
    let mut raw = Vec::with_capacity(height * (1 + 4 * width));
    for row in rgba.chunks(4 * width) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &v in &raw {
        a = (a + v as u32) % 65521;
        b = (b + a) % 65521;
    }
    let mut zlib = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, block) in blocks.iter().enumerate() {
        zlib.push(u8::from(i + 1 == blocks.len()));
        zlib.extend_from_slice(&(block.len() as u16).to_le_bytes());
        zlib.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    };
    let mut header = Vec::new();
    header.extend_from_slice(&(width as u32).to_be_bytes());
    header.extend_from_slice(&(height as u32).to_be_bytes());
    header.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(b"IHDR", &header);
    chunk(b"IDAT", &zlib);
    chunk(b"IEND", &[]);
    std::fs::write(path, out)
}

/// Opens a folder in the file manager.
fn open_folder(folder: &std::path::Path) {
    let _ = std::fs::create_dir_all(folder);
    let program = if cfg!(windows) {
        "explorer"
    } else {
        "xdg-open"
    };
    let _ = std::process::Command::new(program).arg(folder).spawn();
}

/// The options as the settings file has them, read before there is a
/// window: its place and size are among them.
fn saved_options() -> Options {
    let mut options = Options::default();
    if let Ok(text) = std::fs::read_to_string(settings_file()) {
        for line in text.lines() {
            if let Some((key, value)) = line.split_once('=') {
                options.read(key, value);
            }
        }
    }
    options
}

fn lock(core: &Mutex<Gui>) -> MutexGuard<'_, Gui> {
    core.lock().unwrap_or_else(|e| e.into_inner())
}

/// The window: a view of the state it shares with the tray's thread, which
/// keeps that state moving while the window is hidden.
struct App {
    core: Arc<Mutex<Gui>>,
    #[cfg(windows)]
    shell: Option<shell::Shell>,
    /// Started for the tray (`--minimized`): hide once the window is out.
    start_hidden: bool,
    frames: u64,
    /// Keep the window's place and size for the next time (not a self-check's).
    remember_window: bool,
    /// Since when the place or the size differs from what is saved.
    moved: Option<Instant>,
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let mut gui = lock(&self.core);
        // the file dialogs are owned by the window: modal to it, in front
        if gui.dialog_parent.is_none() {
            gui.dialog_parent = Some(rfd::FileDialog::new().set_parent(frame));
        }
        gui.draw(ctx);
        self.frames += 1;
        // the window's place and size, saved a moment after they settle
        if self.remember_window {
            let (outer, inner, minimized) = ctx.input(|i| {
                let v = i.viewport();
                (v.outer_rect, v.inner_rect, v.minimized == Some(true))
            });
            if let (Some(outer), Some(inner), false) = (outer, inner, minimized) {
                let now = [outer.min.x, outer.min.y, inner.width(), inner.height()];
                let same = gui
                    .options
                    .window
                    .is_some_and(|was| was.iter().zip(&now).all(|(a, b)| (a - b).abs() < 1.0));
                // a hidden or minimized window reports a place far off screen
                if !same && now[0] > -10_000.0 && now[1] > -10_000.0 && self.frames > 2 {
                    gui.options.window = Some(now);
                    self.moved = Some(Instant::now());
                }
            }
            if self
                .moved
                .is_some_and(|at| at.elapsed() > Duration::from_secs(1))
            {
                self.moved = None;
                gui.save_settings();
            } else if self.moved.is_some() {
                ctx.request_repaint_after(Duration::from_millis(500));
            }
        }
        #[cfg(windows)]
        if let Some(shell) = self.shell.as_ref().filter(|s| s.alive()) {
            let closing = ctx.input(|i| i.viewport().close_requested());
            // a hidden window has no close button to press: the request is
            // from outside (`taskkill`), and it closes the program
            if closing && gui.options.close_to_tray && shell.window_shown() {
                // to the tray: the session and the microphone stay as they are
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                gui.went_to_tray();
                shell.hide_window();
            } else if self.start_hidden && self.frames >= 2 {
                // the first frame is what makes the window appear at all
                self.start_hidden = false;
                shell.hide_window();
            }
        }
        // until the icon is in the tray, a few frames at most
        if self.start_hidden && self.frames < 600 {
            ctx.request_repaint();
        }
    }
}

impl Drop for App {
    /// The window closed for good: the session ends, the default microphone
    /// is the real one again, and the icon leaves the tray.
    fn drop(&mut self) {
        if self.moved.take().is_some() {
            lock(&self.core).save_settings();
        }
        log::write("the window was closed: ending");
        lock(&self.core).end_session();
        #[cfg(windows)]
        if let Some(shell) = &mut self.shell {
            shell.stop();
        }
    }
}

/// The handle Windows knows the window by.
#[cfg(windows)]
fn window_handle(cc: &eframe::CreationContext<'_>) -> Option<isize> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    match cc.window_handle().ok()?.as_raw() {
        RawWindowHandle::Win32(window) => Some(window.hwnd.get()),
        _ => None,
    }
}

/// The name a user's one copy of the program is known by to the others.
/// `VOICE_ISOLATOR_INSTANCE` adds to it, for a copy under test that must not
/// meet the one in use.
#[cfg(windows)]
fn instance_name() -> String {
    let user: String = std::env::var("USERNAME")
        .unwrap_or_default()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect();
    let extra = std::env::var("VOICE_ISOLATOR_INSTANCE").unwrap_or_default();
    format!("Local\\VoiceIsolator.Gui.{user}{extra}")
}

fn main() -> eframe::Result {
    // what the uninstaller runs: what the program put in the registry (the
    // value that starts it with Windows, the name of its notifications) is
    // taken out, and nothing else happens
    if std::env::args().any(|a| a == "--unregister") {
        startup::registry::turn_off();
        #[cfg(windows)]
        notify::unregister();
        return Ok(());
    }
    // what an installer runs before it replaces or removes the program:
    // the copy that is running, in the tray or not, is asked to leave as by
    // "Sair" (the session ends, the microphone is restored), and this
    // waits until it is gone
    if std::env::args().any(|a| a == "--quit") {
        #[cfg(windows)]
        {
            let gone = win::quit_instance(&instance_name(), Duration::from_secs(15));
            log::write(if gone {
                "--quit: no copy is running now"
            } else {
                "--quit: the running copy did not leave in time"
            });
        }
        return Ok(());
    }
    // the pictures of the documentation: the tray icon in each of its
    // states, side by side, and nothing else (before a copy that is running
    // is looked for: this is not one)
    if let Some(png) = std::env::var("VOICE_ISOLATOR_GUI_ICONS")
        .ok()
        .filter(|p| !p.is_empty())
    {
        let (size, gap) = (64usize, 24usize);
        let states = [
            TrayState::Stopped,
            TrayState::Running,
            TrayState::Waiting,
            TrayState::Failed,
            TrayState::Overloaded,
            TrayState::Muted,
        ];
        let width = states.len() * size + (states.len() - 1) * gap;
        let mut strip = vec![0u8; width * size * 4];
        for (i, state) in states.into_iter().enumerate() {
            let icon = icon::rgba(state, size as u32);
            for row in 0..size {
                let at = (row * width + i * (size + gap)) * 4;
                strip[at..at + size * 4].copy_from_slice(&icon[row * size * 4..][..size * 4]);
            }
        }
        let _ = write_png(&png, width, size, &strip);
        return Ok(());
    }
    // the self-check is a window on its own: no tray, nothing kept running,
    // and it runs beside a copy of the program that is in use
    let self_check = std::env::var_os("VOICE_ISOLATOR_GUI_SELFCHECK").is_some();
    let minimized = std::env::args().any(|a| a == "--minimized");
    let start_hidden = cfg!(windows) && !self_check && minimized;
    // one copy per user: a second one asks the first for its window and
    // leaves (when started for the tray it just leaves)
    #[cfg(windows)]
    let mut instance = None;
    #[cfg(windows)]
    if !self_check {
        match win::claim_instance(&instance_name()) {
            win::Claim::First(first) => instance = Some(first),
            win::Claim::Second => {
                log::write("another copy is running: this one leaves");
                if !minimized {
                    win::signal_instance(&instance_name());
                }
                return Ok(());
            }
        }
    }
    let posed = std::env::var_os("VOICE_ISOLATOR_GUI_SELFCHECK_DEMO").is_some();
    if !posed {
        log::write(&format!(
            "voice-isolate-gui {} started{}",
            env!("CARGO_PKG_VERSION"),
            if minimized { " for the tray" } else { "" }
        ));
    }
    let picture = egui::IconData {
        rgba: icon::rgba(TrayState::Running, 64),
        width: 64,
        height: 64,
    };
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Voice Isolator")
        .with_icon(Arc::new(picture))
        // a picture of the documentation shows the whole page
        .with_inner_size(if posed {
            [560.0, 690.0]
        } else {
            [540.0, 540.0]
        })
        .with_min_inner_size([460.0, 400.0])
        // the self-check must not take the focus from whatever is in front
        .with_active(!self_check);
    // where it was and as large as it was, unless that screen is gone
    if let Some([x, y, width, height]) = saved_options().window.filter(|_| !self_check) {
        viewport = viewport.with_inner_size([width.max(460.0), height.max(400.0)]);
        #[cfg(windows)]
        if win::on_a_screen(x, y) {
            viewport = viewport.with_position([x, y]);
        }
        #[cfg(not(windows))]
        let _ = (x, y);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    // dropping the app at exit stops the session and waits for it
    eframe::run_native(
        "Voice Isolator",
        options,
        Box::new(move |cc| {
            let core = Arc::new(Mutex::new(Gui::new()));
            // "turn on when opened": by the program, so with the microphone
            // of the last session and nothing else
            if !self_check && lock(&core).options.auto_start {
                lock(&core).request_start(false);
            }
            let visible = Arc::new(AtomicBool::new(true));
            {
                let (ctx, visible) = (cc.egui_ctx.clone(), visible.clone());
                lock(&core).wake = Some(Arc::new(move || {
                    if visible.load(Ordering::Relaxed) {
                        ctx.request_repaint();
                    }
                }));
            }
            // told to close by an installer or a script, the program
            // leaves as by "Sair"; told that Windows is shutting down, it
            // restores the microphone, session or no session yet
            #[cfg(windows)]
            if !self_check {
                voice_isolator::winmic::watch_session_end();
            }
            #[cfg(windows)]
            let shell = match window_handle(cc) {
                Some(window) if !self_check => Some(shell::Shell::start(
                    core.clone(),
                    window,
                    cc.egui_ctx.clone(),
                    visible,
                    instance.take(),
                )),
                _ => None,
            };
            Ok(Box::new(App {
                core,
                #[cfg(windows)]
                shell,
                start_hidden,
                frames: 0,
                remember_window: !self_check,
                moved: None,
            }))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_self_check_fed_from_a_file_leaves_the_microphone_alone() {
        let cable = Some("CABLE Input");
        // a session of the user's: the cable becomes the microphone
        assert_eq!(session_output(false, cable, true, "Speakers"), (None, true));
        // the self-check with a file: into the cable, the microphone untouched
        assert_eq!(
            session_output(true, cable, true, "Speakers"),
            (Some("CABLE Input".to_string()), false)
        );
        // playing on a device is the same either way
        assert_eq!(
            session_output(true, cable, false, "Speakers"),
            (Some("Speakers".to_string()), false)
        );
        assert_eq!(session_output(false, None, false, ""), (None, false));
    }

    fn gui() -> Gui {
        let devices = AudioDevices {
            inputs: vec![
                "CABLE Output (VB-Audio Virtual Cable)".into(),
                "Microfone (USB)".into(),
            ],
            default_input: Some("Microfone (USB)".into()),
            outputs: vec![
                "CABLE Input (VB-Audio Virtual Cable)".into(),
                "Alto-falantes (USB)".into(),
            ],
            default_output: Some("Alto-falantes (USB)".into()),
            cables: vec![(
                "CABLE Input (VB-Audio Virtual Cable)".into(),
                "CABLE Output (VB-Audio Virtual Cable)".into(),
                true,
            )],
        };
        Gui::with(
            devices,
            None,
            vec![
                ("cpu".into(), "CPU".into()),
                ("rocm:0".into(), "GPU 0 - Test".into()),
            ],
        )
    }

    /// Draws one frame without a window and returns how many shapes it made.
    fn frame(gui: &mut Gui) -> usize {
        let ctx = egui::Context::default();
        let output = ctx.run(egui::RawInput::default(), |ctx| gui.draw(ctx));
        output.shapes.len()
    }

    #[test]
    fn defaults_follow_the_machine() {
        let g = gui();
        assert_eq!(g.processor, 1, "a GPU is preferred when there is one");
        assert!(
            g.as_microphone,
            "the cable is used as the microphone when there is one"
        );
        assert_eq!(
            g.plain_cable(),
            Some((
                "CABLE Input (VB-Audio Virtual Cable)",
                "CABLE Output (VB-Audio Virtual Cable)"
            ))
        );
        // a cable that went away is still what was chosen: the session
        // waits for it instead of playing somewhere else
        let mut none = gui();
        none.portuguese = false;
        none.devices.cables.clear();
        none.refresh_devices_from(none.devices.clone());
        assert!(none.as_microphone);
        assert_eq!(none.missing().as_deref(), Some("virtual audio cable"));
    }

    #[test]
    fn a_choice_that_is_away_stays_and_is_waited_for() {
        let mut g = gui();
        assert_eq!(g.missing(), None);
        // the saved choices name a headset and a GPU that are not there yet
        g.read_settings("input=Microfone (sem fio)\nprocessor=rocm:1\nas_microphone=1\n");
        assert_eq!(g.input, "Microfone (sem fio)");
        assert_eq!(g.processors[g.processor], ("rocm:1".into(), "GPU 1".into()));
        assert!(!g.processor_present());
        assert!(g.settings_text().contains("input=Microfone (sem fio)\n"));
        assert!(g.settings_text().contains("processor=rocm:1\n"));

        // asked to start, it waits, naming the processor first
        g.request_start(false);
        assert!(matches!(&g.phase, Phase::Waiting(what) if what == "GPU 1"));
        assert!(g.busy() && g.session.is_none());
        // the driver comes up: now it is the microphone it waits for
        g.set_processors(vec![
            ("cpu".into(), "CPU".into()),
            ("rocm:0".into(), "GPU 0 - Test".into()),
            ("rocm:1".into(), "GPU 1 - Integrated".into()),
        ]);
        assert_eq!(g.processors[g.processor].0, "rocm:1");
        let later = Instant::now() + supervise::DEVICE_CHECK;
        g.keep_running(later);
        assert!(matches!(&g.phase, Phase::Waiting(what) if what == "Microfone (sem fio)"));
        // before the next look nothing is tried
        g.devices.inputs.push("Microfone (sem fio)".into());
        g.keep_running(later);
        assert!(matches!(g.phase, Phase::Waiting(_)));
        // the headset is on: it starts, with that microphone and that GPU
        g.keep_running(later + supervise::DEVICE_CHECK);
        assert!(matches!(g.phase, Phase::Starting));
        assert_eq!(
            (g.input.as_str(), g.next_attempt),
            ("Microfone (sem fio)", None)
        );

        // waiting can be cancelled
        let mut g = gui();
        g.read_settings("input=Microfone (sem fio)\n");
        g.toggle();
        assert!(matches!(g.phase, Phase::Waiting(_)));
        g.toggle();
        assert!(matches!(g.phase, Phase::Idle) && !g.busy());
    }

    #[test]
    fn the_default_microphone_is_not_swapped_for_another_in_silence() {
        let mut g = gui();
        g.portuguese = false;
        // the last session used the headset, as "the default"
        g.last_input = "Microfone (sem fio)".into();
        // at sign-in Windows has fallen back on another microphone
        g.request_start(false);
        assert!(matches!(&g.phase, Phase::Waiting(what) if what == "Microfone (sem fio)"));
        // a person pressing Start takes the default as it is
        g.request_stop();
        g.request_start(true);
        assert!(matches!(g.phase, Phase::Starting));
        // and when the headset is the default again, so does the program
        let mut g = gui();
        g.last_input = "Microfone (USB)".into();
        g.request_start(false);
        assert!(matches!(g.phase, Phase::Starting));
    }

    fn info() -> LiveInfo {
        LiveInfo {
            input: "Microfone (USB)".into(),
            input_rate: 48000,
            input_channels: 1,
            output: "CABLE Input (VB-Audio Virtual Cable)".into(),
            output_rate: 48000,
            output_channels: 2,
            processor: "rocm:0 (Test)".into(),
            algorithmic_latency_ms: 42.7,
            microphone: Some("CABLE Output (VB-Audio Virtual Cable)".into()),
        }
    }

    #[test]
    fn the_waits_between_tries_grow_to_a_minute() {
        let waits: Vec<u64> = (1..=7)
            .map(|n| supervise::retry_delay(n).as_secs())
            .collect();
        assert_eq!(waits, [2, 5, 15, 30, 60, 60, 60]);
    }

    #[test]
    fn a_session_that_falls_is_brought_back_and_said_once() {
        let mut g = gui();
        g.portuguese = false;
        let t0 = Instant::now();
        g.request_start(true);
        g.session_started(info(), t0);
        assert!(g.notices.is_empty());

        // it falls: another try in 2 s, and one notification
        g.session_fell("the input device stopped".into(), t0);
        assert!(
            matches!(&g.phase, Phase::Retrying { at, .. } if *at == t0 + Duration::from_secs(2))
        );
        assert!(g.busy());
        assert_eq!(g.notices.len(), 1);
        assert!(g.notices[0]
            .1
            .starts_with("The session fell: the input device stopped."));
        // not before its time
        g.keep_running(t0 + Duration::from_secs(1));
        assert!(matches!(g.phase, Phase::Retrying { .. }));
        // the tries that fail wait longer each time, and say nothing more
        let mut at = t0 + Duration::from_secs(2);
        for wait in [5, 15, 30, 60, 60] {
            g.keep_running(at);
            assert!(matches!(g.phase, Phase::Starting));
            g.session_fell("the input device stopped".into(), at);
            at += Duration::from_secs(wait);
            assert!(matches!(&g.phase, Phase::Retrying { at: next, .. } if *next == at));
        }
        assert_eq!(g.notices.len(), 1);

        // the device is back: it runs, and that is said once
        g.keep_running(at);
        g.session_started(info(), at);
        assert!(matches!(g.phase, Phase::Running(_)));
        assert_eq!(g.notices.len(), 2);
        assert_eq!(g.notices[1].1, "The session is back.");
        // a fall soon after goes on with the long waits
        g.session_fell("the input device stopped".into(), at);
        assert!(
            matches!(&g.phase, Phase::Retrying { at: next, .. } if *next == at + Duration::from_secs(60))
        );
        // one after a minute of running starts them over
        g.session_started(info(), at);
        g.watch(at + supervise::STABLE_AFTER, false);
        g.session_fell(
            "the input device stopped".into(),
            at + supervise::STABLE_AFTER,
        );
        assert!(matches!(&g.phase, Phase::Retrying { at: next, .. }
            if *next == at + supervise::STABLE_AFTER + Duration::from_secs(2)));
    }

    #[test]
    fn the_tries_can_be_cancelled_and_turned_off() {
        let mut g = gui();
        let now = Instant::now();
        g.request_start(false);
        g.session_fell("the GPU was lost".into(), now);
        assert!(matches!(g.phase, Phase::Retrying { .. }));
        // the button, or the tray's menu
        g.toggle();
        assert!(matches!(g.phase, Phase::Idle) && !g.busy());
        g.keep_running(now + Duration::from_secs(120));
        assert!(matches!(g.phase, Phase::Idle));

        // with the option off a fall is the end, and is said
        let mut g = gui();
        g.options.auto_restart = false;
        g.request_start(false);
        g.session_started(info(), now);
        g.session_fell("the GPU was lost".into(), now);
        assert!(matches!(&g.phase, Phase::Failed(e) if e == "the GPU was lost"));
        assert!(!g.busy() && g.notices.len() == 1);

        // a start by hand that never ran is shown, not repeated
        let mut g = gui();
        g.request_start(true);
        g.session_fell("the model could not be loaded".into(), now);
        assert!(matches!(g.phase, Phase::Failed(_)) && !g.busy());

        // and without notifications nothing is queued, the rest the same
        let mut g = gui();
        g.options.notify_errors = false;
        g.request_start(false);
        g.session_fell("the input device stopped".into(), now);
        assert!(matches!(g.phase, Phase::Retrying { .. }) && g.notices.is_empty());
    }

    #[test]
    fn the_hotkeys_act_without_ending_the_session() {
        let mut g = gui();
        g.hotkey(HotkeyAction::Mute);
        assert!(g.muted && g.controls.muted());
        g.hotkey(HotkeyAction::Bypass);
        assert!(g.bypass && g.controls.bypass());
        assert!(!g.busy());
        g.hotkey(HotkeyAction::Mute);
        g.hotkey(HotkeyAction::Bypass);
        assert!(!g.controls.muted() && !g.controls.bypass());
        // the first one is the Start button
        g.hotkey(HotkeyAction::Toggle);
        assert!(g.busy());
        g.hotkey(HotkeyAction::Toggle);
        assert!(!g.busy());
        // a hotkey that could not be taken is shown, in either language
        g.options.hotkeys = ["Ctrl+Alt+L".into(), "not a key".into(), String::new()];
        g.hotkey_errors = [Some(HotkeyError::Taken), Some(HotkeyError::Invalid), None];
        g.page = Page::Options;
        for portuguese in [true, false] {
            g.portuguese = portuguese;
            assert!(frame(&mut g) > 0);
        }
        let mut again = gui();
        again.read_settings(&g.settings_text());
        assert_eq!(again.options.hotkeys, g.options.hotkeys);
    }

    #[test]
    fn the_strength_of_the_removal_reaches_the_session_and_is_kept() {
        let mut g = gui();
        // as it always was until it is changed
        g.tick();
        assert_eq!(g.controls.intensity(), 1.0);
        g.options.intensity = 0.4;
        g.tick();
        assert_eq!(g.controls.intensity(), 0.4);
        let mut again = gui();
        again.read_settings(&g.settings_text());
        assert_eq!(again.options.intensity, 0.4);
    }

    #[test]
    fn the_options_go_back_to_their_defaults_and_the_choices_stay() {
        let mut g = gui();
        g.engine = EngineKind::Dtln;
        g.options.close_to_tray = false;
        g.options.intensity = 0.3;
        g.options.hotkeys[1] = "F9".into();
        g.options.high_priority = true;
        g.options.tray_notice_shown = true;
        g.set_startup(true);
        g.restore_defaults();
        assert_eq!(
            g.options,
            Options {
                tray_notice_shown: true,
                ..Options::default()
            }
        );
        assert!(!g.starts_with_windows);
        assert_eq!(g.engine, EngineKind::Dtln);
    }

    #[test]
    fn the_log_has_a_line_for_each_state() {
        let mut g = gui();
        assert_eq!(g.state_for_the_log(), "stopped");
        g.phase = Phase::Waiting("Microfone (sem fio)".into());
        assert_eq!(g.state_for_the_log(), "waiting for Microfone (sem fio)");
        g.phase = Phase::Running(Box::new(info()));
        assert_eq!(
            g.state_for_the_log(),
            "running voice-isolator on rocm:0 (Test): Microfone (USB) -> CABLE Input (VB-Audio Virtual Cable)"
        );
        g.failures = 3;
        g.phase = Phase::Retrying {
            error: "the input device stopped".into(),
            at: Instant::now(),
        };
        // the same line until something happens: no countdown in it
        assert_eq!(
            g.state_for_the_log(),
            "fell (the input device stopped); trying again, failure 3"
        );
    }

    #[test]
    fn the_files_page_draws_every_state_in_both_languages() {
        use files::{Job, JobState};
        let mut g = gui();
        g.page = Page::Files;
        let job = |id, state| Job {
            id,
            source: PathBuf::from(format!("C:/Gravações/reunião {id}.mp4")),
            state,
        };
        for portuguese in [true, false] {
            g.portuguese = portuguese;
            // empty, then a queue with a file in each state
            g.files.jobs.clear();
            assert!(frame(&mut g) > 0);
            g.files.jobs = vec![
                job(0, JobState::Queued),
                job(1, JobState::Reading(0.4)),
                job(
                    2,
                    JobState::Isolating {
                        done: 0.37,
                        seconds: 754.0,
                    },
                ),
                job(3, JobState::Writing),
                job(
                    4,
                    JobState::Done {
                        voice: PathBuf::from("C:/Gravações/reunião 4_clean.wav"),
                        background: Some(PathBuf::from(
                            "C:/Gravações/reunião 4_clean_background.wav",
                        )),
                        took: 12.5,
                        seconds: 61.0,
                    },
                ),
                job(
                    5,
                    JobState::Failed("no audio track that can be decoded".into()),
                ),
                job(6, JobState::Cancelled),
            ];
            g.files.refused = vec!["notas.txt".into()];
            g.files.folder = Some(PathBuf::from("D:/Limpos"));
            g.files.model = files_page::ModelState::Loading(EngineKind::Dtln, "rocm:0".into());
            assert!(frame(&mut g) > 0);
            // each model's line under the chooser
            for kind in EngineKind::ALL {
                g.files.engine = kind;
                assert!(frame(&mut g) > 0);
            }
            g.files.hovering = true;
            assert!(frame(&mut g) > 0);
            g.files.hovering = false;
        }
    }

    #[test]
    fn the_files_page_keeps_its_choices_and_its_queue_rules() {
        use files::{Job, JobState};
        let mut a = gui();
        a.files.processor = "cpu".into();
        a.files.engine = EngineKind::DeepFilterNet;
        a.files.background = true;
        a.files.folder = Some(PathBuf::from("D:/Limpos"));
        a.files.last_dir = Some(PathBuf::from("C:/Gravações"));
        let mut b = gui();
        b.read_settings(&a.settings_text());
        assert_eq!(b.files.processor, "cpu");
        assert_eq!(b.files.engine, EngineKind::DeepFilterNet);
        assert!(b.files.background);
        assert_eq!(b.files.folder, Some(PathBuf::from("D:/Limpos")));
        assert_eq!(b.files.last_dir, Some(PathBuf::from("C:/Gravações")));
        // a file of 1.2.0 has none of them: the defaults, a GPU when there is one
        let mut c = gui();
        c.read_settings(
            "engine=dtln
",
        );
        assert_eq!(
            (c.files.processor.as_str(), c.files.background),
            ("rocm:0", false)
        );
        assert_eq!(c.files.folder, None);
        // the live session's model is its own: files keep the Voice Isolator
        assert_eq!(c.files.engine, EngineKind::VoiceIsolator);
        c.read_settings(
            "files_model=rnnoise
",
        );
        assert_eq!(c.files.engine, EngineKind::VoiceIsolator);

        // a file waiting is not queued twice; a finished one may be again
        let mut q = gui();
        let src = PathBuf::from("C:/a/b.ogg");
        assert_eq!(q.files.queue(vec![src.clone()], vec![]), 1);
        assert_eq!(q.files.queue(vec![src.clone()], vec![]), 0);
        q.files.jobs[0].state = JobState::Cancelled;
        assert_eq!(q.files.queue(vec![src.clone()], vec!["x.txt".into()]), 1);
        assert_eq!(q.files.refused, vec!["x.txt".to_string()]);
        // Cancel takes the waiting ones off; Clear takes the finished away
        q.files.jobs.push(Job {
            id: 99,
            source: PathBuf::from("C:/a/c.mp4"),
            state: JobState::Queued,
        });
        q.files.cancel_all();
        assert!(q.files.jobs.iter().all(|j| j.state.finished()));
        assert!(!q.files.busy());
        q.files.clear_finished();
        assert!(q.files.jobs.is_empty());
    }

    #[test]
    fn the_poses_for_the_pictures_draw_without_a_session() {
        for pose in [
            "running",
            "stopped",
            "waiting",
            "options",
            "files",
            "interpreter",
            "interpreter-ja",
        ] {
            let mut g = Gui::for_a_picture(pose.to_string());
            for portuguese in [true, false] {
                g.portuguese = portuguese;
                assert!(frame(&mut g) > 0);
            }
            assert!(g.session.is_none() && g.notices.is_empty());
            match pose {
                "running" | "interpreter" | "interpreter-ja" => {
                    assert!(matches!(g.phase, Phase::Running(_)) && g.busy())
                }
                "waiting" => assert!(matches!(g.phase, Phase::Waiting(_)) && g.busy()),
                "options" => assert!(g.page == Page::Options && !g.busy()),
                "files" => assert!(g.page == Page::Files && g.files.busy()),
                _ => assert!(matches!(g.phase, Phase::Idle) && !g.busy()),
            }
            // the names are made up: nothing of the machine is in a picture
            assert!(g
                .devices
                .inputs
                .iter()
                .all(|n| n.contains("Headset") || n.contains("CABLE")));
        }
    }

    #[test]
    fn a_lagging_processor_is_told_once_each_time() {
        let mut g = gui();
        let now = Instant::now();
        g.watch(now, false);
        g.watch(now, true);
        g.watch(now, true);
        assert_eq!(g.notices.len(), 1);
        g.watch(now, false);
        g.watch(now, true);
        assert_eq!(g.notices.len(), 2);
    }

    #[test]
    fn starting_with_windows_is_an_option_and_a_registry_value() {
        let mut g = gui();
        // a test never reaches the registry: only the option moves
        g.set_startup(true);
        assert!(g.options.start_with_windows && g.starts_with_windows);
        assert!(g.run_command().ends_with("\" --minimized"));
        g.options.start_minimized = false;
        assert!(g.run_command().ends_with('"'));
        g.set_startup(false);
        assert!(!g.options.start_with_windows);
    }

    #[test]
    fn every_state_draws_in_both_languages() {
        let mut g = gui();
        for portuguese in [true, false] {
            g.portuguese = portuguese;
            g.phase = Phase::Idle;
            assert!(frame(&mut g) > 0);
            g.phase = Phase::Starting;
            assert!(frame(&mut g) > 0);
            g.phase = Phase::Waiting("Microfone (sem fio)".into());
            assert!(frame(&mut g) > 0);
            g.phase = Phase::Retrying {
                error: "the input device stopped".into(),
                at: Instant::now() + Duration::from_secs(5),
            };
            assert!(frame(&mut g) > 0);
            g.phase = Phase::Failed("the input device stopped".into());
            assert!(frame(&mut g) > 0);
            g.phase = Phase::Running(Box::new(LiveInfo {
                input: "Microfone (USB)".into(),
                input_rate: 48000,
                input_channels: 1,
                output: "CABLE Input (VB-Audio Virtual Cable)".into(),
                output_rate: 48000,
                output_channels: 2,
                processor: "rocm:0 (Test)".into(),
                algorithmic_latency_ms: 42.7,
                microphone: Some("CABLE Output (VB-Audio Virtual Cable)".into()),
            }));
            for (load, verdict) in [
                (0.5, Verdict::Ok),
                (0.9, Verdict::Uneven),
                (1.4, Verdict::TooSlow),
            ] {
                g.status = Some(LiveStatus {
                    load,
                    queue_ms: 55.0,
                    chunk_ms: 20.0,
                    gaps: 0,
                    dropped_input_s: 0.0,
                    dropped_output_s: 0.0,
                    input_peak: 0.3,
                    output_peak: 0.2,
                    removed_rms: 0.05,
                    listening: None,
                    verdict,
                });
                assert!(frame(&mut g) > 0);
            }
            // and the page of options
            g.page = Page::Options;
            assert!(frame(&mut g) > 0);
            g.page = Page::Main;
        }
    }

    #[test]
    fn settings_come_back_as_they_were_saved() {
        let mut a = gui();
        a.engine = EngineKind::DeepFilterNet;
        a.gpu_use = GpuUse::Economy;
        a.portuguese = false;
        a.listen = true;
        a.listen_device = "Fone (sem fio)".into();
        a.listen_volume = 0.35;
        a.options.close_to_tray = false;
        a.options.minimize_to_tray = true;
        a.files.pace = files::Pace::Balanced;
        let mut b = gui();
        b.read_settings(&a.settings_text());

        assert_eq!(
            (b.engine, b.gpu_use, b.portuguese, b.files.pace),
            (
                EngineKind::DeepFilterNet,
                GpuUse::Economy,
                false,
                files::Pace::Balanced
            )
        );
        // a listening device that is away now is still the choice
        assert!(b.listen && b.listen_device == "Fone (sem fio)" && b.listen_volume == 0.35);
        assert_eq!(b.options, a.options);
        assert_eq!(b.settings_text(), a.settings_text());
    }

    /// A folder with every piece of the interpreter (empty files), or none.
    fn pieces_folder(name: &str, full: bool) -> PathBuf {
        use voice_isolator::interp::pieces::PIECES;
        let dir = std::env::temp_dir().join(format!("vi-gui-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for file in PIECES.iter().flat_map(|p| p.files()).filter(|_| full) {
            std::fs::create_dir_all(dir.join(file).parent().unwrap()).unwrap();
            std::fs::write(dir.join(file), b"").unwrap();
        }
        dir
    }

    #[test]
    fn the_interpreter_runs_when_it_is_on_and_its_pieces_are_there() {
        let (full, empty) = (pieces_folder("full", true), pieces_folder("empty", false));
        let with = |on: bool, place: &PathBuf| {
            let mut g = gui();
            g.interpreter.on = on;
            g.interpreter.place = Some(place.clone());
            g
        };
        // off, or on without its pieces: the session is not asked for it
        for mut g in [with(false, &full), with(true, &empty)] {
            g.apply_controls();
            assert!(!g.controls.interpreter.on());
        }
        let mut g = with(true, &full);
        g.apply_controls();
        assert!(g.controls.interpreter.on());
        // turned off, a running session is told at once
        g.interpreter.on = false;
        g.apply_controls();
        assert!(!g.controls.interpreter.on());
        // a self-check never speaks for the person
        let mut g = with(true, &full);
        g.self_check = Some(SelfCheck {
            png: String::new(),
            input_file: None,
            press_switch: false,
            pressed: false,
            files: vec![],
            begun: Instant::now(),
            started: false,
            requested: false,
        });
        g.apply_controls();
        assert!(!g.controls.interpreter.on());
        // the switch is kept from one run to the next; off in older files
        let mut again = gui();
        assert!(!again.interpreter.on);
        again.read_settings(&with(true, &full).settings_text());
        assert!(again.interpreter.on);
        // the language and its voice too, and the session is told of both
        use voice_isolator::interp::{Language, DEFAULT_SPEAKER};
        assert_eq!(
            (again.interpreter.to, again.interpreter.speaker),
            (Language::English, DEFAULT_SPEAKER)
        );
        let mut japanese = with(true, &full);
        japanese.interpreter.to = Language::Japanese;
        japanese.interpreter.speaker = 2;
        japanese.apply_controls();
        let board = &japanese.controls.interpreter;
        assert_eq!((board.to(), board.speaker()), (Language::Japanese, 2));
        again.read_settings(&japanese.settings_text());
        assert_eq!(
            (again.interpreter.to, again.interpreter.speaker),
            (Language::Japanese, 2)
        );
        // what is not a language, or a voice it has, changes nothing
        again.read_settings("interpret_to=xx\ninterpret_voice=99\n");
        assert_eq!(
            (again.interpreter.to, again.interpreter.speaker),
            (Language::Japanese, 2)
        );
        // what is to fetch is the chosen language's, asked again when it
        // changes
        let mut lacking = with(true, &empty);
        let english = lacking.interpreter.missing();
        lacking.interpreter.to = Language::Japanese;
        let japanese = lacking.interpreter.missing();
        assert_eq!(
            (english.div_ceil(1 << 20), japanese.div_ceil(1 << 20)),
            (681, 851)
        );
        for dir in [full, empty] {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn the_language_a_self_check_shows_is_not_saved() {
        let mut g = gui();
        g.read_settings("language=en\n");
        // as VOICE_ISOLATOR_GUI_SELFCHECK_LANG=pt sets it
        g.saved_portuguese = Some(g.portuguese);
        g.portuguese = true;

        assert!(g.settings_text().contains("language=en\n"));
    }

    #[test]
    fn a_settings_file_of_1_1_0_loads_with_the_new_defaults() {
        let mut g = gui();
        g.read_settings(
            "input=\noutput=Alto-falantes (USB)\nprocessor=rocm:0\nas_microphone=1\nlookahead=0\n\
             gpu_use=balanced\nengine=dtln\nlanguage=pt\n",
        );
        assert_eq!((g.engine, g.gpu_use), (EngineKind::Dtln, GpuUse::Balanced));
        assert_eq!(g.options, Options::default());
        assert!(!g.listen && g.listen_volume == 1.0 && !g.muted);
        // and a key of a version to come is passed over
        g.read_settings("engine=deepfilternet\nsomething_new=1\n");
        assert_eq!(g.engine, EngineKind::DeepFilterNet);
    }

    #[test]
    fn the_tray_shows_the_state_and_its_menu_acts_on_it() {
        let mut g = gui();
        g.portuguese = false;
        let view = g.tray_view();
        assert_eq!((view.state, view.busy), (TrayState::Stopped, false));
        assert!(view.tooltip.starts_with("Voice Isolator: stopped\n"));
        assert!(view.tooltip.contains("Voice Isolator · GPU 0 - Test"));
        g.phase = Phase::Starting;
        assert_eq!(g.tray_view().state, TrayState::Waiting);
        g.phase = Phase::Failed("the input device stopped".into());
        assert_eq!(g.tray_view().state, TrayState::Failed);
        g.phase = Phase::Running(Box::new(LiveInfo {
            input: "Microfone (USB)".into(),
            input_rate: 48000,
            input_channels: 1,
            output: "CABLE Input (VB-Audio Virtual Cable)".into(),
            output_rate: 48000,
            output_channels: 2,
            processor: "rocm:0 (Test)".into(),
            algorithmic_latency_ms: 42.7,
            microphone: None,
        }));
        assert_eq!(g.tray_view().state, TrayState::Running);

        // "mute" sends silence without ending anything, and shows
        g.tray_action("mute");
        assert!(g.muted && g.controls.muted());
        assert_eq!(g.tray_view().state, TrayState::Muted);
        g.tray_action("mute");
        assert!(!g.controls.muted());
        // a model chosen while stopped is only the choice
        g.phase = Phase::Idle;
        g.tray_action("model:dtln");
        assert_eq!((g.engine, g.busy()), (EngineKind::Dtln, false));
        g.tray_action("not an item");
        // a long processor name does not overflow the tray's tooltip
        g.processors[1].1 = "G".repeat(300);
        assert_eq!(g.tray_view().tooltip.chars().count(), 127);
    }

    #[test]
    fn the_notice_of_the_tray_is_given_once() {
        let mut g = gui();
        g.went_to_tray();
        g.went_to_tray();
        assert_eq!(g.notices.len(), 1);
        assert!(g.options.tray_notice_shown);
    }

    #[test]
    fn an_overload_is_reported_after_two_seconds_above_real_time() {
        let t0 = Instant::now();
        // above real time: the clock starts, and keeps its start
        let since = overload_start(None, 2.98, t0);
        assert_eq!(since, Some(t0));
        assert_eq!(
            overload_start(since, 1.2, t0 + Duration::from_secs(1)),
            Some(t0)
        );
        // not yet, then yes
        assert!(!overloaded(
            since,
            t0 + Duration::from_millis(500),
            Verdict::Ok
        ));
        assert!(overloaded(since, t0 + Duration::from_secs(3), Verdict::Ok));
        // back under real time: forgotten
        assert_eq!(
            overload_start(since, 0.6, t0 + Duration::from_secs(3)),
            None
        );
        assert!(!overloaded(
            None,
            t0 + Duration::from_secs(9),
            Verdict::Uneven
        ));
        // the session's own verdict needs no wait
        assert!(overloaded(None, t0, Verdict::TooSlow));

        // both wordings draw: the heavy model with its button, a light one without
        let mut g = gui();
        g.phase = Phase::Running(Box::new(LiveInfo {
            input: "Microfone (USB)".into(),
            input_rate: 48000,
            input_channels: 1,
            output: "CABLE Input (VB-Audio Virtual Cable)".into(),
            output_rate: 48000,
            output_channels: 2,
            processor: "rocm:1 (Test)".into(),
            algorithmic_latency_ms: 42.7,
            microphone: None,
        }));
        g.status = Some(LiveStatus {
            load: 2.98,
            queue_ms: 80.0,
            chunk_ms: 80.0,
            gaps: 0,
            dropped_input_s: 0.0,
            dropped_output_s: 0.0,
            input_peak: 0.3,
            output_peak: 0.2,
            removed_rms: 0.05,
            listening: None,
            verdict: Verdict::TooSlow,
        });
        for engine in [EngineKind::VoiceIsolator, EngineKind::Dtln] {
            g.engine = engine;
            assert!(frame(&mut g) > 0);
        }
    }

    #[test]
    fn the_meter_spans_sixty_decibels() {
        assert_eq!(meter(0.0), 0.0);
        assert_eq!(meter(1.0), 1.0);
        assert!((meter(0.001) - 0.0).abs() < 1e-6);
        assert!((meter(0.0316) - 0.5).abs() < 0.01);
    }
}
