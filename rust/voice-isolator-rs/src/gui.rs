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

use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, RichText};
use voice_isolator::backend::hip;
use voice_isolator::engine::EngineKind;
use voice_isolator::live::{
    self, AudioDevices, GpuUse, LiveControls, LiveEvent, LiveInfo, LiveOptions, LiveStatus, Verdict,
};
use voice_isolator::registry;
use voice_isolator::session::{LiveSession, SessionMessage, SessionSettings};

const GREEN: Color32 = Color32::from_rgb(70, 190, 110);
const YELLOW: Color32 = Color32::from_rgb(230, 180, 60);
const RED: Color32 = Color32::from_rgb(225, 80, 70);
const LOOKAHEADS: [usize; 3] = [0, 2, 4];

enum Phase {
    Idle,
    /// The model is loading and the devices are opening.
    Starting,
    Running(Box<LiveInfo>),
    Failed(String),
}

struct Gui {
    portuguese: bool,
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
        Gui {
            portuguese: system_is_portuguese(),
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
        }
    }

    fn new() -> Gui {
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
        let Ok(text) = std::fs::read_to_string(settings_file()) else {
            return;
        };
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match key {
                "input" if value.is_empty() || self.devices.inputs.iter().any(|n| n == value) => {
                    self.input = value.to_string()
                }
                "output" if self.devices.outputs.iter().any(|n| n == value) => {
                    self.output = value.to_string()
                }
                "processor" => {
                    if let Some(i) = self.processors.iter().position(|p| p.0 == value) {
                        self.processor = i;
                    }
                }
                "as_microphone" => {
                    self.as_microphone = value == "1" && self.plain_cable().is_some()
                }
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
                // kept even while the device is away: a headset comes back
                "listen_device" => self.listen_device = value.to_string(),
                "listen_volume" => {
                    self.listen_volume = value.parse().map_or(1.0, |v: f32| v.clamp(0.0, 1.0))
                }
                "language" => self.portuguese = value == "pt",
                _ => {}
            }
        }
    }

    fn save_settings(&self) {
        let text = format!(
            "input={}\noutput={}\nprocessor={}\nas_microphone={}\nlookahead={}\ngpu_use={}\nengine={}\nlanguage={}\nlisten={}\nlisten_device={}\nlisten_volume={:.2}\n",
            self.input,
            self.output,
            self.processors
                .get(self.processor)
                .map_or("cpu", |p| p.0.as_str()),
            u8::from(self.as_microphone),
            self.lookahead,
            self.gpu_use.name(),
            self.engine.name(),
            if self.portuguese { "pt" } else { "en" },
            u8::from(self.listen),
            self.listen_device,
            self.listen_volume
        );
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

    fn busy(&self) -> bool {
        self.session.is_some()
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

    /// Takes a new device listing and drops the choices it no longer holds.
    fn refresh_devices_from(&mut self, devices: AudioDevices) {
        self.devices = devices;
        if !self.input.is_empty() && !self.devices.inputs.contains(&self.input) {
            self.input.clear();
        }
        if !self.devices.outputs.contains(&self.output) {
            self.output = self.devices.default_output.clone().unwrap_or_default();
        }
        if self.plain_cable().is_none() {
            self.as_microphone = false;
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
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
        let wake = ctx.clone();
        self.status = None;
        self.overloaded_since = None;
        self.phase = Phase::Starting;
        self.session = Some(LiveSession::start(settings, move || wake.request_repaint()));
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
            self.session = None;
            self.status = None;
            self.phase = Phase::Failed(
                self.tr(
                    "a sessão terminou de forma inesperada",
                    "the session ended unexpectedly",
                )
                .to_string(),
            );
        }
        for message in messages {
            match message {
                SessionMessage::Event(LiveEvent::Started(info)) => {
                    self.phase = Phase::Running(Box::new(info))
                }
                SessionMessage::Event(LiveEvent::Status(s)) => {
                    self.input_level = self.input_level.max(meter(s.input_peak));
                    self.removed_level = self.removed_level.max(meter(s.removed_rms));
                    self.removed_db = decibels(s.removed_rms);
                    self.overloaded_since =
                        overload_start(self.overloaded_since, s.load, Instant::now());
                    self.status = Some(s);
                }
                SessionMessage::Finished(error) => {
                    // joins the thread: the devices are closed and the
                    // microphone restored before the window says "stopped"
                    self.session = None;
                    self.status = None;
                    self.overloaded_since = None;
                    if error.is_some() {
                        self.switch_to = None;
                    }
                    self.phase = error.map_or(Phase::Idle, Phase::Failed);
                }
            }
        }
    }

    /// Tells the session, running or to come, where to play the output for
    /// listening. A self-check fed from a file never does: its audio is a
    /// test recording, and must not come out of the headset.
    fn apply_listening(&self) {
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
                        self.input.clone()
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
                        _ => self.output.clone(),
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
                ui.add_enabled_ui(editable && microphone.is_some(), |ui| {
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
                            let label = match kind {
                                EngineKind::VoiceIsolator => "Voice Isolator",
                                EngineKind::Dtln => "DTLN",
                                EngineKind::DeepFilterNet => "DeepFilterNet3",
                            };
                            ui.selectable_value(&mut self.engine, kind, label);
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
                        .map_or(String::new(), |p| p.1.clone());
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
        let wait = if check.press_switch { 16.0 } else { 9.0 };
        let request_now = !check.requested
            && (elapsed > wait || (elapsed > 1.0 && matches!(self.phase, Phase::Failed(_))));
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
        if start_now {
            self.start(ctx);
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
                }
            );
            // ends the session and waits: the microphone is back before the window goes
            self.session = None;
            self.self_check = None;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn draw(&mut self, ctx: &egui::Context) {
        self.poll();
        // a switch of model asked for while a session ran: start it again
        if self.session.is_none() {
            if let Some(engine) = self.switch_to.take() {
                self.engine = engine;
                self.start(ctx);
            }
        }
        // the meters fall back between reports
        self.input_level *= 0.92;
        self.removed_level *= 0.92;
        self.apply_listening();
        egui::CentralPanel::default().show(ctx, |ui| {
            // a window made small scrolls instead of cutting its last rows
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .show(ui, |ui| self.panel(ctx, ui));
        });
        if self.busy() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        self.run_self_check(ctx);
    }

    /// Everything the window shows, top to bottom.
    fn panel(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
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
            ui.add_space(10.0);
            if let Some(e) = &self.devices_error {
                ui.colored_label(RED, e);
            }
            self.settings_ui(ui);
            ui.add_space(14.0);
            let (label, enabled) = match (&self.phase, self.busy()) {
                (Phase::Starting, _) => (self.tr("Cancelar", "Cancel"), true),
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
                match &self.session {
                    Some(s) => s.stop(),
                    None => self.start(ctx),
                }
            }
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

impl eframe::App for Gui {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.draw(ctx);
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Voice Isolator")
            .with_inner_size([540.0, 540.0])
            .with_min_inner_size([460.0, 400.0])
            // the self-check must not take the focus from whatever is in front
            .with_active(std::env::var_os("VOICE_ISOLATOR_GUI_SELFCHECK").is_none()),
        ..Default::default()
    };
    // dropping the app at exit stops the session and waits for it
    eframe::run_native(
        "Voice Isolator",
        options,
        Box::new(|_cc| Ok(Box::new(Gui::new()))),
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
        let mut none = gui();
        none.devices.cables.clear();
        none.refresh_devices_from(none.devices.clone());
        assert!(!none.as_microphone);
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
        }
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
