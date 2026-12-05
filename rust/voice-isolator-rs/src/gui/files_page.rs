//! The window's "Arquivos" (Files) page: the queue of files to isolate, the
//! place to drop them or pick them, where the results go, and each file's
//! progress. The work itself is `files.rs`'s.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;

use eframe::egui::{self, Color32, RichText};
use voice_isolator::engine::EngineKind;

use super::dialog;
use super::files::{Job, JobState, Pace, Place, Report, Request, Worker};
use super::naming;
use super::{model_name, Gui, Page, GREEN, RED, YELLOW};

/// The model of the page, as the thread last said.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelState {
    NotLoaded,
    /// This model, on this processor (`cpu`, `rocm:N`).
    Loading(EngineKind, String),
    Loaded(EngineKind, Place),
}

/// What a drop or a pick gave, once looked through: the files to queue, the
/// names of the files not taken, and the folders with nothing to take.
type Added = (Vec<PathBuf>, Vec<String>, Vec<String>);

/// The queue and the choices of the page.
pub struct FileQueue {
    pub jobs: Vec<Job>,
    /// The outputs planned for each job, by id, once it was handed over.
    next_id: usize,
    worker: Option<Worker>,
    /// `cpu` or `rocm:N`: the processor the files are isolated on.
    pub processor: String,
    /// The model they are isolated with; the Voice Isolator unless another
    /// was chosen.
    pub engine: EngineKind,
    /// Write the background (what was removed) too.
    pub background: bool,
    /// How hard the model works the processor ("GPU use").
    pub pace: Pace,
    /// `pace`, as the thread reads it at each step of a file.
    pace_now: Arc<AtomicU8>,
    /// Where the results go; `None` is beside each file.
    pub folder: Option<PathBuf>,
    pub model: ModelState,
    /// A file dialog that is open, and what it will answer.
    picking: Option<Receiver<Vec<PathBuf>>>,
    choosing_folder: Option<Receiver<Option<PathBuf>>>,
    /// Dropped or picked paths being looked through (folders opened, kinds
    /// checked) on a thread of their own: a folder on a slow drive must not
    /// stop the window.
    adding: Vec<Receiver<Added>>,
    /// Where the "open files" dialog opens: the folder of the last pick.
    pub last_dir: Option<PathBuf>,
    /// Files are being dragged over the window.
    pub hovering: bool,
    /// The names of what the last drop or pick held that is not taken.
    pub refused: Vec<String>,
    /// The folders of the last drop that held nothing to isolate.
    pub empty_folders: Vec<String>,
}

impl FileQueue {
    pub fn new(processor: String) -> FileQueue {
        FileQueue {
            jobs: vec![],
            next_id: 0,
            worker: None,
            processor,
            engine: EngineKind::VoiceIsolator,
            background: false,
            pace: Pace::default(),
            pace_now: Arc::new(AtomicU8::new(0)),
            folder: None,
            model: ModelState::NotLoaded,
            picking: None,
            choosing_folder: None,
            adding: vec![],
            last_dir: None,
            hovering: false,
            refused: vec![],
            empty_folders: vec![],
        }
    }

    /// Looks through what was dropped or picked, on a thread of its own;
    /// `drive` adds what it finds.
    pub fn add(&mut self, paths: Vec<PathBuf>) {
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new()
            .name("files to add".into())
            .spawn(move || {
                let found = naming::collect(&paths);
                let refused = paths
                    .iter()
                    .filter(|p| !p.is_dir() && !naming::accepted(p))
                    .map(|p| name_of(p))
                    .collect();
                // a folder of kinds not read, or with its files in subfolders,
                // must not look as if nothing happened
                let empty = paths
                    .iter()
                    .filter(|p| p.is_dir() && naming::collect(std::slice::from_ref(p)).is_empty())
                    .map(|p| name_of(p))
                    .collect();
                let _ = tx.send((found, refused, empty));
            });
        self.adding.push(rx);
    }

    /// Queues the files found. A file that is already waiting is not added
    /// twice.
    pub fn queue(&mut self, found: Vec<PathBuf>, refused: Vec<String>) -> usize {
        self.refused = refused;
        self.empty_folders.clear();
        let mut added = 0;
        for source in found {
            let waiting = self
                .jobs
                .iter()
                .any(|j| j.source == source && !j.state.finished());
            if !waiting {
                self.jobs.push(Job {
                    id: self.next_id,
                    source,
                    state: JobState::Queued,
                });
                self.next_id += 1;
                added += 1;
            }
        }
        added
    }

    /// Whether a file is being worked on or waits.
    pub fn busy(&self) -> bool {
        self.jobs.iter().any(|j| !j.state.finished())
    }

    /// Whether a dialog is open, or dropped paths are being looked through.
    pub fn waiting(&self) -> bool {
        self.picking.is_some() || self.choosing_folder.is_some() || !self.adding.is_empty()
    }

    /// At closing, after `cancel_all`: waits, `limit` at most, for the file
    /// being worked on to stop or be finished. A file being written is
    /// finished rather than cut off, which would leave its staged copy in
    /// the person's folder; anything else stops within a few seconds.
    pub fn settle(&mut self, limit: std::time::Duration) {
        let until = std::time::Instant::now() + limit;
        while let Some(worker) = &mut self.worker {
            if worker.current.is_none() || std::time::Instant::now() >= until {
                break;
            }
            for report in worker.poll() {
                if let Report::State(id, state) = report {
                    if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id) {
                        job.state = state;
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// Stops the file being worked on and takes the waiting ones off.
    pub fn cancel_all(&mut self) {
        if let Some(worker) = &self.worker {
            worker.cancel();
        }
        let current = self.worker.as_ref().and_then(|w| w.current);
        for job in &mut self.jobs {
            if job.state == JobState::Queued && Some(job.id) != current {
                job.state = JobState::Cancelled;
            }
        }
    }

    /// Takes the finished files off the list.
    pub fn clear_finished(&mut self) {
        self.jobs.retain(|j| !j.state.finished());
    }

    /// Moves the queue on: takes the thread's reports, and hands it the next
    /// file when it is free. `wake` is how the thread asks for a redraw.
    pub fn drive(&mut self, wake: impl Fn() + Send + 'static) {
        let mut arrived = vec![];
        self.adding.retain(|rx| match rx.try_recv() {
            Ok(found) => {
                arrived.push(found);
                false
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => true,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => false,
        });
        for (found, refused, empty) in arrived {
            self.queue(found, refused);
            self.empty_folders = empty;
        }
        if let Some(worker) = &mut self.worker {
            for report in worker.poll() {
                match report {
                    Report::Loading(kind, spec) => self.model = ModelState::Loading(kind, spec),
                    Report::Loaded(kind, place) => self.model = ModelState::Loaded(kind, place),
                    Report::Unloaded => self.model = ModelState::NotLoaded,
                    Report::State(id, state) => {
                        if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id) {
                            job.state = state;
                        }
                    }
                }
            }
        }
        let free = self.worker.as_ref().is_none_or(|w| w.current.is_none());
        let next = self.jobs.iter().position(|j| j.state == JobState::Queued);
        if let (true, Some(index)) = (free, next) {
            let request = Request {
                id: self.jobs[index].id,
                source: self.jobs[index].source.clone(),
                folder: self.folder.clone(),
                background: self.background,
                processor: self.processor.clone(),
                model: self.engine,
                pace: self.pace_now.clone(),
            };
            self.pace_now.store(self.pace as u8, Ordering::Relaxed);
            self.jobs[index].state = JobState::Reading(0.0);
            self.worker
                .get_or_insert_with(|| Worker::start(wake))
                .send(request);
        }
    }
}

/// `path` as it fits, by `fits`: whole, or its last parts after "…"
/// (`…\Recordings\Clean`), or its last part alone.
pub fn tail_that_fits(path: &str, fits: impl Fn(&str) -> bool) -> String {
    if fits(path) {
        return path.to_string();
    }
    let sep = if path.contains('\\') { '\\' } else { '/' };
    let parts: Vec<&str> = path.split(['\\', '/']).filter(|p| !p.is_empty()).collect();
    for from in 1..parts.len() {
        let tail = format!("…{sep}{}", parts[from..].join(&sep.to_string()));
        if fits(&tail) || from == parts.len() - 1 {
            return tail;
        }
    }
    path.to_string()
}

/// Why a file failed, as the list says it: in the page's language, and
/// without what the decoder library adds to its own errors ("unsupported
/// feature: core (probe): …"), which means nothing to the person. The
/// thread's words are English, shared with the command line; the row shows
/// them on hover. A message of the system (access denied, a missing path)
/// comes as Windows says it, in the system's language.
pub fn explain(error: &str, portuguese: bool) -> String {
    let tr = |pt: &str, en: &str| {
        if portuguese {
            pt.to_string()
        } else {
            en.to_string()
        }
    };
    // fixed reasons, the decoder's tail dropped
    let fixed: [(&str, &str, &str); 12] = [
        (
            "not an audio or video format this program reads",
            "não é um formato de áudio ou vídeo que o programa leia",
            "not an audio or video format this program reads",
        ),
        (
            "its audio is in a codec this program cannot decode",
            "o áudio está num codec que o programa não decodifica (AC-3, E-AC-3, DTS ou outro)",
            "its audio is in a codec this program cannot decode (AC-3, E-AC-3, DTS or another)",
        ),
        (
            "the file has no audio track",
            "o arquivo não tem faixa de áudio",
            "the file has no audio track",
        ),
        (
            "no audio track that can be decoded",
            "nenhuma faixa de áudio que o programa decodifique",
            "no audio track that can be decoded",
        ),
        (
            "the file is damaged or cut short",
            "o arquivo está danificado ou incompleto",
            "the file is damaged or cut short",
        ),
        (
            "no packet of the file could be decoded",
            "nenhum trecho do arquivo pôde ser decodificado",
            "no packet of the file could be decoded",
        ),
        (
            "the sample rate changes inside the stream",
            "a taxa de amostragem muda no meio do arquivo",
            "the sample rate changes inside the file",
        ),
        (
            "the file has no audio",
            "o arquivo não tem áudio",
            "the file has no audio",
        ),
        (
            "the file is too long for a WAV file",
            "o arquivo é longo demais para um WAV (mais de umas 6 horas a 48 kHz)",
            "the file is too long for a WAV file (more than about 6 hours at 48 kHz)",
        ),
        (
            "the isolation thread stopped",
            "o processamento parou de forma inesperada",
            "the isolation stopped unexpectedly",
        ),
        (
            "the processor failed while isolating this file",
            "o processador falhou ao isolar este arquivo",
            "the processor failed while isolating this file",
        ),
        (
            "no free name for the outputs",
            "nenhum nome livre para os resultados",
            "no free name for the outputs",
        ),
    ];
    for (key, pt, en) in fixed {
        if error.starts_with(key) {
            return tr(pt, en);
        }
    }
    // "<doing> <what>: <the system's reason>": the doing translated, the
    // rest kept (a folder, Windows's own words)
    let doing: [(&str, &str, &str); 6] = [
        (
            "writing in ",
            "não foi possível gravar em ",
            "could not write in ",
        ),
        ("writing ", "não foi possível gravar ", "could not write "),
        ("creating ", "não foi possível criar ", "could not create "),
        ("opening ", "não foi possível abrir ", "could not open "),
        (
            "loading the Voice Isolator",
            "não foi possível carregar o Voice Isolator",
            "could not load the Voice Isolator",
        ),
        ("loading ", "não foi possível carregar ", "could not load "),
    ];
    for (key, pt, en) in doing {
        if let Some(rest) = error.strip_prefix(key) {
            return format!("{}{rest}", tr(pt, en));
        }
    }
    error.to_string()
}

/// A file's name, for a row of the list.
fn name_of(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// Seconds as "1:05" or "12:30:00".
fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

/// Shows a file in the file manager, selected; or opens a folder.
fn reveal(path: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // explorer wants the path quoted after the comma, not the whole switch
        let _ = std::process::Command::new("explorer")
            .raw_arg(format!("/select,\"{}\"", path.display()))
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let folder = path.parent().unwrap_or(path);
        let _ = std::process::Command::new("xdg-open").arg(folder).spawn();
    }
}

/// Opens a file with the program the system plays it with.
fn play(path: &Path) {
    let program = if cfg!(windows) {
        "explorer"
    } else {
        "xdg-open"
    };
    let _ = std::process::Command::new(program).arg(path).spawn();
}

impl Gui {
    /// Takes the files dropped on the window, wherever it was: the page of
    /// files is shown with them.
    pub(super) fn take_drops(&mut self, ctx: &egui::Context) {
        let (dropped, hovering) = ctx.input(|i| {
            (
                i.raw
                    .dropped_files
                    .iter()
                    .filter_map(|f| f.path.clone())
                    .collect::<Vec<_>>(),
                !i.raw.hovered_files.is_empty(),
            )
        });
        self.files.hovering = hovering;
        if hovering {
            ctx.request_repaint();
        }
        if !dropped.is_empty() {
            self.page = Page::Files;
            self.files.add(dropped);
        }
    }

    /// While files are dragged over the window, wherever it is, it says
    /// what a drop will do: the whole window takes the drop.
    pub(super) fn drop_overlay(&self, ctx: &egui::Context) {
        if !self.files.hovering {
            return;
        }
        let screen = ctx.screen_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("drop overlay"),
        ));
        painter.rect_filled(screen, 0.0, Color32::from_black_alpha(170));
        painter.rect_stroke(screen.shrink(6.0), 8.0, egui::Stroke::new(3.0_f32, GREEN));
        painter.text(
            screen.center(),
            egui::Align2::CENTER_CENTER,
            self.tr(
                "Solte para isolar a voz destes arquivos",
                "Drop to isolate the voice of these files",
            ),
            egui::FontId::proportional(20.0),
            Color32::WHITE,
        );
    }

    /// Moves the queue on, and takes what an open dialog answered.
    pub(super) fn drive_files(&mut self) {
        // a picture of the documentation shows a queue that does not run
        if self.demo.is_some() {
            return;
        }
        if let Some(answer) = &self.files.picking {
            match answer.try_recv() {
                Ok(paths) => {
                    self.files.picking = None;
                    if let Some(dir) = paths.first().and_then(|p| p.parent()) {
                        self.files.last_dir = Some(dir.to_path_buf());
                        self.save_settings();
                    }
                    if !paths.is_empty() {
                        self.files.add(paths);
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => self.files.picking = None,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(answer) = &self.files.choosing_folder {
            match answer.try_recv() {
                Ok(folder) => {
                    self.files.choosing_folder = None;
                    if let Some(folder) = folder {
                        self.files.folder = Some(folder);
                        self.save_settings();
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.files.choosing_folder = None
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        let wake = self.wake.clone();
        self.files.drive(move || {
            if let Some(wake) = &wake {
                wake()
            }
        });
    }

    /// Names the window's fonts cannot draw (Japanese, Chinese, Korean)
    /// get a Windows font, the first time one appears: in the queue, or
    /// among what a drop refused.
    /// "on" a GPU as the Processor list names it ("na GPU 0 - AMD Radeon RX
    /// 7900 XT"), from its spec or its description ("rocm:0 (AMD Radeon RX
    /// 7900 XT)"); with the description when the list does not have it.
    fn on_gpu(&self, gpu: &str) -> String {
        let spec = gpu.split(' ').next().unwrap_or(gpu);
        match self.processors.iter().find(|p| p.0 == spec) {
            Some((_, label)) => format!("{} {label}", self.tr("na", "on")),
            None => format!("{} {gpu}", self.tr("na GPU", "on the GPU")),
        }
    }

    pub(super) fn cover_names(&mut self, ctx: &egui::Context) {
        let next = self.files.jobs.iter().map(|j| j.id + 1).max().unwrap_or(0);
        let fresh: Vec<String> = self
            .files
            .jobs
            .iter()
            .filter(|j| j.id >= self.fonts.checked)
            .map(|j| j.source.to_string_lossy().into_owned())
            .chain(self.files.refused.iter().cloned())
            .chain(self.files.empty_folders.iter().cloned())
            .chain(
                self.files
                    .folder
                    .iter()
                    .map(|f| f.to_string_lossy().into_owned()),
            )
            .collect();
        self.fonts.checked = self.fonts.checked.max(next);
        self.fonts.cover(ctx, fresh.iter().map(String::as_str));
    }

    /// The page.
    pub(super) fn files_ui(&mut self, ui: &mut egui::Ui) {
        ui.small(self.tr(
            "Isola a voz de gravações e vídeos com o modelo escolhido abaixo. O resultado sai em WAV, e a sessão ao vivo continua enquanto isso.",
            "Isolates the voice of recordings and videos with the model chosen below. The result is a WAV file, and the live session goes on meanwhile.",
        ));
        ui.add_space(6.0);
        self.drop_zone(ui);
        ui.add_space(8.0);
        self.files_settings(ui);
        ui.add_space(8.0);
        self.files_list(ui);
    }

    fn drop_zone(&mut self, ui: &mut egui::Ui) {
        let hovering = self.files.hovering;
        let stroke = if hovering {
            egui::Stroke::new(2.0_f32, GREEN)
        } else {
            egui::Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color)
        };
        let fill = if hovering {
            GREEN.gamma_multiply(0.12)
        } else {
            ui.visuals().extreme_bg_color
        };
        egui::Frame::none()
            .stroke(stroke)
            .fill(fill)
            .rounding(6.0)
            .inner_margin(egui::Margin::symmetric(12.0, 16.0))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new(if hovering {
                            self.tr("Solte para isolar a voz", "Drop to isolate the voice")
                        } else {
                            self.tr(
                                "Arraste arquivos de áudio ou vídeo para cá",
                                "Drag audio or video files here",
                            )
                        })
                        .size(16.0),
                    );
                    ui.small(
                        "mp4 · mov · mkv · webm · m4a · mp3 · ogg · opus · wav · flac · aac · aiff",
                    );
                    ui.add_space(6.0);
                    let label = self.tr("Escolher arquivos…", "Choose files…");
                    let open = self.files.picking.is_none();
                    if ui.add_enabled(open, egui::Button::new(label)).clicked() {
                        self.files.picking = Some(dialog::pick_files(
                            self.dialog_parent.clone(),
                            self.tr(
                                "Arquivos para isolar a voz",
                                "Files to isolate the voice of",
                            ),
                            self.tr("Áudio e vídeo", "Audio and video"),
                            self.tr("Todos os arquivos", "All files"),
                            self.files.last_dir.as_deref(),
                        ));
                    }
                });
            });
        if !self.files.refused.is_empty() {
            ui.colored_label(
                YELLOW,
                format!(
                    "{} {}",
                    self.tr(
                        "Não é áudio nem vídeo que o programa leia:",
                        "Not audio or video the program reads:"
                    ),
                    self.files.refused.join(", ")
                ),
            );
        }
        if !self.files.empty_folders.is_empty() {
            let text = if self.files.empty_folders.len() == 1 {
                self.tr(
                    "Nenhum áudio ou vídeo que o programa leia nesta pasta (as subpastas não são abertas):",
                    "No audio or video the program reads in this folder (subfolders are not opened):",
                )
            } else {
                self.tr(
                    "Nenhum áudio ou vídeo que o programa leia nestas pastas (as subpastas não são abertas):",
                    "No audio or video the program reads in these folders (subfolders are not opened):",
                )
            };
            ui.colored_label(
                YELLOW,
                format!("{text} {}", self.files.empty_folders.join(", ")),
            );
        }
    }

    fn files_settings(&mut self, ui: &mut egui::Ui) {
        let editable = !self.files.busy();
        let before = (
            self.files.engine,
            self.files.processor.clone(),
            self.files.background,
            self.files.folder.clone(),
            self.files.pace,
        );
        egui::Grid::new("files settings")
            .num_columns(2)
            .spacing([12.0, 8.0])
            .show(ui, |ui| {
                ui.label(self.tr("Modelo", "Model"));
                ui.add_enabled_ui(editable, |ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            for kind in EngineKind::ALL {
                                ui.selectable_value(&mut self.files.engine, kind, model_name(kind));
                            }
                        });
                        ui.small(match self.files.engine {
                            EngineKind::VoiceIsolator => self.tr(
                                "melhor qualidade: separa a voz de tudo, música também (modelo offline)",
                                "best quality: separates the voice from everything, music too (offline model)",
                            ),
                            EngineKind::Dtln => self.tr(
                                "leve, só remove ruído; a voz sai limitada a 8 kHz (16 kHz)",
                                "light, removes noise only; the voice comes out limited to 8 kHz (16 kHz)",
                            ),
                            EngineKind::DeepFilterNet => self.tr(
                                "leve, só remove ruído, 48 kHz; rápido na CPU",
                                "light, removes noise only, 48 kHz; fast on the CPU",
                            ),
                        });
                    });
                });
                ui.end_row();

                ui.label(self.tr("Processador", "Processor"));
                ui.add_enabled_ui(editable, |ui| {
                    let shown = match self.processors.iter().find(|p| p.0 == self.files.processor) {
                        Some(p) => p.1.clone(),
                        None => self.marked(&self.files.processor.clone(), false),
                    };
                    egui::ComboBox::from_id_salt("files processor")
                        .width(300.0)
                        .selected_text(shown)
                        .show_ui(ui, |ui| {
                            for (spec, label) in self.processors.clone() {
                                ui.selectable_value(&mut self.files.processor, spec, label);
                            }
                        });
                });
                ui.end_row();

                let on_gpu = self.files.processor != "cpu";
                ui.label(if on_gpu {
                    self.tr("Uso da GPU", "GPU use")
                } else {
                    self.tr("Uso da CPU", "CPU use")
                });
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        for choice in Pace::ALL {
                            let label = match choice {
                                Pace::Fastest => self.tr("Mais rápido", "Fastest"),
                                Pace::Balanced => self.tr("Equilibrado", "Balanced"),
                                Pace::Economy => self.tr("Econômico", "Economy"),
                            };
                            ui.selectable_value(&mut self.files.pace, choice, label);
                        }
                    });
                    // on the CPU the light models use one thread and the Voice
                    // Isolator a few: the rests are told, not a share of it
                    ui.small(match (self.files.pace, on_gpu) {
                        (Pace::Fastest, true) => self.tr(
                            "toda a GPU enquanto isola: termina antes",
                            "the whole GPU while isolating: done soonest",
                        ),
                        (Pace::Balanced, true) => self.tr(
                            "cerca de metade da GPU: leva umas duas vezes mais",
                            "about half the GPU: takes about twice as long",
                        ),
                        (Pace::Economy, true) => self.tr(
                            "cerca de um quarto da GPU: leva umas quatro vezes mais",
                            "about a quarter of the GPU: takes about four times as long",
                        ),
                        (Pace::Fastest, false) => self.tr(
                            "sem pausas enquanto isola: termina antes",
                            "no rests while isolating: done soonest",
                        ),
                        (Pace::Balanced, false) => self.tr(
                            "descansa metade do tempo: leva umas duas vezes mais",
                            "rests half the time: takes about twice as long",
                        ),
                        (Pace::Economy, false) => self.tr(
                            "descansa três quartos do tempo: leva umas quatro vezes mais",
                            "rests three quarters of the time: takes about four times as long",
                        ),
                    });
                });
                // a change applies to the file being isolated, at its next step
                self.files
                    .pace_now
                    .store(self.files.pace as u8, Ordering::Relaxed);
                ui.end_row();

                // told, not chosen: nothing isolates a file better than the
                // offline model's one pass (examples/file_quality_probe.rs)
                ui.label(self.tr("Qualidade", "Quality"));
                ui.vertical(|ui| {
                    let voice_isolator = self.files.engine == EngineKind::VoiceIsolator;
                    ui.label(if voice_isolator {
                        self.tr("Máxima", "Maximum")
                    } else {
                        self.tr("Leve", "Light")
                    });
                    ui.small(if voice_isolator {
                        self.tr(
                            "sempre, em arquivos: o modelo offline vê o arquivo inteiro",
                            "always, for files: the offline model sees the whole file",
                        )
                    } else {
                        self.tr(
                            "para a máxima, escolha o modelo Voice Isolator",
                            "for the maximum, choose the Voice Isolator model",
                        )
                    });
                });
                ui.end_row();

                ui.label(self.tr("Salvar em", "Save to"));
                ui.horizontal_wrapped(|ui| {
                    // a long folder is cut short (whole on hover) and the
                    // buttons go below it: everything stays in the window
                    ui.set_max_width(ui.available_width());
                    let shown = match &self.files.folder {
                        Some(folder) => folder.display().to_string(),
                        None => self
                            .tr("a mesma pasta de cada arquivo", "the folder of each file")
                            .to_string(),
                    };
                    // room left for the buttons beside it when it is short
                    // room for the first button beside it; the second wraps
                    let room = (ui.available_width() - 130.0).max(120.0);
                    // a long folder keeps its end, which tells folders apart
                    let font = egui::TextStyle::Body.resolve(ui.style());
                    let short = tail_that_fits(&shown, |text| {
                        ui.fonts(|f| {
                            f.layout_no_wrap(text.to_string(), font.clone(), egui::Color32::WHITE)
                                .size()
                                .x
                                <= room
                        })
                    });
                    ui.scope(|ui| {
                        ui.set_max_width(room);
                        ui.add(egui::Label::new(&short).truncate())
                            .on_hover_text(&shown);
                    });
                    let label = self.tr("Escolher pasta…", "Choose folder…");
                    let open = self.files.choosing_folder.is_none();
                    if ui.add_enabled(open, egui::Button::new(label).small()).clicked() {
                        self.files.choosing_folder = Some(dialog::pick_folder(
                            self.dialog_parent.clone(),
                            self.tr("Pasta para os resultados", "Folder for the results"),
                            self.files.folder.as_deref().or(self.files.last_dir.as_deref()),
                        ));
                    }
                    if self.files.folder.is_some() {
                        let label = self.tr("Usar a pasta de cada arquivo", "Use each file's folder");
                        if ui.small_button(label).clicked() {
                            self.files.folder = None;
                        }
                    }
                });
                ui.end_row();

                ui.label("");
                ui.vertical(|ui| {
                    let label = self.tr(
                        "Salvar também o fundo (o que foi removido)",
                        "Also save the background (what was removed)",
                    );
                    ui.checkbox(&mut self.files.background, label);
                });
                ui.end_row();
            });
        ui.add(
            egui::Label::new(
                RichText::new(self.tr(
                    "Nomes: <arquivo>_clean.wav e <arquivo>_clean_background.wav. Nada é sobrescrito: um nome em uso ganha um número.",
                    "Names: <file>_clean.wav and <file>_clean_background.wav. Nothing is overwritten: a name in use gets a number.",
                ))
                .small(),
            )
            .wrap(),
        );
        let after = (
            self.files.engine,
            self.files.processor.clone(),
            self.files.background,
            self.files.folder.clone(),
            self.files.pace,
        );
        if after != before {
            self.save_settings();
        }
    }

    fn files_list(&mut self, ui: &mut egui::Ui) {
        match &self.files.model {
            ModelState::Loading(kind, spec) => {
                let place = if spec == "cpu" {
                    self.tr("na CPU", "on the CPU").to_string()
                } else {
                    self.on_gpu(spec)
                };
                ui.small(format!(
                    "{} {} {place}…",
                    self.tr("Carregando o", "Loading"),
                    model_name(*kind),
                ));
            }
            ModelState::Loaded(kind, place) => {
                let place = match place {
                    Place::Cpu(1) => self
                        .tr("na CPU (uma thread)", "on the CPU (one thread)")
                        .to_string(),
                    Place::Cpu(n) => format!("{} ({n} threads)", self.tr("na CPU", "on the CPU")),
                    Place::Gpu(gpu) => self.on_gpu(gpu),
                };
                ui.small(format!(
                    "{}: {} {place}",
                    self.tr("Modelo carregado", "Model loaded"),
                    model_name(*kind),
                ));
            }
            ModelState::NotLoaded => {}
        }
        if self.files.jobs.is_empty() {
            return;
        }
        ui.separator();
        let mut remove = None;
        for job in &self.files.jobs {
            let removable = job.state == JobState::Queued || job.state.finished();
            // the name, cut short to the window, with the × that takes the
            // row off at the right
            ui.horizontal(|ui| {
                let room = (ui.available_width() - if removable { 28.0 } else { 0.0 }).max(60.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(room, 18.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_min_width(room);
                        ui.add(egui::Label::new(name_of(&job.source)).truncate())
                            .on_hover_text(job.source.display().to_string());
                    },
                );
                if removable
                    && ui
                        .small_button("×")
                        .on_hover_text(self.tr("Tirar da lista", "Remove from the list"))
                        .clicked()
                {
                    remove = Some(job.id);
                }
            });
            // what became of it, and what can be done with it: on as many
            // lines as the window needs
            ui.horizontal_wrapped(|ui| {
                ui.set_max_width(ui.available_width());
                ui.add_space(14.0);
                let bar = (ui.available_width() - 8.0).clamp(80.0, 260.0);
                match &job.state {
                    JobState::Queued => {
                        ui.weak(self.tr("na fila", "queued"));
                    }
                    JobState::Reading(done) => {
                        ui.add(
                            egui::ProgressBar::new(*done as f32)
                                .desired_width(bar)
                                .text(self.tr("lendo o arquivo…", "reading the file…")),
                        );
                    }
                    JobState::Isolating { done, seconds } => {
                        ui.add(
                            egui::ProgressBar::new(*done as f32)
                                .desired_width(bar)
                                .text(format!("{:.0}% · {}", 100.0 * done, clock(*seconds)))
                                .fill(GREEN),
                        );
                    }
                    JobState::Writing => {
                        ui.label(self.tr("gravando…", "writing…"));
                    }
                    JobState::Done {
                        voice,
                        background,
                        took,
                        seconds,
                    } => {
                        ui.colored_label(
                            GREEN,
                            format!(
                                "{} {} ({} {})",
                                self.tr("pronto:", "done:"),
                                clock(*seconds),
                                self.tr("em", "in"),
                                clock(*took)
                            ),
                        );
                        if ui
                            .small_button(self.tr("Ouvir", "Play"))
                            .on_hover_text(voice.display().to_string())
                            .clicked()
                        {
                            play(voice);
                        }
                        if ui
                            .small_button(self.tr("Mostrar na pasta", "Show in folder"))
                            .clicked()
                        {
                            reveal(voice);
                        }
                        if let Some(background) = background {
                            if ui
                                .small_button(self.tr("Fundo", "Background"))
                                .on_hover_text(background.display().to_string())
                                .clicked()
                            {
                                play(background);
                            }
                        }
                    }
                    JobState::Failed(error) => {
                        ui.colored_label(RED, self.tr("erro:", "error:"))
                            .on_hover_text(error);
                        // the reason in the page's language, whole, wrapped;
                        // the program's own words on hover
                        ui.add(
                            egui::Label::new(
                                RichText::new(explain(error, self.portuguese))
                                    .small()
                                    .color(Color32::GRAY),
                            )
                            .wrap(),
                        )
                        .on_hover_text(error);
                    }
                    JobState::Cancelled => {
                        ui.weak(self.tr("cancelado", "cancelled"));
                    }
                }
            });
            ui.add_space(4.0);
        }
        if let Some(id) = remove {
            self.files.jobs.retain(|j| j.id != id);
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    self.files.busy(),
                    egui::Button::new(self.tr("Cancelar", "Cancel")),
                )
                .clicked()
            {
                self.files.cancel_all();
            }
            let any_finished = self.files.jobs.iter().any(|j| j.state.finished());
            if ui
                .add_enabled(
                    any_finished,
                    egui::Button::new(self.tr("Limpar concluídos", "Clear finished")),
                )
                .clicked()
            {
                self.files.clear_finished();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{explain, tail_that_fits};

    #[test]
    fn a_failure_is_told_in_the_page_language_without_the_decoder_words() {
        let probe = "not an audio or video format this program reads: unsupported feature: core (probe): no suitable format reader found";
        assert_eq!(
            explain(probe, true),
            "não é um formato de áudio ou vídeo que o programa leia"
        );
        assert_eq!(
            explain(probe, false),
            "not an audio or video format this program reads"
        );
        assert_eq!(
            explain("the file has no audio track", true),
            "o arquivo não tem faixa de áudio"
        );
        assert_eq!(
            explain("the file has no audio", true),
            "o arquivo não tem áudio"
        );
        assert_eq!(
            explain("writing in D:\\Saída: Acesso negado. (os error 5)", true),
            "não foi possível gravar em D:\\Saída: Acesso negado. (os error 5)"
        );
        assert_eq!(
            explain("loading DTLN: no such file", false),
            "could not load DTLN: no such file"
        );
        // what it does not know stays as it is
        assert_eq!(explain("something else", true), "something else");
    }

    #[test]
    fn a_long_folder_keeps_its_end() {
        let fits = |n: usize| move |t: &str| t.chars().count() <= n;
        let path = r"C:\Users\Me\AppData\Local\Temp\出力フォルダ\処理済み";

        assert_eq!(tail_that_fits(path, fits(100)), path);
        assert_eq!(tail_that_fits(path, fits(16)), r"…\出力フォルダ\処理済み");
        assert_eq!(tail_that_fits(path, fits(3)), r"…\処理済み");
        assert_eq!(
            tail_that_fits("C:/Users/Me/Videos/clean", fits(16)),
            "…/Videos/clean"
        );
    }
}
