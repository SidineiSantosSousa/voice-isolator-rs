//! The interpreter on the Main page: its switch beside Mute and Bypass, and
//! under them what it needs or is doing. Its pieces (681 MB of other
//! projects' models) are fetched from here, when the person asks, and never
//! before.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{self, RichText};
use voice_isolator::interp::{self, pieces, Report, Stage};

use super::{Gui, Phase, RED, YELLOW};

/// A fetch of the pieces, on its own thread.
struct Fetch {
    cancel: Arc<AtomicBool>,
    progress: Arc<Mutex<Option<pieces::Progress>>>,
    done: Receiver<Result<(), String>>,
}

#[derive(Default)]
pub struct InterpreterState {
    /// The switch, as the person left it (saved).
    pub on: bool,
    fetch: Option<Fetch>,
    /// Why the last fetch stopped, if it failed.
    error: Option<String>,
    /// The bytes still to fetch, and when that was looked at.
    missing: Option<(u64, Instant)>,
    /// A picture of the documentation: what it shows of the interpreter.
    pub posed: Option<Report>,
    /// The pieces' folder, when it is not the program's own (tests).
    pub place: Option<PathBuf>,
}

/// How often the pieces' folder is looked at.
const LOOK_EVERY: Duration = Duration::from_secs(3);

impl InterpreterState {
    /// Where the pieces are kept.
    fn folder(&self) -> PathBuf {
        self.place.clone().unwrap_or_else(pieces::folder)
    }

    /// The bytes of the pieces not yet fetched: 0 when it can run.
    pub fn missing(&mut self) -> u64 {
        if self.posed.is_some() {
            return 0;
        }
        match self.missing {
            Some((bytes, at)) if at.elapsed() < LOOK_EVERY => bytes,
            _ => {
                let bytes = pieces::missing_bytes(&self.folder());
                self.missing = Some((bytes, Instant::now()));
                bytes
            }
        }
    }

    /// Whether the window has something of it moving to draw.
    pub fn fetching(&self) -> bool {
        self.fetch.is_some()
    }

    fn start_fetch(&mut self) {
        let cancel = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(Mutex::new(None));
        let (tx, done) = mpsc::channel();
        let (stop, told) = (cancel.clone(), progress.clone());
        let folder = self.folder();
        let spawned = std::thread::Builder::new()
            .name("interpreter pieces".into())
            .spawn(move || {
                let result = pieces::fetch_missing(&folder, &stop, &mut |now| {
                    *told.lock().unwrap_or_else(|e| e.into_inner()) = Some(now);
                });
                let _ = tx.send(result.map_err(|e| format!("{e:#}")));
            });
        self.error = spawned.err().map(|e| e.to_string());
        if self.error.is_none() {
            self.fetch = Some(Fetch {
                cancel,
                progress,
                done,
            });
        }
    }

    /// Takes the end of a fetch, if it ended.
    fn poll(&mut self) {
        let Some(fetch) = &self.fetch else {
            return;
        };
        if let Ok(result) = fetch.done.try_recv() {
            let cancelled = fetch.cancel.load(Ordering::Relaxed);
            self.error = result.err().filter(|_| !cancelled);
            self.fetch = None;
            self.missing = None;
        }
    }
}

fn megabytes(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20)
}

impl Gui {
    /// What the session is told: the interpreter runs when it is switched
    /// on and its pieces are there. Never in a self-check fed from a file.
    pub(super) fn interpreter_wanted(&mut self) -> bool {
        // here, and not where it is drawn: a fetch ends on any page, and
        // with the window hidden
        self.interpreter.poll();
        let rehearsal = self.self_check.is_some();
        self.interpreter.on && !rehearsal && self.interpreter.missing() == 0
    }

    /// The switch, in the row of Mute and Bypass.
    pub(super) fn interpreter_switch(&mut self, ui: &mut egui::Ui) {
        let before = self.interpreter.on;
        let label = self.tr("Intérprete (inglês)", "Interpreter (English)");
        ui.toggle_value(&mut self.interpreter.on, label)
            .on_hover_text(self.tr(
                "Envia a tradução para o inglês do que você fala (português, espanhol, francês, italiano), falada com a sua voz, um a dois segundos depois de cada frase. A sua voz original não é enviada. Com o Desvio ligado, traduz o microfone sem filtro.",
                "Sends the English translation of what you say (Portuguese, Spanish, French, Italian), spoken with your voice, one to two seconds after each sentence. Your own voice is not sent. With Bypass on, the unfiltered microphone is translated.",
            ));
        if self.interpreter.on != before {
            self.save_settings();
        }
    }

    /// Under the row: what the interpreter needs, or what it is doing.
    pub(super) fn interpreter_ui(&mut self, ui: &mut egui::Ui) {
        if !self.interpreter.on {
            return;
        }
        if !pieces::supported() && self.interpreter.posed.is_none() {
            ui.small(self.tr(
                "O intérprete só está disponível no Windows de 64 bits.",
                "The interpreter is available on 64-bit Windows only.",
            ));
            return;
        }
        // a fetch going on
        if let Some(fetch) = &self.interpreter.fetch {
            let now = *fetch.progress.lock().unwrap_or_else(|e| e.into_inner());
            let (done, total, unpacking) =
                now.map_or((0, 0, false), |p| (p.done, p.total, p.unpacking));
            let text = format!(
                "{} {} / {} MB",
                if unpacking {
                    self.tr("desempacotando…", "unpacking…")
                } else {
                    self.tr("baixando…", "downloading…")
                },
                megabytes(done),
                megabytes(total)
            );
            let cancel = self.tr("Cancelar", "Cancel");
            let mut stop = false;
            ui.horizontal(|ui| {
                let fraction = if total > 0 {
                    done as f32 / total as f32
                } else {
                    0.0
                };
                ui.add(
                    egui::ProgressBar::new(fraction)
                        .desired_width(300.0)
                        .text(RichText::new(text).small()),
                );
                stop = ui.small_button(cancel).clicked();
            });
            if stop {
                fetch.cancel.store(true, Ordering::Relaxed);
            }
            return;
        }
        // pieces to fetch
        let missing = self.interpreter.missing();
        if missing > 0 {
            let text = format!(
                "{} {} MB {}",
                self.tr("O intérprete precisa de", "The interpreter needs"),
                megabytes(missing),
                self.tr(
                    "de modelos de outros projetos (reconhecedor de fala, tradutor e voz), baixados uma vez; ocupam cerca de 1 GB no disco.",
                    "of other projects' models (speech recognizer, translator and voice), fetched once; about 1 GB on the disk.",
                )
            );
            let fetch = self.tr("Baixar", "Download");
            let mut start = false;
            ui.horizontal_wrapped(|ui| {
                ui.small(text);
                start = ui.small_button(fetch).clicked();
            });
            if let Some(why) = &self.interpreter.error {
                ui.colored_label(
                    RED,
                    RichText::new(format!(
                        "{} {why}",
                        self.tr("O download parou:", "The download stopped:")
                    ))
                    .small(),
                );
            }
            if start {
                self.interpreter.start_fetch();
            }
            return;
        }
        // ready to run: what it is doing
        let running = matches!(self.phase, Phase::Running(_));
        let report = match &self.interpreter.posed {
            Some(posed) => posed.clone(),
            None => self.controls.interpreter.report(),
        };
        match &report.stage {
            _ if !running => {
                ui.small(self.tr(
                    "O intérprete entra quando a sessão estiver ativa.",
                    "The interpreter comes in when the session is running.",
                ));
            }
            Stage::Off | Stage::Loading => {
                ui.colored_label(
                    YELLOW,
                    RichText::new(self.tr(
                        "Carregando os modelos do intérprete… (a sua voz segue normal até lá)",
                        "Loading the interpreter's models… (your voice goes on as usual until then)",
                    ))
                    .small(),
                );
            }
            Stage::Failed(why) => {
                ui.colored_label(
                    RED,
                    RichText::new(format!(
                        "{} {why}",
                        self.tr("O intérprete falhou:", "The interpreter failed:")
                    ))
                    .small(),
                );
            }
            Stage::Ready if report.sentences == 0 && report.dropped == 0 => {
                ui.small(self.tr(
                    "Intérprete pronto: fale uma frase e faça uma pausa.",
                    "Interpreter ready: say a sentence and pause.",
                ));
            }
            Stage::Ready => {
                ui.small(format!("{} {}", self.tr("ouvi:", "heard:"), report.heard));
                if !report.said.is_empty() {
                    ui.small(format!("{} {}", self.tr("disse:", "said:"), report.said));
                }
                if report.dropped > 0 {
                    ui.colored_label(
                        YELLOW,
                        RichText::new(format!(
                            "{} {}",
                            report.dropped,
                            self.tr(
                                "frase(s) pulada(s): a tradução estava mais de 20 s atrasada",
                                "sentence(s) skipped: the translation was more than 20 s behind",
                            )
                        ))
                        .small(),
                    );
                }
            }
        }
        // the voice it speaks with, and the way to forget it
        if report.stage == Stage::Ready && report.voice < 7.9 {
            ui.small(format!(
                "{} {:.0} / 8 s",
                self.tr("aprendendo a sua voz:", "learning your voice:"),
                report.voice
            ));
        }
        let folder = self.interpreter.folder();
        let kept = pieces::layout(&folder).own_voice.is_file();
        if kept && self.interpreter.posed.is_none() {
            let forget = self.tr("Esquecer minha voz", "Forget my voice");
            if ui
                .small_button(forget)
                .on_hover_text(self.tr(
                    "Apaga os 8 s da sua fala guardados neste computador para a voz do intérprete. Ela é aprendida de novo quando o intérprete for ligado.",
                    "Deletes the 8 s of your speech kept on this computer for the interpreter's voice. It is learnt again when the interpreter is next turned on.",
                ))
                .clicked()
            {
                interp::forget_own_voice(&folder);
            }
        }
    }
}
