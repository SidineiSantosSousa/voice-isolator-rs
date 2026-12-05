//! The interpreter on the Main page: its switch and its language beside
//! Mute and Bypass, and under them what it needs or is doing. Its pieces
//! (other projects' models, 681 MB for English) are fetched from here, when
//! the person asks, and never before.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{self, RichText};
use voice_isolator::interp::{self, pieces, Language, Report, Stage};

use super::{Gui, Phase, RED, YELLOW};

/// A fetch of the pieces, on its own thread.
struct Fetch {
    cancel: Arc<AtomicBool>,
    progress: Arc<Mutex<Option<pieces::Progress>>>,
    done: Receiver<Result<(), String>>,
}

pub struct InterpreterState {
    /// The switch, as the person left it (saved).
    pub on: bool,
    /// The language spoken (saved).
    pub to: Language,
    /// Which of the preset voices speaks, for a language spoken by one
    /// (saved).
    pub speaker: usize,
    fetch: Option<Fetch>,
    /// Why the last fetch stopped, if it failed.
    error: Option<String>,
    /// The bytes still to fetch for a language, and when that was looked at.
    missing: Option<(u64, Instant, Language)>,
    /// A picture of the documentation: what it shows of the interpreter.
    pub posed: Option<Report>,
    /// The pieces' folder, when it is not the program's own (tests).
    pub place: Option<PathBuf>,
}

impl Default for InterpreterState {
    fn default() -> InterpreterState {
        InterpreterState {
            on: false,
            to: Language::default(),
            speaker: interp::DEFAULT_SPEAKER,
            fetch: None,
            error: None,
            missing: None,
            posed: None,
            place: None,
        }
    }
}

/// How often the pieces' folder is looked at.
const LOOK_EVERY: Duration = Duration::from_secs(3);

impl InterpreterState {
    /// Where the pieces are kept.
    fn folder(&self) -> PathBuf {
        self.place.clone().unwrap_or_else(pieces::folder)
    }

    /// The bytes of the pieces not yet fetched for the language chosen: 0
    /// when it can run.
    pub fn missing(&mut self) -> u64 {
        if self.posed.is_some() {
            return 0;
        }
        match self.missing {
            Some((bytes, at, to)) if to == self.to && at.elapsed() < LOOK_EVERY => bytes,
            _ => {
                let bytes = pieces::missing_bytes(&self.folder(), self.to);
                self.missing = Some((bytes, Instant::now(), self.to));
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
        let (folder, to) = (self.folder(), self.to);
        let spawned = std::thread::Builder::new()
            .name("interpreter pieces".into())
            .spawn(move || {
                let result = pieces::fetch_missing(&folder, to, &stop, &mut |now| {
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

/// The name of a preset voice: five of women, then five of men.
fn speaker_name(portuguese: bool, speaker: usize) -> String {
    let (kind, number) = (speaker / 5, speaker % 5 + 1);
    match (portuguese, kind) {
        (true, 0) => format!("Feminina {number}"),
        (true, _) => format!("Masculina {number}"),
        (false, 0) => format!("Female {number}"),
        (false, _) => format!("Male {number}"),
    }
}

impl Gui {
    fn language_name(&self, language: Language) -> &'static str {
        match language {
            Language::English => self.tr("inglês", "English"),
            Language::Japanese => self.tr("japonês", "Japanese"),
        }
    }

    /// What the session is told: the interpreter runs when it is switched
    /// on and its pieces are there. Never in a self-check.
    pub(super) fn interpreter_wanted(&mut self) -> bool {
        // here, and not where it is drawn: a fetch ends on any page, and
        // with the window hidden
        self.interpreter.poll();
        let rehearsal = self.self_check.is_some();
        self.interpreter.on && !rehearsal && self.interpreter.missing() == 0
    }

    /// The switch and the language, in the row of Mute and Bypass.
    pub(super) fn interpreter_switch(&mut self, ui: &mut egui::Ui) {
        let before = (self.interpreter.on, self.interpreter.to);
        let label = self.tr("Intérprete", "Interpreter");
        ui.toggle_value(&mut self.interpreter.on, label)
            .on_hover_text(self.tr(
                "Envia a tradução do que você fala (português, espanhol, francês, italiano), falada depois de cada frase: em inglês com a sua própria voz, um a dois segundos depois; em japonês com uma voz pronta, dois a três segundos depois. A sua voz original não é enviada. Com o Desvio ligado, traduz o microfone sem filtro.",
                "Sends the translation of what you say (Portuguese, Spanish, French, Italian), spoken after each sentence: in English with your own voice, one to two seconds later; in Japanese with a preset voice, two to three seconds later. Your own voice is not sent. With Bypass on, the unfiltered microphone is translated.",
            ));
        let mut to = self.interpreter.to;
        egui::ComboBox::from_id_salt("interpret_to")
            .selected_text(self.language_name(to))
            .width(90.0)
            .show_ui(ui, |ui| {
                for language in Language::ALL {
                    ui.selectable_value(&mut to, language, self.language_name(language));
                }
            })
            .response
            .on_hover_text(self.tr(
                "O idioma em que a tradução é falada. Trocar com a sessão ativa recarrega os modelos do intérprete (alguns segundos).",
                "The language the translation is spoken in. Changing it with a session running loads the interpreter's models again (a few seconds).",
            ));
        self.interpreter.to = to;
        if (self.interpreter.on, self.interpreter.to) != before {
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
                "{} ({}) {} {} MB {}",
                self.tr("O intérprete", "The interpreter"),
                self.language_name(self.interpreter.to),
                self.tr("precisa baixar", "needs to download"),
                megabytes(missing),
                self.tr(
                    "de modelos de outros projetos (reconhecedor de fala, tradutor e voz), uma vez só; no disco eles ocupam cerca de uma vez e meia isso.",
                    "of other projects' models (speech recognizer, translator and voice), once; on the disk they take about one and a half times that.",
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
        // what was said may be in letters the window's fonts do not have
        let ctx = ui.ctx().clone();
        self.fonts.cover(&ctx, [report.said.as_str()]);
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
        match self.interpreter.to {
            Language::English => self.own_voice_ui(ui, &report),
            Language::Japanese => self.speaker_ui(ui),
        }
    }

    /// The person's own voice, which English is spoken with: how much of
    /// it is learnt, and the way to forget it.
    fn own_voice_ui(&mut self, ui: &mut egui::Ui, report: &Report) {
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

    /// The preset voice that speaks: the next sentence is said with it.
    fn speaker_ui(&mut self, ui: &mut egui::Ui) {
        let before = self.interpreter.speaker;
        let mut speaker = before.min(interp::SPEAKERS - 1);
        let portuguese = self.portuguese;
        ui.horizontal(|ui| {
            ui.small(self.tr("Voz:", "Voice:"));
            egui::ComboBox::from_id_salt("interpret_voice")
                .selected_text(RichText::new(speaker_name(portuguese, speaker)).small())
                .width(110.0)
                .show_ui(ui, |ui| {
                    for number in 0..interp::SPEAKERS {
                        ui.selectable_value(&mut speaker, number, speaker_name(portuguese, number));
                    }
                })
                .response
                .on_hover_text(self.tr(
                    "Em japonês a tradução é falada por uma voz pronta: o modelo que imita a sua voz só fala inglês.",
                    "In Japanese the translation is spoken by a preset voice: the model that takes your voice speaks English only.",
                ));
        });
        if speaker != before {
            self.interpreter.speaker = speaker;
            self.save_settings();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::speaker_name;

    #[test]
    fn the_preset_voices_are_named_five_and_five() {
        assert_eq!(speaker_name(true, 0), "Feminina 1");
        assert_eq!(speaker_name(true, 4), "Feminina 5");
        assert_eq!(speaker_name(true, 5), "Masculina 1");
        assert_eq!(speaker_name(false, 9), "Male 5");
    }
}
