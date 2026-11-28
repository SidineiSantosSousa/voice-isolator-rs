//! Keeping a session wanted: it starts when what it needs is there, and
//! until then the window says what it is waiting for.
//!
//! At sign-in a wireless headset, the virtual cable or the GPU's driver may
//! not be there yet. The choice is never changed for something that is: a
//! session on another microphone, or on the CPU, would be a different
//! session from the one that was asked for. The window waits, and looks
//! again every few seconds.

use std::time::{Duration, Instant};

use voice_isolator::live;

use super::{Gui, Phase};

/// How often what is missing is looked for again.
pub const DEVICE_CHECK: Duration = Duration::from_secs(3);

/// A session that ran this long was a working one: the next fall starts
/// the waits over.
pub const STABLE_AFTER: Duration = Duration::from_secs(60);

/// How long to wait before trying again after `failures` failures in a
/// row: 2 s, 5 s, 15 s, 30 s, then every minute.
pub fn retry_delay(failures: usize) -> Duration {
    Duration::from_secs(match failures {
        0 | 1 => 2,
        2 => 5,
        3 => 15,
        4 => 30,
        _ => 60,
    })
}

impl Gui {
    /// Asks for a session. `by_hand` is the Start button or the tray's
    /// menu: a person choosing to start takes the default microphone as it
    /// is now. A start the program makes by itself wants the microphone the
    /// last session used.
    pub(super) fn request_start(&mut self, by_hand: bool) {
        self.want_running = true;
        self.accept_default_input = by_hand;
        self.by_hand = by_hand;
        self.failures = 0;
        self.try_start(Instant::now());
    }

    /// Ends the session, or the wait for one.
    pub(super) fn request_stop(&mut self) {
        self.want_running = false;
        self.next_attempt = None;
        self.switch_to = None;
        // asked to stop: whatever fell is no longer being brought back
        self.down = false;
        match &self.session {
            Some(session) => session.stop(),
            None => self.phase = Phase::Idle,
        }
    }

    /// Starts the session if all it needs is there; otherwise says what is
    /// missing and looks again after `DEVICE_CHECK`.
    pub(super) fn try_start(&mut self, now: Instant) {
        self.refresh_presence();
        match self.missing() {
            Some(what) => {
                self.phase = Phase::Waiting(what);
                self.next_attempt = Some(now + DEVICE_CHECK);
            }
            None => {
                self.next_attempt = None;
                self.start();
            }
        }
    }

    /// Makes the attempt that is due, if one is.
    pub(super) fn keep_running(&mut self, now: Instant) {
        let due = self.next_attempt.is_some_and(|at| now >= at);
        if self.want_running && self.session.is_none() && due {
            self.try_start(now);
        }
    }

    /// Lists the audio devices and the processors again. The choices stay
    /// as they are, there or not.
    fn refresh_presence(&mut self) {
        // a test's devices are the ones it was given
        if cfg!(test) {
            return;
        }
        if let Ok(devices) = live::audio_devices() {
            self.devices = devices;
            self.devices_error = None;
        }
        self.set_processors(super::processors());
    }

    /// Takes a new list of processors, keeping the chosen one in it even
    /// when it is not there any more (a GPU whose driver is not up yet).
    pub(super) fn set_processors(&mut self, fresh: Vec<(String, String)>) {
        let chosen = self.processors.get(self.processor).cloned();
        self.available = fresh.iter().map(|p| p.0.clone()).collect();
        self.processors = fresh;
        if let Some((spec, label)) = chosen {
            self.processor = match self.processors.iter().position(|p| p.0 == spec) {
                Some(i) => i,
                None => {
                    self.processors.push((spec, label));
                    self.processors.len() - 1
                }
            };
        }
    }

    /// Whether the chosen processor is there.
    pub(super) fn processor_present(&self) -> bool {
        self.processors
            .get(self.processor)
            .is_some_and(|p| self.available.contains(&p.0))
    }

    /// What the session needs that is not there, by the name to show: the
    /// processor, the microphone, then where it plays.
    pub(super) fn missing(&self) -> Option<String> {
        if !self.processor_present() {
            return self.processors.get(self.processor).map(|p| p.1.clone());
        }
        // a self-check fed from a file has no microphone to wait for
        let from_a_file = self
            .self_check
            .as_ref()
            .is_some_and(|c| c.input_file.is_some());
        if !from_a_file {
            if !self.input.is_empty() {
                if !self.devices.inputs.contains(&self.input) {
                    return Some(self.input.clone());
                }
            } else if !self.accept_default_input
                && !self.last_input.is_empty()
                && self.devices.default_input.as_deref() != Some(self.last_input.as_str())
            {
                // "the default", and the default is not the microphone of
                // the last session: Windows fell back on another one
                return Some(self.last_input.clone());
            }
        }
        if self.as_microphone {
            if self.plain_cable().is_none() {
                return Some(
                    self.tr("cabo de áudio virtual", "virtual audio cable")
                        .to_string(),
                );
            }
        } else if !self.output.is_empty() && !self.devices.outputs.contains(&self.output) {
            return Some(self.output.clone());
        }
        None
    }
}

impl Gui {
    /// Queues a notification, when they are wanted.
    pub(super) fn notify(&mut self, text: String) {
        // nobody takes them where there is no tray: a few are kept at most
        if self.options.notify_errors && self.notices.len() < 8 {
            self.notices.push(("Voice Isolator".to_string(), text));
        }
    }

    /// The session is running.
    pub(super) fn session_started(&mut self, info: live::LiveInfo, now: Instant) {
        // "the default" was this microphone: a start the program makes by
        // itself will want the same one
        let from_a_file = self
            .self_check
            .as_ref()
            .is_some_and(|c| c.input_file.is_some());
        if self.input.is_empty() && !from_a_file && self.last_input != info.input {
            self.last_input = info.input.clone();
            self.save_settings();
        }
        self.accept_default_input = false;
        self.by_hand = false;
        self.running_since = Some(now);
        if std::mem::take(&mut self.down) {
            self.notify(
                self.tr("A sessão voltou.", "The session is back.")
                    .to_string(),
            );
        }
        self.phase = Phase::Running(Box::new(info));
    }

    /// The session ended with an error, or its thread died. When it is to
    /// be brought back, another try is set for after `retry_delay`; the
    /// notification is given at the fall, not at each try.
    pub(super) fn session_fell(&mut self, error: String, now: Instant) {
        self.session = None;
        self.status = None;
        self.overloaded_since = None;
        self.switch_to = None;
        self.running_since = None;
        // a start by hand that never ran is shown, not repeated: the person
        // is at the window, and the error may be of the choices themselves
        let never_ran = self.by_hand;
        let again = self.want_running
            && self.options.auto_restart
            && !never_ran
            && self.self_check.is_none();
        if again {
            self.failures += 1;
            let at = now + retry_delay(self.failures);
            self.next_attempt = Some(at);
            if !std::mem::replace(&mut self.down, true) {
                self.notify(format!(
                    "{}: {error}. {}",
                    self.tr("A sessão caiu", "The session fell"),
                    self.tr("Tentando de novo.", "Trying again.")
                ));
            }
            self.phase = Phase::Retrying { error, at };
        } else {
            self.want_running = false;
            self.next_attempt = None;
            self.by_hand = false;
            self.notify(format!(
                "{}: {error}",
                self.tr("A sessão parou", "The session stopped")
            ));
            self.phase = Phase::Failed(error);
        }
    }

    /// What follows from the time passing: a session that has run long
    /// enough clears the count of failures, and a processor that does not
    /// keep up is told once for each time it starts to lag.
    pub(super) fn watch(&mut self, now: Instant, too_slow: bool) {
        let stable = self
            .running_since
            .is_some_and(|since| now.duration_since(since) >= STABLE_AFTER);
        if stable {
            self.failures = 0;
        }
        if too_slow && !self.overload_told {
            self.notify(
                self.tr(
                    "O processador não acompanha o tempo real: a voz sai cortada.",
                    "The processor does not keep up with real time: the voice comes out broken.",
                )
                .to_string(),
            );
        }
        self.overload_told = too_slow;
    }
}
