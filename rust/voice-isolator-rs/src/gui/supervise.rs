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

impl Gui {
    /// Asks for a session. `by_hand` is the Start button or the tray's
    /// menu: a person choosing to start takes the default microphone as it
    /// is now. A start the program makes by itself wants the microphone the
    /// last session used.
    pub(super) fn request_start(&mut self, by_hand: bool) {
        self.want_running = true;
        self.accept_default_input = by_hand;
        self.try_start(Instant::now());
    }

    /// Ends the session, or the wait for one.
    pub(super) fn request_stop(&mut self) {
        self.want_running = false;
        self.next_attempt = None;
        self.switch_to = None;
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
