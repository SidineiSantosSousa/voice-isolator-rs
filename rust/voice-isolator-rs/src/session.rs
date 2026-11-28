//! A live session on its own thread, for a front end that must stay
//! responsive (the window in `gui.rs`): `start` loads the model and runs
//! `live::run` in the background, `poll` hands over what happened since the
//! last call, and `stop` (or dropping the session) ends it and waits, which
//! is what puts the default microphone back.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::engine::{Engine, EngineKind, EngineOptions};
use crate::live::{self, LiveEvent, LiveOptions};

#[derive(Clone, Debug)]
pub struct SessionSettings {
    /// The model: the Hub repository id, a registry name or a local file.
    pub model: String,
    /// `cpu`, `rocm:N` or `auto`.
    pub device: String,
    pub lookahead_frames: usize,
    /// Which model runs: the Voice Isolator or one of the light engines.
    pub engine: EngineKind,
    pub live: LiveOptions,
}

pub enum SessionMessage {
    /// The devices are open and audio is flowing.
    Event(LiveEvent),
    /// The session ended: by request (None) or with this error.
    Finished(Option<String>),
}

pub struct LiveSession {
    stop: Arc<AtomicBool>,
    messages: Receiver<SessionMessage>,
    thread: Option<JoinHandle<()>>,
}

impl LiveSession {
    /// Starts a session; `wake` is called from the session's thread after
    /// every message, for a front end to schedule a repaint.
    pub fn start(settings: SessionSettings, wake: impl Fn() + Send + 'static) -> LiveSession {
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, messages) = mpsc::channel();
        let flag = stop.clone();
        let thread = std::thread::spawn(move || {
            let body = std::panic::AssertUnwindSafe(|| -> anyhow::Result<()> {
                let options = EngineOptions {
                    kind: settings.engine,
                    device: Some(settings.device.clone()),
                    model: settings.model.clone(),
                    lookahead_frames: settings
                        .live
                        .gpu_use
                        .lookahead_frames(settings.lookahead_frames),
                    block_frames: settings.live.gpu_use.block_frames(),
                    offline_windows: settings.live.gpu_use.offline_windows(),
                };
                // a stop requested while the model downloads or loads ends
                // the session there, before any device is opened
                let engine = Engine::load(&options, Some(&flag))?;
                if flag.load(Ordering::Relaxed) {
                    return Ok(());
                }
                live::run(&engine, &settings.live, flag.clone(), &mut |event| {
                    let _ = tx.send(SessionMessage::Event(event));
                    wake();
                })
            });
            // a backend failure panics (a lost GPU, device memory): the front
            // end must still learn that the session is over
            let outcome = match std::panic::catch_unwind(body) {
                Ok(result) => result.err().map(|e| format!("{e:#}")),
                Err(payload) => {
                    let what = payload
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unknown error".to_string());
                    Some(format!("the session crashed: {what}"))
                }
            };
            let _ = tx.send(SessionMessage::Finished(outcome));
            wake();
        });
        LiveSession {
            stop,
            messages,
            thread: Some(thread),
        }
    }

    /// Everything the session reported since the last call.
    pub fn poll(&self) -> Vec<SessionMessage> {
        self.messages.try_iter().collect()
    }

    /// Asks the session to end; it finishes its current chunk first.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Whether the session's thread has ended.
    pub fn finished(&self) -> bool {
        self.thread.as_ref().is_none_or(|t| t.is_finished())
    }

    /// Ends the session and waits for it, so that its devices are closed and
    /// the default microphone restored when this returns.
    pub fn join(&mut self) {
        self.stop();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        self.join();
    }
}
