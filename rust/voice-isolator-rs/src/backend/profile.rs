//! A per-operation profile of the GPU backend, for finding where a block's
//! time goes (`VOICE_ISOLATOR_PROFILE=1`).
//!
//! With it on, every HIP entry point waits for the device after its call and
//! records the time under its name, so a kernel's own cost is told apart
//! from the cost of launching it. That waiting changes the total (nothing
//! overlaps any more): the profile says where the time is, and the timing of
//! a normal run says how much there is.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

static ENABLED: OnceLock<bool> = OnceLock::new();
static TOTALS: Mutex<Option<HashMap<String, (u64, Duration)>>> = Mutex::new(None);

pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var("VOICE_ISOLATOR_PROFILE").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Whether each call is followed by a wait for the device
/// (`VOICE_ISOLATOR_PROFILE=1`) or only its own time on the calling thread
/// is taken (`=2`): the second shows which calls block, and how long the
/// host spends queuing.
pub fn waits() -> bool {
    std::env::var("VOICE_ISOLATOR_PROFILE").is_ok_and(|v| v == "1")
}

pub fn record(name: String, elapsed: Duration) {
    let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = totals
        .get_or_insert_with(HashMap::new)
        .entry(name)
        .or_insert((0, Duration::ZERO));
    entry.0 += 1;
    entry.1 += elapsed;
}

/// Forgets what was recorded so far (after a warm-up).
pub fn reset() {
    *TOTALS.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// (operation, calls, total time), the most expensive first.
pub fn report() -> Vec<(String, u64, Duration)> {
    let totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    let mut rows: Vec<(String, u64, Duration)> = totals
        .iter()
        .flatten()
        .map(|(k, v)| (k.clone(), v.0, v.1))
        .collect();
    rows.sort_by_key(|a| std::cmp::Reverse(a.2));
    rows
}

/// Times a stretch of host code under a name while profiling is on (the CPU
/// backend's operations): the time is recorded when the value is dropped.
pub struct Scope(Option<(String, std::time::Instant)>);

pub fn scope(name: &str) -> Scope {
    if enabled() {
        Scope(Some((name.to_string(), std::time::Instant::now())))
    } else {
        Scope(None)
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some((name, started)) = self.0.take() {
            record(name, started.elapsed());
        }
    }
}
