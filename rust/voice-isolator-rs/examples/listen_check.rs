//! Checks listening to the output on a second device without making a
//! sound: a session fed from a file plays into the virtual cable (which is
//! not made the Windows microphone), and the listening device is turned on
//! at volume zero, off, and on again on a device that does not exist. What
//! the session reports at each step is printed.
//!
//! cargo run --release --example listen_check -- <wav>

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use voice_isolator::engine::{Engine, EngineKind, EngineOptions};
use voice_isolator::live::{self, LiveControls, LiveEvent, LiveOptions};

/// When a status came, in seconds, and what it said of listening.
type Report = (f64, Option<bool>);

fn main() -> Result<()> {
    let file = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow!("usage: listen_check <wav>"))?;
    let devices = live::audio_devices()?;
    let cable = devices
        .cables
        .iter()
        .find(|c| c.2)
        .map(|c| c.0.clone())
        .ok_or_else(|| anyhow!("no virtual cable to play into without a sound"))?;
    let engine = Engine::load(
        &EngineOptions {
            kind: EngineKind::Dtln,
            device: Some("cpu".into()),
            ..EngineOptions::default()
        },
        None,
    )?;
    let controls = Arc::new(LiveControls::default());
    controls.set_monitor_volume(0.0);
    // (from this second on, what is asked for)
    let steps: [(f64, Option<&str>); 4] = [
        (0.0, None),
        (2.0, Some("")),
        (5.0, None),
        (7.0, Some("a device that does not exist")),
    ];
    let seen: Arc<Mutex<Vec<Report>>> = Arc::default();
    let begun = Instant::now();
    let driver = {
        let controls = controls.clone();
        std::thread::spawn(move || {
            for (at, device) in steps {
                let wait = at - begun.elapsed().as_secs_f64();
                if wait > 0.0 {
                    std::thread::sleep(Duration::from_secs_f64(wait));
                }
                controls.set_monitor(device.map(str::to_string));
            }
        })
    };
    let log = seen.clone();
    live::run(
        &engine,
        &LiveOptions {
            output: Some(cable),
            seconds: Some(9.0),
            input_file: Some(file),
            status_every: Duration::from_millis(250),
            controls,
            ..LiveOptions::default()
        },
        Arc::new(AtomicBool::new(false)),
        &mut |event| {
            if let LiveEvent::Status(s) = event {
                log.lock()
                    .unwrap()
                    .push((begun.elapsed().as_secs_f64(), s.listening));
            }
        },
    )?;
    driver.join().ok();
    // what was reported in the second half of each step, when it has settled
    let seen = seen.lock().unwrap();
    for (i, (from, asked)) in steps.iter().enumerate() {
        let until = steps.get(i + 1).map_or(9.0, |s| s.0);
        let settled: Vec<Option<bool>> = seen
            .iter()
            .filter(|(t, _)| *t > (from + until) / 2.0 && *t < until)
            .map(|(_, l)| *l)
            .collect();
        println!(
            "{from:.0} to {until:.0} s, asked for {asked:?}: reported {:?} ({} reports)",
            settled.first().copied().flatten(),
            settled.len()
        );
        if settled.windows(2).any(|w| w[0] != w[1]) {
            println!("  (the reports of this step differ: {settled:?})");
        }
    }
    Ok(())
}
