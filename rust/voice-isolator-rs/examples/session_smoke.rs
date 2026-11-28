//! Drives `session::LiveSession`, the layer under the window, with the real
//! devices for a few seconds: start, poll, stop, and the state afterwards.
//!
//! cargo run --release --example session_smoke -- <device> <seconds> [--as-microphone | <output device>]

use std::time::{Duration, Instant};

use voice_isolator::live::{LiveEvent, LiveOptions};
use voice_isolator::registry;
use voice_isolator::session::{LiveSession, SessionMessage, SessionSettings};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seconds: f64 = args[2].parse().unwrap();
    let as_microphone = args.get(3).is_some_and(|a| a == "--as-microphone");
    let settings = SessionSettings {
        model: registry::REPO_ID.to_string(),
        device: args[1].clone(),
        lookahead_frames: 0,
        engine: Default::default(),
        live: LiveOptions {
            output: if as_microphone {
                None
            } else {
                args.get(3).cloned()
            },
            as_microphone,
            status_every: Duration::from_millis(200),
            ..LiveOptions::default()
        },
    };
    let begun = Instant::now();
    let mut session = LiveSession::start(settings, || {});
    let (mut statuses, mut worst_load, mut gaps, mut stop_sent) = (0, 0f64, 0, false);
    loop {
        for message in session.poll() {
            match message {
                SessionMessage::Event(LiveEvent::Started(i)) => println!(
                    "{:.1} s: started: {} -> {} on {} (microphone: {:?})",
                    begun.elapsed().as_secs_f64(),
                    i.input,
                    i.output,
                    i.processor,
                    i.microphone
                ),
                SessionMessage::Event(LiveEvent::Status(s)) => {
                    statuses += 1;
                    worst_load = worst_load.max(s.load);
                    gaps += s.gaps;
                }
                SessionMessage::Finished(error) => {
                    println!("{:.1} s: finished: {error:?}; {statuses} status reports, worst load {:.0}%, {gaps} gap(s)", begun.elapsed().as_secs_f64(), 100.0 * worst_load);
                    session.join();
                    return;
                }
            }
        }
        if !stop_sent && begun.elapsed().as_secs_f64() > seconds {
            println!("{:.1} s: stop requested", begun.elapsed().as_secs_f64());
            session.stop();
            stop_sent = true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}
