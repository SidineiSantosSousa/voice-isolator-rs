//! `voice-isolate`: isolate one file or a whole directory (`cli.py`).
//!
//! A file input always writes its output (an existing output folder receives
//! `<stem>.wav`). Offline also writes `<output-stem>_background.wav` as the
//! input minus the isolated voice. Both are float WAVs at the same sample
//! rate and level. Directory inputs resume only when every requested output
//! exists.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use clap::Parser;
use voice_isolator::audio::{self, Subtype};
use voice_isolator::backend::hip;
use voice_isolator::engine::{Engine, EngineKind, EngineOptions};
use voice_isolator::isolator::{Mode, Options, VoiceIsolator};
use voice_isolator::live::{self, LiveEvent, LiveOptions, Verdict};
use voice_isolator::registry;
use voice_isolator::resample::resample;

const EXTS: &[&str] = &[".wav", ".flac", ".mp3", ".ogg", ".opus"];

#[derive(Parser, Debug)]
#[command(
    name = "voice-isolate",
    version,
    about = "Inworld Voice Isolator: 48 kHz full-band voice isolation (Rust port, CPU or ROCm)."
)]
struct Args {
    /// Audio file, or a directory of audio files.
    #[arg(required_unless_present_any = ["live", "list_devices", "fetch_interpreter"])]
    input: Option<String>,
    /// Output file, or directory for a directory input.
    #[arg(required_unless_present_any = ["live", "list_devices", "fetch_interpreter"])]
    output: Option<String>,
    /// Offline, single-file input: background WAV path. The default is
    /// <output-stem>_background.wav.
    #[arg(long, conflicts_with = "no_background")]
    background: Option<String>,
    /// Offline: save only the isolated voice. Streaming saves only voice.
    #[arg(long)]
    no_background: bool,
    /// The Hub repository inworld/voice-isolator (--mode picks its
    /// checkpoint), a registry name, hf://<org>/<repo>/<file>[@<revision>],
    /// or a local .safetensors checkpoint.
    #[arg(long, default_value = registry::REPO_ID)]
    model: String,
    /// offline (best quality) or streaming (causal, as a live stream runs).
    #[arg(long, default_value = "offline", value_parser = ["offline", "streaming"])]
    mode: String,
    /// Streaming mode: frames of look-ahead (10 ms each), one of the
    /// checkpoint's trained positions.
    #[arg(long, default_value_t = 0)]
    lookahead: usize,
    /// Streaming mode: maximum frames processed together.
    #[arg(long, default_value_t = 4)]
    block_frames: usize,
    /// Streaming mode: attention window in frames (default 600; 0 turns the
    /// windows off).
    #[arg(long)]
    window_frames: Option<usize>,
    /// Streaming mode: frames over which the two lanes blend (default 200).
    #[arg(long)]
    crossfade_frames: Option<usize>,
    /// Output sample rate (default 48000; 0 = keep each input's rate).
    #[arg(long, default_value_t = 48000)]
    output_sr: usize,
    /// cpu | rocm | rocm:N | auto (default: a ROCm GPU when one loads, else cpu).
    #[arg(long)]
    device: Option<String>,
    /// Network precision: auto and fp32 run float32 (the Rust port's only precision).
    #[arg(long, default_value = "auto", value_parser = ["auto", "fp32", "fp16", "bf16"])]
    precision: String,
    /// Offline mode: passes of the model over its own output.
    #[arg(long)]
    offline_passes: Option<usize>,
    /// Offline mode: seconds per render chunk (default: the checkpoint's).
    #[arg(long)]
    chunk_seconds: Option<f64>,
    /// Offline mode: seconds two chunks overlap and crossfade.
    #[arg(long)]
    overlap_seconds: Option<f64>,
    /// With a directory input: this worker's shard.
    #[arg(long, default_value_t = 0)]
    shard: usize,
    /// With a directory input: total workers.
    #[arg(long, default_value_t = 1)]
    num_shards: usize,
    /// With voice-only output, write float32 WAV instead of PCM_16.
    #[arg(long)]
    float32: bool,
    /// List the processors (cpu, rocm:N) and the audio devices, and exit.
    #[arg(long)]
    list_devices: bool,
    /// Live mode: isolate a microphone as it is spoken (the realtime model)
    /// and play the voice on --output-device or, with --as-microphone, into
    /// a virtual cable. No input or output path.
    #[arg(long)]
    live: bool,
    /// Live mode: the microphone, as "default", an index of --list-devices
    /// or part of its name.
    #[arg(long)]
    input_device: Option<String>,
    /// Live mode: the playback device, likewise.
    #[arg(long)]
    output_device: Option<String>,
    /// Live mode (Windows): play into a virtual audio cable and make its
    /// recording side the default Windows microphone until the session ends.
    #[arg(long)]
    as_microphone: bool,
    /// Live mode: stop after this many seconds (default: until Ctrl+C).
    #[arg(long)]
    live_seconds: Option<f64>,
    /// Live mode: audio processed at a time, in ms (10 to 40, or 80 with
    /// --live-gpu-use economy). Default: chosen from the measured load, never
    /// below what --live-gpu-use asks for.
    #[arg(long)]
    live_chunk_ms: Option<f64>,
    /// Live mode: the model. voice-isolator is this program's own (48 kHz,
    /// the best isolation, needs a fast GPU); dtln (16 kHz) and
    /// deepfilternet (48 kHz) are light noise suppressors of other projects,
    /// for any processor, an integrated GPU included: the installer puts
    /// their files beside the program, otherwise they are downloaded on
    /// first use. deepfilternet uses a GPU only when --device names one:
    /// it is cheaper on the CPU.
    #[arg(long, default_value = "voice-isolator", value_parser = ["voice-isolator", "dtln", "deepfilternet"])]
    live_engine: String,
    /// Live mode: how much the processor is used. The model runs once per
    /// chunk of audio: responsive uses the smallest chunk the load allows (10
    /// ms and up, least delay), balanced 40 ms, economy 80 ms (least use).
    /// Two more, for the voice-isolator engine, spend delay on quality:
    /// quality adds 20 ms of look-ahead (as --lookahead 2), and max-quality
    /// runs the offline model over a sliding window, about 0.8 s behind.
    #[arg(long, default_value = "balanced", value_parser = ["responsive", "balanced", "economy", "quality", "max-quality"])]
    live_gpu_use: String,
    /// Live mode: feed this audio file, looped at the pace of real time,
    /// instead of a microphone (to try a set-up without speaking).
    #[arg(long)]
    live_input_file: Option<String>,
    /// Live mode: interpret. What is said in Portuguese (or Spanish, French,
    /// Italian, another Romance language) is sent on in another language
    /// (--interpret-to), spoken a sentence at a time, one to two seconds
    /// after each sentence ends. Needs the interpreter's pieces
    /// (--fetch-interpreter).
    #[arg(long)]
    live_interpret: bool,
    /// The language the interpreter speaks: `en` (English, with the
    /// speaker's own voice) or `ja` (Japanese, with a preset voice).
    #[arg(long, default_value = "en", value_parser = ["en", "ja"])]
    interpret_to: String,
    /// The preset voice that speaks Japanese: 1 to 5 are women's, 6 to 10
    /// men's.
    #[arg(long, default_value_t = 7, value_parser = clap::value_parser!(u8).range(1..=10))]
    interpret_voice: u8,
    /// Fetch the interpreter's pieces for the language of --interpret-to
    /// (681 MB of other projects' models for English, 851 MB for Japanese,
    /// 945 MB for both, each under its own licence) into the cache folder,
    /// and exit.
    #[arg(long)]
    fetch_interpreter: bool,
}

struct Job {
    src: String,
    voice: String,
    background: Option<String>,
}

fn audio_files(folder: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let p = e.path();
        if p.is_dir() {
            audio_files(&p, out);
        } else if p.is_file() && EXTS.iter().any(|x| name.to_lowercase().ends_with(x)) {
            out.push(p);
        }
    }
}

/// A key naming a path whatever its spelling: canonical, and case-folded on
/// Windows and macOS, whose usual file systems ignore case.
fn path_key(p: &str) -> String {
    let path = Path::new(p);
    let abs = if path.exists() {
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    } else {
        let parent = path
            .parent()
            .filter(|x| !x.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let base = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
        base.join(path.file_name().unwrap_or_default())
    };
    let s = abs.to_string_lossy().into_owned();
    if cfg!(any(windows, target_os = "macos")) {
        s.to_lowercase()
    } else {
        s
    }
}

/// A path with its links and `..` resolved, also where it does not exist
/// yet: the deepest ancestor that exists is resolved by the file system and
/// the rest is applied to it by name (`os.path.realpath`).
fn resolved(path: &str) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| PathBuf::from(path));
    let mut existing = abs.as_path();
    let mut rest = vec![];
    loop {
        if let Ok(mut out) = std::fs::canonicalize(existing) {
            for part in rest.iter().rev() {
                match part {
                    std::path::Component::ParentDir => {
                        out.pop();
                    }
                    std::path::Component::CurDir => {}
                    other => out.push(other.as_os_str()),
                }
            }
            return out;
        }
        match (existing.parent(), existing.components().next_back()) {
            (Some(parent), Some(last)) => {
                rest.push(last);
                existing = parent;
            }
            _ => return abs.clone(),
        }
    }
}

/// Whether a path, existing or not, is an existing folder or lies in it
/// (`cli._inside`): the resolved path's ancestors are compared with the
/// folder as whole paths, so a sibling such as `data_clean` is not inside
/// `data`, `data/new/out` is although `data/new` does not exist yet,
/// `data/raw/../clean` is not inside `data/raw`, and a link into the folder is.
fn inside(path: &str, folder: &str) -> bool {
    let fold = |p: &Path| {
        let s = p.to_string_lossy().into_owned();
        if cfg!(any(windows, target_os = "macos")) {
            s.to_lowercase()
        } else {
            s
        }
    };
    let Ok(folder) = std::fs::canonicalize(folder) else {
        return false;
    };
    let target = fold(&folder);
    resolved(path).ancestors().any(|a| fold(a) == target)
}

fn outputs(
    args: &Args,
    input: &str,
    output: &str,
    include_background: bool,
) -> Result<(Vec<Job>, bool)> {
    let (pairs, resume) = if Path::new(input).is_dir() {
        if args.background.is_some() {
            bail!("--background needs a single input file.");
        }
        if Path::new(output).exists() && !Path::new(output).is_dir() {
            bail!("A directory input needs an output directory, and {output} is not one.");
        }
        if inside(output, input) {
            bail!("The output directory must be outside the input directory.");
        }
        let mut files = vec![];
        audio_files(Path::new(input), &mut files);
        files.sort();
        let pairs = files
            .iter()
            .map(|f| {
                let rel = f.strip_prefix(input).unwrap_or(f);
                let dst = Path::new(output).join(rel).with_extension("wav");
                (
                    f.to_string_lossy().into_owned(),
                    dst.to_string_lossy().into_owned(),
                )
            })
            .collect::<Vec<_>>();
        (pairs, true)
    } else {
        let mut out = output.to_string();
        if Path::new(output).is_dir() {
            let stem = Path::new(input)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            out = Path::new(output)
                .join(format!("{stem}.wav"))
                .to_string_lossy()
                .into_owned();
        }
        (vec![(input.to_string(), out)], false)
    };
    let jobs: Vec<Job> = pairs
        .into_iter()
        .map(|(src, voice)| {
            let background = include_background.then(|| {
                args.background.clone().unwrap_or_else(|| {
                    let p = Path::new(&voice);
                    p.with_file_name(format!(
                        "{}_background.wav",
                        p.file_stem().unwrap_or_default().to_string_lossy()
                    ))
                    .to_string_lossy()
                    .into_owned()
                })
            });
            Job {
                src,
                voice,
                background,
            }
        })
        .collect();
    // the port writes WAV only (ADR-008): any other name would hold WAV
    // bytes under a misleading extension
    if jobs.iter().any(|j| {
        [Some(&j.voice), j.background.as_ref()]
            .into_iter()
            .flatten()
            .any(|p| !p.to_lowercase().ends_with(".wav"))
    }) {
        bail!("The Rust port writes WAV only: give the output a .wav name.");
    }
    let inputs: HashMap<String, &str> = jobs
        .iter()
        .map(|j| (path_key(&j.src), j.src.as_str()))
        .collect();
    let mut seen: HashMap<String, (&str, &str)> = HashMap::new();
    for j in &jobs {
        for dst in [Some(&j.voice), j.background.as_ref()]
            .into_iter()
            .flatten()
        {
            if Path::new(dst).is_dir() {
                // a folder typed with '/' gets its files joined with '\\'
                let shown = if cfg!(windows) {
                    dst.replace('/', "\\")
                } else {
                    dst.to_string()
                };
                bail!("Output path is a directory: {shown}");
            }
            let key = path_key(dst);
            if let Some(src) = inputs.get(&key) {
                bail!(
                    "{src} would be overwritten by an output ({dst}): choose another output path."
                );
            }
            if let Some((prev, other)) = seen.get(&key) {
                let writers = if *prev == j.src {
                    format!("The voice and the background of {}", j.src)
                } else {
                    format!("{prev} and {}", j.src)
                };
                let alias = if *other != dst {
                    format!(" (the same file as {other})")
                } else {
                    String::new()
                };
                bail!("{writers} would both be written to {dst}{alias}: choose different output names.");
            }
            seen.insert(key, (&j.src, dst));
        }
    }
    if resume {
        std::fs::create_dir_all(output)
            .map_err(|e| anyhow::anyhow!("Cannot create the output directory {output}: {e}."))?;
        let jobs = jobs
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % args.num_shards == args.shard)
            .map(|(_, j)| j)
            .collect();
        return Ok((jobs, true));
    }
    Ok((jobs, false))
}

fn make_parent(path: &str) -> Result<()> {
    if let Some(p) = Path::new(path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        std::fs::create_dir_all(p)?;
    }
    Ok(())
}

/// Stages both float WAVs before replacing outputs, keeping resume safe.
fn save_pair(
    voice_path: &str,
    background_path: &str,
    voice: &[f32],
    background: &[f32],
    sr: usize,
) -> Result<()> {
    let mut staged = vec![];
    let result = (|| -> Result<()> {
        for (dest, signal) in [(voice_path, voice), (background_path, background)] {
            make_parent(dest)?;
            let tmp = audio::staging_path(dest, ".pair-")?;
            staged.push(tmp.clone());
            audio::write_wav(&tmp, signal, sr, Subtype::Float)?;
        }
        if Path::new(background_path).exists() {
            std::fs::remove_file(background_path)?;
        }
        std::fs::rename(&staged[0], voice_path)?;
        std::fs::rename(&staged[1], background_path)?;
        Ok(())
    })();
    for p in &staged {
        if Path::new(p).exists() {
            let _ = std::fs::remove_file(p);
        }
    }
    result
}

fn list_devices() {
    println!("processors (--device):");
    println!("  cpu: {} threads", rayon::current_num_threads());
    match hip::device_names() {
        Ok(names) => {
            for (i, n) in names.iter().enumerate() {
                println!("  rocm:{i}: {n}");
            }
        }
        Err(e) => {
            println!("  rocm: unavailable: {e:#}");
            let dirs = hip::searched();
            if !dirs.is_empty() {
                println!("    searched: {}", dirs.join(", "));
            }
        }
    }
    if let Err(e) = live::list_audio_devices() {
        println!("audio devices could not be listed: {e:#}");
    }
}

/// The live mode: the realtime model between a microphone and a playback
/// device, until Ctrl+C.
fn run_live(args: &Args) -> Result<u8> {
    if args.input.is_some() || args.output.is_some() {
        bail!("--live takes no input or output path: choose devices with --input-device and --output-device.");
    }
    let gpu_use = voice_isolator::live::GpuUse::parse(&args.live_gpu_use).unwrap_or_default();
    let kind = EngineKind::parse(&args.live_engine).unwrap_or_default();
    if gpu_use.needs_voice_isolator() && kind != EngineKind::VoiceIsolator {
        bail!(
            "--live-gpu-use {} is for --live-engine voice-isolator: {} has one model and no look-ahead.",
            gpu_use.name(),
            kind.name()
        );
    }
    let engine = match kind {
        EngineKind::VoiceIsolator if gpu_use.offline_windows() => Engine::load(
            &EngineOptions {
                kind,
                device: args.device.clone(),
                model: args.model.clone(),
                offline_windows: true,
                ..EngineOptions::default()
            },
            None,
        )?,
        // the Voice Isolator takes every option of the command line
        EngineKind::VoiceIsolator => Engine::VoiceIsolator(Box::new(VoiceIsolator::load(
            &args.model,
            Options {
                device: args.device.clone(),
                precision: args.precision.clone(),
                mode: Mode::Streaming,
                lookahead_frames: gpu_use.lookahead_frames(args.lookahead),
                block_frames: args.block_frames.max(gpu_use.block_frames()),
                cache_frames: None,
                window_frames: args.window_frames,
                crossfade_frames: args.crossfade_frames,
                offline_passes: None,
            },
        )?)),
        _ => Engine::load(
            &EngineOptions {
                kind,
                device: args.device.clone(),
                ..EngineOptions::default()
            },
            None,
        )?,
    };
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    ctrlc::set_handler(move || flag.store(true, Ordering::Relaxed))?;
    let controls = Arc::new(live::LiveControls::default());
    if args.live_interpret {
        let to = interpret_to(args);
        let folder = voice_isolator::interp::pieces::folder();
        if let Some(piece) = voice_isolator::interp::pieces::missing(&folder, to).first() {
            bail!(
                "--live-interpret: the {} is not in {}. Fetch the interpreter's pieces with --fetch-interpreter --interpret-to {}.",
                piece.name,
                folder.display(),
                to.code()
            );
        }
        controls.interpreter.set_to(to);
        controls
            .interpreter
            .set_speaker(usize::from(args.interpret_voice) - 1);
        controls.interpreter.set_on(true);
    }
    let interpreter = controls.interpreter.clone();
    let mut sentences = 0;
    let started = Instant::now();
    live::run(
        &engine,
        &LiveOptions {
            controls,
            input: args.input_device.clone(),
            output: args.output_device.clone(),
            as_microphone: args.as_microphone,
            seconds: args.live_seconds,
            chunk_ms: args.live_chunk_ms.filter(|ms| *ms > 0.0),
            gpu_use,
            input_file: args.live_input_file.clone(),
            ..LiveOptions::default()
        },
        stop,
        &mut |event| match event {
            LiveEvent::Started(i) => {
                println!(
                    "input:     {} ({} Hz, {} ch)",
                    i.input, i.input_rate, i.input_channels
                );
                println!(
                    "output:    {} ({} Hz, {} ch)",
                    i.output, i.output_rate, i.output_channels
                );
                println!("processor: {}", i.processor);
                println!("latency:   {:.0} ms algorithmic (window + look-ahead), plus the chunk and device buffers", i.algorithmic_latency_ms);
                if let Some(m) = i.microphone {
                    println!("microphone: \"{m}\" is now the default Windows recording device (restored on exit)");
                }
                println!("running; press Ctrl+C to stop");
            }
            LiveEvent::Status(s) => {
                // the interpreter's last sentence, when there is a new one
                let report = interpreter.report();
                if let voice_isolator::interp::Stage::Failed(why) = &report.stage {
                    println!("interpreter: {why}");
                }
                if report.sentences > sentences {
                    sentences = report.sentences;
                    println!("heard: {}\nsaid:  {}", report.heard, report.said);
                }
                let verdict = match s.verdict {
                    Verdict::Ok => "ok",
                    Verdict::Uneven => "uneven: the processor stalled at times",
                    Verdict::TooSlow => "TOO SLOW for real time: use a faster processor (--device)",
                };
                // what was taken out of the microphone, when anything was
                let removed = if s.removed_rms > 0.0 {
                    format!(", removed {:.0} dB", 20.0 * s.removed_rms.max(1e-6).log10())
                } else {
                    String::new()
                };
                println!(
                    "load {:.0}% of real time in {:.0} ms chunks, queue {:.0} ms, {} playback gap(s), dropped {:.2} s of input and {:.2} s of output{removed}: {verdict}",
                    100.0 * s.load,
                    s.chunk_ms,
                    s.queue_ms,
                    s.gaps,
                    s.dropped_input_s,
                    s.dropped_output_s
                );
            }
        },
    )?;
    println!("stopped after {:.0} s", started.elapsed().as_secs_f64());
    Ok(0)
}

/// Fetches the interpreter's pieces, telling how far it is.
/// The language of `--interpret-to`.
fn interpret_to(args: &Args) -> voice_isolator::interp::Language {
    voice_isolator::interp::Language::parse(&args.interpret_to).unwrap_or_default()
}

fn fetch_interpreter(to: voice_isolator::interp::Language) -> Result<u8> {
    use voice_isolator::interp::pieces;
    let folder = pieces::folder();
    let lacking = pieces::missing(&folder, to);
    if lacking.is_empty() {
        println!(
            "the interpreter's pieces ({}) are in {}",
            to.code(),
            folder.display()
        );
        return Ok(0);
    }
    for piece in &lacking {
        println!(
            "{} ({:.0} MB, {}): {}",
            piece.name,
            piece.bytes as f64 / 1e6,
            piece.licence,
            piece.url
        );
    }
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    ctrlc::set_handler(move || flag.store(true, Ordering::Relaxed))?;
    let mut told = (String::new(), 0);
    pieces::fetch_missing(&folder, to, &stop, &mut |p| {
        let tenth = (10 * p.done / p.total.max(1)) as usize;
        let state = format!(
            "{}{}",
            p.piece,
            if p.unpacking { ", unpacking" } else { "" }
        );
        if (state.clone(), tenth) != told {
            println!("{:>3}%  {state}", 100 * p.done / p.total.max(1));
            told = (state, tenth);
        }
    })?;
    println!(
        "the interpreter's pieces ({}) are in {}",
        to.code(),
        folder.display()
    );
    Ok(0)
}

fn run(args: Args) -> Result<u8> {
    if args.list_devices {
        list_devices();
        return Ok(0);
    }
    if args.fetch_interpreter {
        return fetch_interpreter(interpret_to(&args));
    }
    if args.live {
        return run_live(&args);
    }
    if args.live_interpret {
        bail!("--live-interpret belongs to the live mode: add --live.");
    }
    if args.as_microphone || args.input_device.is_some() || args.output_device.is_some() {
        bail!("--input-device, --output-device and --as-microphone belong to the live mode: add --live.");
    }
    let (Some(input), Some(output)) = (args.input.clone(), args.output.clone()) else {
        bail!("the input and output paths are required (or --list-devices)");
    };
    if args.num_shards < 1 || args.shard >= args.num_shards {
        bail!(
            "--shard must be in [0, --num-shards); got {} of {}.",
            args.shard,
            args.num_shards
        );
    }
    let mode = Mode::parse(&args.mode)?;
    if args.background.is_some() && mode != Mode::Offline {
        bail!("--background is available only in offline mode.");
    }
    let include_background = mode == Mode::Offline && !args.no_background;
    let (jobs, resume) = outputs(&args, &input, &output, include_background)?;
    let todo: Vec<&Job> = jobs
        .iter()
        .filter(|j| {
            !(resume
                && Path::new(&j.voice).is_file()
                && j.background.as_ref().is_none_or(|b| Path::new(b).is_file()))
        })
        .collect();
    println!("{} file(s), {} to do", jobs.len(), todo.len());
    if todo.is_empty() {
        return Ok(0);
    }
    let vi = VoiceIsolator::load(
        &args.model,
        Options {
            device: args.device.clone(),
            precision: args.precision.clone(),
            mode,
            lookahead_frames: args.lookahead,
            block_frames: args.block_frames,
            cache_frames: None,
            window_frames: args.window_frames,
            crossfade_frames: args.crossfade_frames,
            offline_passes: args.offline_passes,
        },
    )?;
    println!("device: {}", vi.model.device.describe());
    let subtype = if args.float32 {
        Subtype::Float
    } else {
        Subtype::Pcm16
    };
    let t0 = Instant::now();
    let mut ok = 0;
    for (i, job) in todo.iter().enumerate() {
        let result = (|| -> Result<()> {
            let (x, sr) = audio::load_audio(&job.src)?;
            let out_sr = if args.output_sr == 0 {
                sr
            } else {
                args.output_sr
            };
            let y = vi.isolate(
                &x,
                sr,
                Some(out_sr),
                args.chunk_seconds,
                args.overlap_seconds,
            )?;
            match &job.background {
                Some(bg) => {
                    let aligned = audio::fit_length(&resample(&x, sr, out_sr), y.len());
                    let background: Vec<f32> = aligned.iter().zip(&y).map(|(a, v)| a - v).collect();
                    save_pair(&job.voice, bg, &y, &background, out_sr)
                }
                None => {
                    make_parent(&job.voice)?;
                    audio::save_audio(&job.voice, &y, out_sr, subtype)
                }
            }
        })();
        match result {
            Ok(()) => ok += 1,
            Err(e) => {
                // the reading error names the file already
                let message = format!("{e:#}");
                let message = if let Some(m) = message.strip_prefix(&format!("{}: ", job.src)) {
                    m.to_string()
                } else if let Some(m) = message.strip_prefix(&format!("opening {}: ", job.src)) {
                    format!("cannot be opened: {m}")
                } else {
                    message
                };
                // a folder typed with '/' gets its files joined with '\\'
                let shown = if cfg!(windows) {
                    job.src.replace('/', "\\")
                } else {
                    job.src.clone()
                };
                println!("FAIL {shown} {message}")
            }
        }
        if (i + 1) % 25 == 0 {
            println!(
                "  {}/{}  {:.2}s/file",
                i + 1,
                todo.len(),
                t0.elapsed().as_secs_f64() / (i + 1) as f64
            );
        }
    }
    // VOICE_ISOLATOR_PROFILE=1: where the device's time went
    let profile = voice_isolator::backend::profile::report();
    if !profile.is_empty() {
        let all: f64 = profile.iter().map(|r| r.2.as_secs_f64()).sum();
        println!(
            "profile: {:.0} ms in device calls, of {:.0} ms",
            1000.0 * all,
            1000.0 * t0.elapsed().as_secs_f64()
        );
        for (name, count, time) in profile.iter().take(22) {
            println!(
                "  {:>5.1}%  {:>8.1} ms  {:>6} calls  {name}",
                100.0 * time.as_secs_f64() / all,
                1000.0 * time.as_secs_f64(),
                count
            );
        }
    }
    println!(
        "DONE {ok}/{}  ({:.0}s)",
        todo.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(if ok == todo.len() { 0 } else { 1 })
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("{e:#}");
            // as the Python CLI: 1 for a run that failed, 2 only for bad usage (clap)
            ExitCode::from(1)
        }
    }
}
