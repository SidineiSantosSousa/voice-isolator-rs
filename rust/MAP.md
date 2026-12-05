# Port map: voice-isolator to Rust

Goal: a standalone Rust library and `voice-isolate` binary that isolates voices like the Python package,
on the CPU or an AMD GPU through ROCm/HIP, and can serve as a live noise-suppressed microphone.
Decisions: [DECISIONS.md](DECISIONS.md) (ADR-001 to ADR-026).
Third-party models of the light engines: [THIRD_PARTY.md](THIRD_PARTY.md).
Optimisation log: [optimisation/PLAN.md](optimisation/PLAN.md), ceilings in [optimisation/THEORY.md](optimisation/THEORY.md).
Plan source: [research/analyze-whole-app.md](research/analyze-whole-app.md) (`rust-anything analyze --whole-app`).

## Units

| Python | Rust | State | Evidence |
| --- | --- | --- | --- |
| `model.py` (config, band edges, network, enhance) | `config.rs`, `model.rs`, `bands.rs` | done | goldens `offline_3s`, `offline_11s`; `tests/batch.rs` |
| `scan.py` (selective scan) | `backend/cpu.rs::scan`, `kernels.hip::selective_scan{,_wide}` | done | goldens; `tests/backend_parity.rs` |
| `streaming.py` (Stream, lanes, crossfade) | `streaming.rs` | done | goldens `realtime_stream_3s`, `realtime_stream_11s`; `tests/batch.rs` |
| `isolator.py` (VoiceIsolator, checkpoint reading) | `isolator.rs`, `weights.rs` | done | goldens |
| `audio.py` (I/O, resample) | `audio.rs`, `resample.rs` | done | unit tests, CLI run on a 16 kHz FLAC |
| `registry.py` | `registry.rs` | done | sha256 of both released files checked |
| `cli.py` | `main.rs` | done | CLI runs: file, directory with resume, refusals and exit codes |
| `doctor.py` | `--list-devices` | partial (ADR-001) | lists `cpu`, `rocm:0`, `rocm:1` and the audio devices |
| ROCm/HIP backend | `backend/hip.rs`, `backend/kernels.hip` | done | goldens and parity tests on an RX 7900 XT, ROCm 7.2 |
| live mode, `--as-microphone` (new, ADR-010, ADR-013) | `live.rs`, `winmic.rs`, `resample.rs::StreamResampler` | done | run with a real microphone into VB-CABLE on the RX 7900 XT: see "Live" below |
| window (new, ADR-013) | `gui.rs` (`voice-isolate-gui`), `session.rs` | done | headless draw tests; the self-check ran a session and saved a picture of it |
| optimisation switches and profile (new, ADR-015) | `backend/levers.rs`, `backend/profile.rs`, `examples/bench_stream.rs`, `bench_offline.rs`, `hw_probe.rs` | done | `optimisation/ledger.jsonl`; goldens with the levers on and with `-all` |
| light engines (new, ADR-017): DTLN, DeepFilterNet3 | `engine.rs`, `dtln.rs`, `onnx.rs`, `dfn.rs`, `kernels.hip::dtln_*` | done | `tests/dtln.rs` (against the published graphs run by tract, and GPU against CPU); live sessions on the integrated GPU and the CPU; cable recordings |
| quality settings of a live session (new, ADR-021) | `live.rs::GpuUse`, `windowed.rs`, `engine.rs` | done | `tests/windowed.rs` (the stream against the whole-clip render), unit tests of the window's bookkeeping and of the playback queue, `examples/quality_probe.rs` (what each setting buys), sessions in the window and from the command line |
| Files page: isolating recordings and videos dropped on the window or picked, with the Voice Isolator, DTLN or DeepFilterNet3 (new, ADR-024) | `gui/{files,files_page,naming,dialog}.rs`, `audio.rs::load_audio_observed`, `opus_dec.rs`, `model.rs::enhance_observed`, `isolator.rs::isolate_observed` | done | `tests/media.rs` (MP4 and MKV with video first, M4A, HE-AAC, Ogg Opus, Opus in WebM, progress and stop); `tests/observed.rs` (bit for bit against `isolate`); unit tests of names, writing and the page in both languages; the window's check on real files with the model |
| interpreter (new, ADR-025, ADR-026): what is said comes out translated and spoken, a sentence at a time, in English with the speaker's own voice or in Japanese with a preset one | `interp.rs`, `interp/{pieces,sherpa,sherpa_sys,translate,unigram}.rs`, `gui/interpreter.rs`, `live.rs` | done | unit tests; `tests/interp.rs` with the real pieces and one synthetic recording in Portuguese (the English heard back by the recognizer, the Japanese checked as text); `examples/interp_probe.rs` for each stage and its time; one live session from the command line, in English |
| the window as a tray application (new, ADR-023): tray icon and menu, one copy, start with Windows, waiting for devices, recovery, mute / bypass / hotkeys, strength, listening, log | `gui.rs`, `gui/{shell,win,icon,options,startup,supervise,notify,log}.rs`, `live.rs::{LiveControls,shape,Monitor}`, `winmic.rs::close_asked` | done | unit tests (settings of 1.1.0, the `Run` command line, the calendar of tries, the mix at 100 %, the options page in both languages); the scripts of `tests/tray/`, which drive the program on Windows without a session (hidden start, shown by the icon, second copy, registry value, hotkeys, log, request to close); what needs a person is the checklist of ADR-023 |
| "noise removed" meter (new, ADR-022) | `live.rs::Removed`, `engine.rs::Stream::lead_samples`, `gui.rs` | done | unit test of the alignment; `examples/engine_file.rs` on each engine against the level of the recording's pauses; a picture of the window |
| DeepFilterNet3 on a GPU (new, ADR-020) | `dfn_net.rs`, `dfn.rs`, `onnx.rs`, `kernels.hip::dfn_*`, `cpu.rs::dfn_*` | done | `tests/dfn.rs` (audio and estimate against the authors' library frame by frame, GPU against CPU, pieces of any size); a session in the window on the integrated GPU |
| installer (new, ADR-018) | `installer/build-msi.ps1`, `installer/LEIA-ME.txt` | done | built (588 MB), installed and run from the installed folder: see ADR-018 |
| `bench/`, `demo/`, notebook | none | out of scope (ADR-001) | |

## Gate (run by hand, ADR-002)

| Check | Result (2026-11-28, after ADR-015) |
| --- | --- |
| `cargo fmt --check` | pass |
| `cargo clippy --release --all-targets -- -D warnings` | pass |
| `cargo test --release` on the CPU (26 unit, 3 window, 5 backend parity, 2 batch, 2 DTLN, 5 in `golden.rs`) | pass; goldens max abs error 2.9e-7 to 3.6e-7 (tolerance 1e-4) |
| `VOICE_ISOLATOR_TEST_DEVICE=rocm:0 cargo test --release` | pass on the RX 7900 XT, with the default levers and again with `VOICE_ISOLATOR_LEVERS=-all` (goldens and parity) |

## Live (run on 2026-11-27: headset microphone, VB-CABLE, RX 7900 XT, with a game using 92% of the GPU)

| Check | Result |
| --- | --- |
| voice reaches the cable's recording side (`examples/record_level.rs` on "CABLE Output") | yes: silence before, signal in every 100 ms window once running |
| load and gaps over 20 s, chunk chosen from the load | 48% to 53% of real time in 20 ms chunks, 0 gaps, nothing dropped |
| `--as-microphone` | "CABLE Output" is the default recording device during the session, the headset microphone again after it |
| a second session while one holds the switch | refused |
| the process killed during a session | the cable stays default; the next live run restores the headset microphone |
| the window's self-check | opens, runs a session on `rocm:0`, 48% load, about 121 ms of delay, restores the microphone on close |

After the second review's fixes (ADR-014), run again on the same machine:

| Check | Result |
| --- | --- |
| a speech file through the live loop into the cable (`--live-input-file`), the cable recorded and compared with the streaming render of the same file (`examples/compare_wavs.rs`) | correlation 1.00000, level 1.000: the cable carries exactly what the model renders; 35% to 42% load, 0 gaps, nothing dropped |
| `--as-microphone` with the real microphone | switched during the session, restored after it (the microphone was muted for this run, so the cable carried silence) |
| stop requested 0.4 s into start-up | the session ends at 0.5 s without opening a device or switching the microphone |
| the process killed during `--as-microphone`, then the window opened | the record stays on disk with the cable as default; the window restores the headset microphone as it starts |
| the session-end message of Windows sent to the hidden window (unit test) | the restore runs for a real end of session, not for the query or a cancelled one |

With the GPU to itself the same stream needs 49% at 10 ms chunks and 16% at 40 ms; with the game running a block
costs about twice as much, which is why the live loop picks its chunk from the load it measures (ADR-013).

## Speed (RX 7900 XT against 16 CPU threads)

| Workload | CPU | ROCm |
| --- | --- | --- |
| offline, 11 s clip | 21 s | 1.2 s |
| streaming, 11 s clip in 0.5 s pushes | 64 s | 2.1 s |
| streaming, 10 ms pushes (`examples/bench_stream.rs`) | far slower than real time | 45% of real time; per push median 4.3 ms, worst 5.9 ms (49% and 4.7 ms before ADR-015) |
| streaming, 40 ms pushes | | 16% of real time; per push median 5.5 ms, worst 11 ms |
| start of `voice-isolate` to the end of a 3 s file | | 0.86 s (1.03 s before ADR-015) |
| live session, DTLN on the integrated GPU (`--live-engine dtln --device rocm:1`, ADR-017) | 2 % of one CPU thread | 8 % load, 5 to 6 % in economy |
| live session, DeepFilterNet3 (`--live-engine deepfilternet`) | 4 % of one CPU thread | 9.8 % of real time on the integrated GPU in a paced file run (12 to 13 % in short live sessions), 11.0 % on the RX 7900 XT (`--device rocm:N`, ADR-020): it works there and costs more than the CPU |
| live session, `--live-gpu-use responsive` / `balanced` (default) / `economy` (ADR-016) | | load 34 to 41 % / 23 to 26 % / 19 to 20 %, in chunks of 20 / 40 / 80 ms |
| live session, `--live-gpu-use quality` / `max-quality` (ADR-021) | | load 24 % with 20 ms of look-ahead / 35 % with the offline model over 1.6 s windows, about 0.8 s behind |

## Review (ADR-012, ADR-014)

A multi-agent review (six dimensions, each finding checked by a second agent) confirmed 27 defects, 24
distinct, in paths the goldens do not reach; all were fixed. A second pass (five areas, a skeptic per area)
re-checked every fix against its original scenario: 23 are fixed and one was partial (the microphone after a
sign-out or shutdown). It also confirmed 13 new problems, 11 distinct, in the code written since the first
review, most in the live mode and the window; those and the partial one are fixed (ADR-014). The fixes of the
second pass have not been re-checked by a third.

## Open

- Nobody has judged by ear whether the 80 ms chunks of the economy setting are comfortable in a call (the
  window was run in that setting: 18 % load, about 190 ms of delay).
- The integrated GPU (`rocm:1`) runs the Voice Isolator correctly but 2 to 3.5 times slower than real time; no
  block size reaches real time there. The light engines do (`optimisation/PLAN.md`, ADR-017).
- The installer was tried only on the machine it was built on, which also has the HIP SDK (an upgrade and a
  removal were exercised there: `installer/test-upgrade.ps1`, `installer/test-uninstall.ps1`).
- The light engines were not compared by ear with the Voice Isolator or with AMD Noise Suppression, and not
  measured on music or overlapping voices, where they are expected to do worse.
- Nobody has listened to the live output with a real voice in a call. With a file as input the cable carries
  exactly the model's render, so what remains to judge is how the model sounds on this microphone.
- A real sign-out or shutdown during `--as-microphone` was not performed: the handler was exercised by sending
  it the message Windows sends, and the recovery at the next start by killing the process.
- Live sessions with a microphone were 20 s long at most: hours-long runs (clock drift between the devices, the window boundaries
  every 6 s) are untested.
- The overload behaviour (a processor slower than real time) was reasoned through and unit-tested in its
  parts, not provoked on real hardware.
- The interpreter was tried with one synthetic recording in Portuguese. Its Japanese speech was not heard by a
  recognizer or by a person, and the window with a live session and the interpreter on was not run (ADR-025,
  ADR-026).
- CPU streaming is 2.6 times slower than real time on 16 threads (1.2 times faster than the original package
  on the same CPU, `benchmark/README.md`, ADR-019); the GPU is the realtime route.
