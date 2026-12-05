# Decisions of the Rust port

Short ADRs, numbered in order and never renumbered (the rust-anything whole-app format).

## ADR-001: Scope is the inference package and its CLI
Status: accepted (2026-11-27)
Context: `rust-anything analyze --whole-app` (see `research/analyze-whole-app.md`) splits the repository into
`src/inworld/voice_isolation/` (3077 lines), `bench/` (15k lines, depends on ASR and external models) and
`demo/` (Gradio).
Decision: port the inference package: the network (offline and streaming), STFT/iSTFT, kaiser_best
resampling, audio I/O, the registry with sha256 checks, and the `voice-isolate` CLI. `bench/`, `demo/`,
the notebook and `voice-isolate-doctor` stay in Python (`--list-devices` covers the device part of the doctor).
Consequences: the Python benchmark keeps scoring the Python package; the Rust binary is a drop-in for
`voice-isolate` only.

## ADR-002: The equivalence bar is the golden fixtures
Status: accepted (2026-11-27)
Context: rust-anything's `record`/`gate` loop runs the original to record cases, which needs Python and PyTorch
on this machine. The repository already ships golden fixtures rendered by an independent training reference,
with a 1e-4 absolute tolerance (`tests/fixtures/*/meta.json`).
Decision: the port is done when all four fixtures (`offline_3s`, `offline_11s`, `realtime_stream_3s`,
`realtime_stream_11s`) match sample for sample within their tolerance (`tests/golden.rs`), plus the rest of the
gate's definition of done run by hand: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
`cargo test`, and `unsafe` confined to the FFI and GEMM boundaries (ADR-005). `rust-anything gate` itself needs
a `bridge`-made crate and is not run.
Consequences: no PyO3 bridge, no `enable` switch-over inside the Python package; the Rust crate is a standalone
library and binary. Results: max abs error 2.9e-7 to 3.6e-7 on the CPU and 2.0e-7 to 3.6e-7 on an RX 7900 XT
(ROCm 7.2), on all four fixtures.

## ADR-003: GPU through ROCm/HIP, loaded at run time
Status: accepted (2026-11-27), verified on the RX 7900 XT with ROCm 7.2
Context: the target GPU is an AMD Radeon RX 7900 XT (gfx1100) on Windows. Rust ML frameworks either lack ROCm
(candle) or support it on Linux only (burn's cubecl-hip, ROCm libtorch). The AMD HIP SDK for Windows ships
`amdhip64`, `hiprtc` and `hipblas`/`rocblas` for gfx1100.
Decision: a small backend of our own (`src/backend/`): one set of row-major float32 operations with a CPU
implementation (rayon + matrixmultiply) and a HIP one. HIP kernels (`kernels.hip`) are compiled at run time by
hiprtc for the GPU in use; matrix products go to hipBLAS. The libraries are loaded with `libloading` from
`HIP_PATH`, `C:\Program Files\AMD\ROCm\*\bin` or `/opt/rocm*/lib`, so the binary builds without the SDK and
falls back to the CPU (`--device auto`) when it is absent. The same code runs on Linux ROCm.
Consequences: no compile-time dependency on the SDK; the first GPU run per process pays a few seconds of hiprtc
compilation. `VOICE_ISOLATOR_HIP_ARCH` forces a target if hiprtc cannot infer it. HIP keeps its current device
per thread, so every entry point of `hip.rs` makes its device current under the device's lock; one `Hip` exists
per device index (`Hip::shared`), and its memory pool, hipBLAS handle and kernel module are released when the
last user and the last buffer are gone. `rocm:0` and `rocm:1` can be used side by side and from any thread.

## ADR-004: Only safetensors checkpoints
Status: accepted (2026-11-27)
Context: the Python package also reads training `.pt` files with `torch.load(weights_only=True)`, a pickle
format.
Decision: read the release format only (`.safetensors` with the `config` metadata). F32, F16, BF16 and F64
tensors are accepted and widened to float32.
Consequences: training checkpoints must be exported to safetensors first; the error says so.

## ADR-005: `unsafe` lives at the foreign boundaries
Status: accepted (2026-11-27), extended by ADR-010 and amended by ADR-023 (`gui/win.rs`)
Context: calling HIP is FFI, the CPU GEMM (matrixmultiply) takes raw pointers, and Windows audio endpoints are COM.
Decision: `unsafe` appears only in `backend/hip.rs` (every HIP, hiprtc and hipBLAS call), `backend/cpu.rs`
(sgemm calls and disjoint parallel writes) and `winmic.rs` (COM calls), each block with a `SAFETY` comment.
The model, streaming, live loop, DSP and CLI code is safe Rust.

## ADR-006: float32 everywhere
Status: accepted (2026-11-27)
Context: Python's `precision="auto"` runs bfloat16 autocast on CUDA and float32 elsewhere; the goldens are
float32 renders.
Decision: the port runs float32 on both backends; `--precision auto|fp32` are accepted, `fp16`/`bf16` are
refused with a clear message.
Consequences: GPU output matches the CPU and the goldens to float32 rounding instead of bf16 rounding.

## ADR-007: Streaming keeps the Python semantics, with fixed-size attention buffers
Status: accepted (2026-11-27)
Context: `streaming.Stream` grows each lane's key/value buffers from 64 slots by doubling, and packs the band
layers for fewer GPU dispatches.
Decision: allocate each lane's buffers at full capacity on first use (slots keep their index, so the output is
the same), without zeroing them (a lane reads only the slots it has written), and reserve them, with the spare
pair the second lane takes, on the first push. The band encoders and heads are packed (ADR-011). Lanes,
crossfades, window boundaries, compaction with rotary correction, look-ahead reads, per-clip `lengths` and the
release/trim bookkeeping follow the Python code line by line.

## ADR-008: Audio formats
Status: accepted (2026-11-27)
Decision: read WAV (hound) and FLAC, MP3 and Ogg Vorbis (symphonia); write WAV (float32, or PCM16 with peaks
above full scale scaled down, as `save_audio`). Opus is not decoded.

## ADR-009: Build directory outside the session folder on Windows
Status: accepted (2026-11-27)
Context: the working folder's path is long enough that Cargo's build-script paths exceed Windows' MAX_PATH.
Decision: build with a short `CARGO_TARGET_DIR` (for example `%USERPROFILE%\.cache\vi-rs-target`) when the
checkout lives in a deep folder. The GNU toolchain (`stable-x86_64-pc-windows-gnu`) is used because MSVC Build
Tools are not installed; HIP is loaded dynamically, so no import libraries are needed.

## ADR-010: Live mode, and "set as Windows microphone" through a virtual cable
Status: accepted (2026-11-27), verified with VB-CABLE; the processing step is refined by ADR-013
Context: the user wants the isolator to work like a noise-suppression panel: pick an input device, an output
device and a processor, and have applications record the clean voice as a microphone. On Windows only an audio
driver can create a recording endpoint; a user-mode program cannot.
Decision: `voice-isolate --live` captures a microphone (cpal/WASAPI), runs the realtime model through a
streaming session and plays the voice on `--output-device`. `--as-microphone` plays into the render side of an
installed virtual audio cable (endpoints named "<x> Input (...)" / "<x> Output (...)", the VB-CABLE family) and
makes the cable's capture side the default recording device for all three roles through `IPolicyConfig`
(undocumented, the interface the Sound control panel uses, called through its vtable); the previous defaults
are restored when the session ends, Ctrl+C included. Rate conversion on both sides reuses the kaiser_best
filter as a streaming polyphase resampler. When the processor is slower than real time, input older than 0.5 s
is dropped and the status line says so.
Consequences: a virtual cable driver must be installed once (we do not ship a driver). Realtime needs a
processor faster than the CPU path measured here (about 6x slower than real time on 16 threads): the ROCm
backend is the intended one. The previous default is restored by the guard on a normal exit or Ctrl+C, by a
console control handler when the window is closed, and by the next live run after a kill or a power loss, from
a state file in the cache folder. That file is held open without sharing while a switch is in force, so a
second session neither undoes the first one's switch nor switches on top of it. VoiceMeeter's endpoints pair
up by name like a cable but are a mixer's: they are used only when named with `--output-device`.

## ADR-011: Packed band layers, and no start-up cost inside a live session
Status: accepted (2026-11-27)
Context: on the GPU a streaming block cost about 8 ms whatever its size, almost all of it the dispatch of some
740 small operations; 460 of them were the 46 per-band encoders and the 46 per-band heads. With 10 ms pushes
that is 88% of real time. The first block of a session took 290 ms (allocations, hipBLAS start-up) and the
first two-lane block 30 ms.
Decision: `bands.rs` stacks the bands' weights, zero-padded to the widest band, as Python's `_PackedBands`
does, so the encoder is one batched product and the decoder two, over every band; the encoder's layer norm
runs on the host before the single upload. `add_bias` and `layernorm` take one weight row per group of rows.
`VoiceIsolator::warm_up` runs two throwaway sessions over silence (one with tiny windows, to go through
two-lane blocks) before a live session opens its devices.
Consequences: 49% of real time at 10 ms pushes and 16% at 40 ms, worst block 6 ms after warm-up. The same
code serves the offline path and the CPU. `tests/batch.rs` covers the batch axis (several clips, two lanes),
which the goldens do not.

## ADR-012: What the review changed
Status: accepted (2026-11-27)
Context: a review by six agents, each finding checked by a second one, confirmed 27 defects outside the paths
the goldens exercise.
Decision: all were fixed. Backend: per-thread device selection, release of device memory and handles, library
discovery through PATH and distribution folders, the scan for more than 32 states (`selective_scan_wide`), a
kernel-1 conv on the CPU. Model: config values written as floats or 0/1, malformed safetensors offsets, integer
tensors reported as unexpected keys. Streaming: `stream()` overrides of 0, an empty batch. Live: a playback
queue with a target depth (a stall no longer becomes permanent delay), a stopped device ends the session,
cable choice by index or name. CLI and I/O: `inside` by whole path components, WAV-only output names, exit
status 1 for a failed run, model downloads published only after their checksum, WAV files hound cannot read
through and single bad packets no longer fatal, gapless trimming, the resample length as torchaudio computes it.
Consequences: `tests/backend_parity.rs` runs every backend operation on random data, GPU against CPU and CPU
against a plain reference, including the shapes the released checkpoints never use. The independent re-check
of these fixes by a second set of agents was cut short and remains to be done.

## ADR-013: The live loop picks its chunk from the load, and reports through events; a window on top
Status: accepted (2026-11-27)
Context: the first live run, with a game using 92% of the same GPU, needed 90% of real time: the microphone
delivers 10 ms at a time, and a block of the model costs about the same whatever it holds (about 9 ms there,
5 ms on an idle GPU). The user also asked for a window like a noise-suppression panel.
Decision: the loop gathers one, two or four frames (10, 20 or 40 ms) before each step. It starts at 20 ms and
every 2 s doubles the chunk when the load passed 75% or input was dropped, and halves it when the load is under
30%; `--live-chunk-ms` pins it. The playback cushion is one chunk plus 30 ms and follows the chunk.
`live::run` reports `LiveEvent`s (started, status) instead of printing; the command line prints them.
`session::LiveSession` runs a session on its own thread behind start / poll / stop, and `voice-isolate-gui`
(`gui.rs`, egui) is a window over it: input device, output device or "use as the Windows microphone",
processor, look-ahead, start/stop, level meters, load and delay; Portuguese or English after the system
language; the choices are remembered. Dropping the session joins its thread, so closing the window restores
the microphone. `VOICE_ISOLATOR_GUI_SELFCHECK=<png>` opens the window without taking the focus, runs a
session, saves a picture of the window and closes: the window's own end-to-end check.
Consequences: under the game the session holds about 50% of real time in 20 ms chunks with no gaps; the delay
is about 120 ms (43 ms of the model, the chunk, the cushion, the device buffers). The model is also found in a
`models/` folder beside the program, since a window is started from anywhere.

## ADR-014: What the second review changed
Status: accepted (2026-11-27)
Context: a second pass by five checkers, each with a skeptic, re-read the 27 fixes of ADR-012 and the code
written after them. 23 fixes held, one was partial, and 13 new problems (11 distinct) were confirmed.
Decision: all were fixed.
- Live loop: at most one block of the model per step, and a stall is handled on the input side (when more
  than two chunks plus 80 ms wait, everything but the newest chunk is dropped), so an overloaded processor
  loses a little input instead of throwing away most of its output burst after burst. Dropped input is
  "too slow" only at a load near or above real time, otherwise "uneven".
- Start-up can be stopped: the stop flag is read after the model loads, before the devices open and before
  the default microphone would be switched; a model download has a 30 s read timeout and ends when the flag
  is set; the window's button cancels while starting.
- A session whose thread dies (a lost GPU, device memory) reports "the session crashed" instead of leaving
  the window in "running".
- Microphone recovery: decided per role (still on the cable and its microphone present: restore; still on
  the cable and its microphone not connected: keep the record; chosen by hand since: nothing). The record
  names the cable it switched to, survives a session that could not undo it, and is carried over by the next
  switch. The window recovers as it opens. A hidden top-level window hears WM_ENDSESSION and restores at
  sign-out and shutdown, which a window program is not told any other way.
- HIP libraries: the runtime, hiprtc and hipBLAS are taken from the one folder that ships hipBLAS and hiprtc;
  when that folder has no runtime, the one rocBLAS already loaded is used, never the newest found on PATH.
- Streaming: the attention buffers are reserved only once the clip count of the first push is accepted.
- CLI and I/O: `inside` resolves links and `..` before walking the ancestors; a missing path is a usage error
  (status 2) again; temporary download files of interrupted runs are removed after a day.
`--live-input-file` feeds an audio file, looped at the pace of real time, instead of a microphone. With it the
cable's recording was compared with the streaming render of the same file: correlation 1.00000.
Consequences: the second pass's own fixes are covered by unit tests (the stall rule, the recovery plan, the
record, the session-end window) and by the live runs in MAP.md; no third review has read them.

## ADR-015: Optimisation by measured levers; what was kept
Status: accepted (2026-11-28)
Context: the GPU backend was optimised with the method of the inference-optimisation skill: ceilings first
(`optimisation/THEORY.md`), then one change per experiment, control and candidate from one binary, the output
checked against the goldens, every result written down (`optimisation/PLAN.md`, `optimisation/ledger.jsonl`).
Decision: each change is a switch in `src/backend/levers.rs` (`VOICE_ISOLATOR_LEVERS=+name,-name`, `-all` for
none). Three were accepted and are on by default:
- `scan_states`: the Mamba scan of the band direction runs one thread per state (-9.5 % per 10 ms push).
- `kernel_cache`: the code object hiprtc compiles is kept under the cache folder (`kernels/`), named by a
  hash of the kernel source, the flags, the target, the GPU's name and the compiler file's path, size and
  time, and stored with its SHA-256; a file that is cut off or altered is ignored and compiled again.
- `overlap_startup`: the processor is prepared while another thread finds and verifies the model file. The
  device's error is still the one reported first, and a device that fails stops a download in progress.
Seven were rejected and stay in the code, off, so their result can be reproduced: `copy_kernel`,
`small_linear` (judged on a microbenchmark only), `weight_layout`, `scan_states_time`, `banded_kernel`,
`encoder_singles`, `values_singles`.
`VOICE_ISOLATOR_PROFILE=1|2` prints the time per device operation and `VOICE_ISOLATOR_TIMING=1` the phases of
start-up; neither is on in normal use.
Consequences: a start is 173 ms shorter and a 10 ms block 9.5 % cheaper, with the same output (goldens, parity
and batch tests on the GPU with the levers on and with all of them off). The rejected paths are code that the
default tests do not run. The model-file checksum is still computed at every start; skipping it for an
unchanged file was considered and not done, since it is the only check that the weights are the released ones.

## ADR-016: The live mode's GPU use is a setting; the default is 40 ms chunks
Status: accepted (2026-11-28)
Context: a live session showed 52 % load in the window, against about 30 % for the GPU vendor's own noise
suppression. The model runs once per chunk and most of a run's cost does not depend on the chunk's length
(`optimisation/PLAN.md`); the loop used to pick the smallest chunk the load allowed, down to 10 ms. Measured
too: a stream paced like a microphone costs about twice the back-to-back benchmark, because the card slows
down while its average use is low, and keeping it awake does not help (E13). A product kernel of ours, the
first step of a fused backend, lost to hipBLAS again (E12).
Decision: `live::GpuUse` sets the floor of the chunk: `Responsive` (the old behaviour), `Balanced` (40 ms,
the default) and `Economy` (80 ms, the model loaded with blocks of 8 frames). The loop still grows the chunk
under load, never shrinks it below the floor. `--live-gpu-use responsive|balanced|economy` on the command
line, "Uso da GPU" / "GPU use" in the window (kept in its settings file).
Consequences: the default delay of a live session is 20 to 30 ms longer than before, and its load about a
third lower (23 to 26 % instead of 34 to 41 %); economy reaches 19 to 20 % for 80 ms of chunk delay. The fused
backend is not pursued: it would need a matrix-product kernel that beats hipBLAS on small matrices.

## ADR-017: Two light engines beside the Voice Isolator
Status: accepted (2026-11-28)
Context: the goal was a live session on the integrated GPU. The Voice Isolator cannot run there (ADR-016,
`optimisation/PLAN.md`): it needs 0.39 TFLOP/s and that card gives 0.2 to 0.3. What runs there is a model
hundreds of times lighter, as AMD's own is. The user chose to add two.
Decision: a live session runs one of three engines (`src/engine.rs`; `--live-engine`, "Modelo" in the window):
- `voice-isolator`, as before, the default;
- `dtln`: DTLN (MIT), 16 kHz, about a million parameters. Its network is written out in `src/dtln.rs`, once
  for the CPU and once as seven kernels for a HIP GPU (the transform included, so a chunk is one upload, a
  queue of kernels and one download). The weights are read from the two published ONNX files by a small
  protobuf reader (`src/onnx.rs`). It runs on any processor, the integrated GPU included;
- `deepfilternet`: DeepFilterNet3 (MIT or Apache-2.0), 48 kHz, through its authors' own Rust library and
  `tract`. CPU only, one thread.
The weights are downloaded from their projects at a fixed commit on first use and verified (`THIRD_PARTY.md`).
The live loop no longer knows the model: it asks an engine for its sample rate, its step and a stream, and
resamples to and from it. `GpuUse` is now a floor in milliseconds, since a step is 8 ms for DTLN.
Checks: `tests/dtln.rs` runs the two published graphs with tract in the reference implementation's loop and
compares (6e-7), and compares the GPU kernels with the CPU (5e-7 on both GPUs). DeepFilterNet3 is its authors'
code and has no test of its own here beyond running.
Consequences: the goal is met with DTLN on the integrated GPU: 8 % load in a live session (5 to 6 % in
economy), against 275 % for the Voice Isolator there. The light engines suppress noise; they do not isolate a
voice from other voices or music as the Voice Isolator does, and DTLN's output stops at 8 kHz. The binaries
grew from 7.5 and 11 MB to 26 and 30 MB (tract).

## ADR-018: A standalone installer (.msi)
Status: accepted (2026-11-28)
Context: the programs needed a cloned repository, a model download on first use and the AMD HIP SDK installed.
An installer was asked for that carries all of it.
Decision: `installer/build-msi.ps1` builds `VoiceIsolator-<version>-x64.msi` with nothing but Windows itself:
the package database is written through the Windows Installer automation interface and the cabinets by
`makecab.exe` (no WiX, nothing downloaded). It carries the two programs, the Voice Isolator's two models, the
light engines' files, the open-source ROCm libraries the GPU backend loads (hiprtc, comgr, hipBLAS, rocBLAS
with its kernels for every GPU family, hipBLASLt's entry library) and the licences. It installs for the
current user without elevation into `%LOCALAPPDATA%\Programs\Voice Isolator`, adds a Start menu shortcut and
the folder to the user's PATH, and removes an older version first.
For this the programs look beside themselves before anywhere else: `rocm\` for the libraries (after
`VOICE_ISOLATOR_HIP_PATH`, before `HIP_PATH`, `ROCM_PATH` and the SDK's usual folder) and `models\` for the
light engines' files (the Voice Isolator's own models were already looked for there).
Left out on purpose: the AMD graphics driver, which brings the HIP runtime (`amdhip64`), its own `amd_comgr`
and the Visual C++ runtime that rocBLAS needs; and VB-CABLE, a third party's driver with its own installer
and licence. Without a GPU the light engines still run on the CPU.
Checks (on the machine it was built on): installed silently (exit 0, 1538 files, every file the size of its
source, five of them by SHA-256); the product is registered; the shortcut, the PATH entry and the registry
value are there. From the installed folder: the offline render is byte-identical to the development build's;
live sessions run on the RX 7900 XT, with DTLN on the integrated GPU and the CPU, and with DeepFilterNet3;
with an empty cache nothing is downloaded; the loaded ROCm libraries come from the install folder and the
driver's from System32; the window runs a session and the cable carries the engine's render (1.00000).
Consequences: the package is 588 MB (1.04 GB installed). It was tried on one machine, which has the HIP SDK
installed as well: that the libraries in the package are enough on a machine without the SDK is shown by
where they were loaded from, not by a clean machine.
Removal was exercised (`installer/test-uninstall.ps1`): the folder, the shortcut, the registry value, the
product registration and the PATH entry go, the rest of the user's PATH and the settings and cache folder
stay, and the package installs again afterwards.
The upgrade was, and the first attempt lost six files: the package declared no file versions, so a versioned
key file already on disk (`amd_comgr_3.dll`) made the installer leave its whole component out, and the removal
of the old version then deleted those files. The package now declares the version of every file that has one
and sets `REINSTALLMODE=amus`; `installer/test-upgrade.ps1` installs the package, a copy with another product
code over it and the package again, and finds every file, one registered product and one PATH entry each time. The ROCm libraries are AMD's open-source ones under their own licences (`licenses\`); passing the
package on to others is redistribution of those and of the models, under their terms.

## ADR-019: The CPU backend, after the comparison with the original
Status: accepted (2026-11-28)
Context: measured beside the original Python package (`benchmark/README.md`), the port was twice as fast
offline on the CPU and twice as slow streaming. The CPU backend had been written for correctness, with the
GPU as the realtime route (ADR-003).
Decision: five changes, each a lever measured against a control (`optimisation/PLAN.md`, "The CPU backend"),
on by default:
- products of few rows against a wide weight are cut over the weight's columns (`cpu_split_columns`), and
  products of a stream's shape go through the `gemm` crate (`cpu_gemm_crate`, a new dependency, MIT);
  products of many rows stay on `matrixmultiply`, which measured the same or better there;
- the Mamba scan is cut by runs of channels (`cpu_scan_channels`) and computes a channel's decays through an
  exponential the compiler vectorises (`cpu_fast_exp`): a function compiled for AVX2 and FMA, chosen at run
  time, with the plain loop on any other processor;
- element-wise loops hand out larger pieces (`cpu_coarse_tasks`).
One was rejected and stays off: a worker per physical core (`cpu_physical_threads`), 33 % slower offline.
`VOICE_ISOLATOR_PROFILE` now times the CPU backend's operations as well.
Consequences: the stream on the CPU went from 64.0 s to 28.3 s for 10.77 s of audio (the original: 34.9 s)
and the offline render from 22.4 s to 19.4 s (the original: 43.9 s), with renders that still agree with the
original's to 2.1e-7. The CPU is still not a realtime route: 2.6 times real time streaming. The vector
exponential agrees with the library's to a couple of units in the last place, so a render on a processor
without AVX2 may differ from one with it in the last bits; both are inside the goldens' tolerance. The
installer published as v1.0.0 was built before these changes: its GPU path is the same, its CPU path the
slower one. v1.0.1 carries them; it was installed over 1.0.0 the way a double-click does (no switches: six
seconds, nothing asked) and through `installer/test-upgrade.ps1`.

## ADR-020: DeepFilterNet3 on a GPU
Status: accepted (2026-11-28)
Context: DeepFilterNet3 ran on the CPU only (ADR-017), through its authors' library and `tract`. The user
asked for it on the integrated GPU, having been told it would probably cost more there than on the CPU.
Decision: the three networks (encoder, ERB decoder, DF decoder) are written out in `src/dfn_net.rs` from the
published graphs, over six operations that exist on both backends (`dfn_conv`, `dfn_convt`, `dfn_grouped`,
`dfn_affine`, `dfn_gru_cell`, `dfn_swap`: plain loops in `cpu.rs`, kernels in `kernels.hip`). The weights are
read from the three ONNX files of the published archive by `onnx.rs`, which now also reads the tensors of
`Constant` nodes (where the exporter put the GRU weights). Around the networks `src/dfn.rs` repeats the steps
of the library's `DfTract::process` with the library's own transform, features and band gains (`df::DFState`):
the skipping of silent frames, the two rolling spectra, the choice of stages from the signal-to-noise
estimate, the deep filter over five frames. A decoder that a frame skips keeps its state, as in the library.
`--device cpu` (and `auto`, for this engine) still runs the authors' library; a GPU named by `--device`, or
chosen in the window, runs the new path. This amends ADR-017, which said CPU only.
Checks: `tests/dfn.rs` runs six seconds that reach every path (394 frames silenced, 131 with gains and
filter, 58 with gains only, 17 untouched) through the library and through the new networks on the CPU: the
audio agrees to 3.4e-7 and the estimate to 6.5e-5 dB, frame by frame. The GPU agrees with the CPU to 8.9e-8
on both GPUs. Sessions in the window and from the command line ran on the integrated GPU, at 12 to
13 % load in their first seconds.
Consequences: it runs on the integrated GPU with room to spare, and it costs more than on the CPU, as
expected. On `sample_14.wav` in 40 ms chunks at the pace of a microphone: 9.8 % of real time on the
integrated GPU (8.0 % in 80 ms chunks; 11.0 % on the RX 7900 XT) against 3.8 % on the CPU. Windows shows
7.6 % of the integrated GPU for it (DTLN there: 6.5 %), and the process spends 18.6 % of one core driving
it, against 5.3 % of one core for the whole CPU path. The cost is the number of kernels, about sixty a
frame, not the arithmetic: the two GPUs take the same time. One fusion was tried and rejected: a GRU step
as one kernel with a thread per hidden unit took 8.6 % back to back on the integrated GPU against 6.5 %
for the three kernels it replaced. So `auto` keeps this engine on the CPU, and the window says the CPU is
where it is best. The binaries grew by 0.1 MB: the archive is read with `flate2` and `tar`, which the
authors' library already brought in.

## ADR-021: Two settings that spend delay on quality
Status: accepted (2026-11-28)
Context: "Uso da GPU" offered three trades of processor use for delay (ADR-016). A quality setting was asked
for; of the two things it could mean the user chose both.
Decision: `live::GpuUse` has two more values, for the Voice Isolator only (the light engines have one model
and no look-ahead; the window greys them out there and the command line refuses them):
- `Quality` ("Qualidade"): the realtime model in 40 ms chunks with 20 ms of look-ahead, whatever the
  look-ahead row says. 20 and not 40, because 40 measured worse;
- `MaxQuality` ("Máxima"): the offline model, which is the better of the two and is not a stream, over a
  sliding window (`src/windowed.rs`, `Engine::Windowed`). Every 0.25 s it renders the last 1.6 s (1 s of
  past, the step, 0.35 s after it) and keeps the step, blending 10 ms at each seam with what the render
  before made of the same samples. The live loop is unchanged: it is handed 250 ms chunks.
Checks: `examples/quality_probe.rs` mixes the two clean LibriSpeech utterances of the demo with three
backgrounds taken from its noisy samples at 0 and 5 dB and scores each render against the clean speech
(scale-invariant signal-to-distortion ratio, mean of 12 mixes, noisy input 2.4 dB): realtime 20.26 dB,
with 20 ms of look-ahead 20.59, with 40 ms 20.39, the offline model over the whole clip 21.56, over the
window chosen 21.41. The window is never below the realtime model with look-ahead (0.0 to 2.3 dB above it
on the 12 mixes). With 0.25 s of look-ahead it was below it on two to four of them, and with 0.1 s on half;
more look-ahead or more past gave at most 0.03 dB more, for more delay or more work.
`tests/windowed.rs` checks the stream against the render of the whole clip (34 dB apart on the 3 s
fixture, the noisy input 4 dB) and the bookkeeping with a render that changes nothing; the playback queue
got a test for chunks longer than its slack. Both settings ran in the window and from the command line.
Consequences: `Quality` costs what `Balanced` does (24 to 26 % of an RX 7900 XT) and 20 ms more delay, for
0.3 dB. `MaxQuality` costs 35 % of that GPU and about 0.8 s of delay (0.25 s for the step to fill, 0.35 s
of look-ahead, 85 ms of render, the playback cushion), for 0.8 dB more: a setting for recording and
streaming, not for a conversation. The gains are real and small, and were measured with one metric on
speech limited to 8 kHz (LibriSpeech is 16 kHz) over backgrounds that the offline model itself separated;
nobody compared the settings by ear. The look-ahead row still offers 40 ms, which the measurement does not
support.
Testing these, the window's self-check put its test recording on the Windows microphone for the seconds it
ran, since the saved choice was "use as the Windows microphone". A self-check fed from a file now plays
into the cable and leaves the default microphone alone (`gui.rs::session_output`, with a unit test; not
run in a window since).

## ADR-022: The window shows what was removed, and version 1.1.0
Status: accepted (2026-11-28)
Context: the window had two level bars, "Microfone" and "Voz isolada". The user watched a session fed with
a noisy recording, saw the two bars at the same height and asked why the voice had not been isolated. It
had: a bar of peaks shows the voice, which is as loud with the noise as without it (on that recording the
peak is -3.1 dB before and after, while the pauses fall from -28 dB to -62 dB).
Decision: the second bar is now "Ruído removido" / "Noise removed": the level of the input minus the voice,
sample for sample, over each status interval (`live::Removed`, `LiveStatus::removed_rms`), with its value
in dB on the bar. The command line prints the same figure in its status line. To line the two up the
engine's stream says how late its output is in samples (`Stream::lead_samples`): the Voice Isolator's
realtime stream holds samples back and is not late at all in that sense, the others are late by their
latency. `examples/engine_file.rs` used the latency for all of them and saved the Voice Isolator's renders
43 ms early; it now uses the same figure.
The version is 1.1.0: since 1.0.1 the window says when the processor cannot keep up, DeepFilterNet3 runs on
a GPU (ADR-020), a session has two quality settings (ADR-021) and this bar.
Checks: `sample_14.wav` through each engine gives -28.2 dB removed for the Voice Isolator (realtime and
max-quality), -28.0 dB for DeepFilterNet3 and -33.8 dB for DTLN, against pauses at -27.9 dB in the
recording; before the stream said how late it was the realtime figure was -18.4 dB, and a search for the
best alignment found it 2048 samples off. A unit test covers the bookkeeping. The window was pictured with
the bar at -34 dB (DTLN).
Consequences: the bar rises with the noise, stays up while someone speaks over it and is empty on a clean
or silent microphone. It is everything the model took out, so an alteration of the voice counts too. The
voice's own level is no longer shown; `LiveStatus::output_peak` still carries it.
A self-check of the window fed from a file used to become the Windows microphone for its nine seconds, and
applications listening to the microphone got the test recording. It now plays into the cable and leaves
the default microphone alone (`gui.rs::session_output`).
The 1.1.0 installer was built and installed over 1.0.1 without switches (16 s): 1541 files, one product
registered at 1.1.0, the two programs identical to the build, and the installed `voice-isolate` rendered a
file on the GPU with the libraries it carries. No live session was run from the installed copy.

## ADR-023: The window becomes a tray application, and version 1.2.0
Status: accepted (2026-11-28)
Context: the window was something opened to start a session and closed to end it. The user runs it all day
(a wireless headset that goes away when it is switched off, the virtual cable as the Windows microphone,
DeepFilterNet3 on the integrated GPU) and asked for a program that stays: in the tray, started with Windows,
recovering by itself, controlled without its window. Seven items were asked for, in order, a commit each.
Decision:
- **Who owns the session.** A hidden window is not drawn, and with eframe the window's code runs only when
  it is drawn. So the state (`Gui`) is shared (`Arc<Mutex<Gui>>`): the window is a view of it, and a thread
  of its own for the tray (`gui/shell.rs`) has the icon, its menu, the global hotkeys and a tick every
  quarter of a second that moves the session's state on (`Gui::tick`: what the session reported, the tries
  that are due, the notifications). Showing the window again is done from that thread through Windows
  (`ShowWindow`), not through the window's loop, which is asleep.
- **Item 1, tray.** The icon is drawn in code (`gui/icon.rs`), one picture per state: stopped, on, waiting,
  error, overloaded, muted. A left click shows the window; the menu opens it, turns the session on and off,
  mutes, chooses the model and quits. The close button hides to the tray by default (or quits), minimizing
  can too, `--minimized` starts there, and a notice says once that the program is still running. Only
  "Sair" and a real close end the session and restore the microphone.
- **Item 2, one copy.** A mutex named after the user; a second copy signals the first through a named event
  and leaves, and the first shows its window. With `--minimized` it just leaves. The self-check claims
  nothing.
- **Item 3, startup.** "Start with Windows" is a value under the user's `Run` key with the program's path in
  quotes (`gui/startup.rs`), written and removed by the box, corrected as the program opens when it names
  another path, and shown as Windows will act on it (`StartupApproved\\Run` is read too). A session is now
  something that is *wanted* (`gui/supervise.rs`): when the saved microphone, the cable, the output or the
  GPU is not there, the window says what it waits for and looks again every 3 s. Nothing is swapped for
  what happens to be there: the choices are kept as they are, away or not (a listing without them used to
  erase them), and when the choice is "the default microphone" a start the program makes by itself wants
  the microphone the last session used.
- **Item 4, recovery.** A session that ends with an error or whose thread dies is started again after 2, 5,
  15 and 30 s, then every minute, the count starting over after a minute of running; each try looks for
  the devices first, so a headset that is off is waited for. A start by hand that never ran is shown, not
  repeated. One notification at the fall, one when it is back, one when it stops for good, one each time
  the processor starts to lag (`tauri-winrt-notification`, under an application id the program registers
  for the current user).
- **Item 5, quick control.** Mute (silence) and bypass (the microphone unprocessed, with the voice's delay)
  are read by the running loop (`live::LiveControls`), so neither restarts the session. Three global
  hotkeys, off by default (`global-hotkey`, on the tray's thread); one that is not a key combination or
  that another program holds is said beside its field.
- **Item 6, audio.** The strength of the removal: `voice + (1 - s) * (input - voice)` with the input lined
  up by the delay line the "noise removed" meter had (`live::shape`); at 100 % the samples are the voice's,
  bit for bit, and at 0 % the input's. Listening to the output on a second device, with its own volume,
  was asked for again while this work was under way and was done first; it is on the main page.
- **Item 7.** High priority raises the process's class. The window's place and size are kept. A log in the
  cache folder (`voice-isolate-gui.log`, put aside at 256 KB) has a line for each change of state, each
  notification and each request to close. "Restore defaults" resets the options page.
- **Told to close.** `voice-isolate-gui --quit` asks the running copy, through a second named event, to
  leave as by "Sair", and waits until it is gone. The hidden top-level window of ADR-014 also records a
  WM_CLOSE and an end of session with ENDSESSION_CLOSEAPP, the Restart Manager's way
  (`winmic::close_asked`). Either way the session ends, the microphone is restored and the icon goes.
- **`unsafe`** (amending ADR-005): the window's own Win32 calls are in one new module, `gui/win.rs`, each
  block with a `SAFETY` comment: showing and hiding the window, the message loop of the tray's thread, the
  named mutex and event, the process priority, the bounds of the screens. The tray icon, its menu, the
  hotkeys, the notifications and the registry go through crates (`tray-icon`, `global-hotkey`,
  `tauri-winrt-notification`, `winreg`), all Windows-only dependencies.
- **Settings.** One `key=value` line per option in `gui-settings.txt`; a file of 1.1.0 loads with the
  defaults and unknown keys are skipped.
- **The installer.** `build-msi.ps1` gained two actions. `CloseApp` runs the installed program with
  `--quit` before the files are looked at, when this product is installed or the version being replaced is
  1.2.0 or later (found by a second, detect-only row of `Upgrade`); an older version is not run, since it
  would open its window. `Unregister` runs it with `--unregister` at a removal that is not an upgrade's, and
  the value under `Run` and the notifications' application id go with the program. `test-upgrade.ps1` and
  `test-uninstall.ps1` now make their upgrades and their removal with the program open in the tray, and
  check that it left by itself and that its `Run` value is gone.
Audio threads and MMCSS: the audio library (cpal 0.15) sets its WASAPI threads to
THREAD_PRIORITY_TIME_CRITICAL and does not register them with the multimedia scheduler ("Pro Audio").
They only move samples between the device and a queue; the model runs on the session's thread. MMCSS was
not added: it would mean patching the library or registering from inside its callbacks, for threads that
already run above everything in their class. "High priority" raises the class instead, which lifts the
session's thread with them.
Checks: the gate at every commit (`cargo fmt --check`, `cargo clippy --release --all-targets -- -D warnings`,
`cargo test --release`). New unit tests: the settings written and read back and a file of 1.1.0; the
command line of the `Run` value, when it is rewritten and what the "off" of Settings looks like; the
choices kept and waited for; the calendar of tries, the fall, the return and the single notifications; the
mix of the strength (the two ends bit for bit), bypass and mute; the input lined up with the voice; the
view and the menu of the tray; the hotkeys; the date of the log and its rotation; the options page in both
languages; a request to close heard by the hidden window. No test touches the registry or the settings
file of the person at the keyboard, and none opens a microphone.
Driven on this Windows, by scripts, with a settings folder, an instance name and a registry value of
their own and no session: a start with `--minimized` is hidden and uses no processor time; a click on the
icon (the message the tray sends) shows the window, also after it was hidden again; the close button hides
it and the notice is given once; a second copy leaves and the first shows its window; the `Run` value is
corrected, left alone or not put back as it should be, and `--unregister` removes it; a saved microphone
that is away is waited for and kept, and nothing is started; a hotkey is taken and released, and one that
another program holds stops nothing; the place and size of the window come back; Windows took the
notification; `--quit`, a WM_CLOSE to the hidden window and an end of session with ENDSESSION_CLOSEAPP
each end the program by itself, in the tray or shown. Listening was driven at volume zero (the device
opens, closes, and is reported away when it does not exist).
Consequences, and what was not checked:
- Nothing with a person in it was checked: no menu of the icon was clicked, no hotkey was pressed, no
  session fell for real and came back, no sign-in, no sleep, no headset switched off and on, and nobody
  heard the listening device, the strength at 50 % or bypass. The checklist below is for that.
- The 1.2.0 installer was then installed, at the user's word, and its two tests run. `test-upgrade.ps1`:
  1.2.0 over 1.1.0, then two upgrades with the program open in the tray; both times `CloseApp` ran, the
  program left by itself, and all 1541 files were the new ones, without a reboot being asked for.
  `test-uninstall.ps1`: with the program open in the tray and its value under `Run`, the removal ended
  with exit code 0, the program had left, and the value was gone. 1.2.0 is what is installed now.
- **A shell inside a packaged application has a registry and an AppData of its own.** The removal test
  first reported the `Run` value as not removed. The value had never been where the installer looks: the
  test was run from a shell inside an MSIX-packaged application, where a write to HKCU, or to a folder
  under AppData, goes to a copy private to the package. The installer's copy of the program saw the real
  registry, in which there was nothing to remove (a diagnostic build wrote out what it saw: the person's
  own `Run` values, and not the test's). `test-uninstall.ps1` now writes and reads the value, and starts
  the program, through batch files opened by the Windows shell, which run outside any package; it then
  passes. A "fix" made on the first reading of the diagnostic (looking for the person's key by name under
  `HKEY_USERS`) answered a problem that did not exist and was taken out again.
- For the same reason, what the scripts of `tests/tray` did to the registry and to the settings folder
  from that shell (the `Run` value corrected and removed, the notifications' name, the settings file)
  was done in the package's private copy: the same code and the same calls, but not the person's own
  hive. The removal test above is the one that ran against the real registry.
- A plain `taskkill` does not end the program while its window is hidden: it reaches the main window
  only, which is not being drawn. `--quit` is the way; `taskkill /F` leaves the cable as the microphone
  until the program is next opened (the recovery of ADR-014).
- An upgrade from 1.1.0 with 1.1.0 open is as before: 1.1.0 has no `--quit`, so its files are in use.
- With "the default microphone" chosen, a start the program makes by itself waits for the microphone of
  the last session. Someone who changes the Windows default on purpose sees "Aguardando ..." until they
  press Cancel and Start once.
- A start with `--minimized` shows the window for one frame before hiding it: eframe shows every window
  after its first frame.
- The Linux build was not compiled here. Everything of Windows is behind `cfg(windows)` and its crates are
  Windows-only dependencies; on Linux there is no tray, so closing the window quits.
- The binaries grew (the tray, hotkey and notification crates); listening on speakers feeds the
  microphone back, which the hover text says.
- The hotkey fields of the options page were about 45 points wide in the 1.2.0 package: a text field in a
  grid is as narrow as its column. It was found when the pictures of the README were taken, the day after
  the release, and is fixed in the source since (the fields are sized by hand); the package is unchanged.
  The pictures are the program's own, in a pose (`VOICE_ISOLATOR_GUI_SELFCHECK_DEMO`): made-up device
  names, no session, nothing read from or written to the settings.

Checklist for a person at a real Windows (each line: do, then expect):
1. Close the window with a session on. Expect: the icon stays, green; applications still record the voice;
   a notification says the program is still running, this once only.
2. Right-click the icon, "Desligar", then "Ligar", with the window hidden. Expect: the icon goes grey, then
   yellow, then green, at once; "Modelo" restarts the session with the other model; "Silenciar" turns the
   icon blue and applications get silence.
3. Left-click the icon after the window has been hidden for several minutes. Expect: the window, at once.
4. Start the program again from the Start menu while it is in the tray. Expect: the same window comes to
   the front; no second icon.
5. Tick "Iniciar com o Windows" and "Ligar automaticamente ao abrir", sign out and in. Expect: no window,
   the icon in the tray, the session on by itself. In Settings > Apps > Startup, turn the item off:
   the box in "Opções" shows it off within two seconds.
6. Sign in with the headset off. Expect: the icon yellow, "Aguardando" and the name of the microphone of
   the headset in the window, no session on another microphone. Switch the headset on: the session starts
   by itself.
7. With a session on, switch the headset off. Expect: one notification that the session fell; the window
   counts down to the next try, then waits for the headset; switch it on: the session is back, with one
   notification. "Cancelar" in between ends the tries.
8. Put the computer to sleep with a session on and wake it. Expect: as in 7, back by itself.
9. Set hotkeys for on/off, mute and bypass, and press each with another program in front. Expect: each
   acts; a combination another program has shows "em uso por outro programa" beside its field.
10. With a session on, tick "Ouvir a saída" on the headset. Expect: your own cleaned voice, a little late;
    the volume slider acts at once. Press "Desvio": the noise is back, the voice unchanged. Move
    "Intensidade" to 50 %: some of the noise is back.
11. Install a newer package with the program in the tray **and a session on** (the scripts did this with
    no session). Expect: the program leaves by itself, the Windows microphone is the real one meanwhile,
    no reboot is asked for, and the program opened again starts the session if it is set to.
12. Remove the program with a session on and "Iniciar com o Windows" ticked from the window itself (the
    script wrote the value as the program would). Expect: the program leaves by itself, the microphone is
    the real one, the item is gone from Settings > Apps > Startup, the settings folder stays.

## ADR-024: A Files page: the voice of recordings and videos, dropped or picked, and version 1.3.0
Status: accepted (2026-12-04)
Context: the user asked for the voice of audio and video files (mp4, ogg and the like) to be isolated in
the window, by dragging them onto it or picking them, and then for the model to be chosen there. The
command line already isolated WAV, FLAC, MP3 and Ogg Vorbis files; the window only ran live sessions.
Decision:
- **The page.** A third tab, "Arquivos", between "Principal" and "Opções": a place to drop files (a drop
  on any page goes there, with a cover over the window while files are dragged over it), "Escolher
  arquivos…" (the system's dialog, `rfd`, owned by the window through eframe's `Frame`, shown from a thread
  of its own so the window goes on drawing), the model, the processor, where to save (beside each file, or
  a folder), the background on or off, and the queue: each file waiting, reading, isolating (with how far
  and the audio's length), writing, done (Ouvir, Mostrar na pasta, Fundo), failed with its error, or
  cancelled. A dropped folder gives the files directly in it, not those of its subfolders nor the results
  of an earlier run; one that gives none says so. A live session goes on meanwhile.
- **The model.** The Voice Isolator's offline model by default: it is made for whole recordings, is the
  best, and is the only one that takes a voice out of music. DTLN and DeepFilterNet3 can be chosen
  instead; they run over the file as their live stream does, at their own rate, in one-second pieces (a
  step of the progress and a point where Cancel is seen), followed by silence enough to bring out the last
  of the voice, the stream's lead taken off the front, and the voice resampled back to the file's rate and
  length (`gui/files.rs::through_stream`). The page's model and processor are its own, saved
  (`files_model`, `files_processor`), apart from the live session's. One thread (`gui/files.rs`) takes the
  files one at a time and keeps its model until another model or processor is asked for, or until it has
  been idle for five minutes; the model held is let go before another is loaded, since two may not fit on
  one GPU.
- **Reading** (`audio::load_audio_observed`). symphonia gains AAC, ALAC, MP2, MP4/MOV, Matroska/WebM, AIFF,
  CAF and ADPCM; Opus, which symphonia 0.5 does not decode, comes from `opus-pure` (a Rust port of libopus,
  BSD-3-Clause) behind symphonia's decoder interface (`opus_dec.rs`), with its pre-skip, its output gain
  and its end trim. The track decoded is the default one when it can be, otherwise the first that can: a
  video's default track is often its picture. The rate is the decoder's, not the container's (HE-AAC
  decodes at its core rate, Opus always at 48 kHz). Channels are averaged packet by packet, bit for bit as
  before. The progress is the furthest byte read. Raw AAC (ADTS) is probed only for a file named `.aac`:
  its two-byte marker can come before the first frame of an MP3, which it would then claim. A file cut
  short gives what it holds up to the cut, once something was decoded (Matroska reports a cut as a decode
  error). A track of a codec symphonia does not know (AC-3, E-AC-3, DTS) is named as such. The command
  line reads the same formats; its folder mode keeps the extensions of the Python package.
- **Isolating** (`isolator::isolate_observed`, `model::enhance_observed`): the offline path with a report
  after each window of the model and a way to stop between two; `isolate` is it with a report that never
  stops, so its output is unchanged, bit for bit.
- **Writing.** Float WAV, mono, at the input's rate: the voice plus the background is the input, sample
  for sample; a voice may peak above 1, and float keeps it. `<stem>_clean.wav` and
  `<stem>_clean_background.wav`, the command line's names. **Nothing is overwritten**: each file is written
  under a staged name beside its place (`.partial-…`), then put in place by a hard link, which fails if a
  file appeared there meanwhile (on drives without links, a name reserved with `create_new`, then a
  rename); a name in use moves both files to the next number, ` (2)`, ` (3)`. A staged file is removed when
  its writing fails, staged files are never taken as sources, a stem is cut so that the longest name fits
  in 255 characters, and at closing the window waits up to 20 s for a file being written to be finished.
  A file longer than a WAV can hold (about 6 hours at 48 kHz) is refused before it is isolated.
Review: an adversarial review (four reviewers, each finding checked by a fifth agent) confirmed eleven
findings, all fixed: MP3 files with the ADTS marker in front of their first frame, which had loaded before;
a cut Matroska refused whole; staged files left by a failed write or by closing while writing, and then
taken as sources; the model shown as loading forever after a failed load; the dialogs' start folder
looked at on the window's thread (an unreachable network folder froze the window and the tray); a
read-only folder reported as "no free staging name"; a long name whose background did not fit; a dropped
folder with nothing in it that said nothing; AC-3 audio reported as no audio. Eight were refuted.
Checks: `tests/media.rs` (MP4 and MKV with the video first, M4A, HE-AAC, Ogg Opus at 48 and 16 kHz, a voice
note of one page, stereo Opus, Opus in WebM with VP9 first, the progress and a stop, a file that is not
audio, an MP3 behind the ADTS marker, which fails without the fix, a Matroska cut at 50, 80 and 99 %, an
AC-3 track, a folder that cannot be written in); `tests/observed.rs` (the observed path equals `isolate`
bit for bit, a stop at the first window, two passes); unit tests of the names, of the writing (the two
files add up to the input, nothing is overwritten, a name taken meanwhile is not replaced), of the page in
both languages with every state and every model, and of its settings. Driven through the window's
self-check (`VOICE_ISOLATOR_GUI_SELFCHECK_FILES`, with `…_FILES_MODEL` and `…_FILES_PROCESSOR`), on real
files: an MP4 and an MKV with the video first, a WhatsApp-like Ogg Opus, a WAV, an HE-AAC M4A, a folder,
a broken MP4 (failed, with its reason), a second run (` (2)` names), and each model; the light models'
voice lines up with the input (no lag by cross-correlation) at its length. A song of 167 s (MP3, 44.1 kHz,
stereo) took, file read and written included: the Voice Isolator 17.6 s on the RX 7900 XT, DTLN 4.8 s on
it, DeepFilterNet3 11.1 s on the CPU; the Voice Isolator's voice is the same, bit for bit, before and
after the review's fixes.

**After installing it.** A test of the installed 1.3.0 (an upgrade over a running 1.2.0, every model and
processor, both languages, the command line, the installed files) found the outputs right everywhere (the
voice plus the background is the input to 1e-7, no lag, nothing overwritten, the bundled models used), and
these, all fixed:
- The page in a narrow window: a row's **Background** button and its **×** went past the edge, an error
  was cut, and so were the **Save in** buttons. A row is now two lines (the name, then its state, wrapped),
  the folder is shortened with the whole path on hover, and the note on names sits under the grid.
- Errors were symphonia's, in English, in the Portuguese window. They are said in the window's language,
  without the decoder's words (`files_page::explain`); the raw error is on hover.
- "Modelo carregado" mixed the languages and named the processor in its own way: it is now "na CPU (uma
  thread)", "(n threads)" or "na GPU …", from what the model was loaded on (`files::Place`).
- Japanese, Chinese and Korean names were boxes: egui's fonts have none of them. Windows' fonts are added
  as fallbacks the first time a name needs them (`gui/fonts.rs`: Microsoft YaHei, then Yu Gothic or MS
  Gothic; Malgun Gothic), never before: each is 10 to 20 MB and the program stays in the tray all day.
- Three formats symphonia 0.5 misreads (`audio_fixes.rs`): ALAC in CAF as libsndfile writes it (its packet
  table is padded past its entries, and a byte follows the last chunk; the reader said "end of stream") is
  shown to it rebuilt, and cut to the packet table's priming and valid frames (AAC in CAF stays
  unread: Apple's magic cookie is an MPEG-4 descriptor, which symphonia's AAC decoder does not take); float AIFF-C with its type in capitals (`FL32`, as Apple and libsndfile write it) is read with the
  four bytes in lower case; an Ogg Opus voice note of one page kept 648 samples of padding at its end and
  is cut to its last granule position less the pre-skip.
- The command line had no `--version`, named the file twice on a FAIL line, and its `--help`, like
  `THIRD_PARTY.md`, said the light models are downloaded on first use: the installer ships them.
- An adversarial review of these fixes (three reviewers, each finding checked by another agent) confirmed
  five more, fixed: the Opus length was read from the stream of the file's first page, which in an Ogg
  with a video is the video's (its audio would have been cut to a fraction of a second), and is now read
  from the Opus track's own stream; Simplified Chinese characters that Yu Gothic lacks were still boxes
  (Microsoft YaHei is now the first of these fonts, kana included: Yu Gothic's characters
  came out smaller and higher than the window's letters, YaHei's and Malgun's line up with them); the output folder's name was not looked at for
  fonts; the self-check's language was saved into the settings file; and the README said AAC in CAF is
  read. A FAIL line for a file that cannot be opened named it twice, and `THIRD_PARTY.md` placed the
  licences in the `models` folder: both fixed.
Checks: `tests/media.rs` builds an ALAC CAF as libsndfile writes it (with priming frames), a float AIFF-C
with `FL32`, an Ogg whose first and last pages belong to another stream than the Opus one, and holds the
voice note of one page to its exact length; each fails without its fix. A unit test keeps the
self-check's language out of the settings file.

**More from a second test of the installed program.** Every output was right again (the formats above
included), and these were found and fixed:
- An Ogg file with another stream beside the Opus one (a video's): a voice note of one page followed by
  the other stream's page read as "no audio" (symphonia's reader, looking at the first page of each
  stream, is left on the other stream's page and never gives the Opus page's packets: such a file is read
  again with its audio streams' pages alone, `audio_fixes::ogg_audio_pages`); and when the other stream's
  page ended the file, the 648 samples of padding stayed (the length is now read from the Opus stream's
  last page wherever it is, its CRC checked, in the last 8 MB).
- **Save to** kept the start of a long folder (`C:/Users/…`), the same for every folder: it now keeps its
  end (`…/Recordings/Clean`).
- The loaded model's GPU is named as the **Processor** list names it ("GPU 0 - AMD Radeon RX 7900 XT"),
  not by its spec.
- The fonts for Japanese, Chinese and Korean are the light ones (Microsoft YaHei Light, Malgun Gothic
  Semilight), as the window's own letters are.
- A FAIL line of the command line uses one kind of path separator.
- The README now says HE-AAC comes out at half its rate.

**GPU use on the Files page.** Asked for after the test: the live session's **GPU use** sets the size of
its chunks and its look-ahead, which mean nothing for a file already recorded, so the page has its own:
**Fastest**, **Balanced**, **Economy** (`files::Pace`). The model rests between two steps (a window of
the offline model, a second of audio for the light ones) for as long as the step took (Balanced) or three
times as long (Economy): about half and a quarter of the processor, for a computer that stays light while
a long file is isolated. The result is the same bit for bit (checked on sample_14 at each pace: the
isolation's own time went from about 1 s to about 1.7 s and 4.7 s on the RX 7900 XT). The choice is read
at each step, so a change applies to the file being isolated; it is saved as `files_gpu_use`. Checks: the
settings round trip; the Ogg layouts above in `tests/media.rs` (each fails without its fix); the folder
shortening by a unit test.

**A quality mode for files, asked for and measured.** The live page's **GPU use** has *Quality* and *Max
quality*; the same was asked for the Files page. On the live page they spend delay on quality (20 ms of
look-ahead; the offline model over a sliding window, 0.8 s behind). A file has no delay to spend: it is
already isolated by the offline model with the whole file in view, above the live *Max quality*. What
could still be turned was measured (`examples/file_quality_probe.rs`: 18 mixes of clean speech with the
demo's backgrounds at -5, 0 and 5 dB, 178 s, SI-SDR against the clean speech, RX 7900 XT):

| Way | SI-SDR | Time |
|---|---|---|
| one pass, 12 s windows, 2 s overlap (the default) | 20.01 dB | 1x |
| two passes / three passes | 19.99 / 19.96 dB | 2x / 3x |
| 6 s overlap; 6 s windows; 30 s windows | 20.03; 20.01; 20.03 dB | about 1x |
| mean of the render and one with the sign turned | 20.03 dB | 2x |
| mean of 2, 4 and 8 renders moved by some seconds | 20.05, 20.03, 20.05 dB | 2x, 4x, 8x |

Nothing is above the default by more than 0.04 dB, which no one hears, and extra passes are below it
(the worst mix by 0.25 and 0.40 dB). A button that costs two to eight times the time for nothing would be
a lie, so the page has a **Quality** row that tells instead of asking: *Maximum* with the Voice Isolator
("always, for files: the offline model sees the whole file"), *Light* with DTLN and DeepFilterNet3.

**From the third test of the installed program** (the GPU use row, the Ogg layouts, the window's look;
outputs right again, bit for bit across the three paces, the time at about 1x, 1.9x and 3.7x and the GPU
at about 74, 35 and 19 %). Found and fixed:
- A click on **GPU use** was not saved until something else saved the settings: it is saved as it
  changes, as the page's other choices are.
- On the CPU the hint promised "the whole CPU" where DTLN uses one thread: the CPU hints speak of the
  rests ("rests half the time").
- Full-width letters in a name ("ＡＢＣ") came from the window's icon font, heavy and small beside the
  kana: the system's fonts are asked before the icon font (a unit test holds the order).
- Japanese and Chinese characters stood about 2 px below the line and Korean ones about 3.5 px: each font
  has its own offset now (YaHei none, Malgun Gothic raised a tenth of an em), measured in the window
  beside an "H".
- **Save to**, with a long folder whose last parts are Japanese, showed its last part alone: the path has
  the room up to the first button, and the second button wraps.
- "Output path is a directory" named the path with two kinds of separators: one now.
Left as they are: IMA and MS ADPCM WAV files decode a little differently from libsndfile (as ffmpeg's
decoder does; the difference is below the codec's own error).

## ADR-025: An interpreter on the Main page: what is said comes out in English, in the speaker's voice, and version 1.4.0
Status: accepted (2026-12-05)
Context: the user asked for the Main page to translate into another language, in real time, what is said
into the microphone (after the isolation or without it), and named
[debpalash/voicestudio](https://github.com/debpalash/voicestudio) ("dubbing and voice cloning") as the
reference. Asked which language and which voice, they chose English, spoken with their own voice when
there is one, and allowed the download of the models that takes (about 680 MB).
Decision:
- **What the reference is, and what was taken from it.** It dubs files: a Python program (AGPL-3.0) that
  transcribes a recording, translates the text and speaks it with a cloned voice, each stage a large model
  on a GPU. Nothing of it runs live, and its licence does not allow its code here. What was taken is the
  chain (hear, translate, speak with the speaker's voice); the stages are other models, small enough to
  run on the CPU beside a live session, and the code is this crate's own.
- **The chain** (`src/interp.rs`), fed with the session's output, 16 kHz:
  1. *Sentences*: Silero VAD. A sentence ends at 0.45 s of silence, or at 12 s without one.
  2. *Hearing*: NVIDIA Parakeet TDT 0.6b v3 (int8): 25 European languages, the language found by the
     model, punctuation written.
  3. *Translating*: OPUS-MT ROMANCE-en (Marian), the quantized ONNX export: an encoder and a decoder
     with its memory, decoded greedily a sentence at a time (`src/interp/translate.rs`); its SentencePiece
     tokenizer is `src/interp/unigram.rs` (Viterbi over the pieces' scores).
  4. *Speaking*: Kyutai Pocket TTS (int8), which speaks English with the voice of a few seconds of
     reference speech: the first 8 s the person says, kept in `own-voice.wav` for later sessions
     (`forget_own_voice` deletes it).
  The first, second and fourth run through sherpa-onnx's C library, loaded at run time with `libloading`
  (its build is MSVC's; this crate's is GNU: a DLL boundary is the one place they meet); the third through
  the `ort` crate on the ONNX Runtime the same archive brings, so one runtime is loaded once. The structures
  of the C interface are written from its header by `tools/sherpa_bindings.py` and their sizes are held by a
  test against the sizes a C compiler gives; another version of the library is refused when it loads.
- **In the session** (`live.rs`). After the engine and the intensity, the block that would be sent goes
  to the interpreter and what comes back, sample for sample, is the translation being said, or silence.
  The work is on a thread of its own: the audio loop only exchanges blocks, and never waits for a model.
  Until the models are read (a few seconds) the voice goes through as before; if they fail, it goes on
  going through and the window says why. Bypass gives the interpreter the microphone as it is, Mute
  silences what it says, and listening plays what applications get: the English.
- **A sentence at a time, not word by word.** Portuguese and English order their words differently, and
  a voice that starts before the sentence is known has to take words back. Waiting for the pause costs
  the delay of an interpreter (below) and gives whole, correct sentences.
- **The pieces are fetched, not shipped.** 681 MB of other projects' files (965 MB unpacked), under their own licences
  (CC-BY-4.0, Apache-2.0, MIT: `THIRD_PARTY.md`), would more than double the installer for something not
  everyone turns on. Turned on without them, the window says what is needed and how much, and fetches on
  **Download** only: each file from its project at a fixed release or commit, checked against a SHA-256,
  archives unpacked to the files that are used (`src/interp/pieces.rs`). A fetch that is cancelled goes on
  later from the pieces it finished.
- **The window.** A third switch beside Mute and Bypass, "Intérprete (inglês)", saved as `interpret`;
  under it one of: what is needed and the button, the progress of the fetch, "comes in when the session
  is running", "loading", the last sentence heard and said, sentences skipped, the voice being learnt
  (x of 8 s), and **Forget my voice**. A self-check never turns it on.
- **The command line.** `--live-interpret` and `--fetch-interpreter`; a live session prints `heard:` and
  `said:` for each sentence.
Measured (Ryzen 7 7800X3D, four threads, with a DTLN session on the CPU beside it; a recording of 27.5 s
of Portuguese, five sentences, made with a Windows voice): per sentence, hearing about 0.27 s,
translating 0.15 s, speaking 0.5 s; with the 0.45 s of silence that ends a sentence, the English starts
one to two seconds after the person stops. The session's load stayed at 2 %, with no gap. Every sentence
was heard and translated right, and the English that came out, given back to the recognizer, read as the
translator wrote it. The fetch of all the pieces took 30 s on this connection and left the same files as
a download by hand.
Limits, as they are:
- English only as the language spoken, and Romance languages as the ones translated. Pocket TTS speaks
  English; a voice for Portuguese or Japanese (Supertonic 3: 31 languages, preset voices, not the
  person's) and the translator of the other direction (`opus-mt-en-ROMANCE`) are the next pieces, and each
  is a new download to ask the person for.
- The voice is given whole at the end of a sentence: Pocket TTS, as sherpa-onnx runs it, does not hand
  the audio out as it is made. A long sentence therefore waits for all of it.
- A question said flatly is heard as a statement. A sentence of one word may be dropped as a cough.
- On speakers the English is heard by the microphone and interpreted again: headphones.
- The CPU only: sherpa-onnx has no GPU build for Windows, and the three models are small enough.
- 64-bit Windows on x86 only: the library is fetched as built for it.
- The models' files must be in a folder Windows can name in ASCII: for a user folder that is not, the
  short (8.3) name is tried.
- Only Portuguese was tried. The other languages rest on the models' own lists.
Checks: unit tests for the tokenizer (the pieces of a text and back), the cutting into sentences, the
structures' sizes, the pieces' list (source, checksum, one file each, the total the window announces),
the unpacking (`tests/interp/bundle.tar.bz2`: the wanted files under their new names, a missing one
named, nothing left by a cancelled one), the own voice (the first seconds, kept and forgotten), the
exchange before the models are ready, and the window (the switch reaches the session only with its
pieces there, never in a self-check, and is saved). `tests/interp.rs` runs the whole chain on real
pieces and a recording when both are given (`VOICE_ISOLATOR_INTERPRETER`, `…_WAV`), and is skipped, saying
so, otherwise: no test downloads 681 MB.

## ADR-026: The interpreter speaks Japanese too, the commas come back, and version 1.5.0
Status: accepted (2026-12-05)
Context: with the interpreter of ADR-025 installed, the user asked for Japanese. Asked what that meant,
they chose Japanese as a language to speak (Portuguese in, Japanese out), the FuguMT translator, and
allowed the two downloads it takes (264 MB).
Decision:
- **Through English.** There is no small Portuguese-to-Japanese model of good quality; there is a good
  English-to-Japanese one. The English the interpreter already writes is given to a second translator,
  FuguMT en-ja (a Marian model like the first, run by the same code: `Translator::load` on another
  folder). The other candidate, M2M100 418M, translates directly but is four times the download (640 MB),
  slower on the CPU and needs another tokenizer.
- **A preset voice.** Pocket TTS, which takes the person's voice, speaks English only. Japanese is spoken
  by Supertonic 3 (31 languages, ten voices of its own), through the same sherpa-onnx library
  (`Voice::supertonic`; the language goes in the generation's `extra`, `{"lang": "ja"}`). The window
  offers the ten voices as "Feminina 1 to 5" and "Masculina 1 to 5": the package numbers them 0 to 9
  without saying which is which, and their pitch on one sentence (`interp_probe ... ja voices`) is 199 to
  269 Hz for the first five and 93 to 156 Hz for the last five. The default is the seventh, the one of the
  library's example.
- **A language is a setting of the interpreter** (`interp::Language`, on the board the window and the
  session share), not another interpreter: the session makes the interpreter again when the language
  changes, with that language's models. The voice's number is read at each sentence.
- **Pieces by language** (`pieces::Need`). The library, the sentence detector, the recognizer and the
  first translator are for every language; Pocket TTS is English's, FuguMT and Supertonic are Japanese's.
  The window asks for, and fetches, what the chosen language lacks: 681 MB for English, 851 MB for
  Japanese alone, 264 MB for Japanese when English is there.
- **Where the Japanese translator comes from.** The author (staka) publishes it for PyTorch. The ONNX
  files are another user's conversion (Kadonox/fugumt-en-ja-onnx), fixed at a commit and a SHA-256 like
  every piece. An ONNX file is a graph of the runtime's own operations, not a program; what the files
  were checked for is being the model they say: the vocabulary has the author's size, the configuration
  names the author's model, and the translations below are right.
- **The commas (a defect of 1.4.0).** Reading FuguMT's tokenizer showed `unk_id: 2` beside a list where
  the piece number 2 is the word mark, and number 1 is `<unk>`. The first translator's file is the same,
  with a comma at number 2: the converters write SentencePiece's own number there. Taken as written, the
  comma was the "unknown" piece: a comma heard was scored as an unknown character, and a comma the
  translator wrote was left out of what it said ("Good morning guys."). The unknown piece is now the one
  named `<unk>`, and the number only when no piece has that name.
Measured (the recording and machine of ADR-025): Japanese per sentence, hearing 0.2 to 0.45 s, the two
translations 0.2 to 0.4 s, speaking 0.7 to 2.0 s (the longest sentence is 7.5 s of Japanese speech): two
to three seconds after the person stops, a second more than English. The five sentences came out as
おはようございます。 / 今日は、新しい翻訳システムの仕組みをご紹介します。 / 最寄りの駅はどこですか。 /
私は10年間プログラミングに取り組んでいて、私は自分のやりたいことをしています。 /
明日雨が降るから傘を持っていった方がいいよ。: right, but for the fourth, where "I like what I do" became
"I do what I want to do". English after the fix: "Good morning, guys." and "Tomorrow's gonna rain, so you
better take an umbrella.", each sentence heard back by the recognizer as it was written. The program's
own fetch of the Japanese pieces took 16 s and left the same files as a download by hand.
Limits, as they are:
- The Japanese speech was not listened to by a recognizer (the one here hears European languages): that
  it says the text rests on Supertonic and on its length, not on a check.
- Two translations in a row add their errors, and the first one's English is colloquial ("gonna"). A
  greedy decoding is used for both; FuguMT's own setting is a beam of 12.
- Speaking Japanese is the slowest stage: Supertonic takes about a third of the audio's length.
- Japanese is a language to speak, not to hear: someone speaking Japanese into the microphone is not
  understood (another recognizer and translator, another download).
Checks: a unit test for a tokenizer file whose `unk_id` points at a comma (the comma is cut and read
back, an unknown character is `<unk>`); the pieces each language needs, and what is missing with
English's all there; the language and the voice saved, read back and told to the session, and what is to
fetch asked again when the language changes; the board keeping both; the names of the voices.
`tests/interp.rs` has a second test, for Japanese (sentences with kana, speech of a believable length),
skipped like the first without the pieces. The poses for the pictures include `interpreter-ja`, whose
Japanese is drawn with the fonts of ADR-024.
