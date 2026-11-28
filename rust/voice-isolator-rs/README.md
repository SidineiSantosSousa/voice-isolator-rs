# voice-isolator-rs

Rust port of the Inworld Voice Isolator (`src/inworld/voice_isolation/`): 48 kHz voice isolation, offline or
streaming, on the CPU or an AMD GPU through ROCm/HIP. It loads the same released weights
(`inworld/voice-isolator` on Hugging Face) and matches the repository's golden fixtures within 4e-7.

## Build

```sh
# deep checkouts on Windows: keep build paths under MAX_PATH
export CARGO_TARGET_DIR=~/.cache/vi-rs-target
cargo build --release
```

No GPU SDK is needed to build. On Windows without Visual Studio, use the GNU toolchain
(`rustup default stable-x86_64-pc-windows-gnu`).

## Compared with the original

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../benchmark/assets/speed-dark.svg">
    <img src="../benchmark/assets/speed-light.svg" alt="Seconds to process 10.77 s of speech: the original on the CPU, the port on the CPU and the port on a Radeon RX 7900 XT, offline and streaming" width="100%">
  </picture>
</p>

The original's quality boards (Inworld VIBE) cannot be recomputed outside Inworld: its evaluation set is not
distributed. What was measured instead, with the original Python package installed beside the port on one
machine (Ryzen 7 7800X3D, Radeon RX 7900 XT), is in [`../benchmark/README.md`](../benchmark/README.md):

- **Same output.** On every clip, offline and streaming, CPU and GPU, the port's render differs from the
  original package's by at most 2.1e-7 per sample, 132 to 135 dB under the signal. The original's VIBE scores
  (0.768 and 0.718) therefore describe this port's output too; Inworld measured them on the Python package.
- **Speed, 10.77 s of speech, warm:**

| | Offline | Streaming | Peak memory, offline |
| --- | --- | --- | --- |
| original, PyTorch on the CPU | 43.9 s | 34.9 s | 7.1 GB |
| port, CPU | 19.4 s | 28.3 s | 1.6 GB |
| port, RX 7900 XT | 0.92 s | 1.73 s | 0.4 GB |

On the CPU the port is about 2.3 times as fast offline and 1.2 times as fast streaming; neither runs in real
time there. On the GPU the port runs both faster than real time. The original was not run on a GPU.

## Installer

`../installer/build-msi.ps1` builds `VoiceIsolator-<version>-x64.msi` from a release build: the two programs, the
models, the ROCm libraries the GPU backend loads and the licences, with nothing to download afterwards. It installs
for the current user (`%LOCALAPPDATA%\Programs\Voice Isolator`, a Start menu shortcut, the folder on PATH). The AMD
graphics driver and VB-CABLE are not in it. A built package is attached to the repository's
[releases](https://github.com/SidineiSantosSousa/voice-isolator-rs/releases), with the steps to install it: download the
`.msi`, double-click it, open Voice Isolator from the Start menu. See ADR-018 in [`../DECISIONS.md`](../DECISIONS.md).

```powershell
powershell -ExecutionPolicy Bypass -File ..\installer\build-msi.ps1
```

## ROCm / HIP

Install the AMD HIP SDK (Windows) or ROCm (Linux). At run time the binary loads `amdhip64`, `hiprtc` and
`hipblas` from `HIP_PATH`, `C:\Program Files\AMD\ROCm\<version>\bin` or `/opt/rocm*/lib`, compiles its
kernels for the GPU in use, and falls back to the CPU when they are missing. Verified on an AMD Radeon RX 7900 XT
with the HIP SDK 7.2 on Windows: an 11 s clip takes 1.2 s offline, and the realtime model needs 16% to 45% of
real time depending on how small the pieces are (see `../MAP.md`).

```sh
voice-isolate --list-devices          # cpu, rocm:0 (AMD Radeon RX 7900 XT), rocm:1, and the audio devices
VOICE_ISOLATOR_HIP_ARCH=gfx1100 ...   # only if hiprtc cannot infer the target
VOICE_ISOLATOR_LEVERS=-kernel_cache ...   # compile the kernels again instead of using the kept copy
VOICE_ISOLATOR_TIMING=1 ...   # print where the start-up time goes
```

## Use

```sh
voice-isolate sample_14.wav sample_14_clean.wav                 # voice + sample_14_clean_background.wav
voice-isolate in.wav out.wav --mode streaming --lookahead 2     # the realtime model
voice-isolate in_dir/ out_dir/ --device rocm --num-shards 2 --shard 0
```

### Live microphone

`--live-engine` ("Modelo" in the window) chooses the model of a live session:

| Engine | What it is | Runs on | Load in a live session |
| --- | --- | --- | --- |
| `voice-isolator` (default) | this project's model: 48 kHz, isolates the voice from noise, music and other voices | a fast GPU | 23 to 26 % of an RX 7900 XT |
| `dtln` | DTLN, a light noise suppressor: 16 kHz (the voice up to 8 kHz) | any processor, an integrated GPU included | 8 % of the Radeon of a Ryzen 7 7800X3D, 2 % of one CPU thread |
| `deepfilternet` | DeepFilterNet3, a light noise suppressor: 48 kHz | the CPU, one thread; a GPU when `--device` names one, an integrated GPU included | 4 % of one CPU thread; 10 to 13 % of real time on the Radeon of a Ryzen 7 7800X3D |

The two light engines are other projects' models, downloaded from them on first use
([`../THIRD_PARTY.md`](../THIRD_PARTY.md)). `voice-isolate --live --live-engine dtln --device rocm:1 --as-microphone`
is a noise-suppressed microphone on the integrated GPU. DeepFilterNet3 runs there too
(`--live-engine deepfilternet --device rocm:1`), with the same audio as on the CPU, but it is cheaper on the
CPU, which is where `auto` puts it: on a GPU its cost is the sixty small kernels of a frame, not the
arithmetic.

Two more values of `--live-gpu-use`, for the `voice-isolator` engine, spend delay on quality instead:
`quality` adds 20 ms of look-ahead (0.3 dB on the measure below, the delay of a conversation), and
`max-quality` runs the offline model over a sliding window of 1.6 s every 0.25 s (0.8 dB more, 35 % of an
RX 7900 XT, about 0.8 s behind: for recording and streaming, not for a conversation). The measure is the
scale-invariant signal-to-distortion ratio over 12 mixes of clean speech and the demo's backgrounds
(`examples/quality_probe.rs`): 20.26 dB for the realtime model, 20.59 with `quality`, 21.41 with
`max-quality`, 21.56 for the offline model given the whole clip.

While a session runs the window shows the microphone's level and, under it, the level of what is being
removed from it ("Ruído removido"): the voice's own level would say nothing, since it is as loud with the
noise as without. The command line prints the same figure in its status line.

"Ouvir a saída" in the window also plays the output on a second device, with its own volume, to hear what
applications get. It can be turned on and off while a session runs; a device that is away is looked for
again every five seconds and the session goes on without it.

### The window as a program that stays running

`voice-isolate-gui` lives in the tray. Closing its window hides it (the session and the Windows microphone
stay as they are); the icon shows the state, a click brings the window back, and its menu turns the
session on and off, mutes, chooses the model and quits. Only "Sair" ends it. The page "Opções" has the
rest, each a line of `gui-settings.txt`:

| Group | Options |
| --- | --- |
| Inicialização | start with Windows (a value under the user's `Run` key), open in the tray only (`--minimized`), turn on when opened |
| Bandeja | what the close button does; minimize to the tray |
| Recuperação | start the session again when it falls (after 2, 5, 15, 30 s, then every minute); Windows notifications |
| Atalhos | global hotkeys for on/off, mute and bypass, off by default |
| Áudio | strength of the removal (100 % is the voice alone, as before); high priority |

When the saved microphone, the cable or the GPU is not there (a wireless headset that is off, a driver not
up yet at sign-in) the program waits for it and says so; it does not take another microphone or the CPU
instead. A second copy of the program shows the first one's window and leaves. A log,
`voice-isolate-gui.log` in the cache folder, has a line for each change of state.

`--live-gpu-use` ("Uso da GPU" in the window) trades GPU use for delay: `responsive` takes the smallest chunk
the load allows (about 34 to 41 % load on an RX 7900 XT), `balanced` 40 ms chunks (the default, 23 to 26 %),
`economy` 80 ms chunks (19 to 20 %).

```sh
voice-isolate-gui                                 # the same in a window
voice-isolate --list-devices                      # processors and audio devices
voice-isolate --live --device rocm:0 --input-device "Microfone (USB" --output-device "Fone de ouvido"
voice-isolate --live --device rocm:0 --as-microphone   # Windows: become the default microphone
```

`--live` runs the realtime model between a microphone and a playback device until Ctrl+C. Windows only lets a
driver create a microphone, so `--as-microphone` needs a virtual audio cable (for example
[VB-CABLE](https://vb-audio.com/Cable/)): the voice is played into the cable ("CABLE Input") and the cable's
recording side ("CABLE Output") becomes the default Windows microphone until the session ends, when the previous
one is restored; closing the window restores it too, and a session that was killed is undone by the next live
run. `voice-isolate-gui` offers the same choices in a window (input, output or "use as the Windows microphone",
processor, look-ahead) with level meters, the load and the delay.

The loop processes 10, 20 or 40 ms at a time, chosen from the load it measures (`--live-chunk-ms` pins it): on
an RX 7900 XT shared with a game at 92% GPU it holds about 50% of real time in 20 ms chunks, with a delay of
about 120 ms. `--live-input-file speech.wav` feeds a file, looped at the pace of real time, instead of the
microphone: a way to try the set-up without speaking. The status line (every 5 s) shows the load; above 100% the processor is too slow and input is
dropped, which is what the CPU path does.

The options are those of the Python `voice-isolate` (`--model`, `--mode`, `--lookahead`, `--block-frames`,
`--window-frames`, `--crossfade-frames`, `--output-sr`, `--device`, `--offline-passes`, `--chunk-seconds`,
`--overlap-seconds`, `--shard`, `--num-shards`, `--float32`, `--background`, `--no-background`). `--device`
takes `cpu`, `rocm`, `rocm:N` or `auto`; precision is float32 (`fp16`/`bf16` are refused).

```rust
use voice_isolator::{audio, Options, VoiceIsolator, Mode};

let vi = VoiceIsolator::load("inworld/voice-isolator", Options::default())?;
let (wav, sr) = audio::load_audio("sample_14.wav")?;
let voice = vi.isolate(&wav, sr, None, None, None)?;

let live = VoiceIsolator::load("inworld/voice-isolator",
    Options { mode: Mode::Streaming, lookahead_frames: 2, ..Options::default() })?;
let mut session = live.stream(None, None, None, None, None)?;
let mut out = vec![];
for piece in wav.chunks(960) {
    out.extend(session.push_mono(piece)?);   // 20 ms at a time
}
out.extend(session.flush_mono()?);
```

## Tests

```sh
cargo test --release                                   # unit, backend parity, batch and golden tests on the CPU
VOICE_ISOLATOR_TEST_DEVICE=rocm cargo test --release --test golden --test batch   # goldens and batches on the GPU
cargo run --release --example bench_stream -- ../../demo/examples/sample_14.wav rocm 480   # load at 10 ms pushes
cargo run --release --example record_level -- "cable output" 10   # what reaches the cable while a session runs
cargo run --release --example session_smoke -- rocm:0 8 --as-microphone   # the layer under the window
cargo run --release --example compare_wavs -- render.wav cable.wav   # is the recording the model's render?
VOICE_ISOLATOR_GUI_SELFCHECK=gui.png voice-isolate-gui   # the window: runs a session, saves a picture, closes
```

- `tests/golden.rs`: the four fixtures of the repository against the independent reference (tolerance 1e-4).
- `tests/backend_parity.rs`: every backend operation on random data, the GPU against the CPU and the CPU against
  a plain reference; the GPU half is skipped when HIP does not load.
- `tests/batch.rs`: several clips at once, offline and streaming across window boundaries, against each alone.

The golden and batch tests need the released checkpoints in the repository's `models/` folder
(`denoiser.safetensors`, `denoiser_realtime.safetensors`); a missing one is reported as `SKIP`.

## Layout

| File | Python counterpart |
| --- | --- |
| `src/config.rs` | `model.VoiceIsolatorConfig`, `band_edges`, `window_samples` |
| `src/model.rs` | `model.VoiceIsolatorNetwork` and its blocks |
| `src/bands.rs` | `streaming._PackedBands`: the per-band encoders and heads as batched operations |
| `src/live.rs`, `src/winmic.rs` | new: the live microphone mode and the Windows default-microphone switch |
| `src/session.rs`, `src/gui.rs` | new: a live session on its own thread, and the window (`voice-isolate-gui`) |
| `src/streaming.rs` | `streaming.Stream` |
| `src/isolator.rs` | `isolator.VoiceIsolator` |
| `src/weights.rs` | `isolator.read_checkpoint` (safetensors) |
| `src/dsp.rs` | `torch.stft` / `torch.istft`, `correction` |
| `src/resample.rs` | `audio.resample` (torchaudio kaiser_best) |
| `src/audio.rs` | `audio.load_audio`, `save_audio`, `fit_length` |
| `src/registry.rs` | `registry` |
| `src/main.rs` | `cli` |
| `src/backend/` | PyTorch kernels: `cpu.rs` (rayon), `hip.rs` + `kernels.hip` (ROCm) |

Port decisions and status: [`../DECISIONS.md`](../DECISIONS.md), [`../MAP.md`](../MAP.md).
