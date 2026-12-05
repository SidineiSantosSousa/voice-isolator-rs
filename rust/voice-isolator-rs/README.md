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
(`rustup default stable-x86_64-pc-windows-gnu`) with a MinGW-w64 `gcc` on the PATH (WinLibs, for example): some
dependencies compile C.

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
models, the ROCm libraries the GPU backend loads and the licences, with nothing to download afterwards (but the
[interpreter](#the-interpreter)'s pieces, fetched when it is first asked for). It installs
for the current user (`%LOCALAPPDATA%\Programs\Voice Isolator`, a Start menu shortcut, the folder on PATH). The AMD
graphics driver and VB-CABLE are not in it. A built package is attached to the repository's
[releases](https://github.com/SidineiSantosSousa/voice-isolator-rs/releases), with the steps to install it: download the
`.msi`, double-click it, open Voice Isolator from the Start menu. See ADR-018 in [`../DECISIONS.md`](../DECISIONS.md).

```powershell
powershell -ExecutionPolicy Bypass -File ..\installer\build-msi.ps1
```

## The window

`voice-isolate-gui` is the live mode as a program that stays in the tray: pick a microphone, a model and a
processor, press Start, and applications record your voice without the noise. Labels are in Portuguese or
English, after the system's language, with a switch in the corner.

<p align="center">
  <img src="docs/gui/running-en.png" alt="The main page with a session running: devices, model, processor, the Stop button, and bars for the microphone, the noise removed and the load" width="49%">
  <img src="docs/gui/options-en.png" alt="The options page: startup, tray, recovery, hotkeys and audio" width="49%">
</p>

<details>
<summary>Em português</summary>
<p align="center">
  <img src="docs/gui/running-pt.png" alt="A página principal com uma sessão ligada" width="49%">
  <img src="docs/gui/options-pt.png" alt="A página de opções" width="49%">
</p>
</details>

The device names in these pictures are made up; everything else is the program as it draws itself
(see [Pictures](#pictures)).

### Main page

| In the window | What it does |
| --- | --- |
| **Input device** | The microphone to clean. "Use default" follows the Windows default. |
| **Output device** | Where the clean voice is played, when it is not the Windows microphone. |
| **Use as the Windows microphone** | Plays the voice into a virtual audio cable ([VB-CABLE](https://vb-audio.com/Cable/)) and makes the cable's recording side the default Windows microphone, so Discord, Teams, OBS and the like record the clean voice. Your own microphone is the default again when the session ends. |
| **Listen to the output** | Also plays the voice on a second device (your headset), with its own volume, to hear what applications get. It can be turned on and off with a session running. Use headphones: speakers feed the microphone back. |
| **Model** | *Voice Isolator*: this project's model, 48 kHz, isolates the voice from noise, music and other voices; needs a fast GPU. *DTLN*: light noise suppression, 16 kHz, any processor. *DeepFilterNet3*: light noise suppression, 48 kHz, best on the CPU. |
| **Processor** | The CPU, or one of the AMD GPUs found (`GPU 0`, `GPU 1`, ...). |
| **Look-ahead** | 0, 20 or 40 ms of future audio for the Voice Isolator: more delay for a little more quality. |
| **GPU use** | *Least delay* (chunks from 10 ms), *Balanced* (40 ms, the default), *Economy* (80 ms): less use of the processor for more delay. *Quality* (20 ms of look-ahead) and *Max quality* (the offline model over a sliding window, about 0.8 s behind) are the Voice Isolator's alone. |
| **Start / Stop / Cancel** | Starts the session with these choices, ends it, or gives up on a start or a wait. The choices cannot be changed while a session is on. |
| **Mute** | Sends silence. The session goes on and stays the Windows microphone. |
| **Bypass (no filter)** | Sends the microphone unprocessed, with the same delay: to compare with and without the filter. |
| **Interpreter**, and its language | Sends what you say translated and spoken, a sentence at a time: in English with your own voice, or in Japanese with a preset one. See [The interpreter](#the-interpreter). |
| **Refresh devices**, **PT / EN** | Lists the audio devices again; switches the language. |

Under the button, while a session runs:

| Shown | Meaning |
| --- | --- |
| The status line | What the session is: stopped, loading, running (and which device is now the Windows microphone), waiting for a device, fallen and about to be tried again, or the error it ended with. |
| **Microphone** | The level coming in. |
| **Noise removed** | The level of what is being taken out of the microphone, in dB. It rises with the noise, stays up while you speak over it, and is empty on a clean or muted microphone. |
| **Load** | Processing time over audio time. Above 100 % the processor cannot keep up: the window says so and, for the Voice Isolator, offers to switch to the light model. |
| The last line | The processor in use, the delay from microphone to output, and the size of the chunks. |

<p align="center">
  <img src="docs/gui/waiting-en.png" alt="The main page waiting for a microphone that is not there: its name marked unavailable, and 'Waiting for Microphone (Wireless Headset)…' under the Cancel button" width="49%">
</p>

When the microphone, the cable, the output or the GPU that was chosen is not there (a wireless headset that
is off, a driver not up yet at sign-in), the program waits for it, says what it is waiting for and looks
again every three seconds. It does not take another microphone, or the CPU, in its place.

### The interpreter

<p align="center">
  <img src="docs/gui/interpreter-en.png" alt="The main page with the interpreter on, speaking English: under the Mute, Bypass and Interpreter buttons, the sentence heard in Portuguese and the one said in English" width="49%">
  <img src="docs/gui/interpreter-ja-en.png" alt="The same with Japanese chosen: the sentence said in Japanese, and the preset voice that speaks it" width="49%">
</p>

<details>
<summary>Em português</summary>
<p align="center">
  <img src="docs/gui/interpreter-pt.png" alt="A página principal com o intérprete ligado, falando inglês" width="49%">
  <img src="docs/gui/interpreter-ja-pt.png" alt="O mesmo com japonês escolhido" width="49%">
</p>
</details>

With **Interpreter** on, a running session no longer sends your voice: it sends what you said, translated and
spoken in the language chosen beside the switch. You speak Portuguese into the microphone; Discord, Teams or
OBS record English, or Japanese.

| Speaks | With | Starts after you stop | To download |
| --- | --- | --- | --- |
| **English** | your own voice | one to two seconds | 681 MB |
| **Japanese** | one of ten preset voices (five of women, five of men) | two to three seconds | 851 MB, or 264 MB when English is there |

- **A sentence at a time.** A sentence is taken when you pause (0.45 s of silence, or 12 s of speech without
  one), heard, translated and spoken. On four CPU threads hearing takes about 0.3 s, translating 0.15 s (0.4 s
  into Japanese, which goes through English) and speaking 0.5 to 1 s (1 to 2 s in Japanese). This is the pace
  of an interpreter, not of a conversation without pauses. If you go on speaking while a sentence is being
  said, the next ones wait their turn; past 20 s of speech waiting, a sentence is skipped and the window says
  so.
- **Your voice, in English.** The voice is made from the first 8 s you speak with the interpreter on, kept in
  `own-voice.wav` in the interpreter's folder and used again in later sessions. **Forget my voice** deletes
  it. Nothing of it leaves the computer: every model runs here.
- **A preset voice, in Japanese.** The model that takes your voice speaks English only, so Japanese is spoken
  by Supertonic 3 with the voice chosen under the switch (**Voice**); a change applies to the next sentence.
- **What it hears.** The session's output: your voice after the chosen model took the noise out, or the
  microphone as it is with **Bypass** on. **Mute** silences the translation too.
- **What you can speak.** It was tried with Portuguese. The recognizer hears 25 European languages and finds
  the language itself; the first translator is the Romance-to-English one (Portuguese, Spanish, French,
  Italian, Romanian, Catalan and others), so those should work the same, and other languages do not.
- **Changing the language** with a session running loads the interpreter's models again (a few seconds, during
  which your own voice is sent).
- **Listening to it.** Use headphones: a translation played by speakers is heard by the microphone and
  interpreted again.
- **The CPU.** The models run on the CPU (up to four threads), beside the session's own model on the GPU or
  the CPU. There is no GPU build of their runtime for Windows.

Its pieces are other projects' models, each under its own licence ([`../THIRD_PARTY.md`](../THIRD_PARTY.md));
on the disk they take about one and a half times the download. They are not in the installer: the first time
the switch is turned on, or a language chosen, the window says what it needs and its **Download** button
fetches it (from the sherpa-onnx releases on GitHub and from Hugging Face, each file checked against a
SHA-256) into `%LOCALAPPDATA%\voice-isolator-rs\interpreter` (`VOICE_ISOLATOR_INTERPRETER` names another
folder). Windows on a 64-bit Intel or AMD processor only. See ADR-025 and ADR-026 in
[`../DECISIONS.md`](../DECISIONS.md).

From the command line:

```sh
voice-isolate --fetch-interpreter                               # fetch the pieces for English, and exit
voice-isolate --fetch-interpreter --interpret-to ja             # the same for Japanese
voice-isolate --live --live-interpret --device rocm:0 --as-microphone
voice-isolate --live --live-interpret --interpret-to ja --interpret-voice 2 --device rocm:0 --as-microphone
voice-isolate --live --live-interpret --live-engine dtln --device cpu --live-input-file speech-pt.wav
```

`--interpret-voice` takes 1 to 10: 1 to 5 are women's voices, 6 to 10 men's. A live session with
`--live-interpret` prints each sentence as `heard:` and `said:`.

### Files page

Drop recordings or videos anywhere on the window (it switches to this page), or press **Choose files…**,
and the program isolates the voice of each with the model chosen on the page: the Voice Isolator's offline
model (the default, the one made for recordings), or a light noise suppressor. A live session goes on
meanwhile.

<p align="center">
  <img src="docs/gui/files-en.png" alt="The Files page: a place to drop files, the model, the processor, how hard to work it, where to save, and a queue with one file done, one at 62 %, two waiting" width="49%">
</p>

<details>
<summary>Em português</summary>
<p align="center">
  <img src="docs/gui/files-pt.png" alt="A página Arquivos" width="49%">
</p>
</details>

| In the window | What it does |
| --- | --- |
| **Drag audio or video files here** / **Choose files…** | Adds files to the queue: dropped on any page, or picked in the system's dialog. A dropped folder gives the audio and video files directly in it, not those of its subfolders, and not the results of an earlier run. |
| **Model** | **Voice Isolator** (the default): the best result, and the only one that separates a voice from music; a minute of audio takes a few seconds on an RX 7900 XT, about two minutes on the CPU. **DTLN** and **DeepFilterNet3**: light noise suppressors, run over the file as a stream, an hour of audio in a few minutes on the CPU; they take noise away but leave music and other voices. DTLN works at 16 kHz, so its voice has nothing above 8 kHz; DeepFilterNet3 keeps 48 kHz. The live session's model is a choice of its own. |
| **Processor** | Where the model runs: the CPU or a GPU. |
| **GPU use** (**CPU use** on the CPU) | How hard the model works it: **Fastest** (the default), **Balanced** (about half: the file takes about twice as long) or **Economy** (about a quarter: about four times as long), for a computer that stays light while a long file is isolated. The model rests between its steps for as long as a step took, or three times as long; the result is the same, bit for bit. A change applies to the file being isolated. On the CPU the hints speak of rests, not of a share of it: the light models use one thread. |
| **Quality** | Not a choice: with the Voice Isolator model a file is always isolated at the maximum, by the offline model with the whole file in view (the live page's *Max quality*, without its delay). The row says so, and says *Light* for the two light models. More passes, other windows and averages of several renders were measured and add nothing (`examples/file_quality_probe.rs`). |
| **Save to** | Beside each file (the default), or in a folder chosen once. |
| **Also save the background** | Writes what was removed too. The voice plus the background is the input, sample for sample. |
| The queue | Each file: waiting, reading (with how far), isolating (with how far, and the length of the audio), done (with **Play** and **Show in folder**), the error it ended with, or cancelled. **Cancel** stops the file being worked on (at the end of the window of the model it is in, at most a few seconds) and takes the waiting ones off; **Clear finished** empties the list of the rest. |

The results are 32-bit float WAV files at the input's own sample rate, mono: `<file>_clean.wav`, and
`<file>_clean_background.wav` when asked for. **Nothing is overwritten**: a name in use, by a file of an
earlier run or by one that appeared meanwhile, gets a number, ` (2)`, ` (3)`, the same for both files. A
video gives a WAV of its voice; putting it back into the video takes a video editor.

What it reads: WAV, FLAC, MP3, MP2, Ogg Vorbis and Opus (WhatsApp voice notes, `.opus`), AAC and ALAC in
MP4/M4A/MOV and raw `.aac`, Matroska and WebM (Opus, Vorbis, AAC, FLAC, PCM), AIFF and AIFF-C (integer and
float), CAF (PCM and ALAC) and ADPCM WAV. The audio track of a video is found wherever it is; the channels
are averaged. Names in Japanese, Chinese or Korean show in the list with a font of Windows, and the reason a
file failed is given in the window's language. What it does not read, and says
so in the list: AAC in CAF, WMA, AC-3, E-AC-3 and DTS (the 5.1 sound of most films), AAC of more than two channels, and
a QuickTime `.mov` old enough to have no `ftyp` box. A file cut short (a recording stopped by a crash, a
partial download) gives the audio it holds, up to the cut, when it is Matroska, WebM, MP4 or MP3. HE-AAC is decoded without its high band, at half its
rate: the voice comes out band-limited to about 11 kHz, in a WAV at that half rate (22.05 kHz for a 44.1 kHz
file). A WAV file holds at most about 6 hours of float audio at 48 kHz;
longer files are refused.

### Options page

Each option is one line of `gui-settings.txt`, saved as it is changed.

| Group | Option | What it does |
| --- | --- | --- |
| Startup | **Start with Windows** | Adds the program to the user's `Run` key (no administrator rights). The box shows what Windows will do, also when the item was turned off in Settings > Apps > Startup. |
| | **When started with Windows, open in the tray only** | Starts without showing the window (`--minimized`). |
| | **Turn on automatically when opened** | Starts the session with the saved choices. |
| Tray | **When the window is closed** | *Minimize to the tray* (the default) or *Quit*. |
| | **Minimize to the tray when minimized** | Minimizing hides the window too. |
| Recovery | **Start the session again if it falls** | After a device was unplugged, the computer woke from sleep or the GPU was lost: tries again after 2, 5, 15 and 30 s, then every minute. Cancel ends the tries. |
| | **Notify of errors** | A Windows notification when the session falls, when it is back, when it stops for good and when the processor starts to lag. |
| Hotkeys | **Turn on/off**, **Mute**, **Bypass** | Key combinations that work whatever program is in front, written as `Ctrl+Alt+M`. Blank (the default) is none. One that another program holds is said beside its field. |
| Audio | **Strength of the removal** | 0 to 100 %. At 100 %, the default, the output is the voice alone; less puts part of what was removed back, which sounds more natural where there is little noise. |
| | **High priority** | Runs the process at a high priority in Windows. |
| | **Open the log folder** | `voice-isolate-gui.log` has a line, with date and time, for each change of state: what to read when something went wrong with the window hidden. |
| | **Restore defaults** | Resets this page. Devices, model and processor stay. |

### In the tray

Closing the window hides it: the session goes on and stays the Windows microphone. The icon by the clock
shows the state, and its tooltip the model, the processor and the load.

<p align="center">
  <img src="docs/gui/icons.png" alt="The tray icon in its six states" width="378">
</p>

From left to right: stopped, on, starting or waiting, error, overloaded (the processor does not keep up),
muted.

| On the icon (the menu is in the window's language) | What it does |
| --- | --- |
| Left click | Shows the window. |
| **Open** (Abrir) | The same. |
| **Turn on / Turn off** (Ligar / Desligar) | Starts or ends the session, with the window hidden or not. |
| **Mute** (Silenciar) | Sends silence, as the button of the window. |
| **Model** (Modelo) | Chooses the model; a running session is restarted with it. |
| **Quit** (Sair) | Ends the session, restores your microphone as the Windows default and closes the program. With the close button set to minimize, this is how the program is closed. |

Starting the program again while it is in the tray shows the window of the one that is running.

### From the command line

```sh
voice-isolate-gui                # the window
voice-isolate-gui --minimized    # in the tray only: what "start with Windows" runs
voice-isolate-gui --quit         # ask the running copy to leave, and wait until it has
voice-isolate-gui --unregister   # remove what the program wrote in the registry (the uninstaller runs it)
```

The settings (`gui-settings.txt`) and the log are in `%LOCALAPPDATA%\voice-isolator-rs`.

### Pictures

The pictures above are taken by the program, which opens without taking the focus, draws one state with
made-up device names and no session, saves the picture and closes:

```sh
VOICE_ISOLATOR_GUI_SELFCHECK=running.png VOICE_ISOLATOR_GUI_SELFCHECK_DEMO=running voice-isolate-gui
VOICE_ISOLATOR_GUI_ICONS=icons.png voice-isolate-gui     # the tray icon in its six states
```

`VOICE_ISOLATOR_GUI_SELFCHECK_DEMO` takes `running`, `stopped`, `waiting`, `options`, `files`,
`interpreter` or `interpreter-ja`, and
`VOICE_ISOLATOR_GUI_SELFCHECK_LANG` takes `pt` or `en`. Without `_DEMO` the same switch is the window's
end-to-end check: it runs a real session and pictures it. With `VOICE_ISOLATOR_GUI_SELFCHECK_FILES` (paths
separated by `|`) it isolates those files on the Files page instead, pictures the queue when they are done,
and prints what became of each.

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

The command line reads every format the Files page reads (`voice-isolate meeting.mp4 meeting_clean.wav`);
given a folder, it takes the extensions the Python package takes (`.wav`, `.flac`, `.mp3`, `.ogg`, `.opus`).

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

The two light engines are other projects' models: the installer ships their files, and otherwise they
are downloaded from them on first use ([`../THIRD_PARTY.md`](../THIRD_PARTY.md)). `voice-isolate --live --live-engine dtln --device rocm:1 --as-microphone`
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

The window has all of this, and more that only a window has: see [The window](#the-window).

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
run.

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

- `tests/interp.rs`: the interpreter with its real pieces: Portuguese speech goes in as a live session gives
  it; English speech comes out and is understood when the recognizer listens to it, and Japanese speech comes
  out for sentences written in Japanese. It runs when
  `VOICE_ISOLATOR_INTERPRETER` (the pieces' folder) and `VOICE_ISOLATOR_INTERPRETER_WAV` (some sentences in
  Portuguese, anyone's own recording) are set, and says it was skipped otherwise: a test never downloads the
  pieces. `cargo run --release --example interp_probe -- <pieces> in.wav out.wav` shows each stage and its time.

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
| `src/interp.rs`, `src/interp/` | new: the interpreter (sentences, recognizer, translator, voice), its pieces, and the bindings to sherpa-onnx that `tools/sherpa_bindings.py` writes from its C header |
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
