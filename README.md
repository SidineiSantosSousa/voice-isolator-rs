<h1 align="center">Voice Isolator, the Rust port</h1>

<p align="center">
  Your voice without the noise, as the Windows microphone: a tray program, a command line and a Rust library<br>
  around Inworld's open 48 kHz voice isolation model, on the CPU or an AMD GPU.
</p>

<p align="center">
  <a href="https://github.com/SidineiSantosSousa/voice-isolator-rs/releases/latest"><img src="https://img.shields.io/github/v/release/SidineiSantosSousa/voice-isolator-rs?label=download&color=2ea44f" alt="Download the latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="#em-português"><img src="https://img.shields.io/badge/leia-em%20portugu%C3%AAs-009c3b" alt="Leia em português"></a>
</p>

> **Unofficial.** This is a port of [inworld-ai/voice-isolator](https://github.com/inworld-ai/voice-isolator)
> to Rust, made outside Inworld. It is not affiliated with or endorsed by Inworld. The model, its weights and the
> Python package are Inworld's work; what is new here is under [`rust/`](rust/). See
> [What is Inworld's and what is not](#what-is-inworlds-and-what-is-not).

<p align="center">
  <img src="rust/voice-isolator-rs/docs/gui/running-en.png" alt="The window with a session running: devices, model, processor, the Stop button, and bars for the microphone, the noise removed and the load" width="440">
</p>

## What it does

- **A clean microphone, live.** Pick a microphone, a model and a processor, press **Start**, and Discord, Teams,
  OBS and the like record your voice without the keyboard and the fan. With the Voice Isolator model, which
  needs a fast AMD Radeon card to run live, the music and the people around you go too. The program stays in
  the tray, starts with Windows if you want, waits for a headset that is off and starts the session again by
  itself after a device is unplugged or the computer wakes up.
- **Recordings and videos.** Drop files on the window and get the voice of each as a WAV beside it, and what
  was removed too if you ask. It reads the common audio and video formats (MP4, MOV, MKV, WebM, M4A, MP3, Ogg,
  Opus, WAV, FLAC, AAC, AIFF), WhatsApp voice notes included; not WMA, nor the AC-3 or DTS sound of films.
- **An interpreter.** You speak Portuguese; the other side hears English in your own voice, or Japanese in a
  preset one, a sentence at a time. Everything runs on your computer.
- **The model, as fast as the hardware allows.** The same weights and the same output as the original Python
  package, with neither Python nor PyTorch. On the CPU it is about twice as fast on a recording and 1.2 times
  on a stream; on a Radeon RX 7900 XT both run faster than real time. The original was not run on a GPU here.

## Install (Windows)

**[Download the installer from the latest release](https://github.com/SidineiSantosSousa/voice-isolator-rs/releases/latest)**
(`VoiceIsolator-<version>-x64.msi`, about 590 MB), double-click it and open **Voice Isolator** from the Start
menu. The package is not code-signed, so Windows may warn about an unknown publisher: choose **More info**,
then **Run anyway**. It installs for the current user and does not ask for administrator rights. The release
page has the steps in full, the SHA-256 of the file and how to update or remove the program.

You need:

- Windows 10 or 11, 64-bit.
- **For the Voice Isolator model, live:** a fast AMD Radeon graphics card with a current AMD Software
  (Adrenalin) driver. The only card it was tried on is a Radeon RX 7900 XT, where a session takes about a
  quarter of the card; which other Radeon cards are fast enough is not known. The integrated Radeon of a
  Ryzen 7 7800X3D is too slow for this model, and so is the CPU.
- **Without such a card:** choose the **DTLN** or **DeepFilterNet3** model. Both are light noise suppressors
  that run on any processor, an integrated Radeon included. NVIDIA and Intel GPUs are not used; the CPU is.
- **To be the Windows microphone:** [VB-CABLE](https://vb-audio.com/Cable/), a free virtual audio cable, from
  its own site. Without it the program still plays the clean voice on any output device.

First use: pick the **model** and the **processor**, tick **Use as the Windows microphone** and press **Start**.
**CABLE Output** is then the default Windows microphone; in an application that does not follow the default,
choose **CABLE Output** as its microphone. **Stop** makes your own microphone the default again. Closing the
window only hides it; **Quit** (Sair), in the tray icon's menu, ends the program.

Your voice is processed on your computer and the program sends it nowhere. Installed from the package, it
downloads nothing by itself: the interpreter's pieces (its models and the library that runs them) are fetched
only when you press **Download** or run `voice-isolate --fetch-interpreter`, and the command line fetches a
model only when `--model` names one on Hugging Face (`hf://...`).

To remove it: Windows Settings, Apps, **Voice Isolator**, Uninstall. Your settings and the log, and the
interpreter's models and kept voice if you used it, stay in `%LOCALAPPDATA%\voice-isolator-rs`; delete that
folder too to leave nothing.

## The three models

| Model | What it is | Runs on | Load of a live session |
| --- | --- | --- | --- |
| **Voice Isolator** | Inworld's model: 48 kHz, isolates the voice from noise, music and other voices | a fast AMD GPU | 23 to 26 % of an RX 7900 XT |
| **DTLN** | a light noise suppressor, 16 kHz (the voice up to 8 kHz) | any processor, an integrated AMD GPU included | 2 % of one CPU thread |
| **DeepFilterNet3** | a light noise suppressor, 48 kHz | the CPU, one thread (a GPU too) | 4 % of one CPU thread |

The two light ones take noise away but leave music and other voices. They are other projects' models, shipped
by the installer under their own licences ([`rust/THIRD_PARTY.md`](rust/THIRD_PARTY.md)).

## The window

<p align="center">
  <img src="rust/voice-isolator-rs/docs/gui/files-en.png" alt="The Files page: a place to drop files, the model, the processor, how hard to work it, where to save, and a queue with one file done, one at 62 %, two waiting" width="49%">
  <img src="rust/voice-isolator-rs/docs/gui/interpreter-en.png" alt="The main page with the interpreter on, speaking English: the sentence heard in Portuguese and the one said in English" width="49%">
</p>

The labels are in English or Portuguese, after the system's language, with a switch in the corner. The device
names in the pictures are made up.

- **Main page:** the live session. Besides the choices above: **Listen to the output** on your headset,
  **Mute**, **Bypass** (the microphone unprocessed, to compare), how much delay to trade for GPU use or for
  quality, and meters for the microphone, the noise being removed and the load.
- **Files page:** a queue of recordings and videos, isolated with the Voice Isolator's model for recordings
  (the default, and the only one that separates a voice from music) or a light one. A minute of audio takes a
  few seconds on an RX 7900 XT and about two minutes on the CPU. Nothing is overwritten. A live session goes
  on meanwhile.
- **Interpreter**, a switch on the main page: the session sends what you said, translated and spoken, instead
  of your voice. English starts one to two seconds after you stop, Japanese two to three. Its models are
  other projects', run on the CPU and are not in the installer: the first time the switch is turned on the
  window says what it needs, and its **Download** button fetches it (681 MB for English, 264 MB more for
  Japanese).
- **Options page:** start with Windows, turn on when opened, what closing the window does, recovery,
  notifications, global hotkeys, the strength of the removal, a log.
- **In the tray:** an icon that shows the state, with a menu to turn the session on and off, mute, choose the
  model and quit.

Every control, with what it does, is in the [port's own README](rust/voice-isolator-rs/README.md#the-window).

## The command line and the library

The installer puts `voice-isolate` on the PATH. It takes the options of the original's `voice-isolate`, reads
the formats the Files page reads (given a folder, only `.wav`, `.flac`, `.mp3`, `.ogg` and `.opus`, as the
original), and adds the live mode:

```sh
voice-isolate meeting.mp4 meeting_clean.wav                    # the voice, and meeting_clean_background.wav
voice-isolate in.wav out.wav --mode streaming --lookahead 2    # the realtime model over a file
voice-isolate --list-devices                                   # processors and audio devices
voice-isolate --live --device rocm:0 --as-microphone           # a clean microphone, until Ctrl+C
voice-isolate --live --live-engine dtln --device cpu --as-microphone
```

From Rust, as a library. The package is `voice-isolator-rs` and its library crate is `voice_isolator`; it is
not on crates.io, so depend on it by path, from a clone:

```toml
[dependencies]
voice-isolator-rs = { path = "<clone>/rust/voice-isolator-rs" }
```

```rust
use voice_isolator::{audio, Options, VoiceIsolator};

let vi = VoiceIsolator::load("inworld/voice-isolator", Options::default())?;
let (wav, sr) = audio::load_audio("sample_14.wav")?;
let voice = vi.isolate(&wav, sr, None, None, None)?;
```

More of both, the streaming API included: [Use](rust/voice-isolator-rs/README.md#use).

## Compared with the original

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="rust/benchmark/assets/speed-dark.svg">
    <img src="rust/benchmark/assets/speed-light.svg" alt="Seconds to process 10.77 s of speech: the original on the CPU, the port on the CPU and the port on a Radeon RX 7900 XT, offline and streaming" width="100%">
  </picture>
</p>

Measured with the original Python package installed beside the port on one machine (Ryzen 7 7800X3D, Radeon
RX 7900 XT), on 10.77 s of speech, after a first pass ([method and tables](rust/benchmark/README.md)).
*Offline* is the model made for recordings; *streaming* is the realtime model, made for live audio, given the
same file:

| | Offline | Streaming | Peak memory, offline |
| --- | --- | --- | --- |
| original, PyTorch on the CPU | 43.9 s | 34.9 s | 7.1 GB |
| port, CPU | 19.4 s | 28.3 s | 1.6 GB |
| port, RX 7900 XT | 0.92 s | 1.73 s | 0.4 GB |

Peak memory is the peak working set of the process; for the GPU row it does not count the card's own memory.

- **Same output.** On both clips compared (3 s and 10.77 s of speech), offline and streaming, CPU and GPU, the
  port's render differs from the original's by at most 2.1e-7 per sample, 132 to 135 dB under the signal. It
  loads the released weights ([`inworld/voice-isolator`](https://huggingface.co/inworld/voice-isolator) on
  Hugging Face) and matches the repository's golden fixtures.
- **Quality.** The original's quality boards (Inworld VIBE) cannot be recomputed outside Inworld: its
  evaluation set is not distributed. Since the output is the same, Inworld's scores describe this port's
  output too; they were measured on the Python package.
- **Not measured:** the original on a GPU. It was not run on one here.

## What was tried, and what was not

This is one person's project, tried on one machine: Windows 11, a Ryzen 7 7800X3D with its integrated Radeon,
and a Radeon RX 7900 XT.

- **Windows only, in practice.** The window, the tray, the installer and the microphone switch are for
  Windows. The model and the command line have code paths for Linux with ROCm, and were never compiled there.
- **AMD GPUs only.** The GPU backend is ROCm/HIP, AMD's libraries for computing on its graphics cards. There
  is no CUDA, Metal or Vulkan backend: on other hardware the port runs on the CPU, where the Voice Isolator
  model is slower than real time.
- **The installer was tried only where it was built**, on a machine that also has the AMD HIP SDK. That the
  libraries it carries are enough with the graphics driver alone is shown by where the program loaded them
  from, not by an install on a clean machine.
- **Live sessions in the tests were short.** With a real headset microphone into VB-CABLE they ran for 20 s
  at most; the others were fed a recording in place of the microphone (27.5 s long for the interpreter).
  Sessions of hours, and how the live output sounds in a call, were not part of them.
- **What needs a person was not checked:** a click on the tray menu, a hotkey pressed, signing out and in,
  sleep, a headset switched off and on during a session. Scripts drove the nearest thing to each, with no
  session running: the message the tray sends for a click on its icon, a second copy, a saved microphone that
  is absent, a hotkey taken and released, and Windows' requests to close and to end the session. The recovery
  after a fall rests on unit tests. The checklist for a person is in ADR-023 of
  [`rust/DECISIONS.md`](rust/DECISIONS.md).
- **The interpreter** was tried with one synthetic recording in Portuguese. Its English was understood when a
  recognizer listened to it; its Japanese was read as text, and the Japanese speech was not checked. It
  translates a sentence at a time, with pauses, and makes mistakes a translator makes.
- **No roadmap is promised.** The plans in [Inworld's README](README.inworld.md#plans) are Inworld's, for the
  model; none of them is a promise of this port, which runs the version 1 models Inworld has released.

Each decision, with what was measured and what was left unchecked, is recorded in
[`rust/DECISIONS.md`](rust/DECISIONS.md) (ADR-001 to ADR-026); the state of each part, and what is still
open, is in [`rust/MAP.md`](rust/MAP.md).

## Build from source

```sh
cd rust/voice-isolator-rs
cargo build --release      # voice-isolate and voice-isolate-gui
cargo test --release       # the golden tests are skipped unless the released checkpoints are in the repository's models/
```

No GPU SDK is needed to build: the GPU libraries are loaded at run time, and the port falls back to the CPU
when they are missing. On Windows without Visual Studio, use the GNU toolchain
(`rustup default stable-x86_64-pc-windows-gnu`) with a MinGW-w64 `gcc` on the PATH (WinLibs, for example):
some dependencies compile C. Outside the installer, the GPU backend needs the AMD HIP SDK (Windows) or ROCm
(Linux). The installer is built by [`rust/installer/build-msi.ps1`](rust/installer/build-msi.ps1).
Details: [Build](rust/voice-isolator-rs/README.md#build), [ROCm / HIP](rust/voice-isolator-rs/README.md#rocm--hip),
[Tests](rust/voice-isolator-rs/README.md#tests).

## What is Inworld's and what is not

This repository is a copy of [inworld-ai/voice-isolator](https://github.com/inworld-ai/voice-isolator) at
commit `c73b3fa`, with the port added.

| Path | What it is |
| --- | --- |
| [`rust/voice-isolator-rs/`](rust/voice-isolator-rs/) | the port: the library, `voice-isolate`, `voice-isolate-gui`, their tests |
| [`rust/installer/`](rust/installer/) | the script that builds the Windows installer, its upgrade and removal tests, the licences it ships, and its read-me in Portuguese |
| [`rust/benchmark/`](rust/benchmark/) | the port measured beside the original |
| [`rust/optimisation/`](rust/optimisation/), [`rust/research/`](rust/research/) | the port's working notes: the optimisation log with its measurements, the analysis the port's plan came from, and a study of AMD Noise Suppression |
| [`rust/DECISIONS.md`](rust/DECISIONS.md), [`rust/MAP.md`](rust/MAP.md), [`rust/THIRD_PARTY.md`](rust/THIRD_PARTY.md) | why each thing is as it is, the state of each part, and other projects' models and code |
| everything outside `rust/` | Inworld's: the Python package (`src/`), its tests, demo, benchmark, model card and guides, unchanged but for the four things below |

Outside `rust/`, four things differ from Inworld's repository: this README replaces theirs, which is kept
unchanged as [`README.inworld.md`](README.inworld.md); five links that pointed to their README point to that
file (in `AGENTS.md`, `CONTRIBUTING.md` and `examples/README.md`); the Python package's build and its check
read that file too (`pyproject.toml` and `.github/workflows/ci.yml`), so a package built from this copy
still carries Inworld's description; and `.gitignore` ignores five more paths, all under `rust/`.

For the model itself, read Inworld's pages: [their README](README.inworld.md) (the Python package, the VIBE
benchmark, the architecture, their plans) and the [model card](MODEL_CARD.md).

## License

The port is Apache-2.0, like the original ([LICENSE](LICENSE)); Inworld's third-party notices are in
[NOTICE](NOTICE). The model's weights are Inworld's, Apache-2.0, downloaded from Hugging Face or shipped by
the installer. The light engines, the interpreter's models and the libraries the installer ships are other
projects', each under its own licence: [`rust/THIRD_PARTY.md`](rust/THIRD_PARTY.md).

## Em português

Port não oficial, em Rust, do [Voice Isolator da Inworld](https://github.com/inworld-ai/voice-isolator): um
programa de bandeja para Windows que tira o ruído da sua voz e a entrega como o microfone do Windows. Não tem
vínculo com a Inworld; o modelo e os pesos são dela.

<p align="center">
  <img src="rust/voice-isolator-rs/docs/gui/running-pt.png" alt="A janela com uma sessão ligada" width="440">
</p>

**O que faz**

- **Microfone limpo, ao vivo.** Escolha o microfone, o modelo e o processador, clique em **Iniciar**, e o
  Discord, o Teams, o OBS e similares gravam a sua voz sem o teclado e o ventilador. Com o modelo Voice
  Isolator, que ao vivo precisa de uma placa AMD Radeon rápida, saem também a música e as pessoas em volta. O
  programa fica na bandeja, pode iniciar com o Windows, espera um fone que ainda está desligado e religa a
  sessão sozinho depois que um dispositivo é desconectado ou o computador volta da suspensão.
- **Gravações e vídeos.** Arraste arquivos para a janela e receba a voz de cada um num WAV ao lado, e o que
  foi removido também, se quiser. Lê os formatos comuns de áudio e vídeo (MP4, MOV, MKV, WebM, M4A, MP3, Ogg,
  Opus, WAV, FLAC, AAC, AIFF), inclusive áudios do WhatsApp; não lê WMA nem o som AC-3 ou DTS de filmes.
- **Intérprete.** Você fala português; do outro lado ouvem inglês com a sua própria voz, ou japonês com uma
  voz pronta, uma frase de cada vez. Tudo roda no seu computador.

**Como instalar**

1. Baixe o `VoiceIsolator-<versão>-x64.msi` (cerca de 590 MB) na
   [última release](https://github.com/SidineiSantosSousa/voice-isolator-rs/releases/latest).
2. Dê dois cliques no arquivo. O pacote não tem assinatura digital, então o Windows pode avisar que o editor é
   desconhecido: clique em **Mais informações** e depois em **Executar assim mesmo**. Ele não pede permissão
   de administrador.
3. Abra **Voice Isolator** no menu Iniciar.

**Você precisa de**

- Windows 10 ou 11 de 64 bits.
- Para o modelo Voice Isolator ao vivo: uma placa AMD Radeon rápida com o driver AMD Software (Adrenalin)
  atual. A única placa em que foi testado é uma RX 7900 XT; não se sabe quais outras Radeon são rápidas o
  bastante. A Radeon integrada de um Ryzen 7 7800X3D é lenta demais para esse modelo, e a CPU também.
- Sem essa placa: escolha o modelo **DTLN** ou **DeepFilterNet3**, supressores de ruído leves que rodam em
  qualquer processador, inclusive numa Radeon integrada. Eles tiram o ruído, mas deixam música e outras vozes.
  GPUs NVIDIA e Intel não são usadas; a CPU é.
- Para ser o microfone do Windows: o [VB-CABLE](https://vb-audio.com/Cable/), um cabo de áudio virtual
  gratuito, baixado do site dele. Sem ele o programa ainda toca a voz limpa em qualquer dispositivo de saída.

**Primeiro uso:** escolha o **modelo** e o **processador**, marque **Usar como microfone do Windows** e clique em
**Iniciar**. O **CABLE Output** passa a ser o microfone padrão do Windows; num aplicativo que não segue o
padrão, escolha **CABLE Output** como microfone. **Parar** faz o seu microfone voltar a ser o padrão. Fechar a
janela só a esconde; **Sair**, no menu do ícone da bandeja, encerra o programa.

A sua voz é processada no seu computador e o programa não a envia a lugar nenhum. Instalado pelo pacote, ele
não baixa nada por conta própria: as peças do intérprete (os modelos e a biblioteca que os executa) só são
baixadas quando você clica em **Baixar** ou roda `voice-isolate --fetch-interpreter`, e a linha de comando só
baixa um modelo quando `--model` indica um no Hugging Face (`hf://...`).

Para remover: Configurações do Windows, Aplicativos, **Voice Isolator**, Desinstalar. As suas configurações e o
log, e os modelos do intérprete e a voz guardada, se você o usou, ficam em `%LOCALAPPDATA%\voice-isolator-rs`;
apague essa pasta também se não quiser deixar nada.

A página da release traz os passos completos em português, e o instalador inclui um leia-me
([`rust/installer/LEIA-ME.txt`](rust/installer/LEIA-ME.txt)). O restante da documentação está em inglês: cada
controle da janela em [`rust/voice-isolator-rs/README.md`](rust/voice-isolator-rs/README.md#the-window).

**Limites:** é o projeto de uma pessoa, testado numa máquina só (Windows 11, Ryzen 7 7800X3D, Radeon RX 7900 XT).
Só há backend de GPU para AMD. O instalador só foi testado na máquina em que foi gerado, que também tem o AMD
HIP SDK. As sessões ao vivo dos testes foram curtas, de 20 s no máximo com microfone: sessões de horas, e como
a saída soa numa chamada, não foram testadas. O que depende de uma pessoa (o menu da bandeja, os atalhos, a suspensão, um fone desligado no meio de
uma sessão) não foi conferido. O intérprete foi testado com uma gravação sintética em português, e a fala em
japonês não foi conferida. Os planos listados no [README da Inworld](README.inworld.md#plans) são dela, para o
modelo; este port não promete um roteiro próprio.
