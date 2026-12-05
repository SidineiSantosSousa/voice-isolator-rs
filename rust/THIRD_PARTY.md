# Third-party models and code used by the light engines

The Voice Isolator itself is Inworld's (see the repository's licence and
model card). The Rust port can also run two noise suppressors of other
projects (`--live-engine`, "Modelo" in the window). Their weights are not
part of this repository or of its programs: each file comes from its own
project, at a fixed commit, and is checked against a SHA-256
(`src/registry.rs`, `EXTERNAL`). The Windows installer ships them, unchanged,
in a `models` folder beside the program (their licences in `licenses`); otherwise each
is downloaded the first time its engine is used and kept in the cache folder.

| What | Project | Licence | How it is used |
|---|---|---|---|
| DTLN weights (`model_1.onnx`, `model_2.onnx`) | [breizhn/DTLN](https://github.com/breizhn/DTLN), commit `1de1f15a`, Nils L. Westhausen | MIT | shipped by the installer, or downloaded on first use; the network itself is written in `src/dtln.rs` and `src/backend/kernels.hip` from the published description and graphs |
| DeepFilterNet3 model (`DeepFilterNet3_onnx.tar.gz`) | [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), tag `v0.5.6`, Hendrik Schröter | MIT or Apache-2.0 | shipped by the installer, or downloaded on first use; for a GPU the three networks are written in `src/dfn_net.rs` and `src/backend/kernels.hip` from the published graphs |
| `deep_filter` (libDF) 0.5.6 | the same repository | MIT or Apache-2.0 | a Cargo dependency, compiled into the binaries: runs DeepFilterNet3 on the CPU; on a GPU its transform, features and band gains are used around this crate's networks |
| `opus-pure` 0.2.6 | [stephenberry/opus-pure](https://github.com/stephenberry/opus-pure), a Rust port of libopus (Xiph.Org and others) | BSD-3-Clause | a Cargo dependency, compiled into the binaries: decodes Opus (`src/opus_dec.rs`); its licence is in the installer's `licenses` folder |
| `rfd` 0.18 | [PolyMeilex/rfd](https://github.com/PolyMeilex/rfd) | MIT | a Cargo dependency, compiled into the binaries: the window's "open files" and "choose folder" dialogs |
| `tract` 0.19 | [sonos/tract](https://github.com/sonos/tract) | MIT or Apache-2.0 | a dependency of `deep_filter`, compiled into the binaries; also runs the DTLN graphs as the reference of `tests/dtln.rs` |

References:

- N. L. Westhausen and B. T. Meyer, "Dual-Signal Transformation LSTM Network
  for Real-Time Noise Suppression", Interspeech 2020.
- H. Schröter, T. Rosenkranz, A. N. Escalante-B. and A. Maier, "DeepFilterNet:
  Perceptually Motivated Real-Time Speech Enhancement", Interspeech 2023.

## The interpreter's pieces

The interpreter (`--live-interpret`, "Intérprete" in the window) is made of other projects' models and of
one library. None of it is in this repository, in its programs or in the installer: the pieces are fetched
when the person asks for them (the window's **Download**, or `--fetch-interpreter`), each from its own
project at a fixed release or commit, checked against a SHA-256 (`src/interp/pieces.rs`, `PIECES`), and
kept unchanged in the cache folder (`interpreter`).

| What | Project | Licence | How it is used |
|---|---|---|---|
| `sherpa-onnx-c-api.dll` 2.0.3 (Windows x64) | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), release `v2.0.3`, Xiaomi Corporation | Apache-2.0 | loaded at run time (`src/interp/sherpa.rs`): runs the sentence detector, the recognizer and the voice. The structures of `src/interp/sherpa_sys.rs` are written from its `c-api.h` by `tools/sherpa_bindings.py` |
| `onnxruntime.dll` 1.28.2, in the same archive | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT | loaded at run time: runs every model of the interpreter, the translator's through the `ort` crate |
| Silero VAD (`silero_vad.onnx`) | [snakers4/silero-vad](https://github.com/snakers4/silero-vad), as released with sherpa-onnx (`asr-models`) | MIT | finds where a sentence ends |
| Parakeet TDT 0.6b v3, int8 (`sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`) | [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), NVIDIA, as converted for sherpa-onnx (`asr-models`) | CC-BY-4.0 | the recognizer: speech in 25 European languages to text |
| OPUS-MT ROMANCE-en, quantized ONNX | [Helsinki-NLP/opus-mt-ROMANCE-en](https://huggingface.co/Helsinki-NLP/opus-mt-ROMANCE-en), University of Helsinki, as converted in [Xenova/opus-mt-ROMANCE-en](https://huggingface.co/Xenova/opus-mt-ROMANCE-en), revision `f60feaab` | Apache-2.0 | the translator; its tokenizer and its decoding loop are written in `src/interp/unigram.rs` and `src/interp/translate.rs` |
| Pocket TTS, int8 (`sherpa-onnx-pocket-tts-int8-2026-01-26`) | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts), Kyutai, as converted for sherpa-onnx (`tts-models`) | CC-BY-4.0 (weights), MIT (code) | the voice: speaks English with the voice of a few seconds of reference speech |
| FuguMT en-ja, quantized ONNX | [staka/fugumt-en-ja](https://huggingface.co/staka/fugumt-en-ja), Satoshi Takahashi, as converted in [Kadonox/fugumt-en-ja-onnx](https://huggingface.co/Kadonox/fugumt-en-ja-onnx), revision `0997e6ce` | CC-BY-SA-4.0 | for Japanese: the translator from English, run by the same code as the first one |
| Supertonic 3, int8 (`sherpa-onnx-supertonic-3-tts-int8-2026-05-11`) | [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3), Supertone Inc., as converted for sherpa-onnx (`tts-models`) | OpenRAIL-M (model), MIT (code) | for Japanese: the voice, one of the ten it comes with |
| `ort` 2.0.0-rc.15 | [pykeio/ort](https://github.com/pykeio/ort) | MIT or Apache-2.0 | a Cargo dependency, compiled into the binaries: calls the ONNX Runtime library above (nothing of ONNX Runtime itself is compiled in) |
| `bzip2-rs` 0.1, `tar` 0.4 | [paolobarbolini/bzip2-rs](https://github.com/paolobarbolini/bzip2-rs), [alexcrichton/tar-rs](https://github.com/alexcrichton/tar-rs) | MIT or Apache-2.0 | Cargo dependencies, compiled into the binaries: unpack the fetched archives |

The pieces for Japanese are fetched only when Japanese is chosen. The FuguMT files are a conversion to ONNX
published by a Hugging Face user, not by the model's author: their vocabulary has the size of the author's
(32 001 pieces), and the translations were read and are right (ADR-026). CC-BY-SA-4.0 asks that a changed
version of the model be shared under the same licence; nothing here changes it. Supertonic's OpenRAIL-M
licence lists uses that are not allowed (among them deceiving people about who is speaking, and harming or
harassing someone): whoever turns the interpreter on is bound by it.

The voice a person hears in English is made from that person's own speech (the first 8 s spoken with the interpreter
on), kept on their computer (`own-voice.wav`) and deleted with **Forget my voice**. Speaking with someone
else's voice is not what the interpreter is for, and the models' licences and the law of the place apply to
whoever feeds it another person's recording.

[debpalash/voicestudio](https://github.com/debpalash/voicestudio) (AGPL-3.0), named as the reference when the
interpreter was asked for, was read to see how a dubbing program chains these stages. None of its code is
used: it dubs files, in Python, with other models.

References:

- Silero Team, "Silero VAD: pre-trained enterprise-grade Voice Activity Detector", 2024.
- NVIDIA, "Parakeet TDT 0.6b v3", model card, 2025.
- J. Tiedemann and S. Thottingal, "OPUS-MT: Building open translation services for the World", EAMT 2020.
- Kyutai, "Pocket TTS", model card, 2026.
- S. Takahashi, "FuguMT", 2021 (Marian-NMT models for English and Japanese).
- Supertone Inc., "Supertonic 3", model card, 2026.

## In the installer only

The installer package (`installer/build-msi.ps1`) also carries, unmodified, the open-source ROCm libraries the
GPU backend loads, taken from an installed AMD HIP SDK, each with its licence in the package's `licenses`
folder:

| What | Project | Licence |
|---|---|---|
| `hiprtc`, `hiprtc-builtins` | [ROCm/HIP](https://github.com/ROCm/HIP), Advanced Micro Devices | MIT |
| `amd_comgr` | [ROCm/llvm-project](https://github.com/ROCm/llvm-project) (`amd/comgr`), built on LLVM | comgr: University of Illinois/NCSA style; LLVM: Apache-2.0 with LLVM exceptions |
| `hipblas`, `rocblas` and its kernel library, `hipblaslt` | [ROCm](https://github.com/ROCm) | MIT |

It also carries the Voice Isolator's two models (Apache-2.0, with the repository's `LICENSE` and `NOTICE`) and
the DTLN and DeepFilterNet3 files listed above. The HIP runtime itself (`amdhip64`) is not in the package: it
comes with the AMD graphics driver.

Nothing of AMD Noise Suppression is used: it was only looked at
(`research/amd-noise-suppression.md`).
