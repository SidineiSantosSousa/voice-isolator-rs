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
