# Third-party models and code used by the light engines

The Voice Isolator itself is Inworld's (see the repository's licence and
model card). The Rust port can also run two noise suppressors of other
projects (`--live-engine`, "Modelo" in the window). Their weights are not
part of this repository or of its binaries: each file is downloaded from its
own project, at a fixed commit, the first time the engine is used, checked
against a SHA-256, and kept in the cache folder (`src/registry.rs`,
`EXTERNAL`).

| What | Project | Licence | How it is used |
|---|---|---|---|
| DTLN weights (`model_1.onnx`, `model_2.onnx`) | [breizhn/DTLN](https://github.com/breizhn/DTLN), commit `1de1f15a`, Nils L. Westhausen | MIT | downloaded on first use; the network itself is written in `src/dtln.rs` and `src/backend/kernels.hip` from the published description and graphs |
| DeepFilterNet3 model (`DeepFilterNet3_onnx.tar.gz`) | [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), tag `v0.5.6`, Hendrik Schröter | MIT or Apache-2.0 | downloaded on first use |
| `deep_filter` (libDF) 0.5.6 | the same repository | MIT or Apache-2.0 | a Cargo dependency, compiled into the binaries: runs DeepFilterNet3 |
| `tract` 0.19 | [sonos/tract](https://github.com/sonos/tract) | MIT or Apache-2.0 | a dependency of `deep_filter`, compiled into the binaries; also runs the DTLN graphs as the reference of `tests/dtln.rs` |

References:

- N. L. Westhausen and B. T. Meyer, "Dual-Signal Transformation LSTM Network
  for Real-Time Noise Suppression", Interspeech 2020.
- H. Schröter, T. Rosenkranz, A. N. Escalante-B. and A. Maier, "DeepFilterNet:
  Perceptually Motivated Real-Time Speech Enhancement", Interspeech 2023.

Nothing of AMD Noise Suppression is used: it was only looked at
(`research/amd-noise-suppression.md`).
