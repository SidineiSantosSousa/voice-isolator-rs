# What AMD Noise Suppression runs, and what it says about the integrated GPU

Question: AMD Noise Suppression keeps the integrated GPU at about 30 %; the
Voice Isolator cannot run there at all. What does AMD's do differently, and
is there something to take from it?

Method: the workflow of [REA](https://github.com/morluto/rea) (evidence from
the shipped files, with its limits stated), carried out with ordinary tools.
REA's own MCP server was not installed: it needs a set-up step and a restart
of the agent, and its native analysis needs Ghidra, IDA or Hopper. Nothing
here needed a decompiler. Only file listings, text embedded in the binaries,
the configuration file and the structure of the ONNX graphs were read. No
code was decompiled, no model was run, and nothing of AMD's is used by this
project.

## Evidence

Files of the driver package `amdfdans.inf`, installed in
`C:\Windows\System32\AMD\ANR` (dated 2026-06-23):

| File | Size | What it is |
|---|---|---|
| `AMDNoiseSuppression.exe` | 0.4 MB | the process the Radeon software starts and stops (its text: `SET_ANS_STATE`, `SET_ANS_PROC_DEVICE`, `GET_INPUT_DEVICES`) |
| `anronnxlib.dll` | 0.6 MB | the audio loop: WASAPI capture and playback, FFT, the model session (its text: `ippsFFTInit_R_32f`, `CreateSession`, `Failed to get DML execution provider`, `GetHardwareAdapter`, `hann_block`) |
| `onnxruntime.dll`, `DirectML.dll` | 13 MB, 12 MB | ONNX Runtime with the DirectML execution provider: the model runs on a DXGI adapter chosen by number |
| `ippANS.dll` | 3.8 MB | Intel IPP signal processing (the FFT runs on the CPU) |
| `mdfaec.dll` | 0.3 MB | an echo canceller |
| `STLN_modelv2.onnx`, `STLN_model.onnx`, `PMLN_model.onnx` | 10.9, 10.9, 12.7 MB | the models |
| `Default.anrcfg` | 148 bytes | the configuration |

`Default.anrcfg`, whole: `BLOCK_SIZE:512`, `DATA_SIZE:128`,
`MODEL_NAME1:STLN_modelv2.onnx`, `MODEL_TYPE:STLN`, `SAMPLE_RATE:16000`,
`HANN_WINDOW:yes`, `BLOCK_SIZE2:512`, `DATA_SIZE2:128`.

`STLN_modelv2.onnx` (the one the configuration names; exported by tf2onnx,
opset 9), read with [onnx_summary.pl](onnx_summary.pl) (a protobuf walk that reads the
graph and runs nothing):

- inputs: `[1, 1, 257]` (one frame of 257 spectrum magnitudes) and
  `[1, 3, 280, 2]` (the state of three LSTM layers of 280 units);
- outputs: `[1, 1, 257]` after a sigmoid (a mask) and the new state;
- 104 nodes: 3 LSTM, 7 MatMul (dense layers 257 to 280, 280 to 280 three
  times, 280 to 600, 600 to 400, 400 to 257), normalisations;
- 2 710 338 float32 values.

`anronnxlib.dll` also names `dtln_1_8ms.onnx` and `dtln_2_8ms.onnx`: the
design is in the family of DTLN (a published two-stage LSTM noise
suppressor), here in one stage on the spectrum magnitude.

## What follows

| | AMD Noise Suppression | Voice Isolator (realtime checkpoint) |
|---|---|---|
| Sample rate | 16 kHz | 48 kHz |
| Frame | 32 ms window, 8 ms step | 2048-sample window, 10 ms step |
| Output of the model | a magnitude mask per bin (the noisy phase is kept) | a complex mask and a residual per band |
| Parameters | 2.7 million | 58 million (233 MB) |
| Arithmetic | about 5 MFLOP a step, 0.7 GFLOP/s | 3.9 GFLOP a frame, 390 GFLOP/s |
| Runs through | ONNX Runtime, DirectML | hipBLAS and kernels of ours, HIP |

The arithmetic differs by a factor of about 570. That, not the runtime, is
why AMD's fits the integrated GPU. Measured on this machine's integrated
GPU (the Radeon of a Ryzen 7 7800X3D, `rocm:1`):

- it runs the Voice Isolator correctly (the 3 s offline render correlates
  1.00000 with the RX 7900 XT's);
- its peak is 0.5 TFLOP/s on large matrices and 0.2 to 0.3 on the model's
  sizes; the model needs 0.39 for the arithmetic alone;
- streaming load: 356 % in 40 ms blocks, 284 % in 80 ms, 227 % in 160 ms,
  186 % in 320 ms. The cost of one more frame is 15.4 ms, more than the 10 ms
  the frame lasts, so no block size reaches real time;
- a live session in economy mode reports 275 to 294 % and "too slow".

Nothing in AMD's implementation would speed up the Voice Isolator: both do
the transform on the CPU, both carry the recurrent state between calls, both
pay for one model run per step, and AMD's pays it 125 times a second. What
can be taken from it is the scale of the model. A noise suppressor in real
time on an integrated GPU, or on one CPU core, is a model of a few million
parameters; to run there this project would need a second, light engine of
that class beside the Inworld model, with the lower quality that goes with
it (band-limited or a simpler mask, weaker on music and overlapping voices).

## Limits

- AMD Noise Suppression was off during the analysis: its 30 % on the
  integrated GPU is the user's observation, not measured here, and nothing
  was observed of it running.
- The arithmetic of AMD's model is estimated from its parameter count (two
  operations per weight per step), not measured.
- `STLN` and `PMLN` are AMD's names; what they stand for is not in the files.
  `PMLN_model.onnx` (514 values in and out, four LSTM layers) is not the one
  the default configuration selects, and when it is used was not determined.
- No listening comparison of the two products was made.

## What was done with it

The second engine this note ends on was added (ADR-017 in `../DECISIONS.md`): DTLN, of the same family as
AMD's model, runs on the integrated GPU at 8 % load in a live session, and DeepFilterNet3 on one CPU thread
at 4 %.
