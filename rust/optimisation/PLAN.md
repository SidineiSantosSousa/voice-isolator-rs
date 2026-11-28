# Optimisation log: Voice Isolator (Rust, ROCm)

The method is the one of the
[inference-optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill):
ceilings first ([THEORY.md](THEORY.md)), a baseline, then one lever per
experiment, each run as control, candidate, control with medians, each
checked to leave the output unchanged, each written down whether it won or
lost. Every streaming run is a line of [ledger.jsonl](ledger.jsonl), written
by [bench.sh](bench.sh).

A lever is a switch in `src/backend/levers.rs`
(`VOICE_ISOLATOR_LEVERS=+name,-name`), so one binary runs both sides of a
comparison. An accepted lever is on by default; a rejected one stays in the
code, off, so the result can be reproduced.

## How it was measured

- Machine: Radeon RX 7900 XT, HIP SDK 7.2, Windows 11, release build.
- Streaming: `examples/bench_stream.rs` feeds `demo/examples/sample_14.wav`
  to the realtime model as fast as it is taken, in pushes of 10 ms or 40 ms,
  and reports the median time of a push and the load (processing time over
  audio time). Three runs a side at least; the figure is the median of the
  runs' medians.
- Offline: `examples/bench_offline.rs` renders the 10.77 s fixture seven
  times and reports the median of the last six.
- Start-up: the wall time of `voice-isolate` on the 3 s fixture, and the
  phases printed with `VOICE_ISOLATOR_TIMING=1`.
- Lossless check: the golden fixtures (four cases, tolerance 1e-4 against the
  reference implementation's output), the CPU/GPU parity test and the batch
  test, on the GPU with the lever on.
- **Caveat on the experiments:** while E1 to E9 ran, a browser was playing
  video and held the GPU at about 15 % (`ALLOW_BUSY=1`). Controls and
  candidates ran under the same load, minutes apart, so the comparisons
  hold, but the absolute figures of that table are higher than on an idle
  card. The final measurement at the end ran with the GPU idle.

## Where a block's time goes (before any change)

A profile with a wait after every call (`VOICE_ISOLATOR_PROFILE=1`) and one
without (`=2`): the host queues a whole block in about 1.2 ms and then waits
about 3.8 ms in the final download. The block is bound by what the device
executes, not by the host issuing it: about 534 calls, of which about 100
matrix products.

Block size, push equal to block, at the baseline:

| Block | 10 ms | 20 ms | 40 ms | 80 ms | 160 ms | 320 ms |
|---|---|---|---|---|---|---|
| Load | 51 % | 27 % | 16 % | 11 % | 8 % | 7 % |

About 4.6 ms fixed per block plus 0.3 ms per frame: the shape THEORY.md
predicts.

## Experiments

Times are UTC, 2026-11-28. "10 ms" and "40 ms" are the push sizes; figures
are the median milliseconds per push.

| # | Time | Lever | What it changes | Control | Candidate | Verdict |
|---|---|---|---|---|---|---|
| base | 02:28 | none | | 4.89 (10 ms), 5.80 (40 ms) | | load 51 % and 16 % |
| E1 | 02:28 | `copy_kernel` | device copies through a kernel of ours instead of `hipMemcpy` | 4.89 / 5.80 | 4.91 / 5.80 | **rejected**: no difference |
| E2 | about 02:30 | `small_linear` | small products through a kernel of ours instead of hipBLAS | 20 us per product | slower in `hw_probe` at every size tried | **rejected** on the microbenchmark, no full run |
| E3 | 02:31, 02:44 | `weight_layout` | weights of layers that do not widen kept as [inp, out], the form hipBLAS ran faster in isolation (10 against 20 us) | 4.89, then 4.27 over 9 runs | 4.79, then 4.33 over 9 runs | **rejected**: -2 % once, +1.3 % on the repeat, both inside the noise. The microbenchmark had predicted -6 % |
| E4 | 02:37 | `scan_states` | the Mamba scan for the band direction with one thread per state and a shared-memory sum in the same order, instead of one thread walking 16 states | 4.89 / 5.80 | 4.45 / 5.51 | **accepted**: -8.9 % and -4.6 %; parity and goldens pass. Default on |
| E5 | 02:42 | `scan_states_time` | the same for the time direction of a stream (more rows) | 4.27 / 5.50 | 4.39 / 5.50 | **rejected**: no gain |
| E6 | 02:48 | `banded_kernel` | the packed band layers through a kernel of ours that reads each band's weights once | 4.27 / 5.50 | 4.67 / 5.95 | **rejected**: +9.6 % and +8 % slower |
| E8 | offline | `encoder_singles` | the band layers one band at a time when a band has a whole chunk of rows | 876.4, 875.6 ms | 876.8 ms | **rejected**: no effect. The 66 ms a profile had put on that product was first-use cost of a cold run, not steady work |
| E9 | offline | `values_singles` | the values product of a large attention one (row, head) at a time | 883.2, 876.8 ms | 975.8 ms | **rejected**: +11 % slower |
| E10 | 02:58 | `kernel_cache` | the code object hiprtc compiles is kept on disk (named by a hash of the source, the target, the GPU and the compiler's file; stored with its SHA-256) and loaded by the next start | kernels ready in 162, 162, 163, 163 ms | 105, 103 ms (165 ms on the run that writes it) | **accepted**: -59 ms a start; outputs byte-identical. Default on |
| E11 | after E10 | `overlap_startup` | the processor is prepared while another thread finds the model file and checks its SHA-256 | wall 1072, 975, 966, 952, 953 ms (median 966) | 839, 855, 872, 837 ms (median 847) | **accepted**: -119 ms a start; outputs byte-identical; the checksum is still verified at every start. Default on |

"best" in the ledger (02:41, 24 runs) is the tree after E4: 4.27 ms per 10 ms
push, 5.50 ms per 40 ms push. It is lower than E4's own three runs (4.45):
the browser's share of the GPU moved between the two. The honest size of E4
is its control-candidate figure, -8.9 %, not the difference to "best".

There is no E7: the attention kernel it stood for was planned and not built,
because E2 and E6 had both shown that a kernel written here loses to hipBLAS
for the products involved.

## What was learnt

- **hipBLAS is hard to beat at its own job.** Two hand-written replacements
  for its products (E2, E6) lost. The gain came from the one kernel that was
  not a matrix product (E4).
- **Microbenchmarks misled.** E3 was predicted from an isolated measurement
  and vanished in the real block, where the device runs calls back to back.
  A lever counts only when the whole block is measured.
- **A cold profile misattributes.** E8 chased a cost that only the first call
  of a process pays.
- **The fixed cost per block is the limit**, and it is made of several
  hundred small device calls, not of one slow one. Removing it means running
  a block as a handful of fused kernels: a rewrite of the backend, not a lever.

## Status: plateau (final measurement, 2026-11-28 03:07 to 03:11 UTC)

The last run compares the tree with every lever off (`-all`) against the
defaults, twice each, alternating, three runs a side each time, with the GPU
idle (0 % before each run; `final-control` and `final` in the ledger).

| Metric | Baseline (`-all`) | Now | Change | Ceiling (THEORY.md) | How it was measured |
|---|---|---|---|---|---|
| Streaming, 10 ms pushes: time per push | 4.72 ms | 4.27 ms | -9.5 % | 0.3 ms arithmetic; about 3 ms of fixed costs as measured piece by piece | `bench.sh`, median of 6 runs a side |
| Streaming, 10 ms pushes: load | 49.4 % | 44.9 % | | 3 % | same |
| Streaming, 40 ms pushes: time per push | 5.77 ms | 5.49 ms | -4.9 % | 1.2 ms arithmetic plus the same fixed costs | same |
| Streaming, 40 ms pushes: load | 16.1 % | 15.7 % | | 3 % | same |
| Offline, 11 s clip, warm | 881 and 884 ms | 881 ms | none | not computed | `bench_offline`, median of 6 renders |
| Start of `voice-isolate` to the end of a 3 s file | 1028 ms | 855 ms | -17 % (-173 ms) | | wall time, median of 5 runs a side, alternating |
| of which: kernels ready | 163 ms | 104 ms | | | `VOICE_ISOLATOR_TIMING=1` |
| of which: model file found and verified | 133 ms after the processor | hidden under the processor's 128 ms | | | same |

The baseline of the first table (4.89 and 5.80 ms) was taken with a browser
using about 15 % of the GPU; the one above, with the GPU idle, is the one to
quote.

Load by block size with the defaults (push equal to block, idle GPU):

| Block | 10 ms | 20 ms | 40 ms | 80 ms | 160 ms | 320 ms |
|---|---|---|---|---|---|---|
| Load | 45 % | 25 % | 16 % | 12 % | 9 % | 7 % |
| Median per push | 4.3 ms | 4.8 ms | 5.5 ms | 8.1 ms | 11.8 ms | 18.2 ms |

Why it stops here: after E4, three streaming levers in a row (E5, E3 again,
E6) and two offline ones (E8, E9) gave nothing or lost. What is left of the
fixed cost per block is spread over about 500 small device calls, each near
the cost the machine was measured to charge for it. The remaining distance
to the ceiling (45 % against 3 % at 10 ms) is real, but closing it means
fusing a block's layers into a few kernels that keep a band's data on the
device between steps, which is a new backend and not an experiment of this
kind. The live mode already takes the cheap way down that curve: it moves
to 20 ms and 40 ms chunks when the load asks for it (ADR-013).

Not verified:

- No listening test: the levers are lossless by the goldens (and byte
  identical output for E10 and E11), which is the stronger statement, but
  nobody compared audio by ear.
- The live mode itself was not re-run after these changes; its loop was not
  touched, and its model path is the one `bench_stream` exercises.
- E2 was rejected on a microbenchmark alone, the kind of evidence E3 showed
  to be unreliable in the other direction.
- One GPU, one driver. The scan kernel of E4 is sized for 16 states and falls
  back to the old one above 32.
- A kept code object is trusted to match its compiler by the compiler file's
  path, size and time; an SDK that changed the compiler without changing
  that file would need `VOICE_ISOLATOR_LEVERS=-kernel_cache` once (or the
  `kernels` folder of the cache removed).

## After the plateau: the fused kernel, and GPU use in a live session (2026-11-28)

| # | Lever | What it changes | Control | Candidate | Verdict |
|---|---|---|---|---|---|
| E12 | `split_linear` | the small products through a kernel of ours that splits the sum over k between the 64 threads of a block (4 x 4 outputs a thread, 8 loads a step, segments added in order) | hipBLAS, 46 rows: 20.2 us (512 to 512), 21.1 us (512 to 2048), 45.2 us (2048 to 512), 39.7 us (1024 to 512) | 14.7, 59.8, 315.9, 60.3 us with 64 segments; worse with 32 and 16 | **rejected** on the microbenchmark: faster for one shape, 3 to 7 times slower for the others. It runs at about 1.6 TFLOP/s whatever the shape; hipBLAS reaches 4.6 on the wide ones. Goldens, parity and batch pass with it on |
| E13 | (benchmark only) | keeping the GPU from idling between the blocks of a paced stream: the host spinning instead of sleeping, and a tiny kernel every 5, 1 and 0.2 ms | 10.6 ms per 40 ms block, paced | 10.6 (spin), 10.1, 10.3, 9.7 ms | **rejected**: nothing to gain |

E12 was the first step of the "fused" backend the plateau pointed at: a
block can only be fused into a few kernels if those kernels do the matrix
products themselves, and this is the third product kernel written here to
lose to hipBLAS (after E2 and E6). The reason is now measured: a thread that
reads its operands from device memory runs at a sixteenth of the card's
peak, and getting further needs the tiling through shared memory that
hipBLAS's own large-matrix kernels use. That is a matrix-product library,
not a lever; the fused backend is not pursued.

### A paced stream costs twice the benchmark

`bench_stream ... paced` feeds the audio at the pace of a microphone and
idles in between, as the live mode does. A block then takes about twice as
long as when blocks follow each other:

| Block | Back to back | Paced | Paced load |
|---|---|---|---|
| 20 ms | 4.8 ms | 9.4 ms | 44 % |
| 40 ms | 5.5 ms | 10.6 ms | 28 % |
| 80 ms | 8.1 ms | 14.6 ms | 19 % |

E13 shows it is neither the host waking up nor the GPU waking up: the card
runs slower while its average use is low. So the load of a live session is
about double the unpaced figures above, and what the Windows task manager
shows as GPU use is time at a reduced clock.

### The lever that works: the chunk (`--live-gpu-use`, "GPU use" in the window)

The live loop used to take the smallest chunk the load allowed, which spends
the GPU on delay. It now has three settings; a live session of 16 s from a
file into the virtual cable, GPU otherwise idle, three status lines each:

| Setting | Chunk | Load reported | Busiest GPU engine (4 samples) | Delay added by the chunk |
|---|---|---|---|---|
| responsive (the old behaviour) | 20 ms (10 ms when the load is under 30 %) | 34 to 41 % | 26 to 38 % | 10 to 20 ms |
| balanced (new default) | 40 ms | 23 to 26 % | 19 to 29 % | 40 ms |
| economy | 80 ms | 19 to 20 % | 15 to 21 % | 80 ms |

Blocks of 4 and of 8 frames render the same audio (correlation 1.00000 on
the 11 s streaming fixture).

## The integrated GPU (2026-11-28)

Goal asked for: run the live mode on the integrated GPU (`rocm:1`, the
Radeon of the Ryzen 7 7800X3D), as AMD Noise Suppression does.

| Measured on `rocm:1` | Result |
|---|---|
| `sgemm` 2048 and 4096 cubed | 0.5 TFLOP/s (the RX 7900 XT: 9.6 and 26.3) |
| the model's products (184 rows, 512 to 512 / 512 to 2048 / 2048 to 512) | 0.20 / 0.31 / 0.17 TFLOP/s |
| offline, 3 s clip | 6 s; output correlates 1.00000 with the RX 7900 XT's |
| streaming, blocks of 40 / 80 / 160 / 320 ms | 356 % / 284 % / 227 % / 186 % load; 140 / 223 / 356 / 571 ms per block |
| live session, economy | 275 to 294 % load, input dropped, "too slow" |

From the block times: about 79 ms fixed per block and 15.4 ms per frame.
A frame lasts 10 ms, so the load cannot go under 154 % at any block size.
The ceiling agrees: the model needs 0.39 TFLOP/s for its arithmetic and the
card delivers 0.2 to 0.3 on these sizes, 0.5 at its peak. **The goal is out
of reach for this model on this card**, by arithmetic, whatever the code.

AMD Noise Suppression fits there because its model is about 570 times
lighter (2.7 million parameters, 16 kHz, one LSTM stack; see
[../research/amd-noise-suppression.md](../research/amd-noise-suppression.md)).
The way to the integrated GPU, or to one CPU core, is a second engine of
that class, not a faster run of this one.

The window was opened and run in economy mode on the RX 7900 XT: load 18 %,
blocks of 80 ms, delay about 190 to 200 ms, microphone switched to the cable
and back.

## The light engines (2026-11-28)

The goal of the section above is met by another model, not by this one:
DTLN on the integrated GPU. Its GPU kernels were tuned the same way, one
change at a time, on `rocm:1` (`examples/engine_file.rs`, 10.77 s of audio in
40 ms chunks, back to back):

| Step | Load on the integrated GPU | Note |
|---|---|---|
| first version: a thread per output walking its row of the matrix | 21.2 % | the profile put 60 % in the LSTM products, 313 us a call |
| matrices stored [inputs, outputs] | 7.9 % | at each step of the sum neighbouring threads read neighbouring values, which the device fetches together: 105 us a call |
| sums in four partial sums, and the transforms in single precision | 2.8 % | 64 us a call, of which about 40 is the wait the profile adds |

The same output throughout: 5e-7 from the CPU on both GPUs, 6e-7 from the
published graphs.

| Engine and processor | Back to back | Live session (paced), balanced | Live, economy |
|---|---|---|---|
| Voice Isolator, RX 7900 XT | 16 % | 23 to 26 % | 19 to 20 % |
| Voice Isolator, integrated GPU | 356 % | not run | 275 to 294 %, too slow |
| DTLN, integrated GPU | 2.8 % | 8 % (busiest GPU engine 7 %) | 5 to 6 % (4 %) |
| DTLN, RX 7900 XT | 2.0 % | not run | not run |
| DTLN, CPU (one thread) | 1.2 % | 2 % | not run |
| DeepFilterNet3, CPU (one thread) | 3.2 % | 4 % | not run |
| DeepFilterNet3, integrated GPU (ADR-020) | 6.5 % | 9.8 % (GPU engines 7.6 %) | 8.0 % |
| DeepFilterNet3, RX 7900 XT (ADR-020) | 6.0 % | 11.0 % | not run |

What the cable carries is what the engine renders: a recording of the
cable's other end correlates 1.00000 with the file render, for DTLN on the
integrated GPU and for DeepFilterNet3. On `sample_14.wav` the light engines'
renders correlate 0.996 and 0.997 with the Voice Isolator's, the noisy input
0.920: on that clip (one voice over noise) they do the same job. No
measurement was made on the material where they are expected to fall short
(music, several voices), and nobody compared them by ear.

### DeepFilterNet3 on a GPU (2026-11-28, ADR-020)

Asked for after the table above was first written. A frame of 10 ms is about
sixty kernels, two uploads and two downloads (one after the encoder, for the
estimate that decides which decoders run), and the two GPUs take the same
time over them: the cost is launches, not arithmetic. The process spends
18.6 % of one core driving the integrated GPU (DTLN there: 10.8 %), against
5.3 % of one core for DeepFilterNet3 wholly on the CPU. With 10 ms chunks at
the pace of a microphone the integrated GPU takes 24.8 % of real time.

| Experiment | Result | Verdict |
|---|---|---|
| A GRU step as one kernel, a thread per hidden unit (six sums a thread) instead of two affine kernels and a cell | 8.6 % back to back on the integrated GPU against 6.5 %, three runs each; 13.6 % against 9.8 % paced | rejected: ten launches fewer a frame, but 256 threads with six strided walks each are slower there than 1536 threads with one |

Not tried: fusions that keep the width (an addition folded into the kernel
before it, the two affine halves of a GRU in one launch, the transposed
convolution with the pointwise one after it). They would remove about a
fifth of the launches.

## Quality settings (2026-11-28, ADR-021)

`examples/quality_probe.rs` on the RX 7900 XT: the two clean utterances
under `demo/examples/sources`, three backgrounds (a noisy demo sample minus
the voice the offline model finds in it), 0 and 5 dB, 12 mixes. Mean
scale-invariant signal-to-distortion ratio against the clean speech; the
noisy input is 2.36 dB.

| Render | SI-SDR | Delay | Load |
|---|---|---|---|
| realtime model, no look-ahead (`balanced`) | 20.26 dB | 0.17 s | 26 % |
| realtime model, 20 ms of look-ahead (`quality`) | 20.59 dB | 0.19 s | 24 % |
| realtime model, 40 ms of look-ahead | 20.39 dB | 0.21 s | not run |
| offline model, whole clip (not live) | 21.56 dB | | |
| offline windows: past 1 s, ahead 0.35 s, step 0.25 s (`max-quality`) | 21.41 dB | 0.8 s | 35 % |
| past 1 s, ahead 0.5 s, step 0.25 s | 21.42 dB | 0.9 s | 44 % * |
| past 1 s, ahead 0.5 s, step 0.5 s | 21.44 dB | 1.2 s | 24 % * |
| past 0.75 s, ahead 0.5 s, step 0.25 s | 21.36 dB | 0.9 s | 33 % * |
| past 0.75 s, ahead 0.25 s, step 0.25 s | 21.25 dB | 0.6 s | 26 % * |
| past 1.5 s, ahead 0.25 s, step 0.25 s | 21.34 dB | 0.7 s | 50 % * |
| past 1.5 s, ahead 0.5 s, step 0.5 s | 21.42 dB | 1.2 s | 29 % * |
| past 3 s, ahead 0.5 s, step 0.5 s | 21.41 dB | 1.3 s | 46 % * |
| past 2 s, ahead 1 s, step 0.5 s | 21.44 dB | 1.7 s | 43 % * |
| past 1.5 s, ahead 0.1 s, step 0.1 s | 20.44 dB | 0.3 s | 107 % * |

\* the probe's own timing of a window, taken while other work shared the
machine; the loads of the three settings are from paced runs alone
(`examples/engine_file.rs`) and live sessions. Delays of the windows are
the step, the look-ahead, the render and the playback cushion; those of the
realtime model are what a live session reports.

The look-ahead is what matters, up to about a third of a second: the window
chosen is at or above the realtime model with look-ahead on every mix (0.0
to 2.3 dB), the ones with 0.25 s ahead are below it on two to four of the
twelve, and 0.1 s ahead is below it on half, at four times the work.
More past than a second buys nothing. The mixes differ far more than the
means suggest: on six of them the window chosen gains under 0.35 dB over the
realtime model with look-ahead, on the other six 0.8 to 2.3 dB.

Limits: one metric; speech limited to 8 kHz; backgrounds separated by the
offline model itself, which may favour it; no listening test.

## The CPU backend (2026-11-28)

The comparison with the original package (`benchmark/README.md`) showed the
port twice as slow as PyTorch when streaming on the CPU: 64.0 s against 34.9 s
for 10.77 s of audio. The same method, on the CPU this time: a profile first
(`VOICE_ISOLATOR_PROFILE=2` now times the CPU backend's operations too), then
one lever per experiment, control and candidate alternated twice from one
binary, the render compared with the original's each time.

Measured on the 3 s fixture through a stream fed 500 ms at a time, one pass
a run, Ryzen 7 7800X3D. The profile before any change: 75 % of the time in
matrix products, the largest of which ran at the throughput of one core.

| # | Lever | What it changes | Control | Candidate | Verdict |
|---|---|---|---|---|---|
| C1 | `cpu_split_columns` | a product of few rows against a wide weight is cut over the weight's columns, not over the rows: each task of the old cut copied ("packed") the whole 4 MB weight to multiply eight rows | 15.83, 16.81 s | 9.29, 10.15 s | **accepted**: -40 % |
| C2 | `cpu_physical_threads` | one worker per physical core (8) instead of per hardware thread (16) | streaming 9.22, 9.14 s; offline 4.00, 4.06 s | streaming 9.27, 9.17 s; offline 5.32, 5.39 s | **rejected**: nothing streaming, 33 % slower offline. A single earlier run with `RAYON_NUM_THREADS=8` had shown 8.1 s against 9.5 s: one unpaired run, and wrong |
| C3 | `cpu_fast_exp` | the Mamba scan computes the decays of a channel's states together, through an exponential written so that the compiler vectorises it (AVX2 and FMA, found at run time) | 8.87, 9.25 s | 8.53, 8.44 s | **accepted**: -6 % |
| C4 | `cpu_scan_channels` | the scan is cut by runs of 64 channels as well as by rows: along the bands a block has only as many rows as frames, so four threads worked and twelve waited | 8.40, 8.47 s | 7.75, 7.78 s | **accepted**: -8 % |
| C5 | `cpu_coarse_tasks` | simple element-wise loops hand out pieces of about 32 thousand values instead of one row of 512 | streaming 7.85, 8.04 s; offline 3.85, 3.79 s | streaming 7.57, 7.54 s; offline 4.04, 3.64 s | **accepted**: -5 % streaming, nothing offline |
| - | pieces of C1 | 8, 16 (one per thread), 32 or 64 pieces | | 7.81, 7.57, 8.28, 8.58 s | one per thread stays |
| C6 | `cpu_gemm_crate` | products of a stream's shape (few rows, and batches of a few rows) through the `gemm` crate instead of `matrixmultiply` cut into tasks here | streaming 7.56, 7.53 s; offline 3.60, 3.68 s | streaming 6.90, 6.87 s; offline 3.67, 3.61 s | **accepted** in this form: -9 % streaming, nothing offline. For every product it was 3 % slower offline, so products of many rows stay as they were |

After C6, inside the same levers and not measured apart: the convolution's
SiLU through the same exponential, and every product of at most 512 rows
through the crate (6.88 s to 6.75 s together).

Result, on the comparison's clips (median of warm passes):

| | Before | Now | The original |
|---|---|---|---|
| streaming, 3 s | 16.2 s | 6.63 s | 8.13 s |
| streaming, 10.77 s | 64.0 s | 28.3 s | 34.9 s |
| offline, 3 s | 4.03 s | 3.73 s | 7.94 s |
| offline, 10.77 s | 22.4 s | 19.4 s | 43.9 s |

The renders did not move: against the original's they differ by at most
2.1e-7 (132.7 to 135.2 dB under the signal), as before. The goldens, the
parity and the batch tests pass with the levers on and with all of them off;
the CPU goldens take 53 s instead of 97 s.

Left alone:

- GELU through an approximation of erf. It is 5 % of the time, and the best
  cheap approximation is good to about 1e-7 in erf, which would move the
  renders away from the original's by more than everything else here.
- About 1.2 s of the 6.9 s that is not in the backend's operations (the
  transform, the stream's bookkeeping, copies). Not profiled.
- The stream on the CPU still takes 2.6 times real time. The products run at
  roughly a third of what the processor's vector units could do; the rest of
  the distance is a better small-matrix kernel, not a switch.
