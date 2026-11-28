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

What the cable carries is what the engine renders: a recording of the
cable's other end correlates 1.00000 with the file render, for DTLN on the
integrated GPU and for DeepFilterNet3. On `sample_14.wav` the light engines'
renders correlate 0.996 and 0.997 with the Voice Isolator's, the noisy input
0.920: on that clip (one voice over noise) they do the same job. No
measurement was made on the material where they are expected to fall short
(music, several voices), and nobody compared them by ear.
