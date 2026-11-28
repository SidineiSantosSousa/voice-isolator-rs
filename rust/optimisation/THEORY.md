# Ceilings: what this machine can do for this model

Written before the experiments in [PLAN.md](PLAN.md), from measurements of the
machine (`examples/hw_probe.rs`) and the model's own arithmetic. Every later
result is read against these numbers: a lever is worth trying only where the
measured cost is far above its ceiling.

Machine: AMD Radeon RX 7900 XT (20 GB), HIP SDK 7.2 (hipBLAS, hiprtc),
Windows 11, float32 throughout. The model is the realtime checkpoint
(`denoiser_realtime.safetensors`, causal, 46 bands, width 512, 7 blocks) in
streaming mode, and the offline checkpoint for whole files.

## What the machine was measured to do

| Primitive | Measured | Note |
|---|---|---|
| `sgemm` 4096 x 4096 x 4096 | 25.2 TFLOP/s | the peak this card reaches in hipBLAS |
| `sgemm` 2048 x 2048 x 2048 | 9.2 TFLOP/s | already well under the peak |
| one small product (a block's linear layer over a few frames) | about 20 us on the device, 4.8 us to queue | the same whatever the row count: a fixed cost of hipBLAS |
| one small kernel of ours | 1.2 to 1.8 us to launch | also when two kernels alternate |
| device-to-device copy | about 600 GB/s read plus write | |
| batched attention product, 800 keys | 126 us | bound by memory bandwidth, not arithmetic |
| one upload plus one download | 240 us | paid once per block |

## The three ceilings of a streaming block

A block is `frames` new frames of 10 ms through the whole network.

1. **Arithmetic.** One frame costs about 3.9 GFLOP. At half the measured peak
   (small matrices never reach it) that is 0.31 ms per frame: **3 % of real
   time**. Nothing can go below this without changing the model.
2. **Attention memory.** Each block's time attention reads the cached keys and
   values of up to 1200 frames for every band: about 0.5 ms per block at the
   measured bandwidth, whatever the number of new frames.
3. **Dispatch.** A block issues about 534 device calls (about 100 matrix
   products, the rest small kernels, plus 227 pooled allocations). At the
   measured fixed costs the products alone are 100 x 20 us = 2.0 ms and the
   kernels well under 1 ms. This cost does not depend on the number of frames.

So the model's shape, not its arithmetic, sets the price of a block: a fixed
part of a few milliseconds (ceilings 2 and 3) plus about 0.3 ms per frame
(ceiling 1). The baseline measured 4.9 ms for a block of one frame and 5.8 ms
for a block of four, which is that shape: about 4.6 ms fixed, 0.3 ms a frame.

What follows from it:

- The per-frame part is already at its ceiling. Faster arithmetic (half
  precision, bigger batches) has nothing to win in streaming.
- The fixed part is 2 to 2.5 times the sum of its measured components. The
  gap is where the experiments looked: the Mamba scan (one thread walking 16
  states per channel), the many small products, the copies.
- The largest lever is not in the code at all: the fixed cost is paid per
  block, so a block of 4 frames costs a third of four blocks of 1. Latency
  buys load directly (the curve is in PLAN.md).

## Offline

A whole file runs in chunks of 8 s (800 frames) with 2 s of overlap. There the
matrices are large and the fixed costs no longer count: 10.77 s of audio
renders in 0.88 s warm, 12 times real time. No ceiling was computed for it
(the products there are of many sizes, between the two `sgemm` figures above),
so the offline experiments in PLAN.md were chosen from a profile, not from a
gap. The first render of a process is 0.3 to 0.4 s slower than a warm one: the
device libraries prepare themselves on first use.

## Start-up

Before any audio: the processor (load the HIP libraries, compile the kernels
with hiprtc: 187 ms, of which the compile is 163 ms), the model file (find it
and check its SHA-256: 131 ms for 256 MB), the weights (read, convert, upload:
162 ms). The first two do not depend on each other, and the compile produces
the same code object at every start: both are waste that can be removed
without touching the result.
