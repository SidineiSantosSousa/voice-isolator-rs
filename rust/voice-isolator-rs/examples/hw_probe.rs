//! Measures what the processor really does, for the ceilings in
//! `rust/optimisation/THEORY.md`: matrix-product throughput, memory
//! bandwidth, and the fixed cost of the small steps a streaming block is
//! made of (a kernel launch, a small product, a round trip to the host).
//!
//! cargo run --release --example hw_probe -- <device>

use std::time::Instant;

use voice_isolator::backend::{mat, Device, Gemm};

/// The best of `runs` timings of `work`, each ended by a device sync.
fn best(dev: &Device, runs: usize, mut work: impl FnMut()) -> f64 {
    let mut least = f64::MAX;
    for _ in 0..runs {
        dev.synchronize();
        let t = Instant::now();
        work();
        dev.synchronize();
        least = least.min(t.elapsed().as_secs_f64());
    }
    least
}

fn main() -> anyhow::Result<()> {
    let spec = std::env::args().nth(1).unwrap_or_else(|| "auto".into());
    let dev = Device::parse(Some(&spec))?;
    println!("processor: {}", dev.describe());

    // large products: the compute peak
    for n in [2048usize, 4096] {
        let a = dev.upload(&vec![0.5f32; n * n]);
        let b = dev.upload(&vec![0.25f32; n * n]);
        let mut c = dev.empty(n * n);
        let t = best(&dev, 4, || {
            dev.gemm(
                Gemm::nt(n, n, n),
                mat(&a, 0, n),
                mat(&b, 0, n),
                &mut c,
                0,
                n,
            )
        });
        println!(
            "sgemm {n}^3: {:.1} ms, {:.1} TFLOPS",
            1000.0 * t,
            2.0 * (n as f64).powi(3) / t / 1e12
        );
    }

    // the products of a streaming block: 4 frames x 46 bands rows
    let (rows, w) = (184usize, 512usize);
    for (name, m, n, k) in [
        ("linear 184 x 512 -> 512", rows, w, w),
        ("linear 184 x 512 -> 2048", rows, 4 * w, w),
        ("linear 184 x 2048 -> 512", rows, w, 4 * w),
    ] {
        let a = dev.upload(&vec![0.5f32; m * k]);
        let b = dev.upload(&vec![0.25f32; n * k]);
        let mut c = dev.empty(m * n);
        let calls = 2000;
        let t = best(&dev, 3, || {
            for _ in 0..calls {
                dev.gemm(
                    Gemm::nt(m, n, k),
                    mat(&a, 0, k),
                    mat(&b, 0, k),
                    &mut c,
                    0,
                    n,
                );
            }
        });
        let flops = 2.0 * (m * n * k) as f64;
        println!(
            "{name}: {:.1} us per call ({:.2} TFLOPS)",
            1e6 * t / calls as f64,
            flops * calls as f64 / t / 1e12
        );
    }

    // the two ways to hand hipBLAS a linear layer: the weight as stored by
    // the checkpoint [out, in] (transposed product) or transposed [in, out]
    for m in [46usize, 184] {
        for (n, k) in [
            (512usize, 512usize),
            (2048, 512),
            (512, 2048),
            (1536, 512),
            (512, 1024),
            (64, 1024),
            (1024, 32),
        ] {
            let a = dev.upload(&vec![0.5f32; m * k]);
            let b = dev.upload(&vec![0.25f32; n * k]);
            let mut c = dev.empty(m * n);
            let calls = 1500;
            let mut times = [f64::MAX; 2];
            for _ in 0..3 {
                for (slot, trans_b) in [(0usize, true), (1, false)] {
                    let g = Gemm {
                        trans_b,
                        ..Gemm::nt(m, n, k)
                    };
                    let ldb = if trans_b { k } else { n };
                    let t = best(&dev, 1, || {
                        for _ in 0..calls {
                            dev.gemm(g, mat(&a, 0, k), mat(&b, 0, ldb), &mut c, 0, n);
                        }
                    });
                    times[slot] = times[slot].min(t);
                }
            }
            println!(
                "form {m} x {k} -> {n}: [out, in] weight {:.1} us, [in, out] weight {:.1} us",
                1e6 * times[0] / calls as f64,
                1e6 * times[1] / calls as f64
            );
        }
    }

    // where a small product's time goes: the host call that queues it, or the device running it
    for m in [46usize, 184] {
        let a = dev.upload(&vec![0.5f32; m * w]);
        let b = dev.upload(&vec![0.25f32; w * w]);
        let mut c = dev.empty(m * w);
        let calls = 2000;
        let mut queued = f64::MAX;
        let mut total = f64::MAX;
        for _ in 0..3 {
            dev.synchronize();
            let t = Instant::now();
            for _ in 0..calls {
                dev.gemm(
                    Gemm::nt(m, w, w),
                    mat(&a, 0, w),
                    mat(&b, 0, w),
                    &mut c,
                    0,
                    w,
                );
            }
            queued = queued.min(t.elapsed().as_secs_f64());
            dev.synchronize();
            total = total.min(t.elapsed().as_secs_f64());
        }
        println!(
            "linear {m} x 512 -> 512: {:.1} us per call to queue, {:.1} us per call until done",
            1e6 * queued / calls as f64,
            1e6 * total / calls as f64
        );
    }

    // the attention products of a streaming block: 46 bands x 8 heads, 4 queries, 800 keys
    let (batch, tq, tk, d) = (368usize, 4usize, 800usize, 64usize);
    let q = dev.upload(&vec![0.5f32; batch * tq * d]);
    let k = dev.upload(&vec![0.25f32; batch * tk * d]);
    let mut s = dev.empty(batch * tq * tk);
    let g = Gemm {
        trans_b: true,
        m: tq,
        n: tk,
        k: d,
        alpha: 1.0,
        beta: 0.0,
        batch,
        stride_a: tq * d,
        stride_b: tk * d,
        stride_c: tq * tk,
    };
    let calls = 500;
    let t = best(&dev, 3, || {
        for _ in 0..calls {
            dev.gemm(g, mat(&q, 0, d), mat(&k, 0, d), &mut s, 0, tk);
        }
    });
    println!(
        "batched scores 368 x (4 x 800 x 64): {:.1} us per call",
        1e6 * t / calls as f64
    );

    // a small kernel: the launch cost
    let mut x = dev.upload(&vec![1.0f32; 4096]);
    let y = dev.upload(&vec![1.0f32; 4096]);
    let calls = 5000;
    let t = best(&dev, 3, || {
        for _ in 0..calls {
            dev.add(&mut x, 0, &y, 0, 4096);
        }
    });
    println!(
        "small kernel (add over 4096 values): {:.1} us per launch",
        1e6 * t / calls as f64
    );

    // the same small work as alternating kernels, and mixed with products:
    // what a real block looks like to the device
    let mut z = dev.upload(&vec![0.5f32; 46 * 512]);
    let bias = dev.upload(&vec![0.1f32; 512]);
    let wsq = dev.upload(&vec![0.01f32; 512 * 512]);
    let mut out = dev.empty(46 * 512);
    let rounds = 2000;
    let t = best(&dev, 3, || {
        for _ in 0..rounds {
            dev.add(&mut x, 0, &y, 0, 4096);
            dev.gelu(&mut z, 0, 46 * 512);
        }
    });
    println!(
        "two small kernels alternating (add, gelu): {:.1} us per launch",
        1e6 * t / (2 * rounds) as f64
    );
    let t = best(&dev, 3, || {
        for _ in 0..rounds {
            dev.add(&mut x, 0, &y, 0, 4096);
            dev.gelu(&mut z, 0, 46 * 512);
            dev.add_bias(&mut z, 0, 46, 512, 512, &bias);
            dev.layernorm(&z, 0, &mut out, 0, 46, 512, &bias, &bias, 1e-5);
        }
    });
    println!(
        "four small kernels in turn (add, gelu, add_bias, layernorm): {:.1} us per launch",
        1e6 * t / (4 * rounds) as f64
    );
    let t = best(&dev, 3, || {
        for _ in 0..rounds {
            dev.gemm(
                Gemm::nt(46, 512, 512),
                mat(&z, 0, 512),
                mat(&wsq, 0, 512),
                &mut out,
                0,
                512,
            );
        }
    });
    println!(
        "product 46 x 512 -> 512 alone: {:.1} us per call",
        1e6 * t / rounds as f64
    );
    let t = best(&dev, 3, || {
        for _ in 0..rounds {
            dev.gemm(
                Gemm::nt(46, 512, 512),
                mat(&z, 0, 512),
                mat(&wsq, 0, 512),
                &mut out,
                0,
                512,
            );
            dev.add_bias(&mut out, 0, 46, 512, 512, &bias);
        }
    });
    println!(
        "product then add_bias, in turn: {:.1} us per pair",
        1e6 * t / rounds as f64
    );
    let t = best(&dev, 3, || {
        for _ in 0..rounds {
            dev.gemm(
                Gemm::nt(46, 512, 512),
                mat(&z, 0, 512),
                mat(&wsq, 0, 512),
                &mut out,
                0,
                512,
            );
            dev.add_bias(&mut out, 0, 46, 512, 512, &bias);
            dev.gelu(&mut out, 0, 46 * 512);
            dev.layernorm(&out, 0, &mut z, 0, 46, 512, &bias, &bias, 1e-5);
        }
    });
    println!(
        "product, add_bias, gelu, layernorm, in turn: {:.1} us per group of four",
        1e6 * t / rounds as f64
    );

    // device copies, small and large
    let mut dst = dev.empty(4096);
    let t = best(&dev, 3, || {
        for _ in 0..calls {
            dev.copy(&mut dst, 0, &y, 0, 4096);
        }
    });
    println!(
        "small device copy (4096 values): {:.1} us per copy",
        1e6 * t / calls as f64
    );
    let n = 1usize << 27;
    let big = dev.zeros(n);
    let mut big2 = dev.empty(n);
    let t = best(&dev, 4, || dev.copy(&mut big2, 0, &big, 0, n));
    println!(
        "large device copy (512 MiB): {:.1} GB/s read plus write",
        2.0 * (n * 4) as f64 / t / 1e9
    );
    drop((big, big2));

    // pooled allocation, and a round trip to the host
    let t = best(&dev, 3, || {
        for _ in 0..calls {
            let _ = dev.empty(94208);
        }
    });
    println!("pooled allocation: {:.2} us", 1e6 * t / calls as f64);
    let host = vec![0.5f32; 184 * 340];
    let calls = 1000;
    let t = best(&dev, 3, || {
        for _ in 0..calls {
            let up = dev.upload(&host);
            let _ = dev.download(&up);
        }
    });
    println!(
        "upload plus download of a block's decoder output (250 kB): {:.1} us",
        1e6 * t / calls as f64
    );
    Ok(())
}
