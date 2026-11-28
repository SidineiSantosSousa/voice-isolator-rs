//! Every backend operation on random data: the ROCm/HIP kernels against the
//! CPU implementation, and the CPU implementation against a plain reference
//! where the released checkpoints never go (a kernel-1 conv, more than 32
//! scan states, grouped norms, masks at their edges).
//!
//! The GPU half is skipped, with a line saying so, when HIP does not load.

use voice_isolator::backend::{mat, Device, Gemm, MambaDims, Mask, QkvSplit, Tensor};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }

    fn positive(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| 0.05 + 0.5 * (self.next() + 1.0)).collect()
    }
}

fn gpu() -> Option<Device> {
    match Device::parse(Some("rocm")) {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("SKIP the GPU half: {e:#}");
            None
        }
    }
}

fn close(name: &str, a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len(), "{name}: lengths differ");
    let worst = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / (1.0 + x.abs().max(y.abs())))
        .fold(0f32, f32::max);
    assert!(
        worst <= tolerance,
        "{name}: worst relative difference {worst:e}"
    );
}

/// Runs `op` on the CPU and, when there is one, on the GPU, and compares.
fn both(name: &str, tolerance: f32, op: impl Fn(&Device) -> Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    let cpu = op(&Device::Cpu);
    if let Some(g) = gpu() {
        let on_gpu = op(&g);
        assert_eq!(cpu.len(), on_gpu.len());
        for (i, (a, b)) in cpu.iter().zip(&on_gpu).enumerate() {
            close(&format!("{name}[{i}]"), a, b, tolerance);
        }
    }
    cpu
}

fn up(d: &Device, v: &[f32]) -> Tensor {
    d.upload(v)
}

#[test]
fn gemm_matches_in_every_form() {
    let mut r = Rng(1);
    let (m, n, k, batch) = (5, 7, 6, 3);
    let (lda, ldb_t, ldb_n, ldc) = (k + 2, k + 1, n + 3, n + 1);
    let a = r.vec(batch * m * lda + 4);
    let bt = r.vec(batch * n * ldb_t + 4);
    let bn = r.vec(batch * k * ldb_n + 4);
    let c0 = r.vec(batch * m * ldc + 4);
    for trans_b in [true, false] {
        for batch_n in [1, batch] {
            let out = both(
                &format!("gemm trans_b={trans_b} batch={batch_n}"),
                1e-5,
                |d| {
                    let (b, ldb, b_rows) = if trans_b {
                        (&bt, ldb_t, n)
                    } else {
                        (&bn, ldb_n, k)
                    };
                    let g = Gemm {
                        trans_b,
                        m,
                        n,
                        k,
                        alpha: 0.5,
                        beta: 1.0,
                        batch: batch_n,
                        stride_a: m * lda,
                        stride_b: b_rows * ldb,
                        stride_c: m * ldc,
                    };
                    let mut c = up(d, &c0);
                    d.gemm(
                        g,
                        mat(&up(d, &a), 2, lda),
                        mat(&up(d, b), 1, ldb),
                        &mut c,
                        3,
                        ldc,
                    );
                    vec![d.download(&c)]
                },
            );
            // the plain triple loop
            let (b, ldb) = if trans_b { (&bt, ldb_t) } else { (&bn, ldb_n) };
            let mut want = c0.clone();
            for bi in 0..batch_n {
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0f64;
                        for kk in 0..k {
                            let av = a[2 + bi * m * lda + i * lda + kk];
                            let bv = if trans_b {
                                b[1 + bi * n * ldb + j * ldb + kk]
                            } else {
                                b[1 + bi * k * ldb + kk * ldb + j]
                            };
                            acc += av as f64 * bv as f64;
                        }
                        let at = 3 + bi * m * ldc + i * ldc + j;
                        want[at] = (0.5 * acc + c0[at] as f64) as f32;
                    }
                }
            }
            close("gemm reference", &out[0], &want, 1e-5);
        }
    }
}

#[test]
fn elementwise_and_layout_operations_match() {
    let mut r = Rng(2);
    let (rows, cols, group) = (12, 37, 4);
    let x = r.vec(rows * cols + 5);
    let w = r.vec(rows / group * cols);
    let b = r.vec(rows / group * cols);
    let out = both("grouped norm and bias", 2e-5, |d| {
        let xt = up(d, &x);
        let mut normed = d.zeros(rows * cols + 2);
        d.layernorm_grouped(
            &xt,
            5,
            &mut normed,
            2,
            rows,
            cols,
            group,
            &up(d, &w),
            &up(d, &b),
            1e-5,
        );
        let mut biased = up(d, &x);
        d.add_bias_grouped(&mut biased, 5, rows, cols, cols, group, &up(d, &b));
        let mut plain = up(d, &x);
        d.add_bias(&mut plain, 0, 3, cols - 1, cols, &up(d, &b));
        let mut act = up(d, &x);
        d.gelu(&mut act, 3, rows * cols);
        let mut sum = up(d, &x);
        d.add(&mut sum, 1, &xt, 4, rows * cols);
        let mut film = up(d, &x);
        d.film(&mut film, rows, cols, &up(d, &w), 2, &up(d, &b), 3);
        let mut soft = up(d, &x);
        d.softplus_bias(&mut soft, rows, cols, &up(d, &b));
        [normed, biased, plain, act, sum, film, soft]
            .iter()
            .map(|t| d.download(t))
            .collect()
    });
    // the grouped norm against its definition, row 9 (group 2)
    let row = &x[5 + 9 * cols..5 + 10 * cols];
    let mean = row.iter().sum::<f32>() / cols as f32;
    let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / cols as f32;
    let want: Vec<f32> = (0..cols)
        .map(|i| (row[i] - mean) / (var + 1e-5).sqrt() * w[2 * cols + i] + b[2 * cols + i])
        .collect();
    close(
        "grouped norm reference",
        &out[0][2 + 9 * cols..2 + 10 * cols],
        &want,
        2e-5,
    );
    close(
        "grouped bias reference",
        &out[1][5 + 9 * cols..5 + 10 * cols],
        &(0..cols)
            .map(|i| row[i] + b[2 * cols + i])
            .collect::<Vec<_>>(),
        1e-6,
    );

    let (a, bb, c, ww) = (2, 3, 5, 4);
    let y = r.vec(a * bb * c * ww);
    let out = both("transpose and flip", 0.0, |d| {
        let t = d.transpose12(&up(d, &y), a, bb, c, ww);
        let f = d.flip_time(&up(d, &y), a * bb, c, ww);
        vec![d.download(&t), d.download(&f)]
    });
    assert_eq!(
        out[0][((c + 2) * bb + 1) * ww + 3],
        y[(((bb + 1) * c) + 2) * ww + 3]
    );
    assert_eq!(out[1][(c + 1) * ww + 2], y[(c + c - 2) * ww + 2]);
}

#[test]
fn attention_operations_match() {
    let mut r = Rng(3);
    let s = QkvSplit {
        rows: 3,
        frames: 5,
        heads: 2,
        head_dim: 8,
        capacity: 9,
        slot0: 3,
        rope: true,
    };
    let width = s.heads * s.head_dim;
    let qkv = r.vec(4 + s.rows * s.frames * 3 * width);
    let (cos, sin) = voice_isolator::model::rope_tables(s.capacity, s.head_dim);
    let kv = s.rows * s.heads * s.capacity * s.head_dim;
    let old = r.vec(kv);
    let o0 = r.vec(s.rows * s.heads * s.frames * s.head_dim);
    for rope in [true, false] {
        let s = QkvSplit { rope, ..s };
        both(
            &format!("split rope={rope}, exclusive, compact"),
            2e-5,
            |d| {
                let mut q = d.zeros(s.rows * s.heads * s.frames * s.head_dim);
                let (mut k, mut v) = (up(d, &old), up(d, &old));
                d.split_qkv(
                    &up(d, &qkv),
                    4,
                    s,
                    &mut q,
                    &mut k,
                    &mut v,
                    0,
                    &up(d, &cos),
                    &up(d, &sin),
                );
                let mut o = up(d, &o0);
                d.exclusive(
                    &mut o,
                    s.rows * s.heads,
                    s.frames,
                    s.head_dim,
                    &v,
                    0,
                    s.capacity,
                    s.slot0,
                );
                let (mut kc, mut vc) = (d.clone_tensor(&k), d.clone_tensor(&v));
                d.compact(
                    &mut kc,
                    s.rows * s.heads,
                    s.capacity,
                    s.head_dim,
                    2,
                    6,
                    Some((&up(d, &cos), &up(d, &sin))),
                );
                d.compact(
                    &mut vc,
                    s.rows * s.heads,
                    s.capacity,
                    s.head_dim,
                    2,
                    6,
                    None,
                );
                [q, k, v, o, kc, vc].iter().map(|t| d.download(t)).collect()
            },
        );
    }
    let (batch, tq, tk) = (4, 6, 11);
    let scores = r.vec(batch * tq * tk);
    for mask in [
        Mask {
            causal: false,
            q_offset: 0,
            window: 0,
        },
        Mask {
            causal: true,
            q_offset: 5,
            window: 0,
        },
        Mask {
            causal: true,
            q_offset: 5,
            window: 3,
        },
        Mask {
            causal: true,
            q_offset: 5,
            window: 1,
        },
    ] {
        let out = both(&format!("softmax {mask:?}"), 2e-5, |d| {
            let mut t = up(d, &scores);
            d.masked_softmax(&mut t, batch, tq, tk, mask);
            vec![d.download(&t)]
        });
        for row in 0..batch * tq {
            let i = row % tq;
            let p = &out[0][row * tk..(row + 1) * tk];
            let allowed = |j: usize| {
                (!mask.causal || j <= mask.q_offset + i)
                    && (mask.window == 0 || j + mask.window > mask.q_offset + i)
            };
            assert!(
                (p.iter().sum::<f32>() - 1.0).abs() < 1e-4,
                "row {row} does not sum to one under {mask:?}"
            );
            assert!(
                (0..tk).all(|j| allowed(j) || p[j] == 0.0),
                "a masked key got weight under {mask:?}"
            );
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[test]
fn mamba_operations_match_for_every_shape() {
    let mut r = Rng(4);
    // (kernel, states, frames, carried state): the released shape, a
    // kernel-1 conv, a single frame shorter than the tail, 40 scan states
    for (kernel, states, frames, carried) in [
        (4, 16, 9, false),
        (4, 16, 9, true),
        (1, 16, 5, false),
        (4, 16, 1, true),
        (4, 16, 2, false),
        (3, 40, 7, false),
        (3, 40, 7, true),
    ] {
        let m = MambaDims {
            rows: 3,
            frames,
            inner: 10,
            kernel,
            states,
            dt_rank: 2,
        };
        let need = kernel - 1;
        let xz = r.vec(m.rows * frames * 2 * m.inner);
        let tail = r.vec(m.rows * m.inner * need);
        let (w, b) = (r.vec(m.inner * kernel), r.vec(m.inner));
        let delta = r.positive(m.rows * frames * m.inner);
        let a: Vec<f32> = r.positive(m.inner * states).iter().map(|v| -v).collect();
        let bc = r.vec(m.rows * frames * (m.dt_rank + 2 * states));
        let dd = r.vec(m.inner);
        let state = r.vec(m.rows * m.inner * states);
        let name =
            format!("mamba kernel={kernel} states={states} frames={frames} carried={carried}");
        let out = both(&name, 3e-5, |d| {
            let xzt = up(d, &xz);
            let tail_t = up(d, &tail);
            let (u, new_tail) = d.conv_silu(
                &xzt,
                m,
                (carried && need > 0).then_some(&tail_t),
                &up(d, &w),
                &up(d, &b),
            );
            let state_t = up(d, &state);
            let (y, last) = d.scan(
                &u,
                &up(d, &delta),
                &up(d, &a),
                &up(d, &bc),
                &up(d, &dd),
                &xzt,
                carried.then_some(&state_t),
                m,
            );
            vec![
                d.download(&u),
                d.download(&new_tail),
                d.download(&y),
                d.download(&last),
            ]
        });
        // the conv against its definition
        let hist = |row: usize, c: usize, p: isize| -> f32 {
            if p >= 0 {
                xz[(row * frames + p as usize) * 2 * m.inner + c]
            } else if carried {
                tail[(row * m.inner + c) * need + (need as isize + p) as usize]
            } else {
                0.0
            }
        };
        let mut u = vec![0f32; m.rows * frames * m.inner];
        for row in 0..m.rows {
            for c in 0..m.inner {
                for t in 0..frames {
                    let acc: f32 = b[c]
                        + (0..kernel)
                            .map(|j| {
                                w[c * kernel + j]
                                    * hist(row, c, t as isize + j as isize - need as isize)
                            })
                            .sum::<f32>();
                    u[(row * frames + t) * m.inner + c] = silu(acc);
                }
                for j in 0..need {
                    let want = hist(row, c, frames as isize - need as isize + j as isize);
                    assert_eq!(out[1][(row * m.inner + c) * need + j], want, "{name}: tail");
                }
            }
        }
        close(&format!("{name}: conv reference"), &out[0], &u, 2e-5);
        // the scan against the frame-by-frame recurrence
        let ld = m.dt_rank + 2 * states;
        let mut y = vec![0f32; u.len()];
        for row in 0..m.rows {
            for c in 0..m.inner {
                let mut h: Vec<f32> = if carried {
                    state[(row * m.inner + c) * states..][..states].to_vec()
                } else {
                    vec![0.0; states]
                };
                for t in 0..frames {
                    let at = (row * frames + t) * m.inner + c;
                    let line = &bc[(row * frames + t) * ld..];
                    let mut acc = 0f32;
                    for n in 0..states {
                        h[n] = (delta[at] * a[c * states + n]).exp() * h[n]
                            + delta[at] * u[at] * line[m.dt_rank + n];
                        acc += h[n] * line[m.dt_rank + states + n];
                    }
                    y[at] = (acc + u[at] * dd[c])
                        * silu(xz[(row * frames + t) * 2 * m.inner + m.inner + c]);
                }
                close(
                    &format!("{name}: last state"),
                    &out[3][(row * m.inner + c) * states..][..states],
                    &h,
                    3e-5,
                );
            }
        }
        close(&format!("{name}: scan reference"), &out[2], &y, 3e-5);
    }
}

#[test]
fn a_second_device_and_another_thread_use_their_own_gpu() {
    let Some(first) = gpu() else { return };
    // the same index gives the same shared device
    let again = Device::parse(Some("rocm:0")).unwrap();
    let data: Vec<f32> = (0..1000).map(|i| i as f32).collect();
    let t = first.upload(&data);
    assert_eq!(again.download(&t), data);
    // work from another thread lands on the same device
    let moved = first.clone();
    let from_thread = std::thread::spawn(move || {
        let mut x = moved.upload(&[1.0, 2.0, 3.0, 4.0]);
        moved.gelu(&mut x, 0, 4);
        moved.download(&x)
    })
    .join()
    .unwrap();
    let mut x = first.upload(&[1.0, 2.0, 3.0, 4.0]);
    first.gelu(&mut x, 0, 4);
    assert_eq!(first.download(&x), from_thread);
    // a second GPU, when there is one, does not disturb the first
    if let Ok(second) = Device::parse(Some("rocm:1")) {
        let other = second.upload(&[5.0, 6.0]);
        let mut y = first.upload(&[1.0, 2.0, 3.0, 4.0]);
        first.gelu(&mut y, 0, 4);
        assert_eq!(first.download(&y), from_thread);
        assert_eq!(second.download(&other), vec![5.0, 6.0]);
    } else {
        eprintln!("SKIP the two-GPU check: there is no rocm:1");
    }
}
