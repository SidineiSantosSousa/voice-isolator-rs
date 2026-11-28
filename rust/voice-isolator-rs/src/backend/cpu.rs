//! The CPU backend: the same operations as the HIP kernels, in plain Rust,
//! parallel over rows with rayon. Reductions accumulate in f64.

use rayon::prelude::*;

use super::{Gemm, MambaDims, Mask, Mat, QkvSplit, Tensor};

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: every parallel task writes a disjoint region of the buffer behind
// the pointer (its own rows or its own batch entry), and the buffer outlives
// the parallel loop that uses it.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[derive(Clone, Copy)]
struct SendConst(*const f32);
// SAFETY: read-only access to buffers that outlive the parallel loop.
unsafe impl Send for SendConst {}
unsafe impl Sync for SendConst {}

/// One single-threaded sgemm call on raw operands.
///
/// SAFETY (caller): `a`, `b` and `c` address matrices of the given shapes
/// and strides inside live buffers, and `c` is not aliased by `a` or `b`.
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_raw(
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    let (rsb, csb) = if trans_b {
        (1, ldb as isize)
    } else {
        (ldb as isize, 1)
    };
    // SAFETY: forwarded from the caller's contract.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            alpha,
            a,
            lda as isize,
            1,
            b,
            rsb,
            csb,
            beta,
            c,
            ldc as isize,
            1,
        );
    }
}

pub fn gemm(g: Gemm, a: Mat, b: Mat, c: &mut Tensor, coff: usize, ldc: usize) {
    let (b_rows, b_cols) = if g.trans_b { (g.n, g.k) } else { (g.k, g.n) };
    let a_end = a.off + (g.batch - 1) * g.stride_a + (g.m - 1) * a.ld + g.k;
    let b_end = b.off + (g.batch - 1) * g.stride_b + (b_rows - 1) * b.ld + b_cols;
    let c_end = coff + (g.batch - 1) * g.stride_c + (g.m - 1) * ldc + g.n;
    assert!(
        a_end <= a.t.len && b_end <= b.t.len && c_end <= c.len,
        "gemm operand out of range"
    );
    if g.k == 0 {
        let cs = c.cpu_mut();
        for bi in 0..g.batch {
            for i in 0..g.m {
                let row = coff + bi * g.stride_c + i * ldc;
                for v in &mut cs[row..row + g.n] {
                    *v *= g.beta;
                }
            }
        }
        return;
    }
    let ap = SendConst(a.t.cpu().as_ptr());
    let bp = SendConst(b.t.cpu().as_ptr());
    let cp = SendPtr(c.cpu_mut().as_mut_ptr());
    if g.batch > 1 {
        (0..g.batch).into_par_iter().for_each(|bi| {
            let (ap, bp, cp) = (ap, bp, cp);
            // SAFETY: the asserts above bound every batch entry inside its
            // buffer; each task writes only its own C entry.
            unsafe {
                sgemm_raw(
                    g.trans_b,
                    g.m,
                    g.n,
                    g.k,
                    g.alpha,
                    ap.0.add(a.off + bi * g.stride_a),
                    a.ld,
                    bp.0.add(b.off + bi * g.stride_b),
                    b.ld,
                    g.beta,
                    cp.0.add(coff + bi * g.stride_c),
                    ldc,
                );
            }
        });
        return;
    }
    let threads = rayon::current_num_threads().max(1);
    let work = g.m * g.n * g.k;
    let chunk = if work < 1 << 18 {
        g.m
    } else {
        g.m.div_ceil(threads * 2).max(8)
    };
    let chunks: Vec<usize> = (0..g.m).step_by(chunk).collect();
    chunks.into_par_iter().for_each(|start| {
        let (ap, bp, cp) = (ap, bp, cp);
        let rows = chunk.min(g.m - start);
        // SAFETY: rows [start, start + rows) of A and C lie inside the bounds
        // asserted above; each task writes only its own rows of C.
        unsafe {
            sgemm_raw(
                g.trans_b,
                rows,
                g.n,
                g.k,
                g.alpha,
                ap.0.add(a.off + start * a.ld),
                a.ld,
                bp.0.add(b.off),
                b.ld,
                g.beta,
                cp.0.add(coff + start * ldc),
                ldc,
            );
        }
    });
}

/// `bias` holds one row of `cols` values per group of `group` rows.
pub fn add_bias(
    x: &mut [f32],
    off: usize,
    rows: usize,
    cols: usize,
    ld: usize,
    group: usize,
    bias: &[f32],
) {
    let x = &mut x[off..off + (rows - 1) * ld + cols];
    x.par_chunks_mut(ld).enumerate().for_each(|(r, row)| {
        let b = &bias[(r / group) * cols..][..cols];
        for (v, b) in row[..cols].iter_mut().zip(b) {
            *v += *b;
        }
    });
}

/// `w` and `b` hold one row of `cols` values per group of `group` rows.
#[allow(clippy::too_many_arguments)]
pub fn layernorm(
    x: &[f32],
    xoff: usize,
    out: &mut [f32],
    ooff: usize,
    rows: usize,
    cols: usize,
    group: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
) {
    let x = &x[xoff..xoff + rows * cols];
    let out = &mut out[ooff..ooff + rows * cols];
    out.par_chunks_mut(cols)
        .zip(x.par_chunks(cols))
        .enumerate()
        .for_each(|(r, (o, xr))| {
            let w = &w[(r / group) * cols..][..cols];
            let b = &b[(r / group) * cols..][..cols];
            let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
            let var = xr.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / cols as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            let mean = mean as f32;
            let inv = inv as f32;
            for i in 0..cols {
                o[i] = (xr[i] - mean) * inv * w[i] + b[i];
            }
        });
}

pub fn gelu_scalar(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

pub fn gelu(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|c| {
        for v in c {
            *v = gelu_scalar(*v);
        }
    });
}

pub fn add(x: &mut [f32], y: &[f32]) {
    x.par_chunks_mut(4096)
        .zip(y.par_chunks(4096))
        .for_each(|(a, b)| {
            for (u, v) in a.iter_mut().zip(b) {
                *u += *v;
            }
        });
}

pub fn film(x: &mut [f32], rows: usize, cols: usize, scale: &[f32], shift: &[f32]) {
    x[..rows * cols].par_chunks_mut(cols).for_each(|row| {
        for i in 0..cols {
            row[i] = row[i] * (1.0 + scale[i]) + shift[i];
        }
    });
}

pub fn transpose12(src: &[f32], dst: &mut [f32], _a: usize, b: usize, c: usize, w: usize) {
    dst.par_chunks_mut(b * w).enumerate().for_each(|(ac, out)| {
        let (ai, ci) = (ac / c, ac % c);
        for bi in 0..b {
            let s = ((ai * b + bi) * c + ci) * w;
            out[bi * w..(bi + 1) * w].copy_from_slice(&src[s..s + w]);
        }
    });
}

pub fn flip_time(src: &[f32], dst: &mut [f32], rows: usize, t: usize, w: usize) {
    let _ = rows;
    dst.par_chunks_mut(t * w)
        .zip(src.par_chunks(t * w))
        .for_each(|(o, s)| {
            for i in 0..t {
                o[i * w..(i + 1) * w].copy_from_slice(&s[(t - 1 - i) * w..(t - i) * w]);
            }
        });
}

#[allow(clippy::too_many_arguments)]
pub fn split_qkv(
    qkv: &[f32],
    qoff: usize,
    s: QkvSplit,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    kvoff: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let (h, d, t) = (s.heads, s.head_dim, s.frames);
    let width = h * d;
    let half = d / 2;
    let rope = |x: &[f32], out: &mut [f32], pos: usize| {
        if s.rope {
            for i in 0..half {
                let (c, sn) = (cos[pos * half + i], sin[pos * half + i]);
                let (x1, x2) = (x[i], x[i + half]);
                out[i] = x1 * c - x2 * sn;
                out[i + half] = x1 * sn + x2 * c;
            }
        } else {
            out.copy_from_slice(x);
        }
    };
    let qp = SendPtr(q.as_mut_ptr());
    let kp = SendPtr(k.as_mut_ptr());
    let vp = SendPtr(v.as_mut_ptr());
    let (qlen, klen) = (q.len(), k.len());
    assert!(s.rows * h * t * d <= qlen);
    assert!(kvoff + s.rows * h * s.capacity * d <= klen && s.slot0 + t <= s.capacity);
    (0..s.rows * h).into_par_iter().for_each(|rh| {
        let (qp, kp, vp) = (qp, kp, vp);
        let (r, hh) = (rh / h, rh % h);
        for ti in 0..t {
            let base = qoff + (r * t + ti) * 3 * width + hh * d;
            let pos = s.slot0 + ti;
            // SAFETY: (row, head) pairs own disjoint regions of q, k and v,
            // all within the bounds asserted above.
            unsafe {
                let qd = std::slice::from_raw_parts_mut(qp.0.add((rh * t + ti) * d), d);
                rope(&qkv[base..base + d], qd, pos);
                let kslot = kvoff + (rh * s.capacity + pos) * d;
                let kd = std::slice::from_raw_parts_mut(kp.0.add(kslot), d);
                rope(&qkv[base + width..base + width + d], kd, pos);
                let vd = std::slice::from_raw_parts_mut(vp.0.add(kslot), d);
                vd.copy_from_slice(&qkv[base + 2 * width..base + 2 * width + d]);
            }
        }
    });
}

pub fn allowed(mask: Mask, i: usize, j: usize) -> bool {
    let q = mask.q_offset + i;
    if mask.causal && j > q {
        return false;
    }
    if mask.window > 0 && j + mask.window <= q {
        return false;
    }
    true
}

pub fn masked_softmax(s: &mut [f32], batch: usize, tq: usize, tk: usize, mask: Mask) {
    s[..batch * tq * tk]
        .par_chunks_mut(tk)
        .enumerate()
        .for_each(|(row, x)| {
            let i = row % tq;
            let mut max = f32::NEG_INFINITY;
            for (j, v) in x.iter().enumerate() {
                if allowed(mask, i, j) && *v > max {
                    max = *v;
                }
            }
            let mut sum = 0f64;
            for (j, v) in x.iter_mut().enumerate() {
                if allowed(mask, i, j) {
                    *v = (*v - max).exp();
                    sum += *v as f64;
                } else {
                    *v = 0.0;
                }
            }
            let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
            for v in x.iter_mut() {
                *v *= inv;
            }
        });
}

#[allow(clippy::too_many_arguments)]
pub fn exclusive(
    o: &mut [f32],
    bh: usize,
    t: usize,
    d: usize,
    v: &[f32],
    voff: usize,
    capacity: usize,
    slot0: usize,
) {
    o[..bh * t * d]
        .par_chunks_mut(d)
        .enumerate()
        .for_each(|(idx, out)| {
            let (b, ti) = (idx / t, idx % t);
            let vs = &v[voff + (b * capacity + slot0 + ti) * d..][..d];
            let mut ov = 0f64;
            let mut vv = 0f64;
            for i in 0..d {
                ov += out[i] as f64 * vs[i] as f64;
                vv += vs[i] as f64 * vs[i] as f64;
            }
            let coef = (ov / vv.max(1e-6)) as f32;
            for i in 0..d {
                out[i] -= coef * vs[i];
            }
        });
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn conv_silu(
    xz: &[f32],
    m: MambaDims,
    tail: Option<&[f32]>,
    w: &[f32],
    b: &[f32],
    out: &mut [f32],
    new_tail: &mut [f32],
) {
    let (t, inner, k) = (m.frames, m.inner, m.kernel);
    let need = k - 1;
    if need == 0 {
        // kernel 1: no history and no tail; out = silu(b + w * u)
        out.par_chunks_mut(t * inner)
            .enumerate()
            .for_each(|(r, o)| {
                for ti in 0..t {
                    for c in 0..inner {
                        o[ti * inner + c] = silu(b[c] + w[c] * xz[(r * t + ti) * 2 * inner + c]);
                    }
                }
            });
        return;
    }
    out.par_chunks_mut(t * inner)
        .zip(new_tail.par_chunks_mut(inner * need))
        .enumerate()
        .for_each(|(r, (o, nt))| {
            let hist = |c: usize, p: isize| -> f32 {
                if p < 0 {
                    match tail {
                        Some(tl) => tl[(r * inner + c) * need + (need as isize + p) as usize],
                        None => 0.0,
                    }
                } else {
                    xz[(r * t + p as usize) * 2 * inner + c]
                }
            };
            for c in 0..inner {
                for ti in 0..t {
                    let mut acc = b[c];
                    for j in 0..k {
                        acc += w[c * k + j] * hist(c, ti as isize + j as isize - need as isize);
                    }
                    o[ti * inner + c] = silu(acc);
                }
                for j in 0..need {
                    nt[c * need + j] = hist(c, t as isize - need as isize + j as isize);
                }
            }
        });
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

pub fn softplus_bias(x: &mut [f32], rows: usize, cols: usize, bias: &[f32]) {
    x[..rows * cols].par_chunks_mut(cols).for_each(|row| {
        for (v, b) in row.iter_mut().zip(bias) {
            *v = softplus(*v + *b);
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn scan(
    u: &[f32],
    delta: &[f32],
    a: &[f32],
    bc: &[f32],
    d: &[f32],
    xz: &[f32],
    state: Option<&[f32]>,
    m: MambaDims,
    y: &mut [f32],
    last: &mut [f32],
) {
    let (t, inner, ns) = (m.frames, m.inner, m.states);
    let ld = m.dt_rank + 2 * ns;
    y.par_chunks_mut(t * inner)
        .zip(last.par_chunks_mut(inner * ns))
        .enumerate()
        .for_each(|(r, (yr, lr))| {
            let mut h = vec![0f32; ns];
            for c in 0..inner {
                match state {
                    Some(st) => h.copy_from_slice(&st[(r * inner + c) * ns..][..ns]),
                    None => h.iter_mut().for_each(|v| *v = 0.0),
                }
                let rate = &a[c * ns..(c + 1) * ns];
                for ti in 0..t {
                    let at = (r * t + ti) * inner + c;
                    let row = (r * t + ti) * ld;
                    let step = delta[at];
                    let x = u[at];
                    let drive = step * x;
                    let bb = &bc[row + m.dt_rank..row + m.dt_rank + ns];
                    let cc = &bc[row + m.dt_rank + ns..row + m.dt_rank + 2 * ns];
                    let mut out = 0f32;
                    for n in 0..ns {
                        h[n] = (step * rate[n]).exp() * h[n] + drive * bb[n];
                        out += h[n] * cc[n];
                    }
                    out += x * d[c];
                    let g = xz[(r * t + ti) * 2 * inner + inner + c];
                    yr[ti * inner + c] = out * silu(g);
                }
                lr[c * ns..(c + 1) * ns].copy_from_slice(&h);
            }
        });
}

#[allow(clippy::too_many_arguments)]
pub fn compact(
    src: &[f32],
    dst: &mut [f32],
    bh: usize,
    capacity: usize,
    d: usize,
    shift: usize,
    keep: usize,
    table: Option<(&[f32], &[f32])>,
) {
    let half = d / 2;
    dst[..bh * capacity * d]
        .par_chunks_mut(capacity * d)
        .enumerate()
        .for_each(|(b, out)| {
            for s in 0..keep {
                let x = &src[(b * capacity + shift + s) * d..][..d];
                let o = &mut out[s * d..(s + 1) * d];
                match table {
                    Some((cos, sin)) => {
                        for i in 0..half {
                            let (c, sn) = (cos[shift * half + i], -sin[shift * half + i]);
                            let (x1, x2) = (x[i], x[i + half]);
                            o[i] = x1 * c - x2 * sn;
                            o[i + half] = x1 * sn + x2 * c;
                        }
                    }
                    None => o.copy_from_slice(x),
                }
            }
        });
}
