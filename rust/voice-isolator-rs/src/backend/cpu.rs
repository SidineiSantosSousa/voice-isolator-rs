//! The CPU backend: the same operations as the HIP kernels, in plain Rust,
//! parallel over rows with rayon. Reductions accumulate in f64.

use rayon::prelude::*;

use super::{DfnAct, DfnConv, Gemm, MambaDims, Mask, Mat, QkvSplit, Tensor};

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: every parallel task writes a disjoint region of the buffer behind
// the pointer (its own rows or its own batch entry), and the buffer outlives
// the parallel loop that uses it.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[derive(Clone, Copy)]
struct SendConst(*const f32);
/// Sets the worker threads of the CPU backend, once: one per physical core.
/// The work is floating-point arithmetic that fills a core's vector units, so
/// the second hardware thread of a core adds contention, not throughput
/// (measured: 8 threads 8.1 s, 16 threads 9.5 s for the same stream on an
/// 8-core CPU). `RAYON_NUM_THREADS` still decides when it is set.
pub fn init_threads() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("RAYON_NUM_THREADS").is_some()
            || !super::levers::get().cpu_physical_threads
        {
            return;
        }
        // an error means the pool already exists: it keeps its size
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(num_cpus::get_physical().max(1))
            .build_global();
    });
}

// SAFETY: read-only access to buffers that outlive the parallel loop.
unsafe impl Send for SendConst {}
unsafe impl Sync for SendConst {}

/// The fewest pieces of `len` values a task of a simple element-wise loop
/// should take: enough for about 32 thousand values. A piece of a few hundred
/// values costs less to compute than to hand to another thread, and a
/// stream's block is made of such pieces.
fn grain(len: usize) -> usize {
    if super::levers::get().cpu_coarse_tasks {
        (32_768 / len.max(1)).max(1)
    } else {
        1
    }
}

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
    let _probe = if super::profile::enabled() {
        super::profile::scope(&format!(
            "cpu gemm batch {} m {} n {} k {}",
            g.batch, g.m, g.n, g.k
        ))
    } else {
        super::profile::scope("")
    };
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
    if g.batch > 1 && g.m <= 16 && super::levers::get().cpu_gemm_crate {
        // a batch of products with a few rows each (a stream's attention):
        // the `gemm` crate's kernel was faster for these too
        let (rsb, csb) = if g.trans_b {
            (1, b.ld as isize)
        } else {
            (b.ld as isize, 1)
        };
        (0..g.batch).into_par_iter().for_each(|bi| {
            let (ap, bp, cp) = (ap, bp, cp);
            // SAFETY: the asserts above bound every batch entry inside its
            // buffer; each task writes only its own C entry.
            unsafe {
                gemm::gemm(
                    g.m,
                    g.n,
                    g.k,
                    cp.0.add(coff + bi * g.stride_c),
                    1,
                    ldc as isize,
                    g.beta != 0.0,
                    ap.0.add(a.off + bi * g.stride_a),
                    1,
                    a.ld as isize,
                    bp.0.add(b.off + bi * g.stride_b),
                    csb,
                    rsb,
                    g.beta,
                    g.alpha,
                    false,
                    false,
                    false,
                    gemm::Parallelism::None,
                );
            }
        });
        return;
    }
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
    if super::levers::get().cpu_gemm_crate && work >= 1 << 18 && (g.n > g.m || g.m <= 512) {
        // A few rows against a wide weight (a stream's block) go to the `gemm`
        // crate, which cuts the product between the threads itself and is
        // faster there; with many rows (a whole chunk offline) it measured
        // slightly slower than the row split below, which stays. The crate
        // computes dst = alpha * dst + beta * lhs * rhs: its alpha is this beta.
        let (rsb, csb) = if g.trans_b {
            (1, b.ld as isize)
        } else {
            (b.ld as isize, 1)
        };
        // SAFETY: the operands were checked against their buffers above.
        unsafe {
            gemm::gemm(
                g.m,
                g.n,
                g.k,
                cp.0.add(coff),
                1,
                ldc as isize,
                g.beta != 0.0,
                ap.0.add(a.off),
                1,
                a.ld as isize,
                bp.0.add(b.off),
                csb,
                rsb,
                g.beta,
                g.alpha,
                false,
                false,
                false,
                gemm::Parallelism::Rayon(0),
            );
        }
        return;
    }
    // Each task hands its operands to a single-threaded product that copies
    // ("packs") both of them first. Splitting the rows of A makes every task
    // pack the whole of B; splitting the columns of the result makes every
    // task pack the whole of A. The split goes along the larger of the two,
    // so the larger matrix is packed once in all: a stream's block is a few
    // rows of A against a wide weight, and split by rows it spent its time
    // packing that weight again for every eight rows.
    if super::levers::get().cpu_split_columns && work >= 1 << 18 && g.n > g.m {
        // one piece per thread: fewer left threads idle, more (32, 64) were slower
        let chunk = g.n.div_ceil(threads).next_multiple_of(8).max(16);
        let starts: Vec<usize> = (0..g.n).step_by(chunk).collect();
        starts.into_par_iter().for_each(|start| {
            let (ap, bp, cp) = (ap, bp, cp);
            let cols = chunk.min(g.n - start);
            // with B used transposed its rows are the result's columns
            let b_step = if g.trans_b { start * b.ld } else { start };
            // SAFETY: columns [start, start + cols) of the result and the
            // matching part of B lie inside the bounds asserted above; each
            // task writes only its own columns of C.
            unsafe {
                sgemm_raw(
                    g.trans_b,
                    g.m,
                    cols,
                    g.k,
                    g.alpha,
                    ap.0.add(a.off),
                    a.ld,
                    bp.0.add(b.off + b_step),
                    b.ld,
                    g.beta,
                    cp.0.add(coff + start),
                    ldc,
                );
            }
        });
        return;
    }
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
    let _probe = super::profile::scope("cpu add_bias");
    let x = &mut x[off..off + (rows - 1) * ld + cols];
    x.par_chunks_mut(ld)
        .enumerate()
        .with_min_len(grain(cols))
        .for_each(|(r, row)| {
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
    let _probe = super::profile::scope("cpu layernorm");
    let x = &x[xoff..xoff + rows * cols];
    let out = &mut out[ooff..ooff + rows * cols];
    out.par_chunks_mut(cols)
        .zip(x.par_chunks(cols))
        .enumerate()
        .with_min_len(grain(cols))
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
    let _probe = super::profile::scope("cpu gelu");
    x.par_chunks_mut(4096).for_each(|c| {
        for v in c {
            *v = gelu_scalar(*v);
        }
    });
}

pub fn add(x: &mut [f32], y: &[f32]) {
    let _probe = super::profile::scope("cpu add");
    x.par_chunks_mut(4096)
        .zip(y.par_chunks(4096))
        .with_min_len(grain(4096))
        .for_each(|(a, b)| {
            for (u, v) in a.iter_mut().zip(b) {
                *u += *v;
            }
        });
}

pub fn film(x: &mut [f32], rows: usize, cols: usize, scale: &[f32], shift: &[f32]) {
    let _probe = super::profile::scope("cpu film");
    x[..rows * cols]
        .par_chunks_mut(cols)
        .with_min_len(grain(cols))
        .for_each(|row| {
            for i in 0..cols {
                row[i] = row[i] * (1.0 + scale[i]) + shift[i];
            }
        });
}

pub fn transpose12(src: &[f32], dst: &mut [f32], _a: usize, b: usize, c: usize, w: usize) {
    let _probe = super::profile::scope("cpu transpose12");
    dst.par_chunks_mut(b * w)
        .enumerate()
        .with_min_len(grain(b * w))
        .for_each(|(ac, out)| {
            let (ai, ci) = (ac / c, ac % c);
            for bi in 0..b {
                let s = ((ai * b + bi) * c + ci) * w;
                out[bi * w..(bi + 1) * w].copy_from_slice(&src[s..s + w]);
            }
        });
}

pub fn flip_time(src: &[f32], dst: &mut [f32], rows: usize, t: usize, w: usize) {
    let _probe = super::profile::scope("cpu flip_time");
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
    let _probe = super::profile::scope("cpu split_qkv");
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
    let _probe = super::profile::scope("cpu masked_softmax");
    s[..batch * tq * tk]
        .par_chunks_mut(tk)
        .enumerate()
        .with_min_len(grain(tk))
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
    let _probe = super::profile::scope("cpu exclusive");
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

/// `silu` over a slice through `exp_approx`, in a form the compiler
/// vectorises.
#[inline(always)]
fn silu_slice(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + exp_approx(-*v);
    }
}

/// `silu_slice` compiled for AVX2 and FMA.
///
/// SAFETY (caller): the processor has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_slice_avx2(x: &mut [f32]) {
    silu_slice(x)
}

/// `silu` of every value of `x`, vectorised when `vector`.
fn silu_in_place(x: &mut [f32], vector: bool) {
    #[cfg(target_arch = "x86_64")]
    if vector {
        // SAFETY: `vector` comes from `vector_scan`, which found AVX2 and FMA.
        unsafe { silu_slice_avx2(x) };
        return;
    }
    let _ = vector;
    for v in x {
        *v = silu(*v);
    }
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
    let _probe = super::profile::scope("cpu conv_silu");
    let (t, inner, k) = (m.frames, m.inner, m.kernel);
    let need = k - 1;
    let vector = vector_scan();
    if need == 0 {
        // kernel 1: no history and no tail; out = silu(b + w * u)
        out.par_chunks_mut(t * inner)
            .enumerate()
            .for_each(|(r, o)| {
                for ti in 0..t {
                    for c in 0..inner {
                        o[ti * inner + c] = b[c] + w[c] * xz[(r * t + ti) * 2 * inner + c];
                    }
                }
                silu_in_place(o, vector);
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
                    o[ti * inner + c] = acc;
                }
                for j in 0..need {
                    nt[c * need + j] = hist(c, t as isize - need as isize + j as isize);
                }
            }
            silu_in_place(o, vector);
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
    let _probe = super::profile::scope("cpu softplus_bias");
    x[..rows * cols].par_chunks_mut(cols).for_each(|row| {
        for (v, b) in row.iter_mut().zip(bias) {
            *v = softplus(*v + *b);
        }
    });
}

/// e^x in a form the compiler turns into vector instructions: the classic
/// reduction x = n ln 2 + r with a degree-five polynomial in r (the Cephes
/// single-precision coefficients). It agrees with the library's `exp` to a
/// couple of units in the last place; arguments are clamped to the range
/// where the result is a normal float.
#[inline(always)]
fn exp_approx(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    let x = x.clamp(-87.0, 88.0);
    let n = (x * LOG2E + 0.5).floor();
    let r = x - n * LN2_HI - n * LN2_LO;
    let p = ((((1.987_569_1e-4 * r + 1.398_2e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
        + 1.666_666_5e-1)
        * r
        + 0.5;
    let e = p * r * r + r + 1.0;
    e * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

/// The read-only operands of a scan.
#[derive(Clone, Copy)]
struct ScanIn<'a> {
    u: &'a [f32],
    delta: &'a [f32],
    a: &'a [f32],
    bc: &'a [f32],
    d: &'a [f32],
    xz: &'a [f32],
    state: Option<&'a [f32]>,
    m: MambaDims,
}

/// The scan of channels `[c0, c1)` of row `r`: the recurrence over time of
/// each channel's states. `fast` computes the decays of a channel's states
/// together through `exp_approx`; the sum over the states is in the plain
/// order either way.
///
/// SAFETY (caller): `y` addresses [rows, frames, inner] and `last` [rows,
/// inner, states]; no other task writes channels `[c0, c1)` of row `r`.
#[inline(always)]
unsafe fn scan_cells(
    s: ScanIn,
    r: usize,
    c0: usize,
    c1: usize,
    y: *mut f32,
    last: *mut f32,
    fast: bool,
) {
    let (t, inner, ns) = (s.m.frames, s.m.inner, s.m.states);
    let ld = s.m.dt_rank + 2 * ns;
    let mut h = vec![0f32; ns];
    let mut decay = vec![0f32; ns];
    for c in c0..c1 {
        match s.state {
            Some(st) => h.copy_from_slice(&st[(r * inner + c) * ns..][..ns]),
            None => h.iter_mut().for_each(|v| *v = 0.0),
        }
        let rate = &s.a[c * ns..(c + 1) * ns];
        for ti in 0..t {
            let at = (r * t + ti) * inner + c;
            let row = (r * t + ti) * ld;
            let step = s.delta[at];
            let x = s.u[at];
            let drive = step * x;
            let bb = &s.bc[row + s.m.dt_rank..row + s.m.dt_rank + ns];
            let cc = &s.bc[row + s.m.dt_rank + ns..row + s.m.dt_rank + 2 * ns];
            if fast {
                for (dv, rv) in decay.iter_mut().zip(rate) {
                    *dv = exp_approx(step * rv);
                }
            } else {
                for (dv, rv) in decay.iter_mut().zip(rate) {
                    *dv = (step * rv).exp();
                }
            }
            for ((hv, dv), bv) in h.iter_mut().zip(&decay).zip(bb) {
                *hv = dv * *hv + drive * bv;
            }
            let mut out = 0f32;
            for (hv, cv) in h.iter().zip(cc) {
                out += hv * cv;
            }
            out += x * s.d[c];
            let g = s.xz[(r * t + ti) * 2 * inner + inner + c];
            // SAFETY: inside [rows, frames, inner], in this task's channels.
            unsafe { *y.add(at) = out * silu(g) };
        }
        // SAFETY: inside [rows, inner, states], in this task's channels.
        unsafe { std::ptr::copy_nonoverlapping(h.as_ptr(), last.add((r * inner + c) * ns), ns) };
    }
}

/// `scan_cells` with the fast exponential, compiled for AVX2 and FMA.
///
/// SAFETY (caller): as `scan_cells`, and the processor has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scan_cells_avx2(s: ScanIn, r: usize, c0: usize, c1: usize, y: *mut f32, last: *mut f32) {
    // SAFETY: forwarded from the caller's contract.
    unsafe { scan_cells(s, r, c0, c1, y, last, true) }
}

/// Whether the vector form of the scan is used: the lever, and a processor
/// with AVX2 and FMA.
fn vector_scan() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        super::levers::get().cpu_fast_exp
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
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
    let _probe = super::profile::scope("cpu scan");
    let (t, inner, ns) = (m.frames, m.inner, m.states);
    let rows = y.len() / (t * inner).max(1);
    assert!(
        y.len() == rows * t * inner && last.len() >= rows * inner * ns,
        "scan buffers do not match the dimensions"
    );
    let s = ScanIn {
        u,
        delta,
        a,
        bc,
        d,
        xz,
        state,
        m,
    };
    let vector = vector_scan();
    // The channels of a row are independent, so the work is cut by row and
    // by runs of channels: a stream's scan along the bands has only as many
    // rows as the block has frames, and cut by rows alone it kept a few
    // threads busy and the rest idle.
    let run = if super::levers::get().cpu_scan_channels {
        64.min(inner).max(1)
    } else {
        inner.max(1)
    };
    let runs = inner.div_ceil(run);
    let (yp, lp) = (SendPtr(y.as_mut_ptr()), SendPtr(last.as_mut_ptr()));
    (0..rows * runs).into_par_iter().for_each(|task| {
        let (yp, lp) = (yp, lp);
        let (r, c0) = (task / runs, (task % runs) * run);
        let c1 = (c0 + run).min(inner);
        #[cfg(target_arch = "x86_64")]
        if vector {
            // SAFETY: the buffers were checked above, each task has its own
            // channels of its own row, and `vector_scan` found AVX2 and FMA.
            unsafe { scan_cells_avx2(s, r, c0, c1, yp.0, lp.0) };
            return;
        }
        // SAFETY: the buffers were checked above and each task has its own
        // channels of its own row.
        unsafe { scan_cells(s, r, c0, c1, yp.0, lp.0, vector) };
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
    let _probe = super::profile::scope("cpu compact");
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

// ---------------------------------------------------------------------------
// DeepFilterNet3's operations (`dfn_net.rs`), as plain loops: the reference
// the GPU kernels of the same names are checked against. One frame is a few
// million products, so nothing here is parallel.

fn dfn_act(v: f32, act: DfnAct) -> f32 {
    match act {
        DfnAct::None => v,
        DfnAct::Relu => v.max(0.0),
        DfnAct::Sigmoid => 1.0 / (1.0 + (-v).exp()),
        DfnAct::Tanh => v.tanh(),
    }
}

/// See `kernels.hip`: `dfn_conv`.
pub fn dfn_conv(x: &[f32], t0: usize, w: &[f32], b: Option<&[f32]>, s: DfnConv, y: &mut [f32]) {
    let fout = s.fout();
    let pad = (s.kf - 1) / 2;
    let frame = s.inp_g * s.groups * s.fin;
    let out_g = s.out / s.groups;
    for o in 0..s.out {
        let g = o / out_g;
        for f in 0..fout {
            let mut acc = b.map_or(0.0, |b| b[o]);
            for t in 0..s.kt {
                let xs = &x[((t0 + t) % s.kt) * frame..][..frame];
                for ci in 0..s.inp_g {
                    let xc = &xs[(g * s.inp_g + ci) * s.fin..][..s.fin];
                    let wr = &w[((o * s.inp_g + ci) * s.kt + t) * s.kf..][..s.kf];
                    for (k, wv) in wr.iter().enumerate() {
                        let p = (f * s.stride + k) as isize - pad as isize;
                        if p >= 0 && (p as usize) < s.fin {
                            acc += wv * xc[p as usize];
                        }
                    }
                }
            }
            y[o * fout + f] = dfn_act(acc, s.act);
        }
    }
}

/// See `kernels.hip`: `dfn_convt`.
pub fn dfn_convt(x: &[f32], w: &[f32], ch: usize, fin: usize, y: &mut [f32]) {
    let fout = 2 * fin;
    for c in 0..ch {
        for j in 0..fout {
            let mut acc = 0f32;
            for k in 0..3 {
                let n = j as isize + 1 - k as isize;
                if n >= 0 && n % 2 == 0 && ((n / 2) as usize) < fin {
                    acc += w[c * 3 + k] * x[c * fin + (n / 2) as usize];
                }
            }
            y[c * fout + j] = acc;
        }
    }
}

/// See `kernels.hip`: `dfn_grouped`.
pub fn dfn_grouped(
    x: &[f32],
    w: &[f32],
    groups: usize,
    inp: usize,
    out: usize,
    act: DfnAct,
    y: &mut [f32],
) {
    for g in 0..groups {
        let xg = &x[g * inp..(g + 1) * inp];
        let wg = &w[g * inp * out..(g + 1) * inp * out];
        for h in 0..out {
            let (mut a0, mut a1) = (0f32, 0f32);
            let mut j = 0;
            while j + 1 < inp {
                a0 += xg[j] * wg[j * out + h];
                a1 += xg[j + 1] * wg[(j + 1) * out + h];
                j += 2;
            }
            if j < inp {
                a0 += xg[j] * wg[j * out + h];
            }
            y[g * out + h] = dfn_act(a0 + a1, act);
        }
    }
}

/// See `kernels.hip`: `dfn_affine` (the sum in `dtln_column`'s order).
pub fn dfn_affine(x: &[f32], w: &[f32], b: &[f32], inp: usize, out: usize, y: &mut [f32]) {
    for o in 0..out {
        let mut a = [0f32; 4];
        let mut j = 0;
        while j + 3 < inp {
            for (u, lane) in a.iter_mut().enumerate() {
                *lane += w[(j + u) * out + o] * x[j + u];
            }
            j += 4;
        }
        while j < inp {
            a[0] += w[j * out + o] * x[j];
            j += 1;
        }
        y[o] = b[o] + ((a[0] + a[1]) + (a[2] + a[3]));
    }
}

/// See `kernels.hip`: `dfn_gru_cell`.
pub fn dfn_gru_cell(gx: &[f32], gh: &[f32], h: &mut [f32], hidden: usize) {
    for u in 0..hidden {
        let z = 1.0 / (1.0 + (-(gx[u] + gh[u])).exp());
        let r = 1.0 / (1.0 + (-(gx[hidden + u] + gh[hidden + u])).exp());
        let n = (gx[2 * hidden + u] + r * gh[2 * hidden + u]).tanh();
        h[u] = (1.0 - z) * n + z * h[u];
    }
}

/// [a, b] to [b, a].
pub fn dfn_swap(x: &[f32], y: &mut [f32], a: usize, b: usize) {
    for p in 0..a {
        for q in 0..b {
            y[q * a + p] = x[p * b + q];
        }
    }
}
