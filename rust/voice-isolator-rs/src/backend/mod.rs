//! Compute backends: the CPU (pure Rust) and AMD GPUs through ROCm/HIP.
//!
//! Every tensor is a flat float32 buffer; shapes travel with the calls, all
//! row-major. The model in `model.rs` and `streaming.rs` is written once
//! against [`Device`]; each operation dispatches to `cpu` or `hip`.

pub mod cpu;
pub mod hip;
pub mod levers;
pub mod profile;

use std::sync::Arc;

use anyhow::{bail, Result};

/// From this many rows per band the packed band layers run one band at a
/// time (lever `encoder_singles`).
const BANDED_SINGLES_FROM: usize = 64;

pub enum Storage {
    Cpu(Vec<f32>),
    Hip(hip::DeviceBuffer),
}

/// A flat float32 buffer on one device.
pub struct Tensor {
    pub(crate) storage: Storage,
    pub len: usize,
}

impl Tensor {
    pub(crate) fn cpu(&self) -> &[f32] {
        match &self.storage {
            Storage::Cpu(v) => v,
            Storage::Hip(_) => panic!("a GPU tensor reached a CPU operation"),
        }
    }

    pub(crate) fn cpu_mut(&mut self) -> &mut [f32] {
        match &mut self.storage {
            Storage::Cpu(v) => v,
            Storage::Hip(_) => panic!("a GPU tensor reached a CPU operation"),
        }
    }

    pub(crate) fn ptr(&self) -> u64 {
        match &self.storage {
            Storage::Hip(b) => b.ptr,
            Storage::Cpu(_) => panic!("a CPU tensor reached a GPU operation"),
        }
    }
}

/// One matrix operand: buffer, element offset and leading dimension.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub t: &'a Tensor,
    pub off: usize,
    pub ld: usize,
}

pub fn mat(t: &Tensor, off: usize, ld: usize) -> Mat<'_> {
    Mat { t, off, ld }
}

/// `C = alpha * A * op(B) + beta * C`, `batch` times with the given strides.
/// `A` is [m, k]; `B` is [n, k] when `trans_b` (so `op(B) = B^T`), else [k, n].
#[derive(Clone, Copy)]
pub struct Gemm {
    pub trans_b: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub alpha: f32,
    pub beta: f32,
    pub batch: usize,
    pub stride_a: usize,
    pub stride_b: usize,
    pub stride_c: usize,
}

impl Gemm {
    /// A single `C = A * B^T` (a linear layer against a [n, k] weight).
    pub fn nt(m: usize, n: usize, k: usize) -> Gemm {
        Gemm {
            trans_b: true,
            m,
            n,
            k,
            alpha: 1.0,
            beta: 0.0,
            batch: 1,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
        }
    }
}

/// Which keys a query sees: `j <= q_offset + i` when causal, and also
/// `j > q_offset + i - window` when `window > 0`.
#[derive(Clone, Copy, Debug)]
pub struct Mask {
    pub causal: bool,
    pub q_offset: usize,
    pub window: usize,
}

/// Layout of the per-head split of a fused `qkv` projection.
#[derive(Clone, Copy)]
pub struct QkvSplit {
    pub rows: usize,
    pub frames: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Slots in the key and value buffers per (row, head).
    pub capacity: usize,
    /// The slot (and rotary position) of the first new frame.
    pub slot0: usize,
    pub rope: bool,
}

/// Layout of the Mamba conv and scan over `[rows, frames, inner]`.
#[derive(Clone, Copy)]
pub struct MambaDims {
    pub rows: usize,
    pub frames: usize,
    pub inner: usize,
    pub kernel: usize,
    pub states: usize,
    pub dt_rank: usize,
}

#[derive(Clone)]
pub enum Device {
    Cpu,
    Hip(Arc<hip::Hip>),
}

impl Device {
    /// `cpu`, `rocm`/`hip`/`gpu` (optionally `:N`), or `auto` (a HIP GPU when
    /// one loads, else the CPU).
    pub fn parse(spec: Option<&str>) -> Result<Device> {
        cpu::init_threads();
        let spec = spec.unwrap_or("auto").to_ascii_lowercase();
        let (kind, index) = match spec.split_once(':') {
            Some((k, i)) => (k.to_string(), i.parse::<i32>()?),
            None => (spec.clone(), 0),
        };
        match kind.as_str() {
            "cpu" => Ok(Device::Cpu),
            "rocm" | "hip" | "gpu" | "cuda" => Ok(Device::Hip(hip::Hip::shared(index)?)),
            "auto" => match hip::Hip::shared(index) {
                Ok(h) => Ok(Device::Hip(h)),
                Err(e) => {
                    // an installed SDK that fails to start is worth a line;
                    // a machine without one just runs on the CPU
                    if !hip::searched().is_empty() {
                        eprintln!("note: ROCm is installed but could not be used ({e:#}); running on the CPU");
                    }
                    Ok(Device::Cpu)
                }
            },
            _ => bail!("--device must be cpu, rocm (hip), rocm:N or auto, not {spec}"),
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Device::Cpu => format!("cpu ({} threads)", rayon::current_num_threads()),
            Device::Hip(h) => format!("rocm:{} ({})", h.index, h.name),
        }
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self, Device::Hip(_))
    }

    pub fn zeros(&self, n: usize) -> Tensor {
        match self {
            Device::Cpu => Tensor {
                storage: Storage::Cpu(vec![0.0; n]),
                len: n,
            },
            Device::Hip(h) => Tensor {
                storage: Storage::Hip(h.alloc(n, true)),
                len: n,
            },
        }
    }

    /// A buffer whose contents are undefined until written.
    pub fn empty(&self, n: usize) -> Tensor {
        match self {
            Device::Cpu => self.zeros(n),
            Device::Hip(h) => Tensor {
                storage: Storage::Hip(h.alloc(n, false)),
                len: n,
            },
        }
    }

    pub fn upload(&self, data: &[f32]) -> Tensor {
        match self {
            Device::Cpu => Tensor {
                storage: Storage::Cpu(data.to_vec()),
                len: data.len(),
            },
            Device::Hip(h) => {
                let b = h.alloc(data.len(), false);
                h.upload(&b, data);
                Tensor {
                    storage: Storage::Hip(b),
                    len: data.len(),
                }
            }
        }
    }

    pub fn download(&self, t: &Tensor) -> Vec<f32> {
        match (self, &t.storage) {
            (Device::Cpu, Storage::Cpu(v)) => v.clone(),
            (Device::Hip(h), Storage::Hip(b)) => {
                let mut out = vec![0.0; t.len];
                h.download(b, &mut out);
                out
            }
            _ => panic!("tensor on another device"),
        }
    }

    /// `dst[doff..doff + n] = src[soff..soff + n]`.
    pub fn copy(&self, dst: &mut Tensor, doff: usize, src: &Tensor, soff: usize, n: usize) {
        assert!(
            doff + n <= dst.len && soff + n <= src.len,
            "copy out of range"
        );
        if n == 0 {
            return;
        }
        match self {
            Device::Cpu => {
                dst.cpu_mut()[doff..doff + n].copy_from_slice(&src.cpu()[soff..soff + n])
            }
            Device::Hip(h) => h.copy(dst.ptr(), doff, src.ptr(), soff, n),
        }
    }

    pub fn clone_tensor(&self, src: &Tensor) -> Tensor {
        let mut out = self.empty(src.len);
        self.copy(&mut out, 0, src, 0, src.len);
        out
    }

    pub fn gemm(&self, g: Gemm, a: Mat, b: Mat, c: &mut Tensor, coff: usize, ldc: usize) {
        if g.m == 0 || g.n == 0 || g.batch == 0 {
            return;
        }
        match self {
            Device::Cpu => cpu::gemm(g, a, b, c, coff, ldc),
            Device::Hip(h) => h.gemm(g, a, b, c, coff, ldc),
        }
    }

    /// `out = x W^T (+ bias)` for contiguous `x` [rows, k] and `W` [n, k].
    pub fn linear(
        &self,
        x: &Tensor,
        rows: usize,
        w: &Tensor,
        n: usize,
        k: usize,
        bias: Option<&Tensor>,
    ) -> Tensor {
        let mut out = self.empty(rows * n);
        self.linear_into(mat(x, 0, k), rows, w, n, k, bias, &mut out, 0, n);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_into(
        &self,
        x: Mat,
        rows: usize,
        w: &Tensor,
        n: usize,
        k: usize,
        bias: Option<&Tensor>,
        out: &mut Tensor,
        ooff: usize,
        ldo: usize,
    ) {
        self.gemm(Gemm::nt(rows, n, k), x, mat(w, 0, k), out, ooff, ldo);
        if let Some(b) = bias {
            self.add_bias(out, ooff, rows, n, ldo, b);
        }
    }

    /// `x[r, c] += bias[c]` over a [rows, cols] block with row stride `ld`.
    pub fn add_bias(
        &self,
        x: &mut Tensor,
        off: usize,
        rows: usize,
        cols: usize,
        ld: usize,
        bias: &Tensor,
    ) {
        self.add_bias_grouped(x, off, rows, cols, ld, rows, bias);
    }

    /// `x[r, c] += bias[r / group_rows, c]`: one bias row per group of
    /// `group_rows` consecutive rows (the packed band layers).
    #[allow(clippy::too_many_arguments)]
    pub fn add_bias_grouped(
        &self,
        x: &mut Tensor,
        off: usize,
        rows: usize,
        cols: usize,
        ld: usize,
        group_rows: usize,
        bias: &Tensor,
    ) {
        if rows == 0 {
            return;
        }
        assert!(
            group_rows > 0 && rows.div_ceil(group_rows) * cols <= bias.len,
            "bias out of range"
        );
        match self {
            Device::Cpu => cpu::add_bias(x.cpu_mut(), off, rows, cols, ld, group_rows, bias.cpu()),
            Device::Hip(h) => h.add_bias(x.ptr(), off, rows, cols, ld, group_rows, bias.ptr()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(
        &self,
        x: &Tensor,
        xoff: usize,
        out: &mut Tensor,
        ooff: usize,
        rows: usize,
        cols: usize,
        w: &Tensor,
        b: &Tensor,
        eps: f32,
    ) {
        self.layernorm_grouped(x, xoff, out, ooff, rows, cols, rows, w, b, eps);
    }

    /// Layer norm whose weight and bias hold one row per group of
    /// `group_rows` consecutive rows.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_grouped(
        &self,
        x: &Tensor,
        xoff: usize,
        out: &mut Tensor,
        ooff: usize,
        rows: usize,
        cols: usize,
        group_rows: usize,
        w: &Tensor,
        b: &Tensor,
        eps: f32,
    ) {
        if rows == 0 {
            return;
        }
        let groups = rows.div_ceil(group_rows.max(1));
        assert!(
            group_rows > 0 && groups * cols <= w.len && groups * cols <= b.len,
            "norm weights out of range"
        );
        match self {
            Device::Cpu => cpu::layernorm(
                x.cpu(),
                xoff,
                out.cpu_mut(),
                ooff,
                rows,
                cols,
                group_rows,
                w.cpu(),
                b.cpu(),
                eps,
            ),
            Device::Hip(h) => h.layernorm(
                x.ptr(),
                xoff,
                out.ptr(),
                ooff,
                rows,
                cols,
                group_rows,
                w.ptr(),
                b.ptr(),
                eps,
            ),
        }
    }

    pub fn layernorm_new(
        &self,
        x: &Tensor,
        rows: usize,
        cols: usize,
        w: &Tensor,
        b: &Tensor,
    ) -> Tensor {
        let mut out = self.empty(rows * cols);
        self.layernorm(x, 0, &mut out, 0, rows, cols, w, b, 1e-5);
        out
    }

    /// Exact (erf) GELU in place.
    pub fn gelu(&self, x: &mut Tensor, off: usize, n: usize) {
        if n == 0 {
            return;
        }
        match self {
            Device::Cpu => cpu::gelu(&mut x.cpu_mut()[off..off + n]),
            Device::Hip(h) => h.unary(hip::Unary::Gelu, x.ptr(), off, n),
        }
    }

    /// `x += y` over `n` values.
    pub fn add(&self, x: &mut Tensor, xoff: usize, y: &Tensor, yoff: usize, n: usize) {
        if n == 0 {
            return;
        }
        match self {
            Device::Cpu => cpu::add(&mut x.cpu_mut()[xoff..xoff + n], &y.cpu()[yoff..yoff + n]),
            Device::Hip(h) => h.add(x.ptr(), xoff, y.ptr(), yoff, n),
        }
    }

    /// `x = x * (1 + scale) + shift` with `scale`, `shift` of length `cols`.
    #[allow(clippy::too_many_arguments)]
    pub fn film(
        &self,
        x: &mut Tensor,
        rows: usize,
        cols: usize,
        scale: &Tensor,
        soff: usize,
        shift: &Tensor,
        toff: usize,
    ) {
        if rows == 0 {
            return;
        }
        match self {
            Device::Cpu => cpu::film(
                x.cpu_mut(),
                rows,
                cols,
                &scale.cpu()[soff..soff + cols],
                &shift.cpu()[toff..toff + cols],
            ),
            Device::Hip(h) => h.film(x.ptr(), rows, cols, scale.ptr(), soff, shift.ptr(), toff),
        }
    }

    /// `[a, b, c, w] -> [a, c, b, w]`.
    pub fn transpose12(&self, src: &Tensor, a: usize, b: usize, c: usize, w: usize) -> Tensor {
        let mut dst = self.empty(a * b * c * w);
        if dst.len == 0 {
            return dst;
        }
        match self {
            Device::Cpu => cpu::transpose12(src.cpu(), dst.cpu_mut(), a, b, c, w),
            Device::Hip(h) => h.transpose12(src.ptr(), dst.ptr(), a, b, c, w),
        }
        dst
    }

    /// Reverses the middle axis of `[rows, t, w]`.
    pub fn flip_time(&self, src: &Tensor, rows: usize, t: usize, w: usize) -> Tensor {
        let mut dst = self.empty(rows * t * w);
        if dst.len == 0 {
            return dst;
        }
        match self {
            Device::Cpu => cpu::flip_time(src.cpu(), dst.cpu_mut(), rows, t, w),
            Device::Hip(h) => h.flip_time(src.ptr(), dst.ptr(), rows, t, w),
        }
        dst
    }

    /// Splits `qkv` [rows, frames, 3, heads, dim] (at `qoff`, row stride
    /// `3 * width`) into queries [rows, heads, frames, dim] and the key and
    /// value buffers [rows, heads, capacity, dim] at slots `slot0..`; queries
    /// and keys are rotated at their slot's position when `rope` is set.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv(
        &self,
        qkv: &Tensor,
        qoff: usize,
        s: QkvSplit,
        q: &mut Tensor,
        k: &mut Tensor,
        v: &mut Tensor,
        kvoff: usize,
        cos: &Tensor,
        sin: &Tensor,
    ) {
        if s.rows * s.frames == 0 {
            return;
        }
        match self {
            Device::Cpu => cpu::split_qkv(
                qkv.cpu(),
                qoff,
                s,
                q.cpu_mut(),
                k.cpu_mut(),
                v.cpu_mut(),
                kvoff,
                cos.cpu(),
                sin.cpu(),
            ),
            Device::Hip(h) => h.split_qkv(
                qkv.ptr(),
                qoff,
                s,
                q.ptr(),
                k.ptr(),
                v.ptr(),
                kvoff,
                cos.ptr(),
                sin.ptr(),
            ),
        }
    }

    /// Row-wise softmax of `scores` [batch, tq, tk] under `mask`, in place.
    pub fn masked_softmax(&self, s: &mut Tensor, batch: usize, tq: usize, tk: usize, mask: Mask) {
        if batch * tq == 0 {
            return;
        }
        match self {
            Device::Cpu => cpu::masked_softmax(s.cpu_mut(), batch, tq, tk, mask),
            Device::Hip(h) => h.masked_softmax(s.ptr(), batch, tq, tk, mask),
        }
    }

    /// Removes from each output token [bh, t, d] its component along its own
    /// value, read from `v` [bh, capacity, d] at slots `slot0..`.
    #[allow(clippy::too_many_arguments)]
    pub fn exclusive(
        &self,
        o: &mut Tensor,
        bh: usize,
        t: usize,
        d: usize,
        v: &Tensor,
        voff: usize,
        capacity: usize,
        slot0: usize,
    ) {
        if bh * t == 0 {
            return;
        }
        match self {
            Device::Cpu => cpu::exclusive(o.cpu_mut(), bh, t, d, v.cpu(), voff, capacity, slot0),
            Device::Hip(h) => h.exclusive(o.ptr(), bh, t, d, v.ptr(), voff, capacity, slot0),
        }
    }

    /// `[rows, heads, t, d] -> [rows, t, heads * d]`.
    pub fn merge_heads(&self, o: &Tensor, rows: usize, heads: usize, t: usize, d: usize) -> Tensor {
        self.transpose12(o, rows, heads, t, d)
    }

    /// Depthwise causal conv over `u` (the first `inner` columns of `xz`,
    /// row stride `2 * inner`) followed by SiLU; `tail` [rows, inner, k-1]
    /// is the history carried in (zeros when None). Returns the activations
    /// [rows, frames, inner] and the new tail.
    pub fn conv_silu(
        &self,
        xz: &Tensor,
        dims: MambaDims,
        tail: Option<&Tensor>,
        w: &Tensor,
        b: &Tensor,
    ) -> (Tensor, Tensor) {
        let mut out = self.empty(dims.rows * dims.frames * dims.inner);
        let mut new_tail = self.empty(dims.rows * dims.inner * (dims.kernel - 1));
        if dims.rows * dims.inner == 0 {
            return (out, new_tail);
        }
        match self {
            Device::Cpu => cpu::conv_silu(
                xz.cpu(),
                dims,
                tail.map(|t| t.cpu()),
                w.cpu(),
                b.cpu(),
                out.cpu_mut(),
                new_tail.cpu_mut(),
            ),
            Device::Hip(h) => h.conv_silu(
                xz.ptr(),
                dims,
                tail.map(|t| t.ptr()),
                w.ptr(),
                b.ptr(),
                out.ptr(),
                new_tail.ptr(),
            ),
        }
        (out, new_tail)
    }

    /// `x = softplus(x + bias)` over [rows, cols].
    pub fn softplus_bias(&self, x: &mut Tensor, rows: usize, cols: usize, bias: &Tensor) {
        if rows == 0 {
            return;
        }
        match self {
            Device::Cpu => cpu::softplus_bias(x.cpu_mut(), rows, cols, bias.cpu()),
            Device::Hip(h) => h.softplus_bias(x.ptr(), rows, cols, bias.ptr()),
        }
    }

    /// The selective scan (`scan.selective_scan`), gated by SiLU of `z`
    /// (the second half of `xz`). `bc` holds `[dt | b | c]` per frame with
    /// row stride `dt_rank + 2 * states`. Returns `y` and the last state.
    #[allow(clippy::too_many_arguments)]
    pub fn scan(
        &self,
        u: &Tensor,
        delta: &Tensor,
        a: &Tensor,
        bc: &Tensor,
        d: &Tensor,
        xz: &Tensor,
        state: Option<&Tensor>,
        dims: MambaDims,
    ) -> (Tensor, Tensor) {
        let mut y = self.empty(dims.rows * dims.frames * dims.inner);
        let mut last = self.empty(dims.rows * dims.inner * dims.states);
        if dims.rows * dims.inner == 0 {
            return (y, last);
        }
        match self {
            Device::Cpu => cpu::scan(
                u.cpu(),
                delta.cpu(),
                a.cpu(),
                bc.cpu(),
                d.cpu(),
                xz.cpu(),
                state.map(|s| s.cpu()),
                dims,
                y.cpu_mut(),
                last.cpu_mut(),
            ),
            Device::Hip(h) => h.scan(
                u.ptr(),
                delta.ptr(),
                a.ptr(),
                bc.ptr(),
                d.ptr(),
                xz.ptr(),
                state.map(|s| s.ptr()),
                dims,
                y.ptr(),
                last.ptr(),
            ),
        }
        (y, last)
    }

    /// Moves slots `shift..shift + keep` of every (row, head) of a key buffer
    /// [bh, capacity, d] to the front, rotated back by `shift` positions
    /// (`cos`, `sin`: the table row of position `shift`, length d/2). With
    /// `rotate` unset the slots move unchanged (the value buffer).
    #[allow(clippy::too_many_arguments)]
    pub fn compact(
        &self,
        buf: &mut Tensor,
        bh: usize,
        capacity: usize,
        d: usize,
        shift: usize,
        keep: usize,
        table: Option<(&Tensor, &Tensor)>,
    ) {
        if keep == 0 || shift == 0 {
            return;
        }
        let tmp = self.clone_tensor(buf);
        match self {
            Device::Cpu => cpu::compact(
                tmp.cpu(),
                buf.cpu_mut(),
                bh,
                capacity,
                d,
                shift,
                keep,
                table.map(|(c, s)| (c.cpu(), s.cpu())),
            ),
            Device::Hip(h) => h.compact(
                tmp.ptr(),
                buf.ptr(),
                bh,
                capacity,
                d,
                shift,
                keep,
                table.map(|(c, s)| (c.ptr(), s.ptr())),
            ),
        }
    }

    /// One linear layer per band, `rows` rows each: `y[band, row] = x[band,
    /// row] W[band]^T + bias[band]`, with `x` [bands, rows, k], `w` [bands,
    /// n, k], `bias` [bands, n] and `y` [bands, rows, n], all contiguous.
    #[allow(clippy::too_many_arguments)]
    pub fn banded_linear(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        bands: usize,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Tensor {
        assert!(
            bands * rows * k <= x.len && bands * n * k <= w.len,
            "banded operands out of range"
        );
        let mut y = self.empty(bands * rows * n);
        if bands * rows * n == 0 {
            return y;
        }
        if let (Device::Hip(h), true) = (self, levers::get().banded_kernel) {
            h.banded_linear(
                x.ptr(),
                w.ptr(),
                y.ptr(),
                bias.map(|b| b.ptr()),
                bands,
                rows,
                n,
                k,
            );
            return y;
        }
        if levers::get().encoder_singles && rows >= BANDED_SINGLES_FROM {
            // many rows per band (a whole chunk offline): one product per band
            for band in 0..bands {
                self.gemm(
                    Gemm::nt(rows, n, k),
                    mat(x, band * rows * k, k),
                    mat(w, band * n * k, k),
                    &mut y,
                    band * rows * n,
                    n,
                );
            }
        } else {
            let g = Gemm {
                trans_b: true,
                m: rows,
                n,
                k,
                alpha: 1.0,
                beta: 0.0,
                batch: bands,
                stride_a: rows * k,
                stride_b: n * k,
                stride_c: rows * n,
            };
            self.gemm(g, mat(x, 0, k), mat(w, 0, k), &mut y, 0, n);
        }
        if let Some(b) = bias {
            self.add_bias_grouped(&mut y, 0, bands * rows, n, n, rows, b);
        }
        y
    }

    pub fn synchronize(&self) {
        if let Device::Hip(h) = self {
            h.synchronize();
        }
    }
}

// ---------------------------------------------------------------------------
// DeepFilterNet3's operations (`dfn_net.rs`): the same six on either backend.

/// What follows a layer's sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DfnAct {
    None,
    Relu,
    Sigmoid,
    Tanh,
}

/// A convolution over frequency and over the last `kt` frames: `out`
/// channels from `groups` groups of `inp_g`, `kf` taps over frequency
/// (padded by (kf - 1) / 2) at `stride`, on frames of `fin` bins.
#[derive(Clone, Copy, Debug)]
pub struct DfnConv {
    pub out: usize,
    pub inp_g: usize,
    pub groups: usize,
    pub kt: usize,
    pub kf: usize,
    pub stride: usize,
    pub fin: usize,
    pub act: DfnAct,
}

impl DfnConv {
    /// Bins of an output frame.
    pub fn fout(&self) -> usize {
        (self.fin + 2 * ((self.kf - 1) / 2) - self.kf) / self.stride + 1
    }

    /// Values of the `kt` input frames.
    pub fn input_len(&self) -> usize {
        self.kt * self.inp_g * self.groups * self.fin
    }

    pub fn weight_len(&self) -> usize {
        self.out * self.inp_g * self.kt * self.kf
    }
}

impl Device {
    /// `y[yoff..]` = the convolution `s` of the `kt` frames at `x[xoff..]`,
    /// of which slot `t0` is the oldest; `w` is [out, inp_g, kt, kf].
    #[allow(clippy::too_many_arguments)]
    pub fn dfn_conv(
        &self,
        x: &Tensor,
        xoff: usize,
        t0: usize,
        w: &Tensor,
        b: Option<&Tensor>,
        s: DfnConv,
        y: &mut Tensor,
        yoff: usize,
    ) {
        let (frames, n) = (s.input_len(), s.out * s.fout());
        assert!(
            xoff + frames <= x.len
                && yoff + n <= y.len
                && w.len == s.weight_len()
                && b.is_none_or(|b| b.len == s.out)
                && s.out.is_multiple_of(s.groups)
                && t0 < s.kt,
            "dfn_conv operands do not match the layer"
        );
        match self {
            Device::Cpu => cpu::dfn_conv(
                &x.cpu()[xoff..xoff + frames],
                t0,
                w.cpu(),
                b.map(|b| b.cpu()),
                s,
                &mut y.cpu_mut()[yoff..yoff + n],
            ),
            Device::Hip(h) => {
                use hip::KernelArg as A;
                h.kernel(
                    "dfn_conv",
                    n,
                    &[
                        A::Tensor(x),
                        A::Offset(xoff),
                        A::Int(t0),
                        A::Tensor(w),
                        b.map_or(A::Null, A::Tensor),
                        A::Tensor(y),
                        A::Offset(yoff),
                        A::Int(s.out),
                        A::Int(s.inp_g),
                        A::Int(s.groups),
                        A::Int(s.kt),
                        A::Int(s.kf),
                        A::Int(s.stride),
                        A::Int(s.fin),
                        A::Int(s.fout()),
                        A::Int(s.act as usize),
                    ],
                )
            }
        }
    }

    /// The depthwise transposed convolution that doubles the bins:
    /// [ch, fin] to [ch, 2 * fin], with `w` [ch, 3].
    pub fn dfn_convt(&self, x: &Tensor, w: &Tensor, ch: usize, fin: usize, y: &mut Tensor) {
        assert!(
            x.len >= ch * fin && w.len == ch * 3 && y.len >= 2 * ch * fin,
            "dfn_convt operands do not match the layer"
        );
        match self {
            Device::Cpu => cpu::dfn_convt(x.cpu(), w.cpu(), ch, fin, y.cpu_mut()),
            Device::Hip(h) => {
                use hip::KernelArg as A;
                h.kernel(
                    "dfn_convt",
                    2 * ch * fin,
                    &[
                        A::Tensor(x),
                        A::Tensor(w),
                        A::Tensor(y),
                        A::Int(ch),
                        A::Int(fin),
                    ],
                )
            }
        }
    }

    /// A linear layer in groups: `y[yoff..]` [groups, out] from `x[xoff..]`
    /// [groups, inp], with `w` [groups, inp, out].
    #[allow(clippy::too_many_arguments)]
    pub fn dfn_grouped(
        &self,
        x: &Tensor,
        xoff: usize,
        w: &Tensor,
        groups: usize,
        inp: usize,
        out: usize,
        act: DfnAct,
        y: &mut Tensor,
        yoff: usize,
    ) {
        assert!(
            xoff + groups * inp <= x.len
                && w.len == groups * inp * out
                && yoff + groups * out <= y.len,
            "dfn_grouped operands do not match the layer"
        );
        match self {
            Device::Cpu => cpu::dfn_grouped(
                &x.cpu()[xoff..xoff + groups * inp],
                w.cpu(),
                groups,
                inp,
                out,
                act,
                &mut y.cpu_mut()[yoff..yoff + groups * out],
            ),
            Device::Hip(h) => {
                use hip::KernelArg as A;
                h.kernel(
                    "dfn_grouped",
                    groups * out,
                    &[
                        A::Tensor(x),
                        A::Offset(xoff),
                        A::Tensor(w),
                        A::Tensor(y),
                        A::Offset(yoff),
                        A::Int(groups),
                        A::Int(inp),
                        A::Int(out),
                        A::Int(act as usize),
                    ],
                )
            }
        }
    }

    /// `y[yoff..]` = w * `x[xoff..]` + b, with `w` stored [inp, out].
    #[allow(clippy::too_many_arguments)]
    pub fn dfn_affine(
        &self,
        x: &Tensor,
        xoff: usize,
        w: &Tensor,
        b: &Tensor,
        inp: usize,
        out: usize,
        y: &mut Tensor,
        yoff: usize,
    ) {
        assert!(
            xoff + inp <= x.len && w.len == inp * out && b.len == out && yoff + out <= y.len,
            "dfn_affine operands do not match the layer"
        );
        match self {
            Device::Cpu => cpu::dfn_affine(
                &x.cpu()[xoff..xoff + inp],
                w.cpu(),
                b.cpu(),
                inp,
                out,
                &mut y.cpu_mut()[yoff..yoff + out],
            ),
            Device::Hip(h) => {
                use hip::KernelArg as A;
                h.kernel(
                    "dfn_affine",
                    out,
                    &[
                        A::Tensor(x),
                        A::Offset(xoff),
                        A::Tensor(w),
                        A::Tensor(b),
                        A::Tensor(y),
                        A::Offset(yoff),
                        A::Int(inp),
                        A::Int(out),
                    ],
                )
            }
        }
    }

    /// The GRU update of `h` from its two affine halves (3 * hidden each).
    pub fn dfn_gru_cell(&self, gx: &Tensor, gh: &Tensor, h: &mut Tensor, hidden: usize) {
        assert!(
            gx.len >= 3 * hidden && gh.len >= 3 * hidden && h.len >= hidden,
            "dfn_gru_cell operands do not match the layer"
        );
        match self {
            Device::Cpu => cpu::dfn_gru_cell(gx.cpu(), gh.cpu(), h.cpu_mut(), hidden),
            Device::Hip(h_) => {
                use hip::KernelArg as A;
                h_.kernel(
                    "dfn_gru_cell",
                    hidden,
                    &[A::Tensor(gx), A::Tensor(gh), A::Tensor(h), A::Int(hidden)],
                )
            }
        }
    }

    /// `y` [b, a] = `x` [a, b] transposed.
    pub fn dfn_swap(&self, x: &Tensor, a: usize, b: usize, y: &mut Tensor) {
        assert!(x.len >= a * b && y.len >= a * b, "dfn_swap out of range");
        match self {
            Device::Cpu => cpu::dfn_swap(x.cpu(), y.cpu_mut(), a, b),
            Device::Hip(h) => {
                use hip::KernelArg as A;
                h.kernel(
                    "dfn_swap",
                    a * b,
                    &[A::Tensor(x), A::Tensor(y), A::Int(a), A::Int(b)],
                )
            }
        }
    }
}
