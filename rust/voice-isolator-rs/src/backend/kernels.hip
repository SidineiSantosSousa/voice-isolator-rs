// Kernels of the ROCm/HIP backend, compiled at run time with hiprtc for the
// GPU in use. Each mirrors a function of backend/cpu.rs; all math is float32
// (no fast-math), reductions in float with shared-memory trees.

typedef long long i64;

#define BLOCK 256

// bias holds one row of `cols` values per group of `group` rows
extern "C" __global__ void add_bias(float* x, i64 off, int rows, int cols, int ld, int group, const float* bias) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (i64)rows * cols) return;
  int r = (int)(i / cols), c = (int)(i % cols);
  x[off + (i64)r * ld + c] += bias[(i64)(r / group) * cols + c];
}

__device__ float block_sum(float v, float* shared) {
  int t = threadIdx.x;
  shared[t] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) shared[t] += shared[t + s];
    __syncthreads();
  }
  float out = shared[0];
  __syncthreads();
  return out;
}

__device__ float block_max(float v, float* shared) {
  int t = threadIdx.x;
  shared[t] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) shared[t] = fmaxf(shared[t], shared[t + s]);
    __syncthreads();
  }
  float out = shared[0];
  __syncthreads();
  return out;
}

// w and b hold one row of `cols` values per group of `group` rows
extern "C" __global__ void layernorm(const float* x, i64 xoff, float* out, i64 ooff, int rows, int cols, int group,
                                     const float* wg, const float* bg, float eps) {
  __shared__ float shared[BLOCK];
  int r = blockIdx.x;
  const float* xr = x + xoff + (i64)r * cols;
  float* o = out + ooff + (i64)r * cols;
  const float* w = wg + (i64)(r / group) * cols;
  const float* b = bg + (i64)(r / group) * cols;
  float s = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) s += xr[i];
  float mean = block_sum(s, shared) / cols;
  float v = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    float d = xr[i] - mean;
    v += d * d;
  }
  float var = block_sum(v, shared) / cols;
  float inv = 1.0f / sqrtf(var + eps);
  for (int i = threadIdx.x; i < cols; i += blockDim.x) o[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

extern "C" __global__ void gelu(float* x, i64 off, i64 n) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[off + i];
  x[off + i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

extern "C" __global__ void add(float* x, i64 xoff, const float* y, i64 yoff, i64 n) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  x[xoff + i] += y[yoff + i];
}

extern "C" __global__ void film(float* x, i64 rows, int cols, const float* scale, i64 soff, const float* shift, i64 toff) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * cols) return;
  int c = (int)(i % cols);
  x[i] = x[i] * (1.0f + scale[soff + c]) + shift[toff + c];
}

// [a, b, c, w] -> [a, c, b, w]
extern "C" __global__ void transpose12(const float* src, float* dst, int a, int b, int c, int w) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  i64 total = (i64)a * b * c * w;
  if (i >= total) return;
  int wi = (int)(i % w);
  i64 rest = i / w;
  int bi = (int)(rest % b);
  rest /= b;
  int ci = (int)(rest % c);
  int ai = (int)(rest / c);
  dst[i] = src[(((i64)ai * b + bi) * c + ci) * w + wi];
}

extern "C" __global__ void flip_time(const float* src, float* dst, int rows, int t, int w) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (i64)rows * t * w) return;
  int wi = (int)(i % w);
  i64 rest = i / w;
  int ti = (int)(rest % t);
  int r = (int)(rest / t);
  dst[i] = src[((i64)r * t + (t - 1 - ti)) * w + wi];
}

// qkv [rows, frames, 3, heads, d] -> q [rows, heads, frames, d],
// k, v [rows, heads, cap, d] at slot slot0 + t; one thread per (row, t, head, i < d/2).
extern "C" __global__ void split_qkv(const float* qkv, i64 qoff, int rows, int frames, int heads, int d, int cap,
                                     int slot0, int rope, float* q, float* k, float* v, i64 kvoff,
                                     const float* cosv, const float* sinv) {
  int half = d / 2;
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  i64 total = (i64)rows * frames * heads * half;
  if (i >= total) return;
  int j = (int)(i % half);
  i64 rest = i / half;
  int h = (int)(rest % heads);
  rest /= heads;
  int t = (int)(rest % frames);
  int r = (int)(rest / frames);
  int width = heads * d;
  const float* base = qkv + qoff + ((i64)r * frames + t) * 3 * width + (i64)h * d;
  int pos = slot0 + t;
  i64 rh = (i64)r * heads + h;
  float* qd = q + (rh * frames + t) * d;
  float* kd = k + kvoff + (rh * cap + pos) * d;
  float* vd = v + kvoff + (rh * cap + pos) * d;
  float q1 = base[j], q2 = base[j + half];
  float k1 = base[width + j], k2 = base[width + j + half];
  if (rope) {
    float c = cosv[(i64)pos * half + j], s = sinv[(i64)pos * half + j];
    qd[j] = q1 * c - q2 * s;
    qd[j + half] = q1 * s + q2 * c;
    kd[j] = k1 * c - k2 * s;
    kd[j + half] = k1 * s + k2 * c;
  } else {
    qd[j] = q1;
    qd[j + half] = q2;
    kd[j] = k1;
    kd[j + half] = k2;
  }
  vd[j] = base[2 * width + j];
  vd[j + half] = base[2 * width + j + half];
}

__device__ bool allowed(int causal, int q_offset, int window, int i, int j) {
  int q = q_offset + i;
  if (causal && j > q) return false;
  if (window > 0 && j + window <= q) return false;
  return true;
}

// one block per row of [batch * tq, tk]
extern "C" __global__ void masked_softmax(float* s, int tq, int tk, int causal, int q_offset, int window) {
  __shared__ float shared[BLOCK];
  i64 row = blockIdx.x;
  int i = (int)(row % tq);
  float* x = s + row * tk;
  float m = -__builtin_huge_valf();
  for (int j = threadIdx.x; j < tk; j += blockDim.x)
    if (allowed(causal, q_offset, window, i, j)) m = fmaxf(m, x[j]);
  m = block_max(m, shared);
  float sum = 0.0f;
  for (int j = threadIdx.x; j < tk; j += blockDim.x) {
    float e = allowed(causal, q_offset, window, i, j) ? expf(x[j] - m) : 0.0f;
    x[j] = e;
    sum += e;
  }
  sum = block_sum(sum, shared);
  float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  for (int j = threadIdx.x; j < tk; j += blockDim.x) x[j] *= inv;
}

// one block (64 threads) per token
extern "C" __global__ void exclusive_proj(float* o, int t, int d, const float* v, i64 voff, int cap, int slot0) {
  __shared__ float shared[64];
  i64 idx = blockIdx.x;
  i64 b = idx / t;
  int ti = (int)(idx % t);
  float* out = o + idx * d;
  const float* vs = v + voff + (b * cap + slot0 + ti) * d;
  float ov = 0.0f, vv = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    ov += out[i] * vs[i];
    vv += vs[i] * vs[i];
  }
  ov = block_sum(ov, shared);
  vv = block_sum(vv, shared);
  float coef = ov / fmaxf(vv, 1e-6f);
  for (int i = threadIdx.x; i < d; i += blockDim.x) out[i] -= coef * vs[i];
}

__device__ float silu(float x) { return x / (1.0f + expf(-x)); }

// one thread per (row, t, channel) for t < max(frames, k - 1)
extern "C" __global__ void conv_silu(const float* xz, int rows, int frames, int inner, int k, const float* tail,
                                     int has_tail, const float* w, const float* b, float* out, float* new_tail) {
  int need = k - 1;
  int span = frames > need ? frames : need;
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (i64)rows * span * inner) return;
  int c = (int)(i % inner);
  i64 rest = i / inner;
  int t = (int)(rest % span);
  int r = (int)(rest / span);
#define HIST(p) ((p) < 0 ? (has_tail ? tail[((i64)r * inner + c) * need + (need + (p))] : 0.0f) \
                         : xz[((i64)r * frames + (p)) * 2 * inner + c])
  if (t < frames) {
    float acc = b[c];
    for (int j = 0; j < k; ++j) acc += w[c * k + j] * HIST(t + j - need);
    out[((i64)r * frames + t) * inner + c] = silu(acc);
  }
  if (t < need) new_tail[((i64)r * inner + c) * need + t] = HIST(frames - need + t);
#undef HIST
}

extern "C" __global__ void softplus_bias(float* x, i64 rows, int cols, const float* bias) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * cols) return;
  float v = x[i] + bias[i % cols];
  x[i] = v > 20.0f ? v : log1pf(expf(v));
}

#define MAX_STATES 32

// one thread per (row, channel): the recurrence in registers
extern "C" __global__ void selective_scan(const float* u, const float* delta, const float* a, const float* bc,
                                          const float* d, const float* xz, const float* state, int has_state,
                                          int rows, int frames, int inner, int states, int dt_rank, float* y,
                                          float* last) {
  i64 index = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (i64)rows * inner) return;
  int r = (int)(index / inner);
  int c = (int)(index % inner);
  int ld = dt_rank + 2 * states;
  float h[MAX_STATES];
  float rate[MAX_STATES];
  for (int n = 0; n < states; ++n) {
    rate[n] = a[c * states + n];
    h[n] = has_state ? state[index * states + n] : 0.0f;
  }
  float skip = d[c];
  for (int t = 0; t < frames; ++t) {
    i64 at = ((i64)r * frames + t) * inner + c;
    const float* row = bc + ((i64)r * frames + t) * ld;
    float step = delta[at];
    float x = u[at];
    float drive = step * x;
    float out = 0.0f;
    for (int n = 0; n < states; ++n) {
      h[n] = expf(step * rate[n]) * h[n] + drive * row[dt_rank + n];
      out += h[n] * row[dt_rank + states + n];
    }
    out += x * skip;
    float g = xz[((i64)r * frames + t) * 2 * inner + inner + c];
    y[at] = out * silu(g);
  }
  for (int n = 0; n < states; ++n) last[index * states + n] = h[n];
}

// slots shift..shift+keep -> 0..keep, rotated back by `shift` positions when rotate
extern "C" __global__ void compact(const float* src, float* dst, int bh, int cap, int d, int shift, int keep,
                                   int rotate, const float* cosv, const float* sinv) {
  int half = d / 2;
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (i64)bh * keep * half) return;
  int j = (int)(i % half);
  i64 rest = i / half;
  int s = (int)(rest % keep);
  i64 b = rest / keep;
  const float* x = src + (b * cap + shift + s) * d;
  float* o = dst + (b * cap + s) * d;
  float x1 = x[j], x2 = x[j + half];
  if (rotate) {
    float c = cosv[(i64)shift * half + j], sn = -sinv[(i64)shift * half + j];
    o[j] = x1 * c - x2 * sn;
    o[j + half] = x1 * sn + x2 * c;
  } else {
    o[j] = x1;
    o[j + half] = x2;
  }
}

// The same scan for more than MAX_STATES states per channel: the state lives
// in `last` (device memory) instead of registers.
extern "C" __global__ void selective_scan_wide(const float* u, const float* delta, const float* a, const float* bc,
                                               const float* d, const float* xz, const float* state, int has_state,
                                               int rows, int frames, int inner, int states, int dt_rank, float* y,
                                               float* last) {
  i64 index = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (i64)rows * inner) return;
  int r = (int)(index / inner);
  int c = (int)(index % inner);
  int ld = dt_rank + 2 * states;
  float* h = last + index * states;
  const float* rate = a + (i64)c * states;
  for (int n = 0; n < states; ++n) h[n] = has_state ? state[index * states + n] : 0.0f;
  float skip = d[c];
  for (int t = 0; t < frames; ++t) {
    i64 at = ((i64)r * frames + t) * inner + c;
    const float* row = bc + ((i64)r * frames + t) * ld;
    float step = delta[at];
    float x = u[at];
    float drive = step * x;
    float out = 0.0f;
    for (int n = 0; n < states; ++n) {
      float v = expf(step * rate[n]) * h[n] + drive * row[dt_rank + n];
      h[n] = v;
      out += v * row[dt_rank + states + n];
    }
    out += x * skip;
    float g = xz[((i64)r * frames + t) * 2 * inner + inner + c];
    y[at] = out * silu(g);
  }
}

// dst[doff + i] = src[soff + i]: a device copy that queues like any kernel
extern "C" __global__ void copy_f32(float* dst, i64 doff, const float* src, i64 soff, i64 n) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[doff + i] = src[soff + i];
}

// y[m, n] = alpha * x[m, k] w[n, k]^T + beta * y, for the small products of a
// streaming block. One thread per (row tile, output column): it reads its
// weight row once and carries LINEAR_TILE rows of x in registers. Threads of
// one tile are adjacent, so they share the same few rows of x.
#define LINEAR_TILE 4
extern "C" __global__ void linear_small(const float* x, i64 xoff, int ldx, const float* w, i64 woff, int ldw, float* y,
                                        i64 yoff, int ldy, int m, int n, int k, float alpha, float beta) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  int tiles = (m + LINEAR_TILE - 1) / LINEAR_TILE;
  if (i >= (i64)n * tiles) return;
  int col = (int)(i % n);
  int m0 = (int)(i / n) * LINEAR_TILE;
  int rows = m - m0 < LINEAR_TILE ? m - m0 : LINEAR_TILE;
  const float* wr = w + woff + (i64)col * ldw;
  const float* x0 = x + xoff + (i64)m0 * ldx;
  float acc[LINEAR_TILE] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (rows == LINEAR_TILE) {
    const float* x1 = x0 + ldx;
    const float* x2 = x1 + ldx;
    const float* x3 = x2 + ldx;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = 0; j < k; ++j) {
      float wv = wr[j];
      a0 += x0[j] * wv;
      a1 += x1[j] * wv;
      a2 += x2[j] * wv;
      a3 += x3[j] * wv;
    }
    acc[0] = a0;
    acc[1] = a1;
    acc[2] = a2;
    acc[3] = a3;
  } else {
    for (int j = 0; j < k; ++j) {
      float wv = wr[j];
      for (int r = 0; r < rows; ++r) acc[r] += x0[(i64)r * ldx + j] * wv;
    }
  }
  for (int r = 0; r < rows; ++r) {
    float* out = y + yoff + (i64)(m0 + r) * ldy + col;
    *out = beta != 0.0f ? alpha * acc[r] + beta * *out : alpha * acc[r];
  }
}

// The scan for few (row, channel) pairs, as in a stream's block: one small
// block of threads per pair, one thread per state. The register kernel
// walks a pair's states one after the other in a single thread, which is
// right when a whole clip keeps every thread busy, and leaves the device
// idle behind a long sequential loop when there are only a few thousand
// pairs. The arithmetic per state and the order of the sum are the same.
extern "C" __global__ void selective_scan_states(const float* u, const float* delta, const float* a, const float* bc,
                                                 const float* d, const float* xz, const float* state, int has_state,
                                                 int rows, int frames, int inner, int states, int dt_rank, float* y,
                                                 float* last) {
  __shared__ float part[MAX_STATES];
  i64 index = blockIdx.x;
  int n = threadIdx.x;
  if (index >= (i64)rows * inner) return;
  int r = (int)(index / inner);
  int c = (int)(index % inner);
  int ld = dt_rank + 2 * states;
  bool live = n < states;
  float rate = live ? a[c * states + n] : 0.0f;
  float h = live && has_state ? state[index * states + n] : 0.0f;
  float skip = d[c];
  for (int t = 0; t < frames; ++t) {
    i64 at = ((i64)r * frames + t) * inner + c;
    const float* row = bc + ((i64)r * frames + t) * ld;
    float step = delta[at];
    float x = u[at];
    if (live) {
      float drive = step * x;
      h = expf(step * rate) * h + drive * row[dt_rank + n];
      part[n] = h * row[dt_rank + states + n];
    }
    __syncthreads();
    if (n == 0) {
      float out = 0.0f;
      for (int j = 0; j < states; ++j) out += part[j];
      out += x * skip;
      float g = xz[((i64)r * frames + t) * 2 * inner + inner + c];
      y[at] = out * silu(g);
    }
    __syncthreads();
  }
  if (live) last[index * states + n] = h;
}

// The packed band layers: y[band, row, col] = x[band, row, :k] . w[band, col, :k]
// (+ bias[band, col]). There are few rows per band (the frames of a block),
// so one thread per (band, tile of four rows, column) reads its weight row
// once: every band's weights are read once per block, which is the least
// this layer can cost.
extern "C" __global__ void banded_linear(const float* x, const float* w, float* y, const float* bias, int has_bias,
                                         int bands, int rows, int n, int k) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  int tiles = (rows + 3) / 4;
  if (i >= (i64)bands * tiles * n) return;
  int col = (int)(i % n);
  i64 rest = i / n;
  int m0 = (int)(rest % tiles) * 4;
  int band = (int)(rest / tiles);
  int live = rows - m0 < 4 ? rows - m0 : 4;
  const float* wr = w + ((i64)band * n + col) * k;
  const float* x0 = x + ((i64)band * rows + m0) * k;
  // rows past the end of the band read the last row again and are not written
  const float* x1 = x0 + (live > 1 ? k : 0);
  const float* x2 = x0 + (live > 2 ? 2 * k : 0);
  const float* x3 = x0 + (live > 3 ? 3 * k : 0);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int j = 0; j < k; ++j) {
    float wv = wr[j];
    a0 += x0[j] * wv;
    a1 += x1[j] * wv;
    a2 += x2[j] * wv;
    a3 += x3[j] * wv;
  }
  float add = has_bias ? bias[(i64)band * n + col] : 0.0f;
  float* out = y + ((i64)band * rows + m0) * n + col;
  out[0] = a0 + add;
  if (live > 1) out[n] = a1 + add;
  if (live > 2) out[2 * (i64)n] = a2 + add;
  if (live > 3) out[3 * (i64)n] = a3 + add;
}

// A small matrix product y[r, c] = alpha * sum_j x[r, j] * w[c, j] (+ bias[c])
// (+ beta * y[r, c]) for the linear layers of a stream's block: few rows of x.
//
// hipBLAS runs such a product with one thread per output walking all k terms,
// so its time grows with k whatever the size of the output. Here the k terms
// are split: a block of 64 threads is `segs` segments of k times 64 / segs
// tiles of 4 columns, over 4 rows of x. A thread sums its segment for its 4 x 4
// outputs from 8 loads per step, and the segments are then added in their
// order, so the result does not depend on how the threads ran.
#define SPLIT_R 4
#define SPLIT_C 4
#define SPLIT_BLOCK 64
extern "C" __global__ void linear_split(const float* x, i64 xoff, int ldx, const float* w, i64 woff, int ldw, float* y,
                                        i64 yoff, int ldy, int m, int n, int k, int segs, float alpha, float beta,
                                        const float* bias) {
  __shared__ float part[SPLIT_BLOCK * SPLIT_R * SPLIT_C];
  int tiles = SPLIT_BLOCK / segs;  // column tiles in a block
  int t = threadIdx.x;
  int seg = t % segs;
  int tile = t / segs;
  int col_tiles = (n + SPLIT_C - 1) / SPLIT_C;
  int blocks_c = (col_tiles + tiles - 1) / tiles;
  int r0 = (int)(blockIdx.x / blocks_c) * SPLIT_R;
  int ct0 = (int)(blockIdx.x % blocks_c) * tiles;
  int c0 = (ct0 + tile) * SPLIT_C;
  int len = (k + segs - 1) / segs;
  int j0 = seg * len;
  int j1 = j0 + len < k ? j0 + len : k;
  float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
  float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
  float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
  float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;
  if (c0 < n) {
    // rows and columns past the end repeat the last one; they are not written
    const float* xb = x + xoff;
    const float* wb = w + woff;
    const float* x0 = xb + (i64)(r0 < m ? r0 : m - 1) * ldx;
    const float* x1 = xb + (i64)(r0 + 1 < m ? r0 + 1 : m - 1) * ldx;
    const float* x2 = xb + (i64)(r0 + 2 < m ? r0 + 2 : m - 1) * ldx;
    const float* x3 = xb + (i64)(r0 + 3 < m ? r0 + 3 : m - 1) * ldx;
    const float* w0 = wb + (i64)(c0 < n ? c0 : n - 1) * ldw;
    const float* w1 = wb + (i64)(c0 + 1 < n ? c0 + 1 : n - 1) * ldw;
    const float* w2 = wb + (i64)(c0 + 2 < n ? c0 + 2 : n - 1) * ldw;
    const float* w3 = wb + (i64)(c0 + 3 < n ? c0 + 3 : n - 1) * ldw;
    for (int j = j0; j < j1; ++j) {
      float p0 = x0[j], p1 = x1[j], p2 = x2[j], p3 = x3[j];
      float q0 = w0[j], q1 = w1[j], q2 = w2[j], q3 = w3[j];
      a00 += p0 * q0; a01 += p0 * q1; a02 += p0 * q2; a03 += p0 * q3;
      a10 += p1 * q0; a11 += p1 * q1; a12 += p1 * q2; a13 += p1 * q3;
      a20 += p2 * q0; a21 += p2 * q1; a22 += p2 * q2; a23 += p2 * q3;
      a30 += p3 * q0; a31 += p3 * q1; a32 += p3 * q2; a33 += p3 * q3;
    }
  }
  float* mine = part + t * (SPLIT_R * SPLIT_C);
  mine[0] = a00; mine[1] = a01; mine[2] = a02; mine[3] = a03;
  mine[4] = a10; mine[5] = a11; mine[6] = a12; mine[7] = a13;
  mine[8] = a20; mine[9] = a21; mine[10] = a22; mine[11] = a23;
  mine[12] = a30; mine[13] = a31; mine[14] = a32; mine[15] = a33;
  __syncthreads();
  // thread t adds the segments of output t of the block's tiles * 16
  if (t >= tiles * SPLIT_R * SPLIT_C) return;
  int out_tile = t / (SPLIT_R * SPLIT_C);
  int e = t % (SPLIT_R * SPLIT_C);
  int row = r0 + e / SPLIT_C;
  int col = (ct0 + out_tile) * SPLIT_C + e % SPLIT_C;
  if (row >= m || col >= n) return;
  const float* first = part + (out_tile * segs) * (SPLIT_R * SPLIT_C) + e;
  float sum = 0.0f;
  for (int s = 0; s < segs; ++s) sum += first[s * (SPLIT_R * SPLIT_C)];
  float v = alpha * sum;
  if (bias) v += bias[col];
  float* out = y + yoff + (i64)row * ldy + col;
  *out = beta != 0.0f ? v + beta * *out : v;
}

// ---------------------------------------------------------------------------
// DTLN, the light engine (`src/dtln.rs`): one step is a block of 512 samples
// through two small LSTM networks. Everything is one vector at a time, so
// each kernel is a thread per output walking a short sum. The matrices are
// stored [inputs, outputs]: at each step of the sum neighbouring threads
// then read neighbouring values, which the device fetches together.

#define DTLN_BLOCK 512
#define DTLN_BINS 257

// sum_j w[j, o] * v[j] for column `o` of a matrix of `n` columns, in four
// partial sums added at the end: the device does not wait for one product to
// start the next, and the order is fixed.
__device__ float dtln_column(const float* w, int n, int o, const float* v, int len) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  int j = 0;
  for (; j + 3 < len; j += 4) {
    a0 += w[(i64)j * n + o] * v[j];
    a1 += w[(i64)(j + 1) * n + o] * v[j + 1];
    a2 += w[(i64)(j + 2) * n + o] * v[j + 2];
    a3 += w[(i64)(j + 3) * n + o] * v[j + 3];
  }
  for (; j < len; ++j) a0 += w[(i64)j * n + o] * v[j];
  return (a0 + a1) + (a2 + a3);
}

// The spectrum of one block: `mag` its magnitudes, `spec` its real and
// imaginary parts. `tab` holds cos then sin of 2 pi i / 512.
extern "C" __global__ void dtln_spectrum(const float* win, i64 woff, const float* tab, float* mag, float* spec) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= DTLN_BINS) return;
  const float* x = win + woff;
  float re[4] = {0.0f, 0.0f, 0.0f, 0.0f}, im[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int n = 0; n < DTLN_BLOCK; n += 4) {
    for (int u = 0; u < 4; ++u) {
      int i = (k * (n + u)) & (DTLN_BLOCK - 1);
      re[u] += x[n + u] * tab[i];
      im[u] -= x[n + u] * tab[DTLN_BLOCK + i];
    }
  }
  float r = (re[0] + re[1]) + (re[2] + re[3]);
  float m = (im[0] + im[1]) + (im[2] + im[3]);
  if (k == 0 || k == DTLN_BINS - 1) m = 0.0f;
  mag[k] = sqrtf(r * r + m * m);
  spec[2 * k] = r;
  spec[2 * k + 1] = m;
}

// The block of the masked spectrum (the inverse transform, 1 / 512 included).
extern "C" __global__ void dtln_synth(const float* spec, const float* mask, const float* tab, float* y) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= DTLN_BLOCK) return;
  int last = DTLN_BINS - 1;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 1; k < last; ++k) {
    int i = (k * n) & (DTLN_BLOCK - 1);
    acc[k & 3] += mask[k] * (spec[2 * k] * tab[i] - spec[2 * k + 1] * tab[DTLN_BLOCK + i]);
  }
  float ends = spec[0] * mask[0] + ((n & 1) ? -1.0f : 1.0f) * spec[2 * last] * mask[last];
  y[n] = (ends + 2.0f * ((acc[0] + acc[1]) + (acc[2] + acc[3]))) / DTLN_BLOCK;
}

// The four gates of an LSTM layer before their activations:
// z = w * x + r * h + b, with w [inp, 4 * hidden] and r [hidden, 4 * hidden].
extern "C" __global__ void dtln_gates(const float* w, const float* x, i64 xoff, int inp, const float* r,
                                      const float* h, i64 hoff, const float* b, float* z, int hidden) {
  int o = blockIdx.x * blockDim.x + threadIdx.x;
  int n = 4 * hidden;
  if (o >= n) return;
  const float* xv = x + xoff;
  const float* hv = h + hoff;
  z[o] = b[o] + dtln_column(w, n, o, xv, inp) + dtln_column(r, n, o, hv, hidden);
}

// The LSTM update from its gates (input, forget, cell, output), in place.
extern "C" __global__ void dtln_cell(const float* z, float* h, float* c, i64 soff, int hidden) {
  int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= hidden) return;
  float i = 1.0f / (1.0f + expf(-z[u]));
  float f = 1.0f / (1.0f + expf(-z[hidden + u]));
  float g = tanhf(z[2 * hidden + u]);
  float o = 1.0f / (1.0f + expf(-z[3 * hidden + u]));
  float cell = f * c[soff + u] + i * g;
  c[soff + u] = cell;
  h[soff + u] = o * tanhf(cell);
}

// y = sigmoid(w * x + b), times `scale` when there is one.
extern "C" __global__ void dtln_dense(const float* w, const float* b, const float* x, i64 xoff, const float* scale,
                                      float* y, int out, int inp) {
  int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out) return;
  const float* xv = x + xoff;
  float acc = b[o] + dtln_column(w, out, o, xv, inp);
  float s = 1.0f / (1.0f + expf(-acc));
  y[o] = scale ? s * scale[o] : s;
}

// y[yoff + o] = sum_j w[j, o] * x[j], without a bias: the learned transforms
// of stage 2.
extern "C" __global__ void dtln_linear(const float* w, const float* x, float* y, i64 yoff, int out, int inp) {
  int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out) return;
  y[yoff + o] = dtln_column(w, out, o, x, inp);
}

// The normalisation of one vector over all its values; every thread works
// out the mean and the variance for itself (n is a few hundred).
extern "C" __global__ void dtln_norm(const float* x, const float* gain, const float* bias, float* y, int n, float eps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float mean = 0.0f;
  for (int j = 0; j < n; ++j) mean += x[j];
  mean /= (float)n;
  float var = 0.0f;
  for (int j = 0; j < n; ++j) {
    float d = x[j] - mean;
    var += d * d;
  }
  var /= (float)n;
  y[i] = (x[i] - mean) / sqrtf(var + eps) * gain[i] + bias[i];
}

// ---------------------------------------------------------------------------
// DeepFilterNet3 (`src/dfn_net.rs`): three small networks, one frame of 10 ms
// at a time. Each kernel is a thread per output value.

// 0 none, 1 relu, 2 sigmoid, 3 tanh
__device__ float dfn_act(float v, int act) {
  if (act == 1) return v > 0.0f ? v : 0.0f;
  if (act == 2) return 1.0f / (1.0f + expf(-v));
  if (act == 3) return tanhf(v);
  return v;
}

// A convolution over frequency and over the last `kt` frames. `x` holds `kt`
// frames of [groups * inp_g, fin], the oldest in slot `t0` (a ring); `w` is
// [out, inp_g, kt, kf]; the frequency axis is padded by (kf - 1) / 2.
extern "C" __global__ void dfn_conv(const float* x, i64 xoff, int t0, const float* w, const float* b, float* y,
                                    i64 yoff, int out, int inp_g, int groups, int kt, int kf, int stride, int fin,
                                    int fout, int act) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= out * fout) return;
  int o = i / fout;
  int f = i % fout;
  int g = o / (out / groups);
  int pad = (kf - 1) / 2;
  i64 frame = (i64)inp_g * groups * fin;
  float acc = b ? b[o] : 0.0f;
  for (int t = 0; t < kt; ++t) {
    const float* xs = x + xoff + ((t0 + t) % kt) * frame;
    for (int ci = 0; ci < inp_g; ++ci) {
      const float* xc = xs + (i64)(g * inp_g + ci) * fin;
      const float* wr = w + (((i64)o * inp_g + ci) * kt + t) * kf;
      for (int k = 0; k < kf; ++k) {
        int p = f * stride + k - pad;
        if (p >= 0 && p < fin) acc += wr[k] * xc[p];
      }
    }
  }
  y[yoff + i] = dfn_act(acc, act);
}

// A depthwise transposed convolution over frequency: kernel 3, stride 2,
// padding 1, output padding 1, so [ch, fin] becomes [ch, 2 * fin].
extern "C" __global__ void dfn_convt(const float* x, const float* w, float* y, int ch, int fin) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int fout = 2 * fin;
  if (i >= ch * fout) return;
  int c = i / fout;
  int j = i % fout;
  float acc = 0.0f;
  for (int k = 0; k < 3; ++k) {
    int n = j + 1 - k;
    if (n >= 0 && (n & 1) == 0 && n / 2 < fin) acc += w[c * 3 + k] * x[(i64)c * fin + n / 2];
  }
  y[i] = acc;
}

// A linear layer in groups: y[g, h] = act(sum_i x[g, i] * w[g, i, h]).
extern "C" __global__ void dfn_grouped(const float* x, i64 xoff, const float* w, float* y, i64 yoff, int groups,
                                       int inp, int out, int act) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= groups * out) return;
  int g = i / out;
  int h = i % out;
  const float* xg = x + xoff + (i64)g * inp;
  const float* wg = w + (i64)g * inp * out;
  float a0 = 0.0f, a1 = 0.0f;
  int j = 0;
  for (; j + 1 < inp; j += 2) {
    a0 += xg[j] * wg[(i64)j * out + h];
    a1 += xg[j + 1] * wg[(i64)(j + 1) * out + h];
  }
  for (; j < inp; ++j) a0 += xg[j] * wg[(i64)j * out + h];
  y[yoff + i] = dfn_act(a0 + a1, act);
}

// y = w * x + b with w stored [inp, out] (see `dtln_column`).
extern "C" __global__ void dfn_affine(const float* x, i64 xoff, const float* w, const float* b, float* y, i64 yoff,
                                      int inp, int out) {
  int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out) return;
  y[yoff + o] = b[o] + dtln_column(w, out, o, x + xoff, inp);
}

// The GRU update from its two affine halves, gates in the order update,
// reset, new (the reset applies to the hidden half of the new gate):
// h = (1 - z) * n + z * h.
extern "C" __global__ void dfn_gru_cell(const float* gx, const float* gh, float* h, int hidden) {
  int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= hidden) return;
  float z = 1.0f / (1.0f + expf(-(gx[u] + gh[u])));
  float r = 1.0f / (1.0f + expf(-(gx[hidden + u] + gh[hidden + u])));
  float n = tanhf(gx[2 * hidden + u] + r * gh[2 * hidden + u]);
  h[u] = (1.0f - z) * n + z * h[u];
}

// [a, b] to [b, a].
extern "C" __global__ void dfn_swap(const float* x, float* y, int a, int b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a * b) return;
  int p = i / b;
  int q = i % b;
  y[(i64)q * a + p] = x[i];
}
