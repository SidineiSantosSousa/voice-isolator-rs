//! The per-band encoders and decoder heads as a few batched operations
//! (`streaming.py`: `_PackedBands`).
//!
//! The model runs one small layer per band, 46 of them, for each of the
//! encoder and the decoder; one at a time each is a separate GPU dispatch,
//! which dominates a stream's block of a few frames. Here the bands' weights
//! are stacked, zero-padded to the widest band, so each step is one batched
//! operation over every band, and the valid outputs are gathered back in the
//! bands' order. The encoder's layer norm runs on the host, over the few
//! spectrum values of each band, before the one upload.

use realfft::num_complex::Complex32;

use crate::backend::{Device, Tensor};
use crate::weights::HostTensor;

pub const LN_EPS: f32 = 1e-5;

/// Host-side weights of one band's encoder and head, as read from the checkpoint.
pub struct BandWeights {
    pub enc_norm_w: HostTensor,
    pub enc_norm_b: HostTensor,
    pub enc_w: HostTensor,
    pub enc_b: HostTensor,
    pub head_norm_w: HostTensor,
    pub head_norm_b: HostTensor,
    pub head_w: HostTensor,
    pub head_b: HostTensor,
    pub out_w: HostTensor,
    pub out_b: HostTensor,
}

pub struct PackedBands {
    edges: Vec<(usize, usize)>,
    width: usize,
    /// Encoder inputs per band, padded: twice the widest band's bins.
    in_max: usize,
    /// Head outputs per band, padded: four times the widest band's bins.
    out_max: usize,
    enc_norm_w: Vec<Vec<f32>>,
    enc_norm_b: Vec<Vec<f32>>,
    enc_w: Tensor,
    enc_b: Tensor,
    band_embedding: Tensor,
    head_norm_w: Tensor,
    head_norm_b: Tensor,
    head_w: Tensor,
    head_b: Tensor,
    out_w: Tensor,
    out_b: Tensor,
}

impl PackedBands {
    pub fn new(
        dev: &Device,
        edges: &[(usize, usize)],
        width: usize,
        band_embedding: &[f32],
        bands: Vec<BandWeights>,
    ) -> PackedBands {
        let n = edges.len();
        let widest = edges.iter().map(|&(a, b)| b - a).max().unwrap_or(1);
        let (in_max, out_max) = (2 * widest, 4 * widest);
        let mut enc_w = vec![0f32; n * width * in_max];
        let mut enc_b = vec![0f32; n * width];
        let mut head_norm_w = vec![0f32; n * width];
        let mut head_norm_b = vec![0f32; n * width];
        let mut head_w = vec![0f32; n * width * width];
        let mut head_b = vec![0f32; n * width];
        let mut out_w = vec![0f32; n * out_max * width];
        let mut out_b = vec![0f32; n * out_max];
        for (k, (bw, &(a, b))) in bands.iter().zip(edges).enumerate() {
            let (cols, outs) = (2 * (b - a), 4 * (b - a));
            for row in 0..width {
                let dst = (k * width + row) * in_max;
                enc_w[dst..dst + cols]
                    .copy_from_slice(&bw.enc_w.data[row * cols..(row + 1) * cols]);
            }
            enc_b[k * width..(k + 1) * width].copy_from_slice(&bw.enc_b.data);
            head_norm_w[k * width..(k + 1) * width].copy_from_slice(&bw.head_norm_w.data);
            head_norm_b[k * width..(k + 1) * width].copy_from_slice(&bw.head_norm_b.data);
            head_w[k * width * width..(k + 1) * width * width].copy_from_slice(&bw.head_w.data);
            head_b[k * width..(k + 1) * width].copy_from_slice(&bw.head_b.data);
            let dst = k * out_max * width;
            out_w[dst..dst + outs * width].copy_from_slice(&bw.out_w.data);
            out_b[k * out_max..k * out_max + outs].copy_from_slice(&bw.out_b.data);
        }
        PackedBands {
            edges: edges.to_vec(),
            width,
            in_max,
            out_max,
            enc_norm_w: bands.iter().map(|b| b.enc_norm_w.data.clone()).collect(),
            enc_norm_b: bands.iter().map(|b| b.enc_norm_b.data.clone()).collect(),
            enc_w: dev.upload(&enc_w),
            enc_b: dev.upload(&enc_b),
            band_embedding: dev.upload(band_embedding),
            head_norm_w: dev.upload(&head_norm_w),
            head_norm_b: dev.upload(&head_norm_b),
            head_w: dev.upload(&head_w),
            head_b: dev.upload(&head_b),
            out_w: dev.upload(&out_w),
            out_b: dev.upload(&out_b),
        }
    }

    pub fn bands(&self) -> usize {
        self.edges.len()
    }

    /// The normalized encoder inputs [bands, clips * frames, in_max] of
    /// frame-major spectra (`spectra[clip][frame][bin]`), zero-padded.
    fn encoder_input(&self, spectra: &[Vec<Vec<Complex32>>]) -> Vec<f32> {
        let (clips, frames) = (spectra.len(), spectra[0].len());
        let n = clips * frames;
        let mut host = vec![0f32; self.bands() * n * self.in_max];
        for (k, &(a, b)) in self.edges.iter().enumerate() {
            let cols = 2 * (b - a);
            let (w, bias) = (&self.enc_norm_w[k], &self.enc_norm_b[k]);
            for (c, clip) in spectra.iter().enumerate() {
                for (f, frame) in clip.iter().enumerate() {
                    let row = &mut host[(k * n + c * frames + f) * self.in_max..][..cols];
                    for (i, v) in frame[a..b].iter().enumerate() {
                        row[2 * i] = v.re;
                        row[2 * i + 1] = v.im;
                    }
                    let mean = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                    let var =
                        row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / cols as f64;
                    let (mean, inv) = (mean as f32, (1.0 / (var + LN_EPS as f64).sqrt()) as f32);
                    for i in 0..cols {
                        row[i] = (row[i] - mean) * inv * w[i] + bias[i];
                    }
                }
            }
        }
        host
    }

    /// `model.encode`: band tokens [clips, bands, frames, width].
    /// `lookahead` is the look-ahead embedding row in force, when the
    /// checkpoint has one.
    pub fn encode(
        &self,
        dev: &Device,
        spectra: &[Vec<Vec<Complex32>>],
        lookahead: Option<&Tensor>,
    ) -> Tensor {
        let (clips, frames, w) = (spectra.len(), spectra[0].len(), self.width);
        let (bands, n) = (self.bands(), clips * frames);
        let input = dev.upload(&self.encoder_input(spectra));
        let mut features = dev.banded_linear(
            &input,
            &self.enc_w,
            Some(&self.enc_b),
            bands,
            n,
            w,
            self.in_max,
        );
        dev.add_bias_grouped(&mut features, 0, bands * n, w, w, n, &self.band_embedding);
        if let Some(row) = lookahead {
            dev.add_bias(&mut features, 0, bands * n, w, w, row);
        }
        if clips == 1 {
            features
        } else {
            // [bands, clips, frames * width] -> [clips, bands, frames * width]
            dev.transpose12(&features, 1, bands, clips, frames * w)
        }
    }

    /// `model.denoise_decoder` after its conditioning: the heads over
    /// features [clips, bands, frames, width]; returns the raw output
    /// host-side, `[clip][frame][bin * 4]`.
    pub fn decode(
        &self,
        dev: &Device,
        features: Tensor,
        clips: usize,
        frames: usize,
    ) -> Vec<Vec<Vec<f32>>> {
        let (bands, w, n) = (self.bands(), self.width, clips * frames);
        let features = if clips == 1 {
            features
        } else {
            dev.transpose12(&features, 1, clips, bands, frames * w)
        };
        let mut normed = dev.empty(bands * n * w);
        dev.layernorm_grouped(
            &features,
            0,
            &mut normed,
            0,
            bands * n,
            w,
            n,
            &self.head_norm_w,
            &self.head_norm_b,
            LN_EPS,
        );
        let mut hidden =
            dev.banded_linear(&normed, &self.head_w, Some(&self.head_b), bands, n, w, w);
        dev.gelu(&mut hidden, 0, bands * n * w);
        let om = self.out_max;
        let raw = dev.banded_linear(&hidden, &self.out_w, Some(&self.out_b), bands, n, om, w);
        let host = dev.download(&raw);
        let bins = self.edges.last().map_or(0, |e| e.1);
        (0..clips)
            .map(|c| {
                (0..frames)
                    .map(|f| {
                        let mut row = Vec::with_capacity(4 * bins);
                        for (k, &(a, b)) in self.edges.iter().enumerate() {
                            let start = (k * n + c * frames + f) * om;
                            row.extend_from_slice(&host[start..start + 4 * (b - a)]);
                        }
                        row
                    })
                    .collect()
            })
            .collect()
    }
}
