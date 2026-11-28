//! STFT, iSTFT and the decoder's spectral correction, in float32 on the CPU
//! (`model.py`: `stft`, `istft`, `correction`, `bounded_correction`).
//!
//! Spectra are frame-major: `[frames][bins]`.

use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub struct Fft {
    pub n: usize,
    pub window: Vec<f32>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
}

/// `torch.hann_window(n)` (periodic).
pub fn hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32)
        .collect()
}

impl Fft {
    pub fn new(n: usize) -> Fft {
        let mut planner = RealFftPlanner::<f32>::new();
        Fft {
            n,
            window: hann(n),
            forward: planner.plan_fft_forward(n),
            inverse: planner.plan_fft_inverse(n),
        }
    }

    pub fn bins(&self) -> usize {
        self.n / 2 + 1
    }

    /// rfft of one windowed segment of `n` samples.
    pub fn analyze(&self, segment: &[f32]) -> Vec<Complex32> {
        let mut input: Vec<f32> = segment
            .iter()
            .zip(&self.window)
            .map(|(x, w)| x * w)
            .collect();
        let mut out = self.forward.make_output_vec();
        self.forward.process(&mut input, &mut out).expect("rfft");
        out
    }

    /// irfft (normalized by 1/n, as torch) of one spectrum, times the window.
    /// The imaginary parts of the DC and Nyquist bins are ignored, as by
    /// pocketfft's c2r transform.
    pub fn synthesize(&self, spectrum: &[Complex32]) -> Vec<f32> {
        let mut s = spectrum.to_vec();
        s[0].im = 0.0;
        let last = s.len() - 1;
        s[last].im = 0.0;
        let mut out = self.inverse.make_output_vec();
        self.inverse.process(&mut s, &mut out).expect("irfft");
        let scale = 1.0 / self.n as f32;
        out.iter_mut()
            .zip(&self.window)
            .for_each(|(v, w)| *v = *v * scale * w);
        out
    }
}

/// `torch.stft(center=True)`: reflect padding when the clip is longer than
/// half a window, zeros otherwise.
pub fn stft(fft: &Fft, audio: &[f32], hop: usize) -> Vec<Vec<Complex32>> {
    let n = audio.len();
    let pad = fft.n / 2;
    let reflect = n > pad;
    let at = |i: isize| -> f32 {
        let n = n as isize;
        if (0..n).contains(&i) {
            audio[i as usize]
        } else if !reflect {
            0.0
        } else if i < 0 {
            audio[(-i) as usize]
        } else {
            audio[(2 * (n - 1) - i) as usize]
        }
    };
    let frames = 1 + n / hop;
    (0..frames)
        .map(|f| {
            let start = (f * hop) as isize - pad as isize;
            let segment: Vec<f32> = (0..fft.n as isize).map(|j| at(start + j)).collect();
            fft.analyze(&segment)
        })
        .collect()
}

/// `torch.istft(center=True, length=length)` of frame-major spectra.
pub fn istft(fft: &Fft, spectra: &[Vec<Complex32>], hop: usize, length: usize) -> Vec<f32> {
    let frames = spectra.len();
    let total = fft.n + hop * (frames.saturating_sub(1));
    let mut y = vec![0f32; total];
    let mut env = vec![0f32; total];
    let sq: Vec<f32> = fft.window.iter().map(|w| w * w).collect();
    for (f, s) in spectra.iter().enumerate() {
        let frame = fft.synthesize(s);
        let at = f * hop;
        for j in 0..fft.n {
            y[at + j] += frame[j];
            env[at + j] += sq[j];
        }
    }
    let start = fft.n / 2;
    (0..length)
        .map(|i| {
            let k = start + i;
            if k < total {
                y[k] / env[k]
            } else {
                0.0
            }
        })
        .collect()
}

/// The complex change of the spectrum the decoder's output encodes:
/// `spectrum * (2 tanh(r0) + 2i tanh(r1)) + bounded residual(r2, r3)`.
pub fn correction(raw: &[f32], spectrum: &[Complex32], bound: f32) -> Vec<Complex32> {
    spectrum
        .iter()
        .enumerate()
        .map(|(b, s)| {
            let r = &raw[4 * b..4 * b + 4];
            let mask = Complex32::new(2.0 * r[0].tanh(), 2.0 * r[1].tanh());
            let (c0, c1) = (r[2].tanh(), r[3].tanh());
            let norm = (c0 * c0 + c1 * c1).sqrt().max(1.0);
            let magnitude = bound * s.norm();
            let residual = Complex32::new(c0 / norm * magnitude, c1 / norm * magnitude);
            s * mask + residual
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_istft_round_trip() {
        let fft = Fft::new(2048);
        let x: Vec<f32> = (0..20000)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let s = stft(&fft, &x, 480);
        assert_eq!(s.len(), 1 + 20000 / 480);
        let y = istft(&fft, &s, 480, x.len());
        let err = x
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 1e-5, "{err}");
    }
}
