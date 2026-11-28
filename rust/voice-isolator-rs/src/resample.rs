//! kaiser_best resampling (`audio.py`: `resample`), a port of torchaudio's
//! `sinc_interp_kaiser` with `lowpass_filter_width=64`,
//! `rolloff=0.9475937167399596` and `beta=14.769656459379492`.

use rayon::prelude::*;

const LOWPASS_FILTER_WIDTH: f64 = 64.0;
const ROLLOFF: f64 = 0.9475937167399596;
const BETA: f64 = 14.769656459379492;

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Modified Bessel function of the first kind, order zero (power series).
fn i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..500 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The polyphase filter of one rate pair, reduced by their gcd: every
/// `orig` input samples give `new` output samples, one per kernel.
struct Design {
    orig: usize,
    new: usize,
    width: usize,
    taps: usize,
    kernels: Vec<Vec<f32>>,
}

fn design(orig: usize, new: usize) -> Design {
    let g = gcd(orig, new);
    let (orig, new) = (orig / g, new / g);
    let base = orig.min(new) as f64 * ROLLOFF;
    let width = (LOWPASS_FILTER_WIDTH * orig as f64 / base).ceil() as usize;
    let taps = 2 * width + orig;
    let i0b = i0(BETA);
    // kernels[phase][tap], computed in float32 like torchaudio for a float32 input
    let kernels: Vec<Vec<f32>> = (0..new)
        .map(|phase| {
            (0..taps)
                .map(|j| {
                    let idx = (j as f32 - width as f32) / orig as f32;
                    let mut t = (-(phase as f32)) / new as f32 + idx;
                    t *= base as f32;
                    let t = t.clamp(-(LOWPASS_FILTER_WIDTH as f32), LOWPASS_FILTER_WIDTH as f32);
                    let r = t as f64 / LOWPASS_FILTER_WIDTH;
                    let window = (i0(BETA * (1.0 - r * r).max(0.0).sqrt()) / i0b) as f32;
                    let tp = t * std::f32::consts::PI;
                    let sinc = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
                    sinc * window * (base / orig as f64) as f32
                })
                .collect()
        })
        .collect();
    Design {
        orig,
        new,
        width,
        taps,
        kernels,
    }
}

fn dot(kernel: &[f32], segment: &[f32]) -> f32 {
    kernel
        .iter()
        .zip(segment)
        .map(|(a, b)| (*a as f64) * (*b as f64))
        .sum::<f64>() as f32
}

/// The same filter for audio that arrives in pieces (the live mode): each
/// `push` returns the samples that became computable. The output lags the
/// input by the filter's half width (about 4 ms at 16 kHz to 48 kHz).
pub struct StreamResampler {
    design: Option<Design>,
    buffer: Vec<f32>,
}

impl StreamResampler {
    pub fn new(orig: usize, new: usize) -> StreamResampler {
        if orig == new {
            return StreamResampler {
                design: None,
                buffer: vec![],
            };
        }
        let d = design(orig, new);
        StreamResampler {
            buffer: vec![0.0; d.width],
            design: Some(d),
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        let Some(d) = &self.design else {
            return samples.to_vec();
        };
        self.buffer.extend_from_slice(samples);
        let mut out = vec![];
        let mut at = 0;
        while at + d.taps <= self.buffer.len() {
            let segment = &self.buffer[at..at + d.taps];
            out.extend(d.kernels.iter().map(|k| dot(k, segment)));
            at += d.orig;
        }
        self.buffer.drain(..at);
        out
    }
}

/// Resamples `wav` from `orig` Hz to `new` Hz; identity when they match.
pub fn resample(wav: &[f32], orig: usize, new: usize) -> Vec<f32> {
    if orig == new {
        return wav.to_vec();
    }
    let Design {
        orig,
        new,
        width,
        taps,
        kernels,
    } = design(orig, new);
    let length = wav.len();
    let mut padded = vec![0f32; width + length + width + orig];
    padded[width..width + length].copy_from_slice(wav);
    let steps = (padded.len() - taps) / orig + 1;
    // torchaudio rounds the quotient to float32 before the ceil
    let target = ((new as f64 * length as f64 / orig as f64) as f32).ceil() as usize;
    let mut out: Vec<f32> = (0..steps)
        .into_par_iter()
        .flat_map_iter(|s| {
            let seg = &padded[s * orig..s * orig + taps];
            kernels
                .iter()
                .map(|k| {
                    k.iter()
                        .zip(seg)
                        .map(|(a, b)| (*a as f64) * (*b as f64))
                        .sum::<f64>() as f32
                })
                .collect::<Vec<f32>>()
        })
        .collect();
    out.truncate(target);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_keeps_a_low_tone() {
        let x: Vec<f32> = (0..16000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
            .collect();
        let y = resample(&x, 16000, 48000);
        assert_eq!(y.len(), 48000);
        let mid: f32 = (1000..47000)
            .map(|i| (y[i] - (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48000.0).sin()).abs())
            .fold(0.0, f32::max);
        assert!(mid < 1e-3, "{mid}");
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;

    #[test]
    fn stream_matches_the_whole_clip() {
        let x: Vec<f32> = (0..16000)
            .map(|i| ((i as f32) * 0.05).sin() * 0.3)
            .collect();
        let whole = resample(&x, 16000, 48000);
        let mut r = StreamResampler::new(16000, 48000);
        let mut pieces = vec![];
        for chunk in x.chunks(333) {
            pieces.extend(r.push(chunk));
        }
        // the stream has not seen the clip's end: compare what it produced
        assert!(pieces.len() > 47000 && pieces.len() <= whole.len());
        let err = pieces
            .iter()
            .zip(&whole)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 1e-6, "{err}");
    }

    #[test]
    fn equal_rates_pass_through() {
        let mut r = StreamResampler::new(48000, 48000);
        assert_eq!(r.push(&[0.1, 0.2]), vec![0.1, 0.2]);
    }
}
