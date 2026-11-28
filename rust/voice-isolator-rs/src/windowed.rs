//! The offline model on live audio, over a sliding window: the `max-quality`
//! setting of a live session.
//!
//! The offline checkpoint is the better of the two, and it is not a stream:
//! every frame of a render sees the whole clip. Here it renders, once per
//! step, the last seconds of the microphone: some past, the step itself, and
//! a little audio after the step (the look-ahead). Only the step is kept, so
//! each sample is heard as rendered with that much of its future known.
//!
//! The price is delay and work. A sample waits for its step to fill, for the
//! look-ahead after it and for the render, which is of the whole window
//! every step. `examples/quality_probe.rs` measures what it buys.

use anyhow::{bail, Result};

use crate::isolator::VoiceIsolator;

/// The seams between steps are blended over this much: the render before
/// already covered the start of a step, as look-ahead.
const BLEND_SECONDS: f64 = 0.01;

/// The shape of the window, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// Audio before the step that the render sees.
    pub past: f64,
    /// Audio after the step that the render sees: the look-ahead.
    pub ahead: f64,
    /// Audio kept from each render.
    pub step: f64,
}

/// What a live session uses. Measured with `examples/quality_probe.rs`
/// (`optimisation/PLAN.md`): less look-ahead than this isolates no better
/// than the realtime model on some material, and more of it, or more past,
/// adds delay or work for a few hundredths of a decibel.
pub const LIVE: Shape = Shape {
    past: 1.0,
    ahead: 0.35,
    step: 0.25,
};

/// The offline model with the shape of its window, in samples.
pub struct Windowed {
    pub model: VoiceIsolator,
    past: usize,
    ahead: usize,
    step: usize,
    blend: usize,
}

impl Windowed {
    /// `model` must have been loaded in the offline mode.
    pub fn new(model: VoiceIsolator, shape: Shape) -> Result<Windowed> {
        let rate = model.sample_rate() as f64;
        let samples = |seconds: f64| (seconds * rate).round() as usize;
        let (past, ahead, step) = (
            samples(shape.past),
            samples(shape.ahead),
            samples(shape.step),
        );
        let blend = samples(BLEND_SECONDS).min(ahead).min(step);
        if step == 0 {
            bail!("the window's step must be longer than a sample");
        }
        Ok(Windowed {
            model,
            past,
            ahead,
            step,
            blend,
        })
    }

    pub fn sample_rate(&self) -> usize {
        self.model.sample_rate()
    }

    /// Samples kept from each render.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Samples of a render.
    pub fn window(&self) -> usize {
        self.past + self.step + self.ahead
    }

    fn render(&self, window: &[f32]) -> Result<Vec<f32>> {
        self.model
            .isolate(window, self.sample_rate(), None, None, None)
    }

    /// Pays the one-time costs of a first render before audio is flowing.
    pub fn warm_up(&self) -> Result<()> {
        let quiet = vec![0f32; self.window()];
        self.render(&quiet)?;
        self.render(&quiet)?;
        Ok(())
    }

    pub fn stream(&self) -> Stream<'_> {
        Stream {
            of: self,
            steps: Steps::new(self.past, self.ahead, self.step, self.blend),
        }
    }
}

pub struct Stream<'a> {
    of: &'a Windowed,
    steps: Steps,
}

impl Stream<'_> {
    /// A sample comes out this long after it went in, beyond the step it
    /// waits to fill: the look-ahead.
    pub fn latency_samples(&self) -> usize {
        self.steps.ahead
    }

    /// Takes samples and returns the samples ready so far: a step for every
    /// step that filled, each rendered with the look-ahead after it.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let model = self.of;
        self.steps.push(samples, |window| model.render(window))
    }
}

/// The bookkeeping of the sliding window, apart from the model.
struct Steps {
    past: usize,
    ahead: usize,
    step: usize,
    blend: usize,
    /// The newest samples, the length of a render; silence before the start.
    window: Vec<f32>,
    /// Samples that came in since the last render.
    fresh: usize,
    /// The start of the next step as the last render had it.
    carried: Vec<f32>,
}

impl Steps {
    fn new(past: usize, ahead: usize, step: usize, blend: usize) -> Steps {
        Steps {
            past,
            ahead,
            step,
            blend,
            window: vec![0.0; past + step + ahead],
            fresh: 0,
            carried: vec![],
        }
    }

    fn push(
        &mut self,
        samples: &[f32],
        mut render: impl FnMut(&[f32]) -> Result<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let mut out = vec![];
        let mut rest = samples;
        while !rest.is_empty() {
            let take = rest.len().min(self.step - self.fresh);
            self.window.copy_within(take.., 0);
            let at = self.window.len() - take;
            self.window[at..].copy_from_slice(&rest[..take]);
            self.fresh += take;
            rest = &rest[take..];
            if self.fresh == self.step {
                self.fresh = 0;
                let rendered = render(&self.window)?;
                if rendered.len() != self.window.len() {
                    bail!("a render of the window came back with another length");
                }
                let kept = self.past..self.past + self.step;
                let mut step = rendered[kept.clone()].to_vec();
                // a seam: from what the render before made of these samples
                // to what this one makes of them
                for (i, old) in self.carried.iter().enumerate() {
                    let weight = (i + 1) as f32 / (self.carried.len() + 1) as f32;
                    step[i] = old + (step[i] - old) * weight;
                }
                self.carried = rendered[kept.end..kept.end + self.blend].to_vec();
                out.extend(step);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i + 1) as f32).collect()
    }

    #[test]
    fn what_comes_out_is_what_went_in_the_look_ahead_later() {
        // a render that changes nothing shows the bookkeeping alone
        let (past, ahead, step) = (7, 3, 4);
        let x = ramp(40);
        let mut steps = Steps::new(past, ahead, step, 2);
        let mut out = vec![];
        for piece in x.chunks(5) {
            out.extend(steps.push(piece, |w| Ok(w.to_vec())).unwrap());
        }

        // whole steps only, each sample `ahead` samples late
        assert_eq!(out.len(), 40);
        assert_eq!(out[..ahead], [0.0; 3]);
        assert_eq!(out[ahead..], x[..40 - ahead]);
    }

    #[test]
    fn a_render_sees_the_past_the_step_and_the_look_ahead() {
        let (past, ahead, step) = (4, 2, 3);
        let mut steps = Steps::new(past, ahead, step, 0);
        let mut seen = vec![];
        steps
            .push(&ramp(6), |w| {
                seen.push(w.to_vec());
                Ok(w.to_vec())
            })
            .unwrap();

        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], [0., 0., 0., 0., 0., 0., 1., 2., 3.]);
        assert_eq!(seen[1], [0., 0., 0., 1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    fn a_seam_goes_from_the_render_before_to_the_new_one() {
        // each render is a constant, one higher than the last
        let (past, ahead, step, blend) = (2, 3, 4, 3);
        let mut steps = Steps::new(past, ahead, step, blend);
        let mut level = 0.0;
        let out = steps
            .push(&[0.0; 8], |w| {
                level += 1.0;
                Ok(vec![level; w.len()])
            })
            .unwrap();

        assert_eq!(out[..4], [1.0; 4]);
        assert_eq!(out[4..], [1.25, 1.5, 1.75, 2.0]);
    }

    #[test]
    fn a_render_of_another_length_is_an_error() {
        let mut steps = Steps::new(2, 1, 2, 1);
        assert!(steps.push(&[0.0; 2], |_| Ok(vec![0.0; 3])).is_err());
    }
}
