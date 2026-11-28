//! The program's icon, drawn here instead of loaded from a file: a
//! microphone on a disc whose colour is the state of the session. The same
//! picture serves the tray and the window.

/// What the tray icon says at a glance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayState {
    Stopped,
    Running,
    /// Starting, or waiting for a device or for the next try.
    Waiting,
    Failed,
    /// Running, and the processor does not keep up.
    Overloaded,
    /// Running, and sending silence.
    Muted,
}

impl TrayState {
    fn colour(self) -> [u8; 3] {
        match self {
            TrayState::Stopped => [112, 118, 130],
            TrayState::Running => [56, 176, 100],
            TrayState::Waiting => [226, 176, 52],
            TrayState::Failed => [220, 72, 64],
            TrayState::Overloaded => [238, 126, 36],
            TrayState::Muted => [86, 110, 160],
        }
    }
}

/// How much of the unit square's point (x, y) the microphone covers: 1
/// inside, 0 outside.
fn microphone(x: f32, y: f32) -> bool {
    let dx = (x - 0.5).abs();
    // the capsule: a rounded bar
    let capsule = {
        let (top, bottom, half) = (0.27, 0.52, 0.105);
        let nearest = y.clamp(top, bottom);
        (dx * dx + (y - nearest) * (y - nearest)).sqrt() <= half
    };
    // the holder: the lower half of a ring around the capsule
    let holder = {
        let r = (dx * dx + (y - 0.50) * (y - 0.50)).sqrt();
        y >= 0.50 && (0.185..=0.235).contains(&r)
    };
    let stem = dx <= 0.027 && (0.72..=0.80).contains(&y);
    let foot = dx <= 0.12 && (0.79..=0.84).contains(&y);
    capsule || holder || stem || foot
}

/// A bar from the lower left to the upper right: "muted".
fn slash(x: f32, y: f32) -> bool {
    let along = (x - 0.5) - (y - 0.5);
    let across = ((x - 0.5) + (y - 0.5)).abs() / std::f32::consts::SQRT_2;
    across <= 0.055 && along.abs() <= 0.62
}

/// The icon as `size` x `size` pixels of straight (not premultiplied) RGBA.
pub fn rgba(state: TrayState, size: u32) -> Vec<u8> {
    const SUB: u32 = 4;
    let [r, g, b] = state.colour();
    let mut out = Vec::with_capacity((size * size * 4) as usize);
    for py in 0..size {
        for px in 0..size {
            // (disc, white, dark) coverage over a grid of points in the pixel
            let (mut disc, mut white, mut dark) = (0u32, 0u32, 0u32);
            for sy in 0..SUB {
                for sx in 0..SUB {
                    let x = (px as f32 + (sx as f32 + 0.5) / SUB as f32) / size as f32;
                    let y = (py as f32 + (sy as f32 + 0.5) / SUB as f32) / size as f32;
                    let from_centre = ((x - 0.5).powi(2) + (y - 0.5).powi(2)).sqrt();
                    if from_centre > 0.48 {
                        continue;
                    }
                    disc += 1;
                    if state == TrayState::Muted && slash(x, y) {
                        dark += 1;
                    } else if microphone(x, y) {
                        white += 1;
                    }
                }
            }
            let n = (SUB * SUB) as f32;
            let (white, dark) = (white as f32 / n, dark as f32 / n);
            let plain = disc as f32 / n - white - dark;
            let covered = (disc as f32 / n).max(1e-6);
            let mix = |colour: u8| -> u8 {
                ((colour as f32 * plain + 255.0 * white + 34.0 * dark) / covered).round() as u8
            };
            out.extend_from_slice(&[mix(r), mix(g), mix(b), (255.0 * disc as f32 / n) as u8]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const STATES: [TrayState; 6] = [
        TrayState::Stopped,
        TrayState::Running,
        TrayState::Waiting,
        TrayState::Failed,
        TrayState::Overloaded,
        TrayState::Muted,
    ];

    #[test]
    fn every_state_has_its_own_picture() {
        let pictures: Vec<Vec<u8>> = STATES.iter().map(|s| rgba(*s, 32)).collect();
        for (i, p) in pictures.iter().enumerate() {
            assert_eq!(p.len(), 32 * 32 * 4);
            // a disc: clear corners, an opaque middle
            assert_eq!(p[3], 0);
            assert_eq!(p[(16 * 32 + 16) * 4 + 3], 255);
            assert!(pictures[..i].iter().all(|other| other != p));
        }
    }

    #[test]
    fn the_microphone_is_white_on_the_state_colour() {
        let p = rgba(TrayState::Running, 64);
        let at = |x: usize, y: usize| &p[(y * 64 + x) * 4..][..4];
        // the middle of the capsule, and the disc beside it
        assert_eq!(at(32, 26), [255, 255, 255, 255]);
        assert_eq!(at(10, 32), [56, 176, 100, 255]);
    }
}
