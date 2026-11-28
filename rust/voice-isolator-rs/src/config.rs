//! Architecture of a checkpoint (`model.py`: `VoiceIsolatorConfig`, `band_edges`).

use anyhow::{bail, Result};
use serde_json::Value;

pub const TRANSFORMER: &str = "transformer";
pub const MAMBA: &str = "mamba";

const TRAINING_ONLY_FIELDS: &[&str] = &[
    "activation_checkpointing",
    "checkpoint_every",
    "attention_backend",
    "offline_mode_prob",
    "dual_distill",
    "hint_sha256",
    "hint_bf16",
    "grid_width",
    "grid_hidden",
    "grid_kernel",
    "grid_stride",
    "grid_heads",
    "grid_qk_channels",
    "grid_output",
    "grid_normalize_input",
    "decision_head",
];

const KNOWN_FIELDS: &[&str] = &[
    "width",
    "block_types",
    "num_heads",
    "n_fft",
    "hop_length",
    "sample_rate",
    "band_plan",
    "correction_bound",
    "chunk_seconds",
    "overlap_seconds",
    "exclusive_self_attention",
    "exclusive_axes",
    "mamba_state",
    "mamba_conv",
    "mamba_expand",
    "causal",
    "lookahead_frames",
    "lookahead_frames_choices",
    "dual_mode",
    "mode_film",
    "attention_window_frames",
    "offline_passes",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockType {
    Transformer,
    Mamba,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub width: usize,
    pub block_types: Vec<BlockType>,
    pub num_heads: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub sample_rate: usize,
    /// (band width, upper limit) in Hz, per region of the spectrum.
    pub band_plan: Vec<(f64, f64)>,
    pub correction_bound: f32,
    pub chunk_seconds: f64,
    pub overlap_seconds: f64,
    pub exclusive_self_attention: bool,
    pub exclusive_axes: String,
    pub mamba_state: usize,
    pub mamba_conv: usize,
    pub mamba_expand: usize,
    pub causal: bool,
    pub lookahead_frames: usize,
    pub lookahead_frames_choices: Vec<usize>,
    pub dual_mode: bool,
    pub mode_film: bool,
    pub attention_window_frames: usize,
    pub offline_passes: usize,
}

impl Default for Config {
    fn default() -> Self {
        use BlockType::*;
        Config {
            width: 320,
            block_types: vec![
                Transformer,
                Mamba,
                Transformer,
                Mamba,
                Transformer,
                Mamba,
                Transformer,
            ],
            num_heads: 8,
            n_fft: 2048,
            hop_length: 480,
            sample_rate: 48000,
            band_plan: vec![
                (100.0, 1000.0),
                (250.0, 4000.0),
                (500.0, 8000.0),
                (1000.0, 16000.0),
                (2000.0, 24000.0),
            ],
            correction_bound: 0.5,
            chunk_seconds: 12.0,
            overlap_seconds: 2.0,
            exclusive_self_attention: true,
            exclusive_axes: "time".into(),
            mamba_state: 16,
            mamba_conv: 4,
            mamba_expand: 2,
            causal: false,
            lookahead_frames: 0,
            lookahead_frames_choices: vec![],
            dual_mode: false,
            mode_film: false,
            attention_window_frames: 0,
            offline_passes: 1,
        }
    }
}

fn is_empty_value(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// A whole number, also when written as a float (`4.0`), as Python accepts.
fn as_usize(v: &Value, name: &str) -> Result<usize> {
    if let Some(x) = v.as_u64() {
        return Ok(x as usize);
    }
    match v.as_f64() {
        Some(x) if x >= 0.0 && x.fract() == 0.0 && x < 9.0e15 => Ok(x as usize),
        _ => bail!("{name} must be a non-negative whole number, not {v}"),
    }
}

fn as_list<'a>(v: &'a Value, name: &str) -> Result<&'a Vec<Value>> {
    match v.as_array() {
        Some(a) => Ok(a),
        None => bail!("{name} must be a list, not {v}"),
    }
}

fn as_bool(v: &Value, name: &str) -> Result<bool> {
    // Python truthiness for the numbers an exporter may write (0, 1)
    match (v.as_bool(), v.as_f64()) {
        (Some(x), _) => Ok(x),
        (None, Some(x)) => Ok(x != 0.0),
        _ => bail!("{name} must be a boolean, not {v}"),
    }
}

fn as_f64(v: &Value, name: &str) -> Result<f64> {
    match v.as_f64() {
        Some(x) => Ok(x),
        None => bail!("{name} must be a number, not {v}"),
    }
}

impl Config {
    /// Builds the config from a checkpoint's architecture dictionary.
    /// Training-only fields are ignored; a value this port does not implement is refused.
    pub fn from_json(raw: &Value) -> Result<Config> {
        let obj = match raw.as_object() {
            Some(o) => o,
            None => bail!("checkpoint config is not a JSON object"),
        };
        let required: [(&str, Value); 3] = [
            ("representation", Value::String("bands".into())),
            (
                "decoder_type",
                Value::String("complex_mask_residual".into()),
            ),
            ("hint_checkpoint", Value::Null),
        ];
        for (name, value) in &required {
            if let Some(v) = obj.get(*name) {
                if v != value {
                    bail!("This package implements {name}={value}, not {v}.");
                }
            }
        }
        let mut unknown: Vec<&String> = obj
            .iter()
            .filter(|(k, v)| {
                !KNOWN_FIELDS.contains(&k.as_str())
                    && !TRAINING_ONLY_FIELDS.contains(&k.as_str())
                    && !required.iter().any(|(r, _)| r == k)
                    && !is_empty_value(v)
            })
            .map(|(k, _)| k)
            .collect();
        unknown.sort();
        if !unknown.is_empty() {
            bail!("Checkpoint config uses fields this package does not implement: {unknown:?}.");
        }
        let mut c = Config::default();
        for (k, v) in obj {
            match k.as_str() {
                "width" => c.width = as_usize(v, k)?,
                "num_heads" => c.num_heads = as_usize(v, k)?,
                "n_fft" => c.n_fft = as_usize(v, k)?,
                "hop_length" => c.hop_length = as_usize(v, k)?,
                "sample_rate" => c.sample_rate = as_usize(v, k)?,
                "mamba_state" => c.mamba_state = as_usize(v, k)?,
                "mamba_conv" => c.mamba_conv = as_usize(v, k)?,
                "mamba_expand" => c.mamba_expand = as_usize(v, k)?,
                "lookahead_frames" => c.lookahead_frames = as_usize(v, k)?,
                "attention_window_frames" => c.attention_window_frames = as_usize(v, k)?,
                "offline_passes" => {
                    // strict, as Python: an int, not a bool or a float
                    match v.as_u64() {
                        Some(p) if !v.is_boolean() => c.offline_passes = p as usize,
                        _ => bail!("offline_passes must be a whole number of passes, at least 1."),
                    }
                }
                "correction_bound" => c.correction_bound = as_f64(v, k)? as f32,
                "chunk_seconds" => c.chunk_seconds = as_f64(v, k)?,
                "overlap_seconds" => c.overlap_seconds = as_f64(v, k)?,
                "exclusive_self_attention" => c.exclusive_self_attention = as_bool(v, k)?,
                "causal" => c.causal = as_bool(v, k)?,
                "dual_mode" => c.dual_mode = as_bool(v, k)?,
                "mode_film" => c.mode_film = as_bool(v, k)?,
                "exclusive_axes" => match v.as_str() {
                    Some(s) => c.exclusive_axes = s.to_string(),
                    None => bail!("exclusive_axes must be a string"),
                },
                "block_types" => {
                    let mut out = vec![];
                    for item in as_list(v, k)? {
                        match item.as_str() {
                            Some(TRANSFORMER) => out.push(BlockType::Transformer),
                            Some(MAMBA) => out.push(BlockType::Mamba),
                            _ => bail!("block_types must be drawn from (transformer, mamba)."),
                        }
                    }
                    c.block_types = out;
                }
                "band_plan" => {
                    let mut out = vec![];
                    for pair in as_list(v, k)? {
                        match pair.as_array().map(|p| p.as_slice()) {
                            Some([a, b]) => out.push((as_f64(a, k)?, as_f64(b, k)?)),
                            _ => bail!("band_plan needs [width, upto] pairs"),
                        }
                    }
                    c.band_plan = out;
                }
                "lookahead_frames_choices" => {
                    let mut out = vec![];
                    for x in as_list(v, k)? {
                        out.push(as_usize(x, k)?);
                    }
                    c.lookahead_frames_choices = out;
                }
                _ => {}
            }
        }
        c.validate()?;
        Ok(c)
    }

    pub fn validate(&self) -> Result<()> {
        if self.width < 1 || self.num_heads < 1 || !self.width.is_multiple_of(2 * self.num_heads) {
            bail!("width must be a positive multiple of twice num_heads.");
        }
        if self.block_types.is_empty() {
            bail!("block_types must be drawn from (transformer, mamba).");
        }
        if self.n_fft < 4
            || !self.n_fft.is_multiple_of(2)
            || !(0 < self.hop_length && self.hop_length <= self.n_fft / 2)
        {
            bail!("n_fft must be even and hop_length within (0, n_fft / 2].");
        }
        if self.sample_rate < 1
            || self.band_plan.is_empty()
            || self.band_plan.iter().any(|&(w, u)| !(w >= 1.0 && u >= 1.0))
        {
            bail!("band_plan needs positive widths and limits.");
        }
        if !(0.0 < self.correction_bound && self.correction_bound < 1.0) {
            bail!("correction_bound must lie in (0, 1).");
        }
        if self.chunk_seconds * (self.sample_rate as f64) < self.n_fft as f64
            || !(0.0 < self.overlap_seconds && self.overlap_seconds <= self.chunk_seconds / 2.0)
        {
            bail!("chunk_seconds must cover one window and overlap_seconds lie in (0, chunk_seconds / 2].");
        }
        if !["both", "time", "band"].contains(&self.exclusive_axes.as_str()) {
            bail!("exclusive_axes must be one of (both, time, band).");
        }
        if self.mamba_state.min(self.mamba_conv).min(self.mamba_expand) < 1 {
            bail!("Mamba dimensions must be positive.");
        }
        let ch = &self.lookahead_frames_choices;
        if ch.windows(2).any(|w| w[0] >= w[1]) {
            bail!("lookahead_frames_choices must be distinct non-negative frame counts in ascending order.");
        }
        if !ch.is_empty() && !ch.contains(&self.lookahead_frames) {
            bail!("lookahead_frames must be one of lookahead_frames_choices.");
        }
        if (self.lookahead_frames > 0 || !ch.is_empty()) && !(self.causal || self.dual_mode) {
            bail!("A look-ahead needs a causal or dual-mode model.");
        }
        if self.dual_mode && (self.causal || ch.is_empty()) {
            bail!("dual_mode builds a two-sided model switched per forward: leave causal off and list the streaming positions.");
        }
        if self.mode_film && ch.is_empty() {
            bail!("mode_film needs lookahead_frames_choices.");
        }
        if self.attention_window_frames > 0 && !self.causal {
            bail!("attention_window_frames needs a causal model and cannot be negative.");
        }
        if self.offline_passes < 1 {
            bail!("offline_passes must be a whole number of passes, at least 1.");
        }
        if self.offline_passes > 1 && self.causal {
            bail!("A causal model streams in one pass: offline_passes above 1 needs a two-sided or dual-mode model.");
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.width / self.num_heads
    }

    pub fn inner(&self) -> usize {
        self.mamba_expand * self.width
    }

    pub fn dt_rank(&self) -> usize {
        self.width.div_ceil(16)
    }

    pub fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    pub fn exclusive_time(&self) -> bool {
        self.exclusive_self_attention
            && (self.exclusive_axes == "both" || self.exclusive_axes == "time")
    }

    pub fn exclusive_band(&self) -> bool {
        self.exclusive_self_attention
            && (self.exclusive_axes == "both" || self.exclusive_axes == "band")
    }
}

/// Python's `round` (halves to even) for a non-negative ratio.
fn py_round(x: f64) -> usize {
    let r = x.round_ties_even();
    if r < 0.0 {
        0
    } else {
        r as usize
    }
}

/// Bin ranges [start, end) of the bands, covering every bin once.
pub fn band_edges(c: &Config) -> Vec<(usize, usize)> {
    let n_bins = c.n_bins();
    let hz_per_bin = c.sample_rate as f64 / c.n_fft as f64;
    let mut edges = vec![];
    let mut start = 0;
    for &(width_hz, upto_hz) in &c.band_plan {
        let width = py_round(width_hz / hz_per_bin).max(1);
        let upto = n_bins.min(py_round(upto_hz / hz_per_bin));
        while start < upto {
            let end = (start + width).min(upto);
            edges.push((start, end));
            start = end;
        }
    }
    if start < n_bins {
        edges.push((start, n_bins));
    }
    edges
}

/// The window and its crossfade in samples (`model.window_samples`).
pub fn window_samples(
    chunk_seconds: f64,
    overlap_seconds: f64,
    sample_rate: usize,
    min_samples: usize,
) -> Result<(usize, usize)> {
    if !chunk_seconds.is_finite() {
        bail!("chunk_seconds must be finite, not {chunk_seconds}");
    }
    if !overlap_seconds.is_finite() {
        bail!("overlap_seconds must be finite, not {overlap_seconds}");
    }
    let chunk = (chunk_seconds * sample_rate as f64).trunc();
    if chunk < min_samples as f64 {
        bail!(
            "chunk_seconds={chunk_seconds} is shorter than {} ms",
            1000.0 * min_samples as f64 / sample_rate as f64
        );
    }
    if overlap_seconds < 0.0 {
        bail!("overlap_seconds must not be negative, not {overlap_seconds}");
    }
    let chunk = chunk as usize;
    let overlap = ((overlap_seconds * sample_rate as f64).trunc() as usize).min(chunk / 2);
    Ok((chunk, overlap))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_band_plan_has_46_bands() {
        let edges = band_edges(&Config::default());
        assert_eq!(edges.len(), 46);
        assert_eq!(edges[0], (0, 4));
        assert_eq!(*edges.last().unwrap(), (1024, 1025));
        assert!(edges.windows(2).all(|w| w[0].1 == w[1].0));
    }

    #[test]
    fn window_samples_caps_overlap() {
        assert_eq!(
            window_samples(8.0, 2.0, 48000, 480).unwrap(),
            (384000, 96000)
        );
        assert_eq!(
            window_samples(1.0, 5.0, 48000, 480).unwrap(),
            (48000, 24000)
        );
        assert!(window_samples(0.001, 0.0, 48000, 480).is_err());
    }
}
