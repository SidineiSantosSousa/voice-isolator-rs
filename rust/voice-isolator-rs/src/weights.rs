//! Checkpoint reading (`isolator.py`: `read_checkpoint`, `_strip_prefixes`).
//!
//! Only the release format is read: a `.safetensors` file whose metadata
//! carries the architecture JSON under `config`. Training `.pt` files are
//! pickles and are refused (see rust/DECISIONS.md, ADR-004).

use std::collections::{BTreeMap, HashMap};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

const STATE_PREFIXES: &[&str] = &["_forward_module.", "module.", "model.", "isolator."];
pub const TRAINING_ONLY_PREFIXES: &[&str] = &[
    "discriminator.",
    "disc.",
    "ema.",
    "optimizer.",
    "scheduler.",
    "enhance_decoder.",
    "decision_head.",
];

#[derive(Clone, Debug)]
pub struct HostTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    /// False for an integer tensor, whose values are not read.
    pub float: bool,
}

pub struct Checkpoint {
    pub architecture: Value,
    pub tensors: HashMap<String, HostTensor>,
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn strip_prefixes(mut state: HashMap<String, HostTensor>) -> HashMap<String, HostTensor> {
    for p in STATE_PREFIXES {
        if state.keys().any(|k| k.starts_with(p)) {
            state = state
                .into_iter()
                .map(|(k, v)| match k.strip_prefix(p) {
                    Some(s) => (s.to_string(), v),
                    None => (k, v),
                })
                .collect();
        }
    }
    state
}

/// Parses a safetensors file: its architecture JSON and float weights.
pub fn read_checkpoint(path: &str) -> Result<Checkpoint> {
    if !path.ends_with(".safetensors") {
        bail!(
            "{path}: only .safetensors checkpoints are supported by the Rust port; \
             export training .pt checkpoints to safetensors first."
        );
    }
    let bytes = std::fs::read(path).with_context(|| format!("reading {path}"))?;
    parse_safetensors(&bytes, path)
}

pub fn parse_safetensors(bytes: &[u8], path: &str) -> Result<Checkpoint> {
    if bytes.len() < 8 {
        bail!("{path}: not a safetensors file");
    }
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(n)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| anyhow!("{path}: truncated safetensors header"))?;
    let header: BTreeMap<String, Value> = serde_json::from_slice(&bytes[8..header_end])
        .with_context(|| format!("{path}: bad safetensors header"))?;
    let data = &bytes[header_end..];
    let meta = header.get("__metadata__").and_then(|m| m.as_object());
    let config = meta
        .and_then(|m| m.get("config"))
        .and_then(|c| c.as_str())
        .ok_or_else(|| anyhow!("{path}: safetensors metadata lacks the 'config' entry."))?;
    let architecture: Value =
        serde_json::from_str(config).with_context(|| format!("{path}: config is not JSON"))?;
    let mut tensors = HashMap::new();
    for (name, info) in &header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"]
            .as_str()
            .ok_or_else(|| anyhow!("{path}: {name} has no dtype"))?;
        let shape: Vec<usize> = info["shape"]
            .as_array()
            .ok_or_else(|| anyhow!("{path}: {name} has no shape"))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let offs = info["data_offsets"]
            .as_array()
            .ok_or_else(|| anyhow!("{path}: {name} has no offsets"))?;
        let (a, b) = match offs.as_slice() {
            [a, b] => match (a.as_u64(), b.as_u64()) {
                (Some(a), Some(b)) => (a as usize, b as usize),
                _ => bail!("{path}: {name} has malformed data_offsets"),
            },
            _ => bail!("{path}: {name} has malformed data_offsets"),
        };
        if a > b || b > data.len() {
            bail!("{path}: {name} lies outside the file");
        }
        let raw = &data[a..b];
        let count: usize = shape.iter().product();
        let values: Vec<f32> = match dtype {
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            "F64" => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c) as f32)
                .collect(),
            // not a learned weight: kept by name so that the key check
            // reports it as unexpected, as load_state_dict does
            _ => {
                tensors.insert(
                    name.clone(),
                    HostTensor {
                        shape,
                        data: vec![],
                        float: false,
                    },
                );
                continue;
            }
        };
        if values.len() != count {
            bail!(
                "{path}: {name} holds {} values for shape {shape:?}",
                values.len()
            );
        }
        tensors.insert(
            name.clone(),
            HostTensor {
                shape,
                data: values,
                float: true,
            },
        );
    }
    Ok(Checkpoint {
        architecture,
        tensors: strip_prefixes(tensors),
    })
}

/// Takes the named weights out of a checkpoint and checks nothing learned is
/// missing or spare (`_check_state_keys`).
pub struct WeightStore {
    path: String,
    tensors: HashMap<String, HostTensor>,
    missing: Vec<String>,
}

impl WeightStore {
    pub fn new(path: &str, tensors: HashMap<String, HostTensor>) -> Self {
        WeightStore {
            path: path.to_string(),
            tensors,
            missing: vec![],
        }
    }

    /// Takes a tensor of the given shape; a missing one is recorded for `finish`.
    pub fn take(&mut self, name: &str, shape: &[usize]) -> HostTensor {
        match self.tensors.remove(name) {
            Some(t) if t.float && t.shape == shape => t,
            Some(t) if !t.float => {
                self.missing.push(format!("{name} (not a float tensor)"));
                HostTensor {
                    shape: shape.to_vec(),
                    data: vec![0.0; shape.iter().product()],
                    float: true,
                }
            }
            Some(t) => {
                self.missing
                    .push(format!("{name} (shape {:?}, expected {shape:?})", t.shape));
                HostTensor {
                    shape: shape.to_vec(),
                    data: vec![0.0; shape.iter().product()],
                    float: true,
                }
            }
            None => {
                self.missing.push(name.to_string());
                HostTensor {
                    shape: shape.to_vec(),
                    data: vec![0.0; shape.iter().product()],
                    float: true,
                }
            }
        }
    }

    pub fn finish(self) -> Result<()> {
        let mut spare: Vec<&String> = self
            .tensors
            .keys()
            .filter(|k| !TRAINING_ONLY_PREFIXES.iter().any(|p| k.starts_with(p)))
            .collect();
        spare.sort();
        if !self.missing.is_empty() || !spare.is_empty() {
            bail!(
                "{}: checkpoint does not match the architecture: {} missing key(s) {:?}, {} unexpected key(s) {:?}.",
                self.path,
                self.missing.len(),
                &self.missing[..self.missing.len().min(4)],
                spare.len(),
                &spare[..spare.len().min(4)]
            );
        }
        Ok(())
    }
}
