//! The translator: a Marian model of the OPUS-MT project (Helsinki-NLP,
//! Apache-2.0), as exported to ONNX for transformers.js (an encoder, and a
//! decoder that keeps what it computed for the words already written), run
//! by the ONNX Runtime that sherpa-onnx brings.
//!
//! A sentence is read whole by the encoder; the decoder then writes the
//! translation a piece at a time, each time the likeliest one, until it
//! writes the end mark. Marian models translate a sentence at a time: a text
//! of several is cut at its full stops.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use ort::environment::Environment;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor};

use super::unigram::Unigram;

/// ONNX Runtime, loaded from the file sherpa-onnx brings. Made once.
pub fn onnxruntime(file: &Path) -> Result<Environment> {
    ort::init_from(file)
        .map_err(|e| anyhow!("loading {}: {e}", file.display()))?
        .with_name("voice-isolator-interpreter")
        .build()
        .map_err(|e| anyhow!("starting ONNX Runtime: {e}"))
}

pub struct Translator {
    encoder: Session,
    decoder: Session,
    words: Unigram,
    /// The names of the decoder's memory inputs ("past_key_values.0.decoder.key", ...).
    memory: Vec<String>,
    heads: usize,
    head_size: usize,
    start: i64,
    end: i64,
    pad: i64,
    longest: usize,
}

fn session(env: &Environment, file: &Path, threads: usize) -> Result<Session> {
    let failed = |e: String| anyhow!("loading {}: {e}", file.display());
    if !file.is_file() {
        bail!("{} is missing", file.display());
    }
    Session::builder(env)
        .map_err(|e| failed(e.to_string()))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| failed(e.to_string()))?
        .commit_from_file(file)
        .map_err(|e| failed(e.to_string()))
}

impl Translator {
    /// From the folder of the model: `config.json`, `tokenizer.json` and
    /// `onnx/encoder_model_quantized.onnx`, `onnx/decoder_model_merged_quantized.onnx`.
    pub fn load(env: &Environment, dir: &Path, threads: usize) -> Result<Translator> {
        let read = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .with_context(|| format!("reading {}", dir.join(name).display()))
        };
        let config: serde_json::Value =
            serde_json::from_str(&read("config.json")?).context("config.json is not JSON")?;
        let number = |key: &str| {
            config[key]
                .as_i64()
                .ok_or_else(|| anyhow!("config.json has no {key}"))
        };
        let words = Unigram::from_tokenizer_json(&read("tokenizer.json")?)?;
        let heads = number("decoder_attention_heads")? as usize;
        let width = number("d_model")? as usize;
        let encoder = session(env, &dir.join("onnx/encoder_model_quantized.onnx"), threads)?;
        let decoder = session(
            env,
            &dir.join("onnx/decoder_model_merged_quantized.onnx"),
            threads,
        )?;
        let memory: Vec<String> = decoder
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .filter(|n| n.starts_with("past_key_values."))
            .collect();
        if memory.is_empty() {
            bail!("{}: a decoder without memory inputs", dir.display());
        }
        Ok(Translator {
            encoder,
            decoder,
            memory,
            heads,
            head_size: width / heads.max(1),
            start: number("decoder_start_token_id")?,
            end: number("eos_token_id")?,
            pad: number("pad_token_id")?,
            longest: number("max_length").unwrap_or(512) as usize,
            words,
        })
    }

    /// The translation of a text of one or more sentences.
    pub fn translate(&mut self, text: &str) -> Result<String> {
        let mut out: Vec<String> = vec![];
        for sentence in sentences(text) {
            let translated = self.sentence(&sentence)?;
            if !translated.is_empty() {
                out.push(translated);
            }
        }
        Ok(out.join(" "))
    }

    fn sentence(&mut self, text: &str) -> Result<String> {
        let mut ids: Vec<i64> = self.words.encode(text).into_iter().map(i64::from).collect();
        if ids.is_empty() {
            return Ok(String::new());
        }
        ids.truncate(self.longest - 1);
        ids.push(self.end);
        let n = ids.len();
        let run = |e: ort::Error| anyhow!("translating: {e}");

        // the sentence, read once
        let mask = vec![1i64; n];
        let read = self
            .encoder
            .run(ort::inputs![
                "input_ids" => Tensor::from_array(([1, n], ids)).map_err(run)?,
                "attention_mask" => Tensor::from_array(([1, n], mask.clone())).map_err(run)?,
            ])
            .map_err(run)?;
        let (shape, hidden) = read["last_hidden_state"]
            .try_extract_tensor::<f32>()
            .map_err(run)?;
        let shape: Vec<i64> = shape.iter().copied().collect();
        let hidden = Tensor::from_array((shape, hidden.to_vec())).map_err(run)?;
        drop(read);
        let mask = Tensor::from_array(([1, n], mask)).map_err(run)?;

        // written a piece at a time; what each layer computed for the
        // pieces before (and, once, for the sentence) is given back to it
        let mut written: Vec<u32> = vec![];
        let mut last = self.start;
        let mut memory: Vec<Option<DynValue>> = (0..self.memory.len()).map(|_| None).collect();
        // a translation is rarely much longer than its sentence
        let most = (n * 2 + 16).min(self.longest);
        for step in 0..most {
            let mut inputs: Vec<(Cow<str>, SessionInputValue)> = vec![
                ("encoder_attention_mask".into(), (&mask).into()),
                ("encoder_hidden_states".into(), (&hidden).into()),
                (
                    "input_ids".into(),
                    Tensor::from_array(([1, 1], vec![last]))
                        .map_err(run)?
                        .into(),
                ),
                (
                    "use_cache_branch".into(),
                    Tensor::from_array(([1], vec![step > 0]))
                        .map_err(run)?
                        .into(),
                ),
            ];
            for (name, kept) in self.memory.iter().zip(&memory) {
                let value: SessionInputValue = match kept {
                    Some(value) => value.into(),
                    None => {
                        Tensor::from_array(([1, self.heads, 0, self.head_size], Vec::<f32>::new()))
                            .map_err(run)?
                            .into()
                    }
                };
                inputs.push((name.as_str().into(), value));
            }
            let mut outputs = self.decoder.run(inputs).map_err(run)?;
            let (_, logits) = outputs["logits"].try_extract_tensor::<f32>().map_err(run)?;
            let size = self.words.len().min(logits.len());
            // the scores of the last piece's place
            let scores = &logits[logits.len() - size..];
            let next = scores
                .iter()
                .enumerate()
                .filter(|(i, _)| *i as i64 != self.pad)
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as i64)
                .ok_or_else(|| anyhow!("the translator gave no scores"))?;
            // the memory for the next piece: the decoder's own grows at each
            // step; the sentence's is computed at the first step only
            let mut next_memory = vec![];
            for (name, kept) in self.memory.iter().zip(memory.iter_mut()) {
                let of_sentence = name.contains(".encoder.");
                if of_sentence && kept.is_some() {
                    next_memory.push(kept.take());
                    continue;
                }
                let present = name.replacen("past_key_values", "present", 1);
                next_memory.push(Some(
                    outputs
                        .remove(&present)
                        .ok_or_else(|| anyhow!("the translator's decoder gave no {present}"))?,
                ));
            }
            drop(outputs);
            memory = next_memory;
            if next == self.end {
                break;
            }
            written.push(next as u32);
            last = next;
        }
        Ok(self.words.decode(
            &written,
            &[self.end as u32, self.pad as u32, self.words.unknown],
        ))
    }
}

/// A text as its sentences: cut after `.`, `!`, `?` and `…` followed by
/// white space. A number ("3.5") or an abbreviation without a space after
/// it stays whole.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut current = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        current.push(c);
        let ends = matches!(c, '.' | '!' | '?' | '\u{2026}');
        if ends && chars.peek().is_none_or(|next| next.is_whitespace()) {
            let sentence = current.trim();
            if !sentence.is_empty() {
                out.push(sentence.to_string());
            }
            current.clear();
        }
    }
    let rest = current.trim();
    if !rest.is_empty() {
        out.push(rest.to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::sentences;

    #[test]
    fn a_text_is_cut_at_its_full_stops() {
        assert_eq!(
            sentences("Bom dia, pessoal. Onde fica a estação?  Custa 3.5 reais!"),
            vec![
                "Bom dia, pessoal.",
                "Onde fica a estação?",
                "Custa 3.5 reais!"
            ]
        );
        assert_eq!(sentences("sem ponto no fim"), vec!["sem ponto no fim"]);
        assert_eq!(
            sentences("Espera... já volto."),
            vec!["Espera...", "já volto."]
        );
        assert!(sentences("   ").is_empty());
    }
}
