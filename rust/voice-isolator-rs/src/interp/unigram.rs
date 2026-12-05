//! The words of a translation model as it reads them: pieces of words, each
//! with a score, and a text cut into the pieces whose scores add up highest
//! (SentencePiece's unigram model). Read from the `tokenizer.json` the model
//! is published with, whose rules these are: a text is split at white space,
//! each word gets the mark "▁" in front, and is cut on its own.

use std::collections::HashMap;

use anyhow::{anyhow, Context, Result};

/// The mark of a word's start in a piece.
const WORD: char = '\u{2581}';
/// What an unknown character costs below the least likely piece
/// (SentencePiece's and the `tokenizers` library's constant).
const UNKNOWN_PENALTY: f32 = 10.0;

pub struct Unigram {
    /// A piece's id: its place in the list.
    ids: HashMap<String, u32>,
    pieces: Vec<String>,
    scores: Vec<f32>,
    /// The id given to what no piece covers.
    pub unknown: u32,
    unknown_score: f32,
    /// The longest piece, in characters.
    longest: usize,
}

impl Unigram {
    pub fn from_tokenizer_json(json: &str) -> Result<Unigram> {
        let root: serde_json::Value =
            serde_json::from_str(json).context("tokenizer.json is not JSON")?;
        let model = &root["model"];
        if model["type"] != "Unigram" {
            return Err(anyhow!(
                "tokenizer.json: a {} model, not the Unigram one this program reads",
                model["type"]
            ));
        }
        let list = model["vocab"]
            .as_array()
            .ok_or_else(|| anyhow!("tokenizer.json has no vocabulary"))?;
        let (mut pieces, mut scores) = (vec![], vec![]);
        for entry in list {
            let piece = entry[0]
                .as_str()
                .ok_or_else(|| anyhow!("tokenizer.json: a piece without its text"))?;
            pieces.push(piece.to_string());
            scores.push(entry[1].as_f64().unwrap_or(0.0) as f32);
        }
        // the piece named <unk> is the unknown one. The converters of
        // Marian models write SentencePiece's own number as `unk_id`, which
        // in this list is another piece (a comma, or the word mark): read
        // as it is written, commas would be lost
        let named = pieces.iter().position(|p| p == "<unk>");
        let unknown = match named {
            Some(at) => at as u32,
            None => model["unk_id"]
                .as_u64()
                .ok_or_else(|| anyhow!("tokenizer.json names no unknown piece"))?
                as u32,
        };
        if unknown as usize >= pieces.len() {
            return Err(anyhow!(
                "tokenizer.json: the unknown piece is not in the vocabulary"
            ));
        }
        let ids = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), i as u32))
            .collect();
        let least = scores.iter().copied().fold(f32::MAX, f32::min);
        let longest = pieces.iter().map(|p| p.chars().count()).max().unwrap_or(1);
        Ok(Unigram {
            ids,
            pieces,
            scores,
            unknown,
            unknown_score: least - UNKNOWN_PENALTY,
            longest,
        })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn id(&self, piece: &str) -> Option<u32> {
        self.ids.get(piece).copied()
    }

    /// The ids of a text's pieces. What no piece covers is one `unknown`,
    /// however long.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        for word in text.split_whitespace() {
            let chars: Vec<char> = std::iter::once(WORD).chain(word.chars()).collect();
            self.cut(&chars, &mut out);
        }
        out
    }

    /// The best cut of one word: for each end, the best score of a cut that
    /// ends there and the piece it ends with.
    fn cut(&self, chars: &[char], out: &mut Vec<u32>) {
        let n = chars.len();
        // (score, start of the last piece, its id)
        let mut best: Vec<(f32, usize, u32)> = vec![(f32::MIN, 0, self.unknown); n + 1];
        best[0].0 = 0.0;
        let mut piece = String::new();
        for end in 1..=n {
            for start in end.saturating_sub(self.longest)..end {
                if best[start].0 == f32::MIN {
                    continue;
                }
                piece.clear();
                piece.extend(&chars[start..end]);
                let found = self.ids.get(&piece).filter(|id| **id != self.unknown);
                let (score, id) = match found {
                    Some(id) => (self.scores[*id as usize], *id),
                    // one character that no piece covers
                    None if end - start == 1 => (self.unknown_score, self.unknown),
                    None => continue,
                };
                if best[start].0 + score > best[end].0 {
                    best[end] = (best[start].0 + score, start, id);
                }
            }
        }
        let mut ids = vec![];
        let mut end = n;
        while end > 0 {
            let (_, start, id) = best[end];
            // unknown characters in a row are one unknown
            if !(id == self.unknown && ids.last() == Some(&self.unknown)) {
                ids.push(id);
            }
            end = start;
        }
        out.extend(ids.into_iter().rev());
    }

    /// The text of pieces, without the ones in `skip` (the marks of the
    /// model: end, padding, unknown).
    pub fn decode(&self, ids: &[u32], skip: &[u32]) -> String {
        let mut text = String::new();
        for id in ids {
            if skip.contains(id) {
                continue;
            }
            if let Some(piece) = self.pieces.get(*id as usize) {
                text.push_str(piece);
            }
        }
        text.replace(WORD, " ").trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> Unigram {
        let json = r#"{"model": {"type": "Unigram", "unk_id": 1, "vocab": [
            ["</s>", 0.0], ["<unk>", 0.0], ["▁", -3.0], ["▁bom", -4.0], ["▁dia", -4.5],
            ["▁b", -6.0], ["om", -6.0], ["d", -7.0], ["i", -7.0], ["a", -7.0],
            ["▁di", -9.0], [",", -2.0], ["▁bo", -8.0], ["m", -7.5]
        ]}}"#;
        Unigram::from_tokenizer_json(json).unwrap()
    }

    #[test]
    fn a_text_is_cut_into_the_likeliest_pieces() {
        let u = small();
        // whole words where they are pieces
        assert_eq!(u.encode("bom dia"), vec![3, 4]);
        // a comma after a word is its own piece, of the same word
        assert_eq!(u.encode("  bom,   dia "), vec![3, 11, 4]);
        // "dia" alone is not a piece without its word mark: ▁ + d + i + a
        // (-24) loses to ▁dia (-4.5); "dom" has no whole piece
        assert_eq!(u.encode("dom"), vec![2, 7, 6]);
    }

    #[test]
    fn what_no_piece_covers_is_one_unknown() {
        let u = small();
        assert_eq!(u.encode("bom xyz dia"), vec![3, 2, 1, 4]);
        assert_eq!(u.encode("会議"), vec![2, 1]);
        assert!(u.encode("   ").is_empty());
    }

    #[test]
    fn pieces_read_back_as_the_text() {
        let u = small();
        let ids = u.encode("bom, dia");
        assert_eq!(u.decode(&ids, &[0, 1]), "bom, dia");
        assert_eq!(u.decode(&[3, 1, 4, 0], &[0, 1]), "bom dia");
    }

    #[test]
    fn the_unknown_piece_is_the_one_named_so() {
        // as the Marian models' files have it: `unk_id` points at a comma
        let json = r#"{"model": {"type": "Unigram", "unk_id": 2, "vocab": [
            ["</s>", 0.0], ["<unk>", 0.0], [",", -2.0], ["▁bom", -4.0], ["▁dia", -4.5]
        ]}}"#;
        let u = Unigram::from_tokenizer_json(json).unwrap();
        assert_eq!(u.unknown, 1);
        let ids = u.encode("bom, dia");
        assert_eq!(ids, vec![3, 2, 4]);
        // the comma is a piece like another, and is read back
        assert_eq!(u.decode(&ids, &[0, u.unknown]), "bom, dia");
        assert_eq!(u.encode("bom 会議"), vec![3, 1]);
        // without a piece of that name, the number is taken
        let json =
            r#"{"model": {"type": "Unigram", "unk_id": 0, "vocab": [["?", 0.0], ["a", -1.0]]}}"#;
        assert_eq!(Unigram::from_tokenizer_json(json).unwrap().unknown, 0);
    }

    #[test]
    fn another_kind_of_tokenizer_is_refused() {
        let json = r#"{"model": {"type": "BPE", "vocab": {}}}"#;
        assert!(Unigram::from_tokenizer_json(json).is_err());
    }
}
