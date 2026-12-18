//! Zero-dependency pure-Rust Qwen3 Byte-Level BPE tokenizer reading HuggingFace `tokenizer.json`.
//!
//! Matches `AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")(text, add_special_tokens=False)`:
//! - Pre-tokenizer: GPT-4 / Qwen3 regex split + GPT-2 ByteLevel mapping
//! - Model: BPE merges from `model.merges` + `model.vocab`
//! - Empty text falls back to encoding `" "` (matching `LastTokenEncoder::ids`).

use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Pure-Rust Byte-Level BPE tokenizer for Qwen3-8B.
#[derive(Clone, Debug)]
pub struct Qwen3Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    added_tokens: Vec<(String, u32)>,
    id_to_added: HashMap<u32, String>,
    merges: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Qwen3Tokenizer {
    /// Load a Qwen3 BPE tokenizer from `tokenizer.json` (or a model directory containing it).
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let file_path = if p.is_dir() {
            p.join("tokenizer.json")
        } else {
            p.to_path_buf()
        };
        let raw = fs::read_to_string(&file_path)
            .map_err(|e| format!("failed to read {}: {e}", file_path.display()))?;
        Self::from_json_str(&raw)
    }

    /// Parse from a `tokenizer.json` JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let doc: Value =
            serde_json::from_str(raw).map_err(|e| format!("invalid tokenizer.json: {e}"))?;
        let model = doc
            .get("model")
            .ok_or_else(|| "tokenizer.json missing model".to_string())?;
        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| "tokenizer.json missing model.vocab".to_string())?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut id_to_token = HashMap::with_capacity(vocab_obj.len());
        for (tok, id_val) in vocab_obj {
            let id = id_val
                .as_u64()
                .ok_or_else(|| format!("invalid vocab id for {tok:?}"))?
                as u32;
            vocab.insert(tok.clone(), id);
            id_to_token.insert(id, tok.clone());
        }

        let mut added_tokens = Vec::new();
        let mut id_to_added = HashMap::new();
        if let Some(arr) = doc.get("added_tokens").and_then(Value::as_array) {
            for entry in arr {
                if let (Some(content), Some(id)) = (
                    entry.get("content").and_then(Value::as_str),
                    entry.get("id").and_then(Value::as_u64),
                ) {
                    let id = id as u32;
                    added_tokens.push((content.to_string(), id));
                    id_to_added.insert(id, content.to_string());
                }
            }
        }
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let merges_arr = model
            .get("merges")
            .and_then(Value::as_array)
            .ok_or_else(|| "tokenizer.json missing model.merges".to_string())?;
        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            if let Some(s) = entry.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(pair) = entry.as_array()
                && pair.len() == 2
                && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
            {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let byte_to_char = build_byte_to_unicode();
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, &ch) in byte_to_char.iter().enumerate() {
            char_to_byte.insert(ch, b as u8);
        }

        Ok(Self {
            vocab,
            id_to_token,
            added_tokens,
            id_to_added,
            merges,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Look up a special/added or regular vocabulary token ID.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added_tokens
            .iter()
            .find(|(t, _)| t == token)
            .map(|(_, id)| *id)
            .or_else(|| self.vocab.get(token).copied())
    }

    /// Encode text into token IDs (`add_special_tokens = false`), falling back to `" "` if empty.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = self.encode_raw(text);
        if ids.is_empty() {
            ids = self.encode_raw(" ");
        }
        ids
    }

    /// Encode text while recognizing `added_tokens` (e.g. `<|im_start|>`, `<|im_end|>`, `<think>`).
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        if self.added_tokens.is_empty() {
            return self.encode(text);
        }
        let mut out = Vec::new();
        let mut plain_start = 0usize;
        let mut i = 0usize;
        while i < text.len() {
            let rest = &text[i..];
            if let Some((tok, id)) = self
                .added_tokens
                .iter()
                .find(|(tok, _)| rest.starts_with(tok.as_str()))
            {
                if i > plain_start {
                    out.extend(self.encode_raw(&text[plain_start..i]));
                }
                out.push(*id);
                i += tok.len();
                plain_start = i;
            } else {
                let ch_len = rest.chars().next().map_or(1, char::len_utf8);
                i += ch_len;
            }
        }
        if plain_start < text.len() {
            out.extend(self.encode_raw(&text[plain_start..]));
        }
        if out.is_empty() {
            out = self.encode_raw(" ");
        }
        out
    }

    /// Decode a sequence of token IDs back to UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(special) = self.id_to_added.get(&id) {
                if !skip_special {
                    bytes.extend_from_slice(special.as_bytes());
                }
            } else if let Some(piece) = self.id_to_token.get(&id) {
                for ch in piece.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Encode text with keep-head truncation to `max_tokens`.
    pub fn encode_keep_head(&self, text: &str, max_tokens: usize) -> Vec<u32> {
        let mut ids = self.encode(text);
        if max_tokens > 0 && ids.len() > max_tokens {
            ids.truncate(max_tokens);
        }
        ids
    }

    fn encode_raw(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for piece in qwen3_pretokenize(text) {
            let mut word: Vec<String> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();
            if word.is_empty() {
                continue;
            }
            self.bpe_merge(&mut word);
            for tok in word {
                if let Some(&id) = self.vocab.get(&tok) {
                    out.push(id);
                }
            }
        }
        out
    }

    fn bpe_merge(&self, word: &mut Vec<String>) {
        while word.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone()))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some((word[i].clone(), word[i + 1].clone()));
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let merged = format!("{first}{second}");
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(word[i].clone());
                    i += 1;
                }
            }
            *word = next;
        }
    }
}

fn build_byte_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    for byte in 0u8..=255u8 {
        let regular = (b'!'..=b'~').contains(&byte)
            || (0xa1..=0xac).contains(&byte)
            || (0xae..=0xff).contains(&byte);
        let cp = if regular {
            byte as u32
        } else {
            let c = 256 + extra;
            extra += 1;
            c
        };
        table[byte as usize] = char::from_u32(cp).expect("valid ByteLevel char");
    }
    table
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_line_sep(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Match English contractions `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at char index `i`.
fn match_contraction(chars: &[char], i: usize) -> Option<usize> {
    if chars[i] != '\'' || i + 1 >= chars.len() {
        return None;
    }
    let c1 = chars[i + 1].to_ascii_lowercase();
    if matches!(c1, 's' | 't' | 'm' | 'd') {
        return Some(2);
    }
    if i + 2 < chars.len() {
        let c2 = chars[i + 2].to_ascii_lowercase();
        if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
            return Some(3);
        }
    }
    None
}

/// Exact hand-written scanner for the Qwen3 / GPT-4 pre-tokenizer regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn qwen3_pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;

    while i < n {
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(len) = match_contraction(&chars, i) {
            out.push(chars[i..i + len].iter().collect());
            i += len;
            continue;
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(chars[i]) {
            let start = i;
            i += 1;
            while i < n && is_letter(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        if !is_line_sep(chars[i]) && !is_number(chars[i]) && i + 1 < n && is_letter(chars[i + 1]) {
            let start = i;
            i += 2;
            while i < n && is_letter(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }

        // 3. \p{N}
        if is_number(chars[i]) {
            out.push(chars[i].to_string());
            i += 1;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let is_punct = |c: char| !c.is_whitespace() && !is_letter(c) && !is_number(c);
        if is_punct(chars[i]) || (chars[i] == ' ' && i + 1 < n && is_punct(chars[i + 1])) {
            let start = i;
            if chars[i] == ' ' {
                i += 1;
            }
            while i < n && is_punct(chars[i]) {
                i += 1;
            }
            while i < n && is_line_sep(chars[i]) {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }

        // 5. \s*[\r\n]+
        if chars[i].is_whitespace() {
            let start = i;
            let mut last_nl = None;
            let mut j = i;
            while j < n && chars[j].is_whitespace() {
                if is_line_sep(chars[j]) {
                    last_nl = Some(j + 1);
                }
                j += 1;
            }
            if let Some(end) = last_nl {
                out.push(chars[start..end].iter().collect());
                i = end;
                continue;
            }
            // 6. \s+(?!\S)
            if j == n {
                out.push(chars[start..j].iter().collect());
                i = j;
                continue;
            }
            if j - start > 1 {
                out.push(chars[start..j - 1].iter().collect());
                i = j - 1;
                continue;
            }
            // 7. \s+
            out.push(chars[start..j].iter().collect());
            i = j;
            continue;
        }

        // Fallback (unreachable for valid UTF-8, kept for totality)
        out.push(chars[i].to_string());
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenize_matches_qwen3_rules() {
        let s = "Search my own document shard about 'mission' for the fact 'mission_sponsor'.";
        let pieces = qwen3_pretokenize(s);
        assert_eq!(
            pieces,
            vec![
                "Search",
                " my",
                " own",
                " document",
                " shard",
                " about",
                " '",
                "mission",
                "'",
                " for",
                " the",
                " fact",
                " '",
                "mission",
                "_sponsor",
                "'."
            ]
        );

        let digits = qwen3_pretokenize("task t123: don't wait!\n\n  next");
        assert_eq!(
            digits,
            vec![
                "task", " t", "1", "2", "3", ":", " don", "'t", " wait", "!\n\n", " ", " next"
            ]
        );
    }

    #[test]
    fn minimal_bpe_roundtrip() {
        let mut vocab = serde_json::Map::new();
        let table = build_byte_to_unicode();
        for b in 0u8..=255u8 {
            vocab.insert(table[b as usize].to_string(), (b as u64).into());
        }
        vocab.insert("hi".into(), 256.into());
        let doc = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": ["h i"]
            }
        });
        let tok = Qwen3Tokenizer::from_json_str(&doc.to_string()).unwrap();
        assert_eq!(tok.encode("hi"), vec![256]);
        assert_eq!(tok.encode(""), tok.encode(" "));
        assert_eq!(tok.decode(&[256], true), "hi");

        let doc_special = serde_json::json!({
            "added_tokens": [
                {"id": 151644, "content": "<|im_start|>"},
                {"id": 151645, "content": "<|im_end|>"}
            ],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": ["h i"]
            }
        });
        let tok_sp = Qwen3Tokenizer::from_json_str(&doc_special.to_string()).unwrap();
        assert_eq!(
            tok_sp.encode_with_special("<|im_start|>hi<|im_end|>"),
            vec![151644, 256, 151645]
        );
        assert_eq!(tok_sp.decode(&[151644, 256, 151645], true), "hi");
        assert_eq!(
            tok_sp.decode(&[151644, 256, 151645], false),
            "<|im_start|>hi<|im_end|>"
        );
    }
}
