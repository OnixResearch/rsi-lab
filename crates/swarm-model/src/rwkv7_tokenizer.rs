//! RWKV World ranked byte-prefix tokenizer, as pinned by G1j. The released
//! tokenizer.json advertises WordPiece, but its Python implementation uses
//! longest-ranked UTF-8 byte prefixes instead of WordPiece's unknown-token
//! fallback. The existing FLA adapter calls the upstream RWKV trie directly,
//! so ordinary event text never activates the HF `added_tokens` rule for
//! literal `<|endoftext|>`. Using `tokenizers::Tokenizer::encode` differs.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const G1J_TOKENIZER_SHA256: &str =
    "1c0bc8e5f355de60a4587a1e9abb9aa4ef65508ff59641344e7f9f10f76feacf";
const END: &str = "<|endoftext|>";

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("tokenizer I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("RWKV tokenizer differs from pinned G1j semantics: {0}")]
    Format(String),
    #[error("RWKV tokenizer contains no encoding for byte {0:#04x}")]
    MissingByte(u8),
    #[error("RWKV tokenizer cannot decode token {0}")]
    InvalidToken(u32),
}

#[derive(Default)]
struct Node {
    children: BTreeMap<u8, usize>,
    rank: Option<u32>,
}

pub struct RwkvTokenizer {
    nodes: Vec<Node>,
    bytes_by_id: Vec<Option<Vec<u8>>>,
    max_token_bytes: usize,
}

impl RwkvTokenizer {
    #[cfg(test)]
    pub(crate) fn synthetic() -> Self {
        Self::from_bytes(&tests::fixture()).expect("valid synthetic byte vocabulary")
    }

    pub fn from_g1j_file(path: &Path) -> Result<Self, TokenizerError> {
        let bytes = std::fs::read(path)?;
        if format!("{:x}", Sha256::digest(&bytes)) != G1J_TOKENIZER_SHA256 {
            return Err(TokenizerError::Format("tokenizer SHA-256 mismatch".into()));
        }
        Self::from_bytes(&bytes)
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let doc: Value =
            serde_json::from_slice(bytes).map_err(|e| TokenizerError::Format(e.to_string()))?;
        let model = &doc["model"];
        let pretok = &doc["pre_tokenizer"];
        if model["type"] != "WordPiece"
            || model["unk_token"] != END
            || model["continuing_subword_prefix"] != ""
            || !doc["normalizer"].is_null()
            || pretok["type"] != "ByteLevel"
            || pretok["add_prefix_space"] != false
            || pretok["use_regex"] != false
            || doc["decoder"]["type"] != "ByteLevel"
            || doc["added_tokens"].as_array().is_none_or(|added| {
                added.len() != 1
                    || added[0]["id"] != 0
                    || added[0]["content"] != END
                    || added[0]["special"] != true
            })
        {
            return Err(TokenizerError::Format(
                "incompatible tokenizer schema".into(),
            ));
        }
        let vocab = model["vocab"]
            .as_object()
            .ok_or_else(|| TokenizerError::Format("missing vocabulary".into()))?;
        if vocab.get(END).and_then(Value::as_u64) != Some(0) || vocab.is_empty() {
            return Err(TokenizerError::Format("invalid end token".into()));
        }
        let mut sorted = vec![None; vocab.len()];
        for (text, id) in vocab {
            let id = id
                .as_u64()
                .and_then(|id| usize::try_from(id).ok())
                .filter(|id| *id < sorted.len())
                .ok_or_else(|| TokenizerError::Format("noncontiguous vocabulary ID".into()))?;
            if sorted[id].replace(text.as_str()).is_some() {
                return Err(TokenizerError::Format("duplicate vocabulary ID".into()));
            }
        }
        if sorted.iter().any(Option::is_none) {
            return Err(TokenizerError::Format("missing vocabulary ID".into()));
        }
        let inverse = byte_level_inverse();
        let mut nodes = vec![Node::default()];
        let mut bytes_by_id = Vec::with_capacity(sorted.len());
        let mut max_token_bytes = 1;
        bytes_by_id.push(None); // The special end token is not ordinary bytes.
        for (id, token) in sorted.iter().enumerate().skip(1) {
            let token = token.expect("validated contiguous vocabulary");
            if let Some(missing_id) = token
                .strip_prefix('\u{e000}')
                .and_then(|s| s.strip_suffix('\u{e001}'))
            {
                if missing_id.parse::<usize>().ok() != Some(id) {
                    return Err(TokenizerError::Format(
                        "invalid placeholder vocabulary ID".into(),
                    ));
                }
                bytes_by_id.push(None);
                continue;
            }
            let mut raw = Vec::with_capacity(token.len());
            for ch in token.chars() {
                raw.push(*inverse.get(&ch).ok_or_else(|| {
                    TokenizerError::Format("invalid ByteLevel vocabulary character".into())
                })?);
            }
            if raw.is_empty() {
                return Err(TokenizerError::Format("empty byte token".into()));
            }
            let mut index = 0;
            for byte in &raw {
                let next = nodes[index].children.get(byte).copied();
                index = match next {
                    Some(index) => index,
                    None => {
                        let child = nodes.len();
                        nodes.push(Node::default());
                        nodes[index].children.insert(*byte, child);
                        child
                    }
                };
            }
            if nodes[index].rank.replace(id as u32).is_some() {
                return Err(TokenizerError::Format("duplicate byte token".into()));
            }
            max_token_bytes = max_token_bytes.max(raw.len());
            bytes_by_id.push(Some(raw));
        }
        for byte in u8::MIN..=u8::MAX {
            let node = nodes[0].children.get(&byte).copied();
            if node.and_then(|node| nodes[node].rank).is_none() {
                return Err(TokenizerError::MissingByte(byte));
            }
        }
        for (id, raw) in bytes_by_id.iter().enumerate() {
            let Some(raw) = raw else { continue };
            let mut node = 0;
            for byte in &raw[..raw.len() - 1] {
                node = nodes[node].children[byte];
                if nodes[node].rank.is_some_and(|prefix| prefix as usize > id) {
                    return Err(TokenizerError::Format(
                        "ranked token conflicts with its prefix".into(),
                    ));
                }
            }
        }
        Ok(Self {
            nodes,
            bytes_by_id,
            max_token_bytes,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        self.encode_bytes(text.as_bytes(), &mut ids);
        ids
    }

    fn encode_bytes(&self, data: &[u8], ids: &mut Vec<u32>) {
        let mut position = 0;
        while position < data.len() {
            let mut node = 0;
            let mut best_id = None;
            let mut best_end = position;
            for (offset, byte) in data[position..]
                .iter()
                .take(self.max_token_bytes)
                .enumerate()
            {
                let Some(next) = self.nodes[node].children.get(byte) else {
                    break;
                };
                node = *next;
                if let Some(id) = self.nodes[node].rank
                    && best_id.is_none_or(|previous| id > previous)
                {
                    best_id = Some(id);
                    best_end = position + offset + 1;
                }
            }
            // Singleton coverage is checked at construction.
            ids.push(best_id.expect("every byte has a singleton token"));
            position = best_end;
        }
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut result = Vec::new();
        for id in ids {
            result.extend_from_slice(
                self.bytes_by_id
                    .get(*id as usize)
                    .and_then(Option::as_ref)
                    .ok_or(TokenizerError::InvalidToken(*id))?,
            );
        }
        Ok(result)
    }
}

fn byte_level_inverse() -> BTreeMap<char, u8> {
    let mut map = BTreeMap::new();
    let mut extra = 0;
    for byte in u8::MIN..=u8::MAX {
        let regular = (b'!'..=b'~').contains(&byte)
            || (0xa1..=0xac).contains(&byte)
            || (0xae..=0xff).contains(&byte);
        let codepoint = if regular {
            byte as u32
        } else {
            let cp = 256 + extra;
            extra += 1;
            cp
        };
        map.insert(char::from_u32(codepoint).expect("ByteLevel scalar"), byte);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn fixture() -> Vec<u8> {
        let mut vocab = serde_json::Map::new();
        vocab.insert(END.into(), 0.into());
        for (ch, byte) in byte_level_inverse() {
            let unicode = ch.to_string();
            vocab.insert(unicode, (byte as u64 + 1).into());
        }
        vocab.insert("abc".into(), 257.into());
        serde_json::to_vec(&serde_json::json!({
            "normalizer":null,
            "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},
            "decoder":{"type":"ByteLevel"},
            "added_tokens":[{"id":0,"content":END,"special":true}],
            "model":{"type":"WordPiece","unk_token":END,
                "continuing_subword_prefix":"","vocab":vocab}
        }))
        .unwrap()
    }

    #[test]
    fn utf8_bytes_longest_rank_and_end_token() {
        let t = RwkvTokenizer::from_bytes(&fixture()).unwrap();
        assert_eq!(t.encode("abc"), vec![257]);
        let literal = t.encode("a<|endoftext|>bc");
        assert!(!literal.contains(&0));
        assert_eq!(t.decode_bytes(&literal).unwrap(), b"a<|endoftext|>bc");
        let ids = t.encode("café");
        assert_eq!(t.decode_bytes(&ids).unwrap(), "café".as_bytes());
    }

    #[test]
    fn malformed_vocab_and_byte_coverage_fail_closed() {
        let mut doc: Value = serde_json::from_slice(&fixture()).unwrap();
        doc["model"]["vocab"].as_object_mut().unwrap().remove("a");
        assert!(RwkvTokenizer::from_bytes(&serde_json::to_vec(&doc).unwrap()).is_err());
        let mut doc: Value = serde_json::from_slice(&fixture()).unwrap();
        doc["model"]["vocab"]["a"] = 1.into(); // Duplicate ID; cannot shift/alias silently.
        assert!(matches!(
            RwkvTokenizer::from_bytes(&serde_json::to_vec(&doc).unwrap()),
            Err(TokenizerError::Format(_))
        ));
    }
}
