//! Content-addressed artifact store and per-agent document shards.
//!
//! Exact document text lives here, outside recurrent memory. Agents reference it by
//! [`EvidenceRef`] and fetch bytes through the `FetchArtifact` RPC.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use parking_lot::RwLock;

use crate::protocol::{AgentId, ContentHash, EvidenceRef, NodeId, SourceRef, Span, ValueRule};

#[derive(Clone, Debug)]
pub struct Artifact {
    pub media_type: String,
    pub bytes: Arc<[u8]>,
}

/// Node-local, content-addressed byte store. Old versions stay addressable after a
/// document is updated, so previously shared references remain verifiable.
#[derive(Debug, Default)]
pub struct ArtifactStore {
    items: RwLock<HashMap<ContentHash, Artifact>>,
}

impl ArtifactStore {
    pub fn put(&self, media_type: &str, bytes: impl Into<Arc<[u8]>>) -> ContentHash {
        let bytes = bytes.into();
        let hash = ContentHash::of(&bytes);
        self.items.write().entry(hash).or_insert_with(|| Artifact {
            media_type: media_type.to_owned(),
            bytes,
        });
        hash
    }

    pub fn get(&self, hash: &ContentHash) -> Option<Artifact> {
        self.items.read().get(hash).cloned()
    }
}

#[derive(Clone, Debug)]
pub struct Document {
    pub id: String,
    pub hash: ContentHash,
    pub media_type: String,
    pub text: Arc<str>,
}

#[derive(Clone, Debug)]
pub struct Shard {
    pub id: String,
    pub owner: AgentId,
    pub topics: Vec<String>,
    /// Bumped on every document update; part of search idempotency keys.
    pub revision: u64,
    /// Simulated tool latency for `search_shard` on this shard.
    pub latency_ms: u64,
    pub documents: BTreeMap<String, Document>,
}

/// Search hit: exact sentence span within a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    pub reference: EvidenceRef,
    pub text: String,
}

/// Returns `(start, end)` byte ranges of sentences (split on `.`, `!`, `?`, newline).
fn sentences(text: &str) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut start = 0;
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    for (i, b) in bytes.iter().enumerate() {
        if matches!(b, b'.' | b'!' | b'?' | b'\n') {
            out.push((start, i + 1));
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push((start, bytes.len()));
    }
    out.into_iter().filter_map(move |(s, e)| {
        let seg = &text[s..e];
        let lead = seg.len() - seg.trim_start().len();
        let trail = seg.len() - seg.trim_end().len();
        (e - trail > s + lead).then_some((s + lead, e - trail))
    })
}

fn query_terms(query: &str) -> Vec<String> {
    query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

impl Shard {
    /// First value `rule` extracts from a sentence of this shard's documents (document id
    /// order): resolves a placeholder from evidence the shard owner holds itself.
    pub fn find_value(&self, rule: &ValueRule) -> Option<String> {
        self.documents.values().find_map(|doc| {
            sentences(&doc.text).find_map(|(s, e)| rule.extract(&doc.text[s..e]).map(str::to_owned))
        })
    }

    /// [`Shard::find_value`] and the document version that supplied the value.
    pub fn find_value_source(&self, rule: &ValueRule) -> Option<(String, &Document)> {
        self.documents.values().find_map(|doc| {
            sentences(&doc.text)
                .find_map(|(s, e)| rule.extract(&doc.text[s..e]).map(|v| (v.to_owned(), doc)))
        })
    }

    /// Case-insensitive conjunctive term search over sentences of all documents.
    pub fn search(&self, holder: NodeId, query: &str, max_hits: usize) -> Vec<Hit> {
        let terms = query_terms(query);
        if terms.is_empty() {
            return Vec::new();
        }
        let mut hits = Vec::new();
        for doc in self.documents.values() {
            for (s, e) in sentences(&doc.text) {
                let sentence = &doc.text[s..e];
                let lower = sentence.to_ascii_lowercase();
                let words: Vec<&str> = lower
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                    .collect();
                if terms.iter().all(|t| words.contains(&t.as_str())) {
                    hits.push(Hit {
                        reference: EvidenceRef {
                            hash: doc.hash,
                            size: doc.text.len() as u64,
                            media_type: doc.media_type.clone(),
                            source: SourceRef {
                                holder,
                                agent: self.owner.clone(),
                                shard: self.id.clone(),
                                doc: doc.id.clone(),
                            },
                            span: Some(Span {
                                start: s as u64,
                                end: e as u64,
                            }),
                        },
                        text: sentence.to_owned(),
                    });
                    if hits.len() >= max_hits {
                        return hits;
                    }
                }
            }
        }
        hits
    }
}

/// All shards hosted on a node.
#[derive(Debug, Default)]
pub struct Shards {
    shards: RwLock<HashMap<String, Shard>>,
}

impl Shards {
    pub fn insert(&self, shard: Shard) {
        self.shards.write().insert(shard.id.clone(), shard);
    }

    pub fn get(&self, id: &str) -> Option<Shard> {
        self.shards.read().get(id).cloned()
    }

    pub fn revision(&self, id: &str) -> Option<u64> {
        self.shards.read().get(id).map(|s| s.revision)
    }

    /// Runs `f` on the hosted shards under the read lock: no document update interleaves
    /// with it (the report publication's linearization point, see `tools.rs`).
    pub fn read<R>(&self, f: impl FnOnce(&HashMap<String, Shard>) -> R) -> R {
        f(&self.shards.read())
    }

    pub fn ids(&self) -> Vec<String> {
        let mut v: Vec<String> = self.shards.read().keys().cloned().collect();
        v.sort();
        v
    }

    /// Replaces (or adds) one document; stores bytes in `store`; bumps the shard revision.
    /// Returns the previous document hash, if any.
    pub fn update_document(
        &self,
        store: &ArtifactStore,
        shard: &str,
        doc: &str,
        media_type: &str,
        text: &str,
    ) -> Option<Option<ContentHash>> {
        let hash = store.put(media_type, text.as_bytes().to_vec());
        let mut shards = self.shards.write();
        let s = shards.get_mut(shard)?;
        s.revision += 1;
        let previous = s
            .documents
            .insert(
                doc.to_owned(),
                Document {
                    id: doc.to_owned(),
                    hash,
                    media_type: media_type.to_owned(),
                    text: text.into(),
                },
            )
            .map(|d| d.hash);
        Some(previous)
    }
}

/// Extracts the exact span text from fetched bytes, verifying hash and size first.
pub fn extract_span(reference: &EvidenceRef, bytes: &[u8]) -> Result<String, String> {
    if bytes.len() as u64 != reference.size {
        return Err(format!(
            "size mismatch: {} != {}",
            bytes.len(),
            reference.size
        ));
    }
    if ContentHash::of(bytes) != reference.hash {
        return Err("content hash mismatch".into());
    }
    let (s, e) = match reference.span {
        Some(span) => (span.start as usize, span.end as usize),
        None => (0, bytes.len()),
    };
    let slice = bytes.get(s..e).ok_or("span out of bounds")?;
    String::from_utf8(slice.to_vec()).map_err(|_| "span is not valid utf-8".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_returns_exact_verifiable_spans() {
        let store = ArtifactStore::default();
        let shards = Shards::default();
        shards.insert(Shard {
            id: "s1".into(),
            owner: AgentId::new("a1"),
            topics: vec!["orbit".into()],
            revision: 0,
            latency_ms: 0,
            documents: BTreeMap::new(),
        });
        let text = "Intro line.\nThe orbit altitude of Kestrel is 412 km. Other: fuel is none.";
        shards.update_document(&store, "s1", "d0", "text/plain", text);
        let shard = shards.get("s1").unwrap();
        let hits = shard.search(NodeId::local_named("n"), "Orbit altitude kestrel", 4);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].text, "The orbit altitude of Kestrel is 412 km.");
        let art = store.get(&hits[0].reference.hash).unwrap();
        assert_eq!(
            extract_span(&hits[0].reference, &art.bytes).unwrap(),
            hits[0].text
        );
        let mut tampered = art.bytes.to_vec();
        tampered[0] = b'X';
        assert!(extract_span(&hits[0].reference, &tampered).is_err());
    }

    /// The hit cap is inclusive and a query with no terms matches nothing. Both were unpinned: the
    /// sweep on 2026-11-11 (`runs/mutation/artifacts-guards-20261111/`) removed the cap (`>=` -> `>`) and
    /// the empty-terms guard without failing a test - and without the guard an empty term set matches
    /// every sentence, because `all()` over an empty iterator is true.
    #[test]
    fn search_stops_at_max_hits_and_a_termless_query_matches_nothing() {
        let store = ArtifactStore::default();
        let shards = Shards::default();
        shards.insert(Shard {
            id: "s1".into(),
            owner: AgentId::new("a1"),
            topics: vec!["orbit".into()],
            revision: 0,
            latency_ms: 0,
            documents: BTreeMap::new(),
        });
        let text = "Orbit one is set. Orbit two is set. Orbit three is set. Fuel is none.";
        shards.update_document(&store, "s1", "d0", "text/plain", text);
        let shard = shards.get("s1").unwrap();
        let node = NodeId::local_named("n");
        assert_eq!(
            shard.search(node, "orbit", 2).len(),
            2,
            "the cap is inclusive: two hits, not three"
        );
        assert!(
            shard.search(node, "!!! ?", 8).is_empty(),
            "a query with no terms must not match every sentence"
        );
    }

    /// Each rule by its own message: a reference whose size disagrees with the bytes, a span past
    /// the end, and a span that splits a character are refused; no span means the whole text.
    #[test]
    fn a_span_comes_only_from_the_referenced_bytes_within_bounds_and_as_utf8() {
        use crate::protocol::{SourceRef, Span};
        let bytes = "orbit \u{e9}".as_bytes(); // 'é' takes two bytes
        let n = bytes.len() as u64;
        let reference = |size: u64, span: Option<(u64, u64)>| EvidenceRef {
            hash: ContentHash::of(bytes),
            size,
            media_type: "text/plain".into(),
            source: SourceRef {
                holder: NodeId::local_named("n"),
                agent: AgentId::new("a"),
                shard: "s".into(),
                doc: "d".into(),
            },
            span: span.map(|(start, end)| Span { start, end }),
        };
        assert_eq!(
            extract_span(&reference(n, Some((0, 5))), bytes).unwrap(),
            "orbit"
        );
        assert_eq!(
            extract_span(&reference(n, None), bytes).unwrap(),
            "orbit \u{e9}"
        );
        assert_eq!(
            extract_span(&reference(n - 1, None), bytes).unwrap_err(),
            format!("size mismatch: {n} != {}", n - 1)
        );
        assert_eq!(
            extract_span(&reference(n, Some((0, n + 1))), bytes).unwrap_err(),
            "span out of bounds"
        );
        assert_eq!(
            extract_span(&reference(n, Some((0, n - 1))), bytes).unwrap_err(),
            "span is not valid utf-8"
        );
    }
}
