//! Candidate-action embedding cache keyed by (encoder revision, head revision, definition hash).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::types::CandidateAction;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub invalidations: u64,
    pub evictions: u64,
}

/// Bounded FIFO cache. Every entry belongs to one (encoder, head) revision pair; switching
/// to a different pair drops all entries, so an embedding is never reused across revisions.
#[derive(Debug)]
pub struct ActionEmbeddingCache {
    encoder_revision: String,
    head_revision: String,
    capacity: usize,
    entries: HashMap<[u8; 32], Arc<[f32]>>,
    order: VecDeque<[u8; 32]>,
    stats: CacheStats,
}

impl ActionEmbeddingCache {
    pub fn new(encoder_revision: &str, head_revision: &str, capacity: usize) -> Self {
        Self {
            encoder_revision: encoder_revision.to_owned(),
            head_revision: head_revision.to_owned(),
            capacity: capacity.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
            stats: CacheStats::default(),
        }
    }

    /// Switches the active revisions; clears the cache if they changed.
    pub fn set_revisions(&mut self, encoder_revision: &str, head_revision: &str) {
        if self.encoder_revision != encoder_revision || self.head_revision != head_revision {
            self.encoder_revision = encoder_revision.to_owned();
            self.head_revision = head_revision.to_owned();
            self.entries.clear();
            self.order.clear();
            self.stats.invalidations += 1;
        }
    }

    pub fn get(&mut self, candidate: &CandidateAction) -> Option<Arc<[f32]>> {
        let hit = self.entries.get(&candidate.definition_hash()).cloned();
        if hit.is_some() {
            self.stats.hits += 1;
        } else {
            self.stats.misses += 1;
        }
        hit
    }

    pub fn insert(&mut self, candidate: &CandidateAction, embedding: Arc<[f32]>) {
        let key = candidate.definition_hash();
        if self.entries.insert(key, embedding).is_none() {
            self.order.push_back(key);
            while self.order.len() > self.capacity {
                if let Some(old) = self.order.pop_front() {
                    self.entries.remove(&old);
                    self.stats.evictions += 1;
                }
            }
        }
    }

    pub fn get_or_insert_with(
        &mut self,
        candidate: &CandidateAction,
        compute: impl FnOnce(&CandidateAction) -> Vec<f32>,
    ) -> Arc<[f32]> {
        if let Some(hit) = self.get(candidate) {
            return hit;
        }
        let embedding: Arc<[f32]> = compute(candidate).into();
        self.insert(candidate, embedding.clone());
        embedding
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(desc: &str) -> CandidateAction {
        CandidateAction::new("search_local", desc).arg("fact", "x")
    }

    #[test]
    fn revision_change_invalidates_and_definition_changes_miss() {
        let mut cache = ActionEmbeddingCache::new("enc1", "head1", 8);
        let a = cand("search shard");
        let first = cache.get_or_insert_with(&a, |_| vec![1.0]);
        let again = cache.get_or_insert_with(&a, |_| vec![2.0]);
        assert_eq!(&*again, &*first, "same definition + revisions must hit");

        // Any field of the definition is part of the key.
        let b = a.clone().arg("fact", "y");
        assert!(cache.get(&b).is_none());

        cache.set_revisions("enc1", "head2");
        assert!(cache.is_empty());
        let recomputed = cache.get_or_insert_with(&a, |_| vec![3.0]);
        assert_eq!(
            &*recomputed,
            &[3.0][..],
            "must not reuse embedding across head revisions"
        );
        assert_eq!(cache.stats().invalidations, 1);
    }

    #[test]
    fn capacity_bound_evicts_oldest() {
        let mut cache = ActionEmbeddingCache::new("e", "h", 2);
        for i in 0..3 {
            cache.insert(&cand(&i.to_string()), vec![i as f32].into());
        }
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&cand("0")).is_none());
        assert!(cache.get(&cand("2")).is_some());
    }
}
