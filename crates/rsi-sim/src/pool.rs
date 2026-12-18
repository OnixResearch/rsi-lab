//! Pure-Rust Stage D pool construction (`train/stage_d/pool.py`), `normalized_parent`
//! zero-overlap splitting/filtering (`train/recursive_curriculum.py`), and `sim/generate.py`
//! deterministic seeding helpers.

use crate::policy::{CommAbout, RecipientCandidate};
use crate::rules::{CandidateAction, DecisionPacket, PacketFact};
use crate::runtime::digest_json;
use crate::scenarios::{
    EpisodeKnobs, SampleConfig, random_episode, sample_episode, single_agent, validate_scenario,
};
use crate::texts::{
    EnumeratedEvidence, LOAD_BUCKETS, ORIGINS, about_text, enumerate_evidence, item_text,
    peer_text, render_candidate, self_text, type_text,
};
use crate::world::GENERATOR_VERSION;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use swarm_core::scenario::{Action, Scenario};

pub const POOL_FORMAT: &str = "rwkv-clm-stage-d-pool/1";
pub const EMBED_FORMAT: &str = "rwkv-clm-stage-d-embed/1";
pub const SPLITS: &[&str] = &["train", "val", "test"];
pub const ENUMERABLE_TEMPLATES: &[&str] = &["prose_v1"];
pub const PER_FACT_KINDS: &[&str] = &[
    "search_local",
    "request_information",
    "fetch_evidence",
    "share_finding",
    "cancel_redundant",
];
pub const FIXED_KINDS: &[&str] = &["wait", "defer", "complete"];

/// Exact `pool.py::pool_seed(seed, split, i)`:
/// `int.from_bytes(sha256(f"stage-d:{seed}:{split}:{i}").digest()[:8], "little") >> 1`.
pub fn pool_seed(seed: u64, split: &str, i: usize) -> u64 {
    let h = Sha256::digest(format!("stage-d:{seed}:{split}:{i}").as_bytes());
    u64::from_le_bytes(h[..8].try_into().unwrap()) >> 1
}

/// Exact `pool.py::pass_seed(entry_seed, n)`.
pub fn pass_seed(entry_seed: u64, n: usize) -> u64 {
    if n == 0 {
        return entry_seed;
    }
    let h = Sha256::digest(format!("stage-d-pass:{entry_seed}:{n}").as_bytes());
    u64::from_le_bytes(h[..8].try_into().unwrap()) >> 1
}

/// Exact `generate.py::episode_seed(cfg, i)`.
pub fn episode_seed(name: &str, seed: u64, i: usize) -> u64 {
    let h = Sha256::digest(format!("{name}:{seed}:{i}").as_bytes());
    u64::from_le_bytes(h[..8].try_into().unwrap()) >> 1
}

// ---------------------------------------------------------------------------- normalized_parent
/// Exact parity with `train/recursive_curriculum.py::normalized_parent(scenario)`:
/// canonicalizes via `Scenario`, strips `name` and `seed`, alpha-renames
/// agents/shards/tasks/documents in declaration order, updates `update_document` refs,
/// and hashes canonical compact JSON with SHA-256.
pub fn normalized_parent(scenario: &Scenario) -> String {
    let mut val = serde_json::to_value(scenario).expect("Scenario serializes to Value");
    let obj = val.as_object_mut().expect("Scenario is JSON object");
    obj.remove("name");
    obj.remove("seed");

    let mut names: HashMap<String, String> = HashMap::new();
    for (field, prefix) in [("agents", "agent"), ("shards", "shard"), ("tasks", "task")] {
        if let Some(arr) = obj.get(field).and_then(|v| v.as_array()) {
            for (i, item) in arr.iter().enumerate() {
                if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                    names.insert(id.to_string(), format!("<{prefix}:{i}>"));
                }
            }
        }
    }

    let mut documents: HashMap<(String, String), String> = HashMap::new();
    if let Some(shards) = obj.get_mut("shards").and_then(|v| v.as_array_mut()) {
        for (i, shard) in shards.iter_mut().enumerate() {
            let shard_id = shard
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if let Some(docs) = shard.get_mut("documents").and_then(|v| v.as_array_mut()) {
                for (j, doc) in docs.iter_mut().enumerate() {
                    if let Some(doc_obj) = doc.as_object_mut() {
                        let doc_id = doc_obj
                            .get("id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let renamed = format!("<document:{i}:{j}>");
                        documents.insert((shard_id.clone(), doc_id), renamed.clone());
                        doc_obj.insert("id".to_string(), Value::String(renamed));
                    }
                }
            }
        }
    }

    if let Some(events) = obj.get_mut("events").and_then(|v| v.as_array_mut()) {
        for event in events {
            if let Some(action) = event.get_mut("action").and_then(|v| v.as_object_mut())
                && action.get("type").and_then(|v| v.as_str()) == Some("update_document")
            {
                let shard_id = action
                    .get("shard")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let doc_id = action
                    .get("doc")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if let Some(renamed) = documents.get(&(shard_id, doc_id)) {
                    action.insert("doc".to_string(), Value::String(renamed.clone()));
                }
            }
        }
    }

    fn visit(v: Value, names: &HashMap<String, String>) -> Value {
        match v {
            Value::Object(map) => {
                let mut out = Map::new();
                for (k, val) in map {
                    out.insert(k, visit(val, names));
                }
                Value::Object(out)
            }
            Value::Array(arr) => Value::Array(arr.into_iter().map(|x| visit(x, names)).collect()),
            Value::String(s) => Value::String(names.get(&s).cloned().unwrap_or(s)),
            other => other,
        }
    }

    let renamed = visit(val, &names);
    digest_json(&renamed)
}

// ---------------------------------------------------------------------------- Pool structs & construction
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolEntry {
    pub uid: String,
    pub split: String,
    pub seed: u64,
    pub category: String,
    pub comm_useful: bool,
    pub scenario: Scenario,
    pub knobs: EpisodeKnobs,
    pub interventions: Vec<String>,
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subregime: Option<String>,
    #[serde(default)]
    pub single_agent: Option<Scenario>,
}

#[derive(Debug, Clone, Default)]
pub struct PoolConfig {
    pub seed: u64,
    pub train: usize,
    pub val: usize,
    pub test: usize,
    pub runtime_random_test: usize,
    pub sample: Option<SampleConfig>,
    pub single_agent_test: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolSummary {
    pub format: String,
    pub generator_version: String,
    pub counts: BTreeMap<String, BTreeMap<String, usize>>,
    pub comm_useless: BTreeMap<String, usize>,
    pub single_agent_test: bool,
}

#[derive(Debug, Clone)]
pub struct Pool {
    pub entries: Vec<PoolEntry>,
    pub summary: PoolSummary,
}

impl Pool {
    pub fn split(&self, name: &str) -> Vec<&PoolEntry> {
        self.entries.iter().filter(|e| e.split == name).collect()
    }

    pub fn split_owned(&self, name: &str) -> Vec<PoolEntry> {
        self.entries
            .iter()
            .filter(|e| e.split == name)
            .cloned()
            .collect()
    }

    /// Verify zero `normalized_parent` overlap between any two distinct splits in this pool.
    pub fn verify_zero_overlap(&self) -> Result<(), String> {
        verify_zero_overlap(&self.entries)
    }
}

/// Exact mirror of `train/stage_d/pool.py::build_pool` (in-memory).
pub fn build_pool(cfg: &PoolConfig) -> Result<Pool, String> {
    let sole_nontrivial = cfg.sample.as_ref().is_some_and(|sc| {
        let active: Vec<&str> = sc
            .categories
            .iter()
            .filter(|(_, w)| **w > 0.0)
            .map(|(k, _)| k.as_str())
            .collect();
        active == ["nontrivial_local_vs_remote"] && sc.nontrivial_variant.is_none()
    });

    let mut entries = Vec::with_capacity(cfg.train + cfg.val + cfg.test + cfg.runtime_random_test);
    for (split, n) in [("train", cfg.train), ("val", cfg.val), ("test", cfg.test)] {
        for i in 0..n {
            let sd = pool_seed(cfg.seed, split, i);
            let eff_sample = if sole_nontrivial {
                let mut sc = cfg.sample.clone().unwrap();
                sc.nontrivial_variant = Some(
                    if i % 2 == 0 {
                        "remote_needed"
                    } else {
                        "local_needed"
                    }
                    .to_string(),
                );
                Some(sc)
            } else {
                cfg.sample.clone()
            };
            let spec = sample_episode(sd, eff_sample.as_ref()).map_err(|e| e.to_string())?;
            let single = if cfg.single_agent_test && split == "test" {
                Some(single_agent(&spec.scenario))
            } else {
                None
            };
            entries.push(PoolEntry {
                uid: format!("{split}-{i}"),
                split: split.to_string(),
                seed: sd,
                category: spec.category,
                comm_useful: spec.comm_useful,
                scenario: spec.scenario,
                knobs: spec.knobs,
                interventions: spec.interventions,
                source: "sampled".to_string(),
                subregime: spec.subregime,
                single_agent: single,
            });
        }
    }
    for i in 0..cfg.runtime_random_test {
        let sd = pool_seed(cfg.seed, "test-rt", i);
        let scn = random_episode(sd);
        validate_scenario(&scn).map_err(|e| e.to_string())?;
        let comm_useful = scn.tasks.iter().any(|t| t.communication_useful);
        let single = if cfg.single_agent_test {
            Some(single_agent(&scn))
        } else {
            None
        };
        entries.push(PoolEntry {
            uid: format!("test-rt{i}"),
            split: "test".to_string(),
            seed: sd,
            category: "runtime_random".to_string(),
            comm_useful,
            scenario: scn,
            knobs: EpisodeKnobs::default(),
            interventions: Vec::new(),
            source: "runtime_random_episode".to_string(),
            subregime: None,
            single_agent: single,
        });
    }

    let mut counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for e in &entries {
        *counts
            .entry(e.split.clone())
            .or_default()
            .entry(e.category.clone())
            .or_insert(0) += 1;
    }
    let mut comm_useless = BTreeMap::new();
    for &s in SPLITS {
        let cnt = entries
            .iter()
            .filter(|e| e.split == s && !e.comm_useful)
            .count();
        comm_useless.insert(s.to_string(), cnt);
    }

    Ok(Pool {
        entries,
        summary: PoolSummary {
            format: POOL_FORMAT.to_string(),
            generator_version: GENERATOR_VERSION.to_string(),
            counts,
            comm_useless,
            single_agent_test: cfg.single_agent_test,
        },
    })
}

// ---------------------------------------------------------------------------- zero-overlap filtering & splitting
#[derive(Debug, Clone)]
pub struct ZeroOverlapFilterResult {
    pub kept_indices: Vec<usize>,
    pub dropped_indices: Vec<usize>,
    pub normalized_parents: Vec<String>,
    pub overlap_count: usize,
}

/// Filter candidate pool entries in parallel (`rayon`), dropping any entry whose
/// `normalized_parent` appears in `forbidden` or duplicates an earlier kept entry.
pub fn filter_zero_overlap(
    entries: &[PoolEntry],
    forbidden: &HashSet<String>,
    deduplicate_within: bool,
) -> ZeroOverlapFilterResult {
    let nps: Vec<String> = entries
        .par_iter()
        .map(|e| normalized_parent(&e.scenario))
        .collect();
    let mut kept_indices = Vec::new();
    let mut dropped_indices = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut overlap_count = 0usize;
    for (i, np) in nps.iter().enumerate() {
        if forbidden.contains(np) {
            overlap_count += 1;
            dropped_indices.push(i);
        } else if deduplicate_within && !seen.insert(np.clone()) {
            dropped_indices.push(i);
        } else {
            kept_indices.push(i);
        }
    }
    ZeroOverlapFilterResult {
        kept_indices,
        dropped_indices,
        normalized_parents: nps,
        overlap_count,
    }
}

/// Verify that no `normalized_parent` crosses two distinct `entry.split` cohorts
/// and no duplicate `uid` exists.
pub fn verify_zero_overlap(entries: &[PoolEntry]) -> Result<(), String> {
    let nps: Vec<String> = entries
        .par_iter()
        .map(|e| normalized_parent(&e.scenario))
        .collect();
    let mut uids: HashSet<&str> = HashSet::new();
    let mut seen_np: HashMap<&str, &str> = HashMap::new();
    for (e, np) in entries.iter().zip(nps.iter()) {
        if !uids.insert(&e.uid) {
            return Err(format!("duplicate episode identity: {}", e.uid));
        }
        if let Some(&prev_split) = seen_np.get(np.as_str()) {
            if prev_split != e.split {
                return Err(format!(
                    "normalized_parent crosses splits ({prev_split} vs {}): {}",
                    e.split, e.uid
                ));
            }
        } else {
            seen_np.insert(np.as_str(), &e.split);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------- text enumeration
pub type ScenarioFactTuple = (String, String, String);
pub type ScenarioAgentTuple = (String, Vec<String>, Vec<String>);

pub fn scenario_fields(scn: &Scenario) -> (Vec<ScenarioFactTuple>, Vec<ScenarioAgentTuple>) {
    let mut facts: Vec<ScenarioFactTuple> = Vec::new();
    let mut seen: HashSet<ScenarioFactTuple> = HashSet::new();
    for t in &scn.tasks {
        for f in &t.facts {
            let tup = (f.key.clone(), f.topic.clone(), f.query.clone());
            if seen.insert(tup.clone()) {
                facts.push(tup);
            }
        }
    }
    for e in &scn.events {
        if let Action::UpdateTask {
            facts: Some(fs), ..
        } = &e.action
        {
            for f in fs {
                let tup = (f.key.clone(), f.topic.clone(), f.query.clone());
                if seen.insert(tup.clone()) {
                    facts.push(tup);
                }
            }
        }
    }
    let topics: HashMap<&str, Vec<String>> = scn
        .shards
        .iter()
        .map(|s| (s.id.as_str(), s.topics.clone()))
        .collect();
    let agents = scn
        .agents
        .iter()
        .map(|a| {
            let holds = a
                .shard
                .as_deref()
                .and_then(|sid| topics.get(sid))
                .cloned()
                .unwrap_or_default();
            (a.role.clone(), a.responsibilities.clone(), holds)
        })
        .collect();
    (facts, agents)
}

pub fn scenario_texts(
    scn: &Scenario,
    evidence: &[EnumeratedEvidence],
    candidate_template: &str,
) -> Result<BTreeSet<String>, String> {
    let (facts, agents) = scenario_fields(scn);
    let mut out = BTreeSet::new();
    for &k in FIXED_KINDS {
        let c = CandidateAction {
            kind: k.to_string(),
            description: String::new(),
            args: BTreeMap::new(),
        };
        out.insert(render_candidate(candidate_template, &c)?);
    }
    for t in ["delegate", "evidence_request"] {
        out.insert(type_text(t));
    }
    for (key, topic, query) in &facts {
        for &k in PER_FACT_KINDS {
            let mut args = BTreeMap::new();
            args.insert("fact".to_string(), key.clone());
            args.insert("topic".to_string(), topic.clone());
            let c = CandidateAction {
                kind: k.to_string(),
                description: String::new(),
                args,
            };
            out.insert(render_candidate(candidate_template, &c)?);
        }
        out.insert(about_text(&CommAbout {
            fact: key.clone(),
            topic: topic.clone(),
            query: query.clone(),
        }));
        out.insert(item_text(key, None));
    }
    for (role, resp, holds) in &agents {
        for &origin in ORIGINS {
            let pkt = DecisionPacket {
                question: String::new(),
                facts: vec![
                    PacketFact {
                        key: "agent.holdings".to_string(),
                        value: holds.join(","),
                    },
                    PacketFact {
                        key: "task.origin".to_string(),
                        value: origin.to_string(),
                    },
                ],
                evidence: Vec::new(),
            };
            out.insert(self_text(&pkt));
        }
        for available in [true, false] {
            for &load in LOAD_BUCKETS {
                out.insert(peer_text(&RecipientCandidate {
                    agent: String::new(),
                    role: role.clone(),
                    responsibilities: resp.clone(),
                    holdings: holds.clone(),
                    available,
                    load,
                }));
            }
        }
    }
    for e in evidence {
        out.insert(item_text(&e.fact, Some(&e.text)));
    }
    Ok(out)
}

pub fn pool_texts(entries: &[PoolEntry], candidate_template: &str) -> Result<Vec<String>, String> {
    if !ENUMERABLE_TEMPLATES.contains(&candidate_template) {
        return Err(format!(
            "Stage D enumerates candidate texts ahead of training; candidate template '{candidate_template}' is not enumerable"
        ));
    }
    let mut out = BTreeSet::new();
    for e in entries {
        out.extend(scenario_texts(
            &e.scenario,
            &enumerate_evidence(&e.scenario),
            candidate_template,
        )?);
        if let Some(sa) = &e.single_agent {
            out.extend(scenario_texts(
                sa,
                &enumerate_evidence(sa),
                candidate_template,
            )?);
        }
    }
    Ok(out.into_iter().collect())
}
