//! Deterministic scenario canonicalization, `normalized_parent` identity hashing,
//! `blake3` `scenario_hash`, and `rayon`-parallel zero-overlap TRAIN/VAL pool filtering
//! anchored directly to `swarm_core::scenario::Scenario`.

use crate::custody::sha256_bytes;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use swarm_core::scenario::Scenario;

/// Recursively sort all JSON object keys so compact serialization matches
/// Python `json.dumps(v, sort_keys=True, separators=(",", ":"))`.
fn sort_json_keys(v: Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, val) in map {
                sorted.insert(k, sort_json_keys(val));
            }
            let mut out = Map::new();
            for (k, val) in sorted {
                out.insert(k, val);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(sort_json_keys).collect()),
        other => other,
    }
}

/// Canonical `sha256(json.dumps(v, sort_keys=True, separators=(",", ":")))` parity with `recursive_curriculum.sha`.
pub fn canonical_json_sha256(v: &Value) -> Result<String> {
    let sorted = sort_json_keys(v.clone());
    let compact = serde_json::to_string(&sorted)?;
    Ok(sha256_bytes(compact.as_bytes()))
}

/// Exact `swarm_core::scenario::Scenario` round-trip canonicalization + 16-hex-char `blake3` hash
/// (`eval.rs:scenario_hash` / `sim/scenarios.py:scenario_hash`).
pub fn scenario_hash(scenario_val: &Value) -> Result<String> {
    let sc: Scenario = serde_json::from_value(scenario_val.clone())
        .context("deserialize swarm_core::scenario::Scenario")?;
    let pretty = serde_json::to_string_pretty(&sc)?;
    let hash = blake3::hash(pretty.as_bytes());
    Ok(hash.as_bytes()[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Exact parity with `recursive_curriculum.py:normalized_parent(scenario)`:
/// canonicalizes via `swarm_core::scenario::Scenario`, strips `name` and `seed`,
/// alpha-renames agents/shards/tasks/documents in declaration order, updates
/// `update_document` event refs, and hashes canonical compact JSON with SHA-256.
pub fn normalized_parent(scenario_val: &Value) -> Result<String> {
    let sc: Scenario = serde_json::from_value(scenario_val.clone())
        .context("deserialize swarm_core::scenario::Scenario")?;
    let mut val = serde_json::to_value(&sc)?;
    let obj = val
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("scenario must be JSON object"))?;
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
    canonical_json_sha256(&renamed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolFilterRequest {
    pub scenarios: Vec<Value>,
    pub forbidden_normalized_parents: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolFilterResult {
    pub total_input: usize,
    pub kept_indices: Vec<usize>,
    pub excluded_forbidden: usize,
    pub excluded_duplicate: usize,
    pub normalized_parents: Vec<String>,
    pub scenario_hashes: Vec<String>,
}

/// Parallel `rayon` zero-overlap TRAIN/VAL pool filter: computes `normalized_parent` and
/// `scenario_hash` for every candidate scenario in parallel, then deterministically keeps
/// only scenarios absent from `forbidden_normalized_parents` and unique within the pool.
pub fn filter_pool_zero_overlap(req: &PoolFilterRequest) -> Result<PoolFilterResult> {
    let computed: Vec<(String, String)> = req
        .scenarios
        .par_iter()
        .map(|sc| {
            let np = normalized_parent(sc)?;
            let sh = scenario_hash(sc)?;
            Ok((np, sh))
        })
        .collect::<Result<Vec<_>>>()?;

    let forbidden: HashSet<&str> = req
        .forbidden_normalized_parents
        .iter()
        .map(|s| s.as_str())
        .collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut kept_indices = Vec::new();
    let mut kept_nps = Vec::new();
    let mut kept_hashes = Vec::new();
    let mut excluded_forbidden = 0usize;
    let mut excluded_duplicate = 0usize;

    for (idx, (np, sh)) in computed.into_iter().enumerate() {
        if forbidden.contains(np.as_str()) {
            excluded_forbidden += 1;
            continue;
        }
        if !seen.insert(np.clone()) {
            excluded_duplicate += 1;
            continue;
        }
        kept_indices.push(idx);
        kept_nps.push(np);
        kept_hashes.push(sh);
    }

    Ok(PoolFilterResult {
        total_input: req.scenarios.len(),
        kept_indices,
        excluded_forbidden,
        excluded_duplicate,
        normalized_parents: kept_nps,
        scenario_hashes: kept_hashes,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HashPair {
    pub normalized_parent: String,
    pub scenario_hash: String,
}

pub fn hash_scenario(scenario_val: &Value) -> Result<HashPair> {
    if !scenario_val.is_object() {
        bail!("scenario must be a JSON object");
    }
    Ok(HashPair {
        normalized_parent: normalized_parent(scenario_val)?,
        scenario_hash: scenario_hash(scenario_val)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_scenario(name: &str, seed: u64, agent_id: &str) -> Value {
        serde_json::json!({
            "format": "rwkv-clm-scenario",
            "version": 1,
            "name": name,
            "seed": seed,
            "agents": [
                {"id": agent_id, "role": "worker", "responsibilities": ["search"], "shard": "s1"}
            ],
            "shards": [
                {
                    "id": "s1",
                    "owner": agent_id,
                    "topics": ["alpha"],
                    "latency_ms": 10,
                    "documents": [
                        {"id": "d1", "media_type": "text/plain", "text": "alpha=42"}
                    ]
                }
            ],
            "tasks": [
                {
                    "id": "t1",
                    "assignee": agent_id,
                    "question": "What is alpha?",
                    "facts": [
                        {"key": "alpha", "topic": "alpha", "query": "alpha"}
                    ],
                    "answer_template": "{alpha}",
                    "expected": {"alpha": "42"},
                    "communication_useful": false,
                    "assign_at_start": true
                }
            ],
            "events": [],
            "timeout_ms": 20000
        })
    }

    #[test]
    fn normalized_parent_is_invariant_to_name_seed_and_agent_renaming() {
        let s1 = sample_scenario("run_a", 1, "agent_x");
        let s2 = sample_scenario("run_b", 999, "agent_y");
        let np1 = normalized_parent(&s1).unwrap();
        let np2 = normalized_parent(&s2).unwrap();
        assert_eq!(np1, np2);
        assert_ne!(scenario_hash(&s1).unwrap(), scenario_hash(&s2).unwrap());
    }

    #[test]
    fn pool_filter_excludes_forbidden_and_duplicates() {
        let s1 = sample_scenario("a", 1, "a1");
        let s2 = sample_scenario("b", 2, "a2"); // alpha-equivalent to s1
        let mut s3 = sample_scenario("c", 3, "a3");
        s3["tasks"][0]["expected"]["alpha"] = Value::String("99".into());
        let np3 = normalized_parent(&s3).unwrap();

        let res = filter_pool_zero_overlap(&PoolFilterRequest {
            scenarios: vec![s1, s2, s3],
            forbidden_normalized_parents: vec![np3],
        })
        .unwrap();
        assert_eq!(res.total_input, 3);
        assert_eq!(res.kept_indices, vec![0]);
        assert_eq!(res.excluded_duplicate, 1);
        assert_eq!(res.excluded_forbidden, 1);
    }
}
