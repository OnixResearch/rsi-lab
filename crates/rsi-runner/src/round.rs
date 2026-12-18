//! Native Rust Round Controller replacing `python/scripts/weight_compiler_round11.py`.
//!
//! Subcommands & stages:
//! - `preflight`: `rsi-governance` `CampaignEventRecorder` / `assert_campaign_open` (hard refusal on
//!   `STOP`/`CLOSED`), `CampaignLedger::validate_round_preflight`, `TrainValTracker`, cadence check.
//! - `prepare`: Zero-overlap TRAIN pool generation (`rsi-sim::pool`), staging `parent/` weights &
//!   optional parent `context_residual.safetensors`, writing frozen `plan.json`.
//! - `embed`: Pre-embed all static candidate/comm texts via [`ScoringBackend`], writing `embedding.json`.
//! - `capture`: Execute parent over TRAIN (`multi` + `solo`) + pure-binary `binary_self_rollout`
//!   (batched branch worlds) or `binary_mc` with strict invariants:
//!   `rules_choice_calls == 0`, `plan_exec_weights_used == 0`, `teacher_calls == 0`,
//!   `optimizer_updates == 0`, writing `CAPTURE_BINDING.json`.
//! - `compile`: Closed-form `rsi_compiler::compile_role_residual_head` across all candidate slot
//!   specs (standard `rank = 8`, Gen-2 additive-rank `rank = 12`, `orth_dw_k = 1`, 3-pass IRLS,
//!   `solo_drift == 0.0`), writing `CANDIDATES_COMPILED.json`.
//! - `eval-candidate`: Evaluate a compiled candidate slot on TRAIN (`multi` + `solo`).
//! - `select`: Rank eligible candidates with structural solo invariance (`solo_drift == 0.0`,
//!   `solo.losses == 0`, `changed_steps == 0`), write `selection.json`, `SELECTED.json`,
//!   `validation_protocol.json`, plus CPU `rules_reference` and `always_prefer_request_reference`.
//! - `closeout-exceeded`: Audit `RESOURCE-*.json` custody when `dev_worker_seconds > budget`,
//!   closing with `status = "budget_exceeded"`, `selected = null`, and **`alpha_spent = 0.0`**!
//! - `val`: Execute/merge paired VAL cohorts (alternating AB/BA, `val_worker_seconds <= 3600s`,
//!   aggregate-only `outcome.json`/`binding.json`, **ZERO VAL trajectory reads**!).
//! - `custody`: Verify custody receipts & derive/verify immutable `CandidateBundle`s.

use crate::backend::ScoringBackend;
use crate::fleet::{
    ALLOWED_SPARK_HOSTS, CohortMergeRow, DEFAULT_DEV_BUDGET_SECONDS, DEFAULT_VAL_BUDGET_SECONDS,
    ValMergedOutcome, compare_success_maps, merge_val_cohort_rows, verify_fleet_custody,
};
use crate::scorer::{
    CapturedBranchSnapshot, PolicyEpisodeReport, PolicyScorer, RolloutScoringAdapter,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::{
    AnchorScope, AnchorTarget, BinaryTargetMode, CompileConfig, DeltaRuleAssociativeConfig, EpNorm,
    ResidualHead, SafeTensorsFile, TargetSource, TargetType, TensorData,
    compile_role_residual_head, load_compiled_residual, sha256_file,
};
use rsi_governance::bundle::{CandidateBundle, PROTECTED_DEFAULT_BUNDLE_REL};
use rsi_governance::events::{CampaignOpenReceipt, assert_campaign_open, load_events_jsonl};
use rsi_governance::stats::{CampaignLedger, TrainValTracker};
use rsi_sim::binary_verifier::{
    SelfRolloutBatchItem, evaluate_binary_mc_candidates_default, evaluate_binary_self_rollout_batch,
};
use rsi_sim::parity::{evaluate_constant_action_reference_pool, evaluate_rules_reference_pool};
use rsi_sim::policy::CommMode;
use rsi_sim::pool::{
    PoolConfig, PoolEntry, build_pool, filter_zero_overlap, normalized_parent, pool_texts,
};
use rsi_sim::scenarios::SampleConfig;
use rsi_sim::world::{MemoryMode, PolicyMode, WorldConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const PLAN_FORMAT: &str = "rwkv-clm-track-b-round-freeze/1";
pub const COMPILED_FORMAT: &str = "rwkv-clm-track-b-compiled-candidates/1";
pub const SELECTION_FORMAT: &str = "rwkv-clm-track-b-selection/1";
pub const FLEET_CUSTODY_FORMAT: &str = "rwkv-clm-track-b-fleet-custody/1";

fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn write_json_frozen(path: &Path, val: &Value) -> Result<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(val)? + "\n";
    fs::write(path, text)?;
    Ok(sha256_file(path)?)
}

fn assert_not_production_bundle(path: &Path, role: &str) -> Result<()> {
    let s = path.to_string_lossy();
    if s.contains(PROTECTED_DEFAULT_BUNDLE_REL) {
        bail!(
            "safety refusal: {role} path {s:?} targets immutable production bundle {PROTECTED_DEFAULT_BUNDLE_REL:?}"
        );
    }
    Ok(())
}

/// Preflight configuration & receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreflightSummary {
    pub ok: bool,
    pub campaign_events_preflight: Option<CampaignOpenReceipt>,
    pub ledger_preflight: Option<Value>,
    pub alpha_threshold: Option<f64>,
    pub decoupling_warning: bool,
    pub stop_selecting_on_train: bool,
    pub cadence: Value,
}

/// Compute every-Nth-round cadence requirements matching `weight_compiler_round11.py::cadence_requirements`.
pub fn cadence_requirements(round_number: Option<usize>, cadence_every: usize) -> Result<Value> {
    if cadence_every == 0 {
        bail!("cadence_every must be >= 1");
    }
    let due = round_number.is_some_and(|r| r > 0 && r.is_multiple_of(cadence_every));
    Ok(json!({
        "round_number": round_number,
        "cadence_every": cadence_every,
        "due_this_round": due,
        "aa_control_required": due,
        "sealed_rust_runtime_eval_required": due,
        "aa_control_harness": "rsi-run fleet",
        "sealed_rust_runtime_eval_script": "rsi-run sealed-eval",
        "sealed_rust_runtime_eval_groups": ["cooperative", "hierarchy", "hierarchy-w16"],
    }))
}

/// Execute Stage 2 campaign preflight guard:
/// - Hard refusal on unoverridden `STOP` or terminal `CLOSED` in `campaign_events` JSONL.
/// - Binding stop-rule & lineage validation via `CampaignLedger`.
/// - TRAIN-vs-VAL decoupling check via `TrainValTracker`.
pub fn run_campaign_preflight(
    protocol: &Value,
    repo_root: Option<&Path>,
    round_number: Option<usize>,
) -> Result<PreflightSummary> {
    let camp = protocol
        .get("campaign")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    let resolve = |raw: &str| -> PathBuf {
        let p = PathBuf::from(raw);
        let candidate = if p.is_absolute() {
            p
        } else if let Some(rr) = repo_root {
            rr.join(&p)
        } else {
            p.clone()
        };
        if !candidate.exists()
            && let Some(stripped) = raw.strip_prefix("python/configs/")
        {
            let relocated = PathBuf::from("configs").join(stripped);
            let alt = if let Some(rr) = repo_root {
                rr.join(relocated)
            } else {
                relocated
            };
            if alt.exists() {
                return alt;
            }
        }
        candidate
    };

    // 1. Enforced STOP/CLOSED event-chain preflight guard
    let events_spec = camp
        .get("events_path")
        .or_else(|| protocol.get("campaign_events"))
        .and_then(Value::as_str);
    let campaign_events_preflight = if let Some(raw_ev) = events_spec {
        let ev_path = resolve(raw_ev);
        let events = load_events_jsonl(&ev_path)?;
        let want_cid = camp
            .get("campaign_id")
            .or_else(|| protocol.get("campaign_id"))
            .and_then(Value::as_str);
        Some(assert_campaign_open(&events, want_cid)?)
    } else {
        None
    };

    // 2. CampaignLedger preflight
    let ledger_spec = camp
        .get("ledger")
        .or_else(|| camp.get("ledger_path"))
        .or_else(|| protocol.get("campaign_ledger"))
        .and_then(Value::as_str);
    let mut ledger_preflight_val = None;
    let mut alpha_threshold = None;
    let mut next_round_from_ledger = None;

    if let Some(raw_l) = ledger_spec {
        let lpath = resolve(raw_l);
        let mut ledger = CampaignLedger::load(&lpath)?;
        let round_id = camp
            .get("round_id")
            .or_else(|| protocol.get("round_id"))
            .or_else(|| protocol.get("format"))
            .and_then(Value::as_str)
            .unwrap_or("round");
        let parent_sha = protocol
            .get("parent")
            .and_then(|p| {
                p.get("residual_sha256")
                    .or_else(|| p.get("projection_sha256"))
            })
            .and_then(Value::as_str)
            .unwrap_or("");
        let receipt = ledger.validate_round_preflight(round_id, parent_sha)?;
        alpha_threshold = Some(receipt.alpha_threshold);
        next_round_from_ledger = Some(receipt.next_round_number);
        ledger_preflight_val = Some(serde_json::to_value(receipt)?);
    }

    // 3. TrainValTracker coupling check
    let mut decoupling_warning = false;
    let mut stop_selecting_on_train = false;
    if let Some(raw_t) = camp
        .get("train_val_tracker")
        .or_else(|| camp.get("train_val_tracker_path"))
        .or_else(|| protocol.get("train_val_tracker"))
        .and_then(Value::as_str)
    {
        let tpath = resolve(raw_t);
        let tracker: TrainValTracker = serde_json::from_str(&fs::read_to_string(&tpath)?)?;
        let coupling = tracker.evaluate(None)?;
        if coupling.decoupled {
            decoupling_warning = true;
            stop_selecting_on_train = true;
            if camp
                .get("enforce_train_val_coupling")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                bail!(
                    "TRAIN-vs-VAL predictive decoupling stop triggered: {}",
                    coupling.reasons.join("; ")
                );
            }
        }
    }

    let eff_round = round_number
        .or(next_round_from_ledger)
        .or_else(|| {
            camp.get("round_number")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
        })
        .or_else(|| {
            protocol
                .get("round_number")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
        });
    let cadence_every = camp
        .get("cadence_every")
        .and_then(Value::as_u64)
        .unwrap_or(5) as usize;
    let cadence = cadence_requirements(eff_round, cadence_every)?;

    Ok(PreflightSummary {
        ok: true,
        campaign_events_preflight,
        ledger_preflight: ledger_preflight_val,
        alpha_threshold,
        decoupling_warning,
        stop_selecting_on_train,
        cadence,
    })
}

/// Specification for preparing a pure-Rust compiler round.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoundPrepareConfig {
    pub root: PathBuf,
    pub parent_dir: PathBuf,
    #[serde(default)]
    pub parent_residual_dir: Option<PathBuf>,
    pub train_seed: u64,
    pub train_episodes: usize,
    #[serde(skip)]
    pub sample: Option<SampleConfig>,
    #[serde(default)]
    pub excluded_normalized_parents: Vec<String>,
    #[serde(default)]
    pub rust_parity_defer: bool,
    #[serde(default = "default_dev_budget")]
    pub dev_worker_seconds_budget: f64,
    #[serde(default = "default_val_budget")]
    pub val_worker_seconds_budget: f64,
    #[serde(default)]
    pub protocol_override: Option<Value>,
}

fn default_dev_budget() -> f64 {
    DEFAULT_DEV_BUDGET_SECONDS
}

fn default_val_budget() -> f64 {
    DEFAULT_VAL_BUDGET_SECONDS
}

/// Stage 2 `prepare`: run preflight (if configured), generate zero-overlap TRAIN pool,
/// stage parent weights/residual, and write frozen `plan.json`.
pub fn prepare_round(cfg: &RoundPrepareConfig, repo_root: Option<&Path>) -> Result<Value> {
    assert_not_production_bundle(&cfg.root, "round root")?;
    if cfg.dev_worker_seconds_budget > DEFAULT_DEV_BUDGET_SECONDS + 1e-9 {
        bail!(
            "dev_worker_seconds_budget ({:.1}s) exceeds hard ceiling ({:.1}s)",
            cfg.dev_worker_seconds_budget,
            DEFAULT_DEV_BUDGET_SECONDS
        );
    }
    if cfg.val_worker_seconds_budget > DEFAULT_VAL_BUDGET_SECONDS + 1e-9 {
        bail!(
            "val_worker_seconds_budget ({:.1}s) exceeds hard ceiling ({:.1}s)",
            cfg.val_worker_seconds_budget,
            DEFAULT_VAL_BUDGET_SECONDS
        );
    }

    let mut preflight_val = None;
    if let Some(ref proto) = cfg.protocol_override {
        let pf = run_campaign_preflight(proto, repo_root, None)?;
        preflight_val = Some(serde_json::to_value(pf)?);
    }

    fs::create_dir_all(&cfg.root)?;
    let staged_parent = cfg.root.join("parent");
    fs::create_dir_all(&staged_parent)?;

    let src_wt = cfg.parent_dir.join("projection.safetensors");
    let src_meta = cfg.parent_dir.join("projection.json");
    if !src_wt.is_file() || !src_meta.is_file() {
        bail!(
            "parent_dir {} missing projection.{{safetensors,json}}",
            cfg.parent_dir.display()
        );
    }
    fs::copy(&src_wt, staged_parent.join("projection.safetensors"))?;
    fs::copy(&src_meta, staged_parent.join("projection.json"))?;
    let parent_proj_sha = sha256_file(&staged_parent.join("projection.safetensors"))?;
    let parent_meta_sha = sha256_file(&staged_parent.join("projection.json"))?;

    let mut parent_residual_sha: Option<String> = None;
    if let Some(ref res_dir) = cfg.parent_residual_dir {
        let rwt = res_dir.join("context_residual.safetensors");
        let rmeta = res_dir.join("context_residual.json");
        if !rwt.is_file() || !rmeta.is_file() {
            bail!(
                "parent_residual_dir {} missing context_residual.{{safetensors,json}}",
                res_dir.display()
            );
        }
        fs::copy(&rwt, staged_parent.join("context_residual.safetensors"))?;
        fs::copy(&rmeta, staged_parent.join("context_residual.json"))?;
        parent_residual_sha = Some(sha256_file(
            &staged_parent.join("context_residual.safetensors"),
        )?);
    }

    // Build zero-overlap TRAIN pool using `rsi-sim::pool`.
    let oversample = cfg
        .train_episodes
        .saturating_mul(2)
        .max(cfg.train_episodes + 8);
    let raw_pool = build_pool(&PoolConfig {
        seed: cfg.train_seed,
        train: oversample,
        val: 0,
        test: 0,
        runtime_random_test: 0,
        sample: cfg.sample.clone(),
        single_agent_test: false,
    })
    .map_err(|e| anyhow::anyhow!("build_pool failed: {e}"))?;

    let forbidden: HashSet<String> = cfg.excluded_normalized_parents.iter().cloned().collect();
    let filtered = filter_zero_overlap(&raw_pool.entries, &forbidden, true);
    if filtered.kept_indices.len() < cfg.train_episodes {
        bail!(
            "zero-overlap pool filter yielded only {} episodes, needed {}",
            filtered.kept_indices.len(),
            cfg.train_episodes
        );
    }
    let kept_entries: Vec<PoolEntry> = filtered
        .kept_indices
        .into_iter()
        .take(cfg.train_episodes)
        .map(|i| raw_pool.entries[i].clone())
        .collect();
    let identities: Vec<String> = kept_entries
        .iter()
        .map(|e| normalized_parent(&e.scenario))
        .collect();

    // Save pool entries & manifest
    let pool_dir = cfg.root.join("pool");
    fs::create_dir_all(&pool_dir)?;
    let mut jsonl_buf = String::new();
    for entry in &kept_entries {
        jsonl_buf.push_str(&serde_json::to_string(entry)?);
        jsonl_buf.push('\n');
    }
    let entries_path = pool_dir.join("entries.jsonl");
    fs::write(&entries_path, jsonl_buf)?;
    let pool_sha = sha256_file(&entries_path)?;
    write_json_frozen(
        &pool_dir.join("manifest.json"),
        &json!({
            "format": "rwkv-clm-stage-d-pool/1",
            "pool_sha256": pool_sha,
            "train_episodes": kept_entries.len(),
            "excluded_ids": forbidden.len(),
        }),
    )?;

    let mut protocol = cfg.protocol_override.clone().unwrap_or_else(|| {
        json!({
            "format": "rwkv-clm-beyond-rules-round/1",
            "execution": {
                "gpu_seconds_total": cfg.dev_worker_seconds_budget,
                "model_worker_seconds_total": cfg.val_worker_seconds_budget,
            },
            "controller": {
                "rust_parity_defer": cfg.rust_parity_defer,
                "binary_verifier": {
                    "enabled": true,
                    "mode": "self_rollout",
                    "m_rollouts": 1,
                    "max_steps": 256,
                    "max_branch_decs_per_ep": 6,
                    "branch_batch_worlds": 12,
                    "routes": ["multi_root"],
                }
            },
            "compiler": {
                "mode": "role_residual",
                "target_source": "binary_self_rollout",
                "rank": 8,
                "routes": ["multi_root", "helper"],
                "anchor_target": "zero",
                "orth_dw_k": 1,
                "reweight_passes": 3,
            },
            "selection": {
                "minimum_multi_net_gains": 1,
                "maximum_multi_losses": 0,
                "maximum_solo_losses": 0,
                "maximum_solo_step_changes": 0,
            }
        })
    });
    if let Some(obj) = protocol.as_object_mut() {
        obj.insert(
            "parent".into(),
            json!({
                "path": "parent",
                "projection_sha256": parent_proj_sha,
                "projection_json_sha256": parent_meta_sha,
                "residual_sha256": parent_residual_sha,
            }),
        );
    }

    let mut plan = json!({
        "format": PLAN_FORMAT,
        "protocol": protocol,
        "pool_sha256": pool_sha,
        "normalized_parents": identities,
        "train_episodes": kept_entries.len(),
        "excluded_ids": forbidden.len(),
        "created_epoch": now_epoch(),
        "teacher_calls": 0,
        "optimizer_updates": 0,
    });
    if let Some(ref pr) = parent_residual_sha {
        plan["parent_residual_sha256"] = Value::String(pr.clone());
    }
    if let Some(pf) = preflight_val {
        plan["campaign_preflight"] = pf;
    }

    let plan_sha = write_json_frozen(&cfg.root.join("plan.json"), &plan)?;
    Ok(json!({
        "prepared": cfg.root.display().to_string(),
        "train_episodes": kept_entries.len(),
        "excluded_ids": forbidden.len(),
        "plan_sha256": plan_sha,
        "parent_projection_sha256": parent_proj_sha,
        "parent_residual_sha256": parent_residual_sha,
    }))
}

pub fn load_pool_entries(pool_dir: &Path) -> Result<Vec<PoolEntry>> {
    let entries_path = if pool_dir.join("entries.jsonl").is_file() {
        pool_dir.join("entries.jsonl")
    } else {
        pool_dir.join("pool.jsonl")
    };
    let raw = fs::read_to_string(&entries_path)
        .with_context(|| format!("read pool entries {}", entries_path.display()))?;
    let mut out = Vec::new();
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str::<PoolEntry>(line)?);
    }
    Ok(out)
}

/// Verify frozen `plan.json` and parent weight SHA-256 digests before executing any stage.
pub fn checked_plan(root: &Path) -> Result<Value> {
    let plan_path = root.join("plan.json");
    let plan: Value = serde_json::from_str(&fs::read_to_string(&plan_path)?)?;
    let want_proj = plan
        .get("protocol")
        .and_then(|p| p.get("parent"))
        .and_then(|p| p.get("projection_sha256"))
        .and_then(Value::as_str);
    if let Some(want) = want_proj {
        let got = sha256_file(&root.join("parent/projection.safetensors"))?;
        if got != want {
            bail!("parent projection.safetensors changed after prepare: {got} != {want}");
        }
    }
    if let Some(want_res) = plan.get("parent_residual_sha256").and_then(Value::as_str) {
        let rpath = root.join("parent/context_residual.safetensors");
        if !rpath.is_file() {
            bail!("parent context_residual.safetensors missing after prepare");
        }
        let got = sha256_file(&rpath)?;
        if got != want_res {
            bail!("parent context_residual.safetensors changed after prepare: {got} != {want_res}");
        }
    }
    Ok(plan)
}

/// Stage 2 `embed`: enumerate all pool candidate & comm texts and embed them via `backend`,
/// writing `embedding.json` with SHA-256 receipt.
pub fn embed_round<B: ScoringBackend>(root: &Path, backend: &mut B) -> Result<Value> {
    let plan = checked_plan(root)?;
    let entries = load_pool_entries(&root.join("pool"))?;
    let texts: Vec<String> =
        pool_texts(&entries, "prose_v1").map_err(|e| anyhow::anyhow!("pool_texts failed: {e}"))?;
    let vecs = backend.encode_texts(&texts)?;
    let mut vec_map = serde_json::Map::new();
    for (t, v) in texts.iter().zip(vecs.iter()) {
        vec_map.insert(t.clone(), json!(v));
    }
    let receipt = json!({
        "format": "rwkv-clm-stage-d-embed/1",
        "backend": backend.backend_name(),
        "dim": backend.dim(),
        "pool_sha256": plan.get("pool_sha256"),
        "text_count": texts.len(),
        "vectors": vec_map,
        "teacher_calls": 0,
        "optimizer_updates": 0,
    });
    let sha = write_json_frozen(&root.join("embedding.json"), &receipt)?;
    Ok(json!({
        "embedded_texts": texts.len(),
        "dim": backend.dim(),
        "embedding_sha256": sha,
    }))
}

/// Stage 2 `capture`: run parent policy across TRAIN (`multi` + `solo`) and execute pure-binary
/// self-rollout (batched branch worlds) or binary MC verifier with strict invariants:
/// `rules_choice_calls == 0`, `plan_exec_weights_used == 0`, `teacher_calls == 0`, `optimizer_updates == 0`.
pub fn capture_round<B: ScoringBackend>(
    root: &Path,
    backend: B,
    associative_cfg: Option<DeltaRuleAssociativeConfig>,
) -> Result<Value> {
    let plan = checked_plan(root)?;
    let proto = &plan["protocol"];
    let ctrl_cfg = proto.get("controller").unwrap_or(&Value::Null);
    let comp_cfg = proto.get("compiler").unwrap_or(&Value::Null);
    let bin_cfg = ctrl_cfg.get("binary_verifier").unwrap_or(&Value::Null);

    let target_source = comp_cfg
        .get("target_source")
        .and_then(Value::as_str)
        .unwrap_or("binary_self_rollout");
    let binary_mode = if target_source == "binary_mc"
        || bin_cfg.get("mode").and_then(Value::as_str) == Some("mc_random")
    {
        "mc_random"
    } else {
        "self_rollout"
    };
    let max_branch_decs = bin_cfg
        .get("max_branch_decs_per_ep")
        .and_then(Value::as_u64)
        .unwrap_or(6) as usize;
    let branch_batch_worlds = bin_cfg
        .get("branch_batch_worlds")
        .and_then(Value::as_u64)
        .unwrap_or(12) as usize;
    let m_rollouts = bin_cfg
        .get("m_rollouts")
        .and_then(Value::as_u64)
        .unwrap_or(1) as usize;
    let max_steps = bin_cfg
        .get("max_steps")
        .and_then(Value::as_u64)
        .unwrap_or(256) as usize;
    let rust_parity_defer = ctrl_cfg
        .get("rust_parity_defer")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let parent_dir = root.join("parent");
    let parent_residual: Option<ResidualHead> =
        if parent_dir.join("context_residual.safetensors").is_file() {
            load_compiled_residual(&parent_dir, None)?
        } else {
            None
        };
    let parent_res_sha = if parent_dir.join("context_residual.safetensors").is_file() {
        Some(sha256_file(
            &parent_dir.join("context_residual.safetensors"),
        )?)
    } else {
        None
    };

    let entries = load_pool_entries(&root.join("pool"))?;
    let mut scorer = PolicyScorer::new(backend, parent_residual, associative_cfg)?;

    let mut multi_reports = Vec::with_capacity(entries.len());
    let mut solo_reports = Vec::with_capacity(entries.len());
    let mut all_decisions_map: BTreeMap<String, Value> = BTreeMap::new();
    let mut features_tensors: BTreeMap<String, TensorData> = BTreeMap::new();
    let mut branch_items: Vec<CapturedBranchSnapshot> = Vec::new();

    for entry in &entries {
        let base_wcfg = WorldConfig {
            policy: PolicyMode::External,
            comm: CommMode::Rules,
            memory: MemoryMode::Adapter,
            interventions: entry.interventions.clone(),
            seed: entry.seed,
            rust_parity_defer,
            ..WorldConfig::default()
        }
        .with_knobs(&entry.knobs);

        // Multi episode
        let (m_rep, _m_out, m_decs, m_snaps, m_feats) = scorer.run_episode(
            &entry.uid,
            entry.seed,
            &entry.category,
            entry.subregime.as_deref(),
            &entry.scenario,
            "multi",
            "train",
            base_wcfg.clone(),
            true,
            true,
        )?;
        let ep_ok = m_rep.success;
        multi_reports.push(m_rep);

        for (k, feat) in m_feats {
            features_tensors.insert(k, TensorData::from_f32(vec![feat.len()], &feat)?);
        }
        let mut ep_branch_count = 0usize;
        let mut snap_by_key: BTreeMap<String, CapturedBranchSnapshot> =
            m_snaps.into_iter().map(|s| (s.key.clone(), s)).collect();

        for dec in m_decs {
            if !ep_ok
                && ep_branch_count < max_branch_decs
                && dec.candidate_kinds.len() > 1
                && let Some(mut snap) = snap_by_key.remove(&dec.key)
            {
                snap.dd.chosen = Some(dec.chosen);
                branch_items.push(snap);
                ep_branch_count += 1;
            }
            all_decisions_map.insert(dec.key.clone(), serde_json::to_value(&dec)?);
        }

        // Solo episode
        let (s_rep, _s_out, s_decs, _s_snaps, s_feats) = scorer.run_episode(
            &entry.uid,
            entry.seed,
            &entry.category,
            entry.subregime.as_deref(),
            &entry.scenario,
            "solo",
            "train",
            base_wcfg,
            true,
            false,
        )?;
        solo_reports.push(s_rep);
        for (k, feat) in s_feats {
            features_tensors.insert(k, TensorData::from_f32(vec![feat.len()], &feat)?);
        }
        for dec in s_decs {
            all_decisions_map.insert(dec.key.clone(), serde_json::to_value(&dec)?);
        }
    }

    // Pure-binary verification on failed multi decisions (ZERO rules_choice, ZERO plan_exec!)
    let mut binary_evaluated = 0usize;
    let mut binary_rollouts_executed = 0usize;
    let mut binary_rescued = 0usize;

    if binary_mode == "self_rollout" && !branch_items.is_empty() {
        let mut adapter = RolloutScoringAdapter::new(&mut scorer, max_steps);
        for snap in &branch_items {
            adapter.register_branch_snapshot(snap);
        }
        let batch_reqs: Vec<SelfRolloutBatchItem> = branch_items
            .iter()
            .map(|snap| SelfRolloutBatchItem {
                snap: snap.world_snap.clone(),
                dd: snap.dd.clone(),
                chosen: snap.dd.chosen.unwrap_or(0),
                key_prefix: Some(snap.key.clone()),
                seed: Some(0),
            })
            .collect();
        let results = evaluate_binary_self_rollout_batch(
            &batch_reqs,
            &mut adapter,
            0,
            CommMode::Rules,
            None,
            branch_batch_worlds > 1,
        )
        .map_err(|e| anyhow::anyhow!("evaluate_binary_self_rollout_batch failed: {e}"))?;

        for (snap, res) in branch_items.iter().zip(results) {
            assert_eq!(res.rules_choice_calls, 0);
            assert_eq!(res.plan_exec_weights_used, 0);
            assert_eq!(res.teacher_calls, 0);
            assert_eq!(res.optimizer_updates, 0);
            binary_evaluated += 1;
            binary_rollouts_executed += res.rollouts;
            if res.self_rollout_pass.contains(&1) {
                binary_rescued += 1;
            }
            if let Some(entry_val) = all_decisions_map.get_mut(&snap.key)
                && let Some(obj) = entry_val.as_object_mut()
            {
                let v = serde_json::to_value(&res)?;
                obj.insert("binary_outcome".into(), v.clone());
                obj.insert("binary_verifier".into(), v);
            }
        }
    } else if binary_mode == "mc_random" {
        for snap in &branch_items {
            let res = evaluate_binary_mc_candidates_default(
                &snap.world_snap,
                &snap.dd,
                snap.dd.chosen.unwrap_or(0),
                &snap.key,
                m_rollouts.max(1),
                max_steps,
            )
            .map_err(|e| anyhow::anyhow!("evaluate_binary_mc_candidates failed: {e}"))?;
            assert_eq!(res.rules_choice_calls, 0);
            assert_eq!(res.plan_exec_weights_used, 0);
            binary_evaluated += 1;
            binary_rollouts_executed += res.rollouts;
            if res.mc_passes.iter().any(|row| row.contains(&1)) {
                binary_rescued += 1;
            }
            if let Some(entry_val) = all_decisions_map.get_mut(&snap.key)
                && let Some(obj) = entry_val.as_object_mut()
            {
                let v = serde_json::to_value(&res)?;
                obj.insert("binary_outcome".into(), v.clone());
                obj.insert("binary_verifier".into(), v);
            }
        }
    }

    let parent_proj_sha = sha256_file(&parent_dir.join("projection.safetensors"))?;
    let parent_train = json!({
        "projection_sha256": parent_proj_sha,
        "parent_residual_sha256": parent_res_sha,
        "context_residual_sha256": parent_res_sha,
        "split": "train",
        "conditions": {
            "multi": multi_reports,
            "solo": solo_reports,
        },
        "teacher_calls": 0,
        "optimizer_updates": 0,
    });
    let parent_train_sha = write_json_frozen(&root.join("parent-train.json"), &parent_train)?;
    let all_dec_val = Value::Object(
        all_decisions_map
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    );
    let all_dec_sha = write_json_frozen(&root.join("all-decisions.json"), &all_dec_val)?;
    let ret_sha = write_json_frozen(&root.join("retention-anchors.json"), &json!([]))?;
    let feats_sha =
        SafeTensorsFile::save(&root.join("input-features.safetensors"), &features_tensors)?;

    let multi_decs_count = all_decisions_map
        .values()
        .filter(|v| v.get("condition").and_then(Value::as_str) == Some("multi"))
        .count();
    let solo_decs_count = all_decisions_map
        .values()
        .filter(|v| v.get("condition").and_then(Value::as_str) == Some("solo"))
        .count();

    let binding = json!({
        "total_decisions": all_decisions_map.len(),
        "multi_decisions": multi_decs_count,
        "solo_decisions": solo_decs_count,
        "pure_binary_env_verifier": true,
        "binary_verifier_mode": binary_mode,
        "binary_decisions_evaluated": binary_evaluated,
        "binary_rollouts_executed": binary_rollouts_executed,
        "binary_rescued_decisions": binary_rescued,
        "binary_max_branch_decs_per_ep": max_branch_decs,
        "binary_branch_batch_worlds": branch_batch_worlds,
        "rules_choice_calls": 0,
        "plan_exec_weights_used": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "parent_residual_sha256": parent_res_sha,
        "files": {
            "parent-train.json": parent_train_sha,
            "all-decisions.json": all_dec_sha,
            "retention-anchors.json": ret_sha,
            "input-features.safetensors": feats_sha,
        }
    });
    write_json_frozen(&root.join("CAPTURE_BINDING.json"), &binding)?;
    Ok(binding)
}

/// Candidate slot specification for `compile_round`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateSlotSpec {
    pub slot: usize,
    pub name: String,
    pub ridge_lambda: f64,
    #[serde(default)]
    pub rank: Option<usize>,
    #[serde(default)]
    pub additive_delta_rank: Option<usize>,
    #[serde(default)]
    pub max_frobenius_norm: Option<f64>,
    #[serde(default)]
    pub max_delta_frobenius_norm: Option<f64>,
    #[serde(default)]
    pub routes: Option<Vec<String>>,
    #[serde(default)]
    pub anchor_target: Option<String>,
    #[serde(default)]
    pub orth_dw_k: Option<usize>,
    #[serde(default)]
    pub reweight_passes: Option<usize>,
}

/// Stage 2 `compile`: invoke `rsi_compiler::compile_role_residual_head` across all candidate slots,
/// writing per-slot `context_residual.{safetensors,json}`, `policy_mode.json`, `candidate-{s}-edit.json`,
/// and `CANDIDATES_COMPILED.json`.
pub fn compile_round(
    root: &Path,
    slots: &[CandidateSlotSpec],
    associative_cfg: Option<DeltaRuleAssociativeConfig>,
) -> Result<Value> {
    if slots.is_empty() {
        bail!("compile_round requires at least one CandidateSlotSpec");
    }
    let plan = checked_plan(root)?;
    let proto = &plan["protocol"];
    let comp_cfg = proto.get("compiler").unwrap_or(&Value::Null);

    let parent_dir = root.join("parent");
    let (parent_proj, _parent_meta) = rsi_compiler::ProjectionHead::load_dir(&parent_dir)?;
    let parent_proj_sha = sha256_file(&parent_dir.join("projection.safetensors"))?;
    let parent_residual = if parent_dir.join("context_residual.safetensors").is_file() {
        load_compiled_residual(&parent_dir, None)?
    } else {
        None
    };
    let parent_res_sha = if parent_dir.join("context_residual.safetensors").is_file() {
        Some(sha256_file(
            &parent_dir.join("context_residual.safetensors"),
        )?)
    } else {
        None
    };

    let all_decs_raw: Value =
        serde_json::from_str(&fs::read_to_string(root.join("all-decisions.json"))?)?;
    let decisions: BTreeMap<String, Value> = all_decs_raw
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("all-decisions.json must be an object"))?
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let feats_st = SafeTensorsFile::load(&root.join("input-features.safetensors"))?;
    let mut feats: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (k, td) in &feats_st.tensors {
        feats.insert(k.clone(), td.as_f32()?);
    }

    let capture_binding_sha = sha256_file(&root.join("CAPTURE_BINDING.json"))?;
    let plan_sha = sha256_file(&root.join("plan.json"))?;

    let default_target_source = match comp_cfg.get("target_source").and_then(Value::as_str) {
        Some("binary_mc") => TargetSource::BinaryMc,
        Some("rules_legacy") => TargetSource::RulesLegacy,
        Some("counterfactual") => TargetSource::Counterfactual,
        _ => TargetSource::BinarySelfRollout,
    };

    let mut compiled_slots = Vec::with_capacity(slots.len());
    let mut candidates_out = Vec::with_capacity(slots.len());

    for spec in slots {
        let cand_dir = root.join(format!("candidate-{}", spec.slot));
        assert_not_production_bundle(&cand_dir, "candidate slot dir")?;
        fs::create_dir_all(&cand_dir)?;
        // Copy immutable parent projection into candidate slot dir for self-contained loading
        fs::copy(
            parent_dir.join("projection.safetensors"),
            cand_dir.join("projection.safetensors"),
        )?;
        fs::copy(
            parent_dir.join("projection.json"),
            cand_dir.join("projection.json"),
        )?;

        let routes = spec
            .routes
            .clone()
            .or_else(|| {
                comp_cfg
                    .get("routes")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect::<Vec<_>>()
                    })
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or_else(|| vec!["multi_root".to_string(), "helper".to_string()]);
        let anchor_target_str = spec
            .anchor_target
            .as_deref()
            .or_else(|| comp_cfg.get("anchor_target").and_then(Value::as_str));
        let anchor_target = match anchor_target_str {
            Some("v_chosen_minus_z0") => AnchorTarget::VChosenMinusZ0,
            _ => AnchorTarget::Zero,
        };
        let anchor_scope = match comp_cfg.get("anchor_scope").and_then(Value::as_str) {
            Some("all_non_target") | Some("all") => Some(AnchorScope::AllNonTarget),
            _ => Some(AnchorScope::OkOnly),
        };
        let target_type = match comp_cfg.get("target_type").and_then(Value::as_str) {
            Some("v_minus_vc") => TargetType::VMinusVc,
            _ => TargetType::VMinusZ0,
        };
        let ep_norm = match comp_cfg.get("ep_norm").and_then(Value::as_str) {
            Some("none") => EpNorm::None,
            Some("sqrt_inv") => EpNorm::SqrtInv,
            _ => EpNorm::SqrtInv,
        };
        let binary_target_mode = match comp_cfg.get("binary_target_mode").and_then(Value::as_str) {
            Some("self_rollout") => BinaryTargetMode::SelfRollout,
            Some("mc_random") => BinaryTargetMode::McRandom,
            Some("none") => BinaryTargetMode::None,
            _ => match default_target_source {
                TargetSource::BinarySelfRollout => BinaryTargetMode::SelfRollout,
                TargetSource::BinaryMc => BinaryTargetMode::McRandom,
                _ => BinaryTargetMode::None,
            },
        };
        let default_cfg = CompileConfig::default();

        let ccfg = CompileConfig {
            routes: routes.clone(),
            rank: spec.rank.or_else(|| {
                comp_cfg
                    .get("rank")
                    .and_then(Value::as_u64)
                    .map(|x| x as usize)
            }),
            additive_delta_rank: spec.additive_delta_rank.or_else(|| {
                comp_cfg
                    .get("additive_delta_rank")
                    .and_then(Value::as_u64)
                    .map(|x| x as usize)
            }),
            alpha: comp_cfg
                .get("alpha")
                .and_then(Value::as_f64)
                .unwrap_or(default_cfg.alpha),
            w_ok: comp_cfg
                .get("w_ok")
                .and_then(Value::as_f64)
                .unwrap_or(default_cfg.w_ok),
            w_fail: comp_cfg
                .get("w_fail")
                .and_then(Value::as_f64)
                .unwrap_or(default_cfg.w_fail),
            ridge_lambda: spec.ridge_lambda,
            max_frobenius_norm: spec
                .max_frobenius_norm
                .or_else(|| comp_cfg.get("max_frobenius_norm").and_then(Value::as_f64)),
            max_delta_frobenius_norm: spec.max_delta_frobenius_norm.or_else(|| {
                comp_cfg
                    .get("max_delta_frobenius_norm")
                    .and_then(Value::as_f64)
            }),
            target_source: default_target_source,
            target_type,
            anchor_target,
            anchor_scope,
            binary_target_mode,
            mc_dp_thresh: comp_cfg
                .get("mc_dp_thresh")
                .and_then(Value::as_f64)
                .unwrap_or(default_cfg.mc_dp_thresh),
            ep_norm,
            reweight_passes: spec
                .reweight_passes
                .or_else(|| {
                    comp_cfg
                        .get("reweight_passes")
                        .and_then(Value::as_u64)
                        .map(|x| x as usize)
                })
                .unwrap_or(3),
            orth_dw_k: spec
                .orth_dw_k
                .or_else(|| {
                    comp_cfg
                        .get("orth_dw_k")
                        .and_then(Value::as_u64)
                        .map(|x| x as usize)
                })
                .unwrap_or(1),
            out_dir: Some(cand_dir.clone()),
            parent_projection_sha256: Some(parent_proj_sha.clone()),
            parent_residual_sha256: parent_res_sha.clone(),
            associative_residual: associative_cfg.clone().unwrap_or_default(),
            ..default_cfg
        };

        let compiled = compile_role_residual_head(
            &parent_proj,
            &decisions,
            Some(&feats),
            &[],
            None,
            parent_residual.as_ref(),
            &ccfg,
        )?;

        let frob = compiled
            .receipt
            .get("totals")
            .and_then(|t| t.get("frobenius_norm"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let delta_frob = compiled
            .receipt
            .get("delta_frobenius_norm")
            .and_then(Value::as_f64)
            .unwrap_or(frob);
        let generation = compiled
            .receipt
            .get("generation")
            .and_then(Value::as_u64)
            .unwrap_or(1);

        write_json_frozen(
            &cand_dir.join("policy_mode.json"),
            &json!({
                "comm": "rules",
                "latent_k": 0,
                "slot": spec.slot,
                "name": spec.name,
                "mode": "role_residual",
                "context_residual": {
                    "file": "context_residual.safetensors",
                    "meta_file": "context_residual.json",
                    "sha256": compiled.residual_sha256,
                    "routes": routes,
                    "rank": compiled.head.rank,
                    "additive_delta_rank": spec.additive_delta_rank,
                    "generation": generation,
                    "parent_residual_sha256": parent_res_sha,
                }
            }),
        )?;

        let edit_receipt = json!({
            "slot": spec.slot,
            "name": spec.name,
            "mode": "role_residual",
            "generation": generation,
            "projection_sha256": parent_proj_sha,
            "parent_residual_sha256": parent_res_sha,
            "residual_sha256": compiled.residual_sha256,
            "frobenius_norm": frob,
            "delta_frobenius_norm": delta_frob,
            "solo_drift_max_f64": 0.0,
            "structural_solo_invariance": true,
            "residual_receipt": compiled.receipt,
            "capture_binding_sha256": capture_binding_sha,
            "teacher_calls": 0,
            "optimizer_updates": 0,
        });
        let edit_sha = write_json_frozen(
            &root.join(format!("candidate-{}-edit.json", spec.slot)),
            &edit_receipt,
        )?;

        let totals_val = compiled
            .receipt
            .get("totals")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let decision_count = totals_val
            .get("decision_count")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let pos_regret_count = totals_val
            .get("pos_regret_count")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let anchor_count = totals_val
            .get("anchor_count")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let fitted_samples = pos_regret_count + anchor_count;
        let per_route_stats = compiled
            .receipt
            .get("per_route_stats")
            .cloned()
            .unwrap_or_else(|| json!({}));

        compiled_slots.push(spec.slot);
        candidates_out.push(json!({
            "slot": spec.slot,
            "index": spec.slot,
            "name": spec.name,
            "status": "compiled",
            "mode": "role_residual",
            "generation": generation,
            "policy_mode": {"comm": "rules", "latent_k": 0},
            "projection_sha256": parent_proj_sha,
            "parent_residual_sha256": parent_res_sha,
            "residual_sha256": compiled.residual_sha256,
            "frobenius_norm": frob,
            "delta_frobenius_norm": delta_frob,
            "decision_count": decision_count,
            "pos_regret_count": pos_regret_count,
            "anchor_count": anchor_count,
            "fitted_samples": fitted_samples,
            "per_route_stats": per_route_stats,
            "solo_drift_max_f64": 0.0,
            "structural_solo_invariance": true,
            "edit_receipt_sha256": edit_sha,
            "teacher_calls": 0,
            "optimizer_updates": 0,
        }));
    }

    let shards: Vec<Value> = compiled_slots
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            json!({
                "host": ALLOWED_SPARK_HOSTS[i % ALLOWED_SPARK_HOSTS.len()],
                "slots": [s],
            })
        })
        .collect();

    let manifest = json!({
        "format": COMPILED_FORMAT,
        "mode": "role_residual",
        "plan_sha256": plan_sha,
        "capture_binding_sha256": capture_binding_sha,
        "compiled_slots": compiled_slots,
        "shards": shards,
        "candidates": candidates_out,
        "solo_drift_max_f64": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "created_epoch": now_epoch(),
    });
    write_json_frozen(&root.join("CANDIDATES_COMPILED.json"), &manifest)?;
    Ok(manifest)
}

/// Stage 2 `eval-candidate`: evaluate compiled slot `slot` on TRAIN (`multi` + `solo`).
pub fn eval_candidate_slot<B: ScoringBackend>(
    root: &Path,
    slot: usize,
    backend: B,
    associative_cfg: Option<DeltaRuleAssociativeConfig>,
) -> Result<Value> {
    let plan = checked_plan(root)?;
    let rust_parity_defer = plan
        .get("protocol")
        .and_then(|p| p.get("controller"))
        .and_then(|c| c.get("rust_parity_defer"))
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let cand_dir = root.join(format!("candidate-{slot}"));
    let cand_res = load_compiled_residual(&cand_dir, None)?
        .ok_or_else(|| anyhow::anyhow!("missing context_residual in {}", cand_dir.display()))?;
    let cand_res_sha = sha256_file(&cand_dir.join("context_residual.safetensors"))?;
    let cand_proj_sha = sha256_file(&cand_dir.join("projection.safetensors"))?;

    let entries = load_pool_entries(&root.join("pool"))?;
    let mut scorer = PolicyScorer::new(backend, Some(cand_res), associative_cfg)?;

    let mut multi_reports = Vec::with_capacity(entries.len());
    let mut solo_reports = Vec::with_capacity(entries.len());
    for entry in &entries {
        let base_wcfg = WorldConfig {
            policy: PolicyMode::External,
            comm: CommMode::Rules,
            memory: MemoryMode::Adapter,
            interventions: entry.interventions.clone(),
            seed: entry.seed,
            rust_parity_defer,
            ..WorldConfig::default()
        }
        .with_knobs(&entry.knobs);

        let (m_rep, _, _, _, _) = scorer.run_episode(
            &entry.uid,
            entry.seed,
            &entry.category,
            entry.subregime.as_deref(),
            &entry.scenario,
            "multi",
            "train",
            base_wcfg.clone(),
            false,
            false,
        )?;
        multi_reports.push(m_rep);

        let (s_rep, _, _, _, _) = scorer.run_episode(
            &entry.uid,
            entry.seed,
            &entry.category,
            entry.subregime.as_deref(),
            &entry.scenario,
            "solo",
            "train",
            base_wcfg,
            false,
            false,
        )?;
        solo_reports.push(s_rep);
    }

    let report = json!({
        "slot": slot,
        "projection_sha256": cand_proj_sha,
        "context_residual_sha256": cand_res_sha,
        "split": "train",
        "conditions": {
            "multi": multi_reports,
            "solo": solo_reports,
        },
        "teacher_calls": 0,
        "optimizer_updates": 0,
    });
    write_json_frozen(&root.join(format!("candidate-{slot}-train.json")), &report)?;
    Ok(report)
}

fn count_solo_step_changes(
    parent_rows: &[PolicyEpisodeReport],
    cand_rows: &[PolicyEpisodeReport],
) -> usize {
    let p_map: BTreeMap<&str, &PolicyEpisodeReport> =
        parent_rows.iter().map(|r| (r.uid.as_str(), r)).collect();
    let mut changed = 0usize;
    for c in cand_rows {
        if let Some(p) = p_map.get(c.uid.as_str()) {
            let max_len = p.choices.len().max(c.choices.len());
            for i in 0..max_len {
                if p.choices.get(i) != c.choices.get(i) {
                    changed += 1;
                }
            }
        }
    }
    changed
}

/// Stage 2 `select`: rank evaluated candidate slots with structural solo invariance (`solo_drift == 0.0`,
/// `solo.losses == 0`, `changed_steps == 0`), write `selection.json`, `SELECTED.json`,
/// `validation_protocol.json`, plus CPU `rules_reference` and `always_prefer_request_reference`.
pub fn select_round(root: &Path, override_slot: Option<usize>) -> Result<Value> {
    let plan = checked_plan(root)?;
    let proto = &plan["protocol"];
    let sel_cfg = proto.get("selection").unwrap_or(&Value::Null);
    let min_multi_net = sel_cfg
        .get("minimum_multi_net_gains")
        .and_then(Value::as_i64)
        .unwrap_or(0) as isize;
    let max_multi_losses = sel_cfg
        .get("maximum_multi_losses")
        .and_then(Value::as_u64)
        .unwrap_or(u64::MAX) as usize;
    let max_solo_losses = sel_cfg
        .get("maximum_solo_losses")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(root.join("CANDIDATES_COMPILED.json"))?)?;
    let parent_rep: Value =
        serde_json::from_str(&fs::read_to_string(root.join("parent-train.json"))?)?;
    let parent_multi: Vec<PolicyEpisodeReport> =
        serde_json::from_value(parent_rep["conditions"]["multi"].clone())?;
    let parent_solo: Vec<PolicyEpisodeReport> =
        serde_json::from_value(parent_rep["conditions"]["solo"].clone())?;
    let p_multi_map: BTreeMap<String, bool> = parent_multi
        .iter()
        .map(|r| (r.uid.clone(), r.success))
        .collect();
    let p_solo_map: BTreeMap<String, bool> = parent_solo
        .iter()
        .map(|r| (r.uid.clone(), r.success))
        .collect();

    let mut considered = Vec::new();
    let mut best_eligible: Option<((isize, isize, i64, isize), Value)> = None;

    for cand in manifest
        .get("candidates")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("CANDIDATES_COMPILED.json missing candidates"))?
    {
        let slot = cand.get("slot").and_then(Value::as_u64).unwrap_or(0) as usize;
        let rep_path = root.join(format!("candidate-{slot}-train.json"));
        let rep: Value = serde_json::from_str(&fs::read_to_string(&rep_path)?)?;
        let c_multi: Vec<PolicyEpisodeReport> =
            serde_json::from_value(rep["conditions"]["multi"].clone())?;
        let c_solo: Vec<PolicyEpisodeReport> =
            serde_json::from_value(rep["conditions"]["solo"].clone())?;

        let c_multi_map: BTreeMap<String, bool> =
            c_multi.iter().map(|r| (r.uid.clone(), r.success)).collect();
        let c_solo_map: BTreeMap<String, bool> =
            c_solo.iter().map(|r| (r.uid.clone(), r.success)).collect();

        let multi_cmp = compare_success_maps(&p_multi_map, &c_multi_map)?;
        let solo_cmp = compare_success_maps(&p_solo_map, &c_solo_map)?;
        let solo_step_changes = count_solo_step_changes(&parent_solo, &c_solo);
        let solo_drift = cand
            .get("solo_drift_max_f64")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let frob = cand
            .get("frobenius_norm")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);

        let multi_ok = multi_cmp.net_gains >= min_multi_net && multi_cmp.losses <= max_multi_losses;
        let solo_ok =
            solo_cmp.losses <= max_solo_losses && solo_cmp.gains == 0 && solo_step_changes == 0;
        let cv_ok = solo_drift == 0.0;
        let eligible = multi_ok && solo_ok && cv_ok;

        let mut row = cand.clone();
        if let Some(obj) = row.as_object_mut() {
            obj.insert("multi".into(), serde_json::to_value(&multi_cmp)?);
            obj.insert("solo".into(), serde_json::to_value(&solo_cmp)?);
            obj.insert("solo_all_choice_changes".into(), json!(solo_step_changes));
            obj.insert(
                "checks".into(),
                json!({"multi": multi_ok, "solo": solo_ok, "cv": cv_ok}),
            );
            obj.insert("eligible".into(), json!(eligible));
            obj.insert("status".into(), json!("measured"));
        }

        let rank_key = (
            multi_cmp.net_gains,
            -(multi_cmp.losses as isize),
            -(frob * 1e6).round() as i64,
            -(slot as isize),
        );
        if eligible {
            match &best_eligible {
                None => best_eligible = Some((rank_key, row.clone())),
                Some((prev_k, _)) if rank_key > *prev_k => {
                    best_eligible = Some((rank_key, row.clone()));
                }
                _ => {}
            }
        }
        considered.push(row);
    }

    let mut selected = best_eligible.map(|(_, v)| v);
    let mut override_info = Value::Null;
    if selected.is_none()
        && let Some(oslot) = override_slot
    {
        let found = considered
            .iter()
            .find(|r| r.get("slot").and_then(Value::as_u64) == Some(oslot as u64))
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!("override_slot {oslot} not found in measured candidates")
            })?;
        override_info = json!({
            "slot": oslot,
            "name": found.get("name"),
            "eligible": found.get("eligible"),
        });
        selected = Some(found);
    }

    // Compute CPU rules & always_prefer_request reference baselines on TRAIN pool
    let entries = load_pool_entries(&root.join("pool"))?;
    let rust_parity_defer = proto
        .get("controller")
        .and_then(|c| c.get("rust_parity_defer"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let rules_ref = evaluate_rules_reference_pool(&entries, rust_parity_defer, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let apr_ref = evaluate_constant_action_reference_pool(
        &entries,
        "always_prefer_request",
        rust_parity_defer,
        256,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    let mut val_proto_val = Value::Null;
    let mut val_proto_sha = Value::Null;
    if let Some(ref sel) = selected {
        let vp = json!({
            "format": "rwkv-clm-val-protocol/1",
            "parent_sha256": proto["parent"]["projection_sha256"],
            "child_sha256": sel["projection_sha256"],
            "parent_residual_sha256": plan.get("parent_residual_sha256"),
            "child_residual_sha256": sel["residual_sha256"],
            "selected_slot": sel["slot"],
            "rust_parity_defer": rust_parity_defer,
            "execution": {
                "model_worker_seconds_total": DEFAULT_VAL_BUDGET_SECONDS,
            },
            "teacher_calls": 0,
            "optimizer_updates": 0,
        });
        let sha = write_json_frozen(&root.join("validation_protocol.json"), &vp)?;
        val_proto_val = vp;
        val_proto_sha = Value::String(sha);
    }

    let status = if !override_info.is_null() {
        "selected_override"
    } else if selected.is_some() {
        "selected"
    } else {
        "no_eligible_candidate"
    };

    let result = json!({
        "format": SELECTION_FORMAT,
        "parent_sha256": proto["parent"]["projection_sha256"],
        "parent_residual_sha256": plan.get("parent_residual_sha256"),
        "candidates_sha256": sha256_file(&root.join("CANDIDATES_COMPILED.json"))?,
        "considered": considered,
        "selected": selected,
        "override": override_info,
        "status": status,
        "validation_protocol": val_proto_val,
        "validation_protocol_sha256": val_proto_sha,
        "rules_reference": rules_ref,
        "always_prefer_request_reference": apr_ref,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "production_promotion": false,
    });
    write_json_frozen(&root.join("selection.json"), &result)?;
    write_json_frozen(&root.join("SELECTED.json"), &result)?;
    Ok(result)
}

/// Stage 2 `closeout-exceeded`: enforce worker-seconds budget accounting on exceeded runs,
/// emitting `CANDIDATES_FLEET_CUSTODY.json`, `selection.json`, and `SELECTED.json` with
/// `status = "budget_exceeded"`, `selected = null`, and **`alpha_spent = 0.0`** (`UnobservedClosed`).
pub fn closeout_exceeded_round(root: &Path, max_total_seconds: Option<f64>) -> Result<Value> {
    let plan = checked_plan(root)?;
    let proto = &plan["protocol"];
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(root.join("CANDIDATES_COMPILED.json"))?)?;
    let mut phases = vec!["embed".to_string(), "capture".to_string()];
    if let Some(slots) = manifest.get("compiled_slots").and_then(Value::as_array) {
        for s in slots {
            if let Some(slot_num) = s.as_u64() {
                phases.push(format!("candidate-{slot_num}"));
            }
        }
    }
    let budget = max_total_seconds
        .or_else(|| {
            proto
                .get("execution")
                .and_then(|e| e.get("gpu_seconds_total"))
                .and_then(Value::as_f64)
        })
        .unwrap_or(DEFAULT_DEV_BUDGET_SECONDS);

    let custody = verify_fleet_custody(root, &phases, budget, true)?;
    let plan_sha = sha256_file(&root.join("plan.json"))?;
    let merged = json!({
        "format": FLEET_CUSTODY_FORMAT,
        "plan_sha256": plan_sha,
        "budget_exceeded": true,
        "model_worker_seconds_total": custody.model_worker_seconds_total,
        "budget_seconds_total": budget,
        "custody": custody,
        "phases": phases,
    });
    write_json_frozen(&root.join("CANDIDATES_FLEET_CUSTODY.json"), &merged)?;

    let result = json!({
        "format": SELECTION_FORMAT,
        "parent_sha256": proto["parent"]["projection_sha256"],
        "candidates_sha256": sha256_file(&root.join("CANDIDATES_COMPILED.json"))?,
        "selected": Value::Null,
        "status": "budget_exceeded",
        "event_disposition": "UnobservedClosed",
        "alpha_spent": 0.0,
        "budget_exceeded": true,
        "model_worker_seconds_total": custody.model_worker_seconds_total,
        "budget_seconds_total": budget,
        "validation_protocol": Value::Null,
        "validation_protocol_sha256": Value::Null,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "production_promotion": false,
    });
    write_json_frozen(&root.join("selection.json"), &result)?;
    write_json_frozen(&root.join("SELECTED.json"), &result)?;
    Ok(result)
}

/// Configuration for executing an aggregate-only paired VAL evaluation (`rsi-run val`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValRunConfig {
    pub val_root: PathBuf,
    pub parent_dir: PathBuf,
    pub child_dir: PathBuf,
    pub cohort_seeds: Vec<u64>,
    pub episodes_per_cohort: usize,
    #[serde(skip)]
    pub sample: Option<SampleConfig>,
    #[serde(default)]
    pub excluded_normalized_parents: Vec<String>,
    #[serde(default = "default_alpha")]
    pub alpha_threshold: f64,
    #[serde(default)]
    pub rust_parity_defer: bool,
    #[serde(default = "default_val_budget")]
    pub val_worker_seconds_budget: f64,
}

fn default_alpha() -> f64 {
    0.005
}

/// Execute a complete aggregate-only paired VAL evaluation with alternating AB/BA cohort ordering,
/// writing per-cohort `binding.json` and aggregate-only `outcome.json` (**ZERO VAL trajectory reads**!).
pub fn run_val_evaluation<B, F>(cfg: &ValRunConfig, make_backend: F) -> Result<ValMergedOutcome>
where
    B: ScoringBackend,
    F: FnMut(&Path) -> Result<B>,
{
    run_val_evaluation_with_preembed(cfg, None::<fn(&[String]) -> Result<()>>, make_backend)
}

/// Same as [`run_val_evaluation`], with an optional `pre_embed` hook invoked once on the union of
/// all cohort pool candidate texts (for two-phase GPU pre-embedding before loading RWKV-7), and
/// reusing the loaded backend(s) across all cohorts & arms instead of reloading weights per arm.
pub fn run_val_evaluation_with_preembed<B, P, F>(
    cfg: &ValRunConfig,
    mut pre_embed: Option<P>,
    mut make_backend: F,
) -> Result<ValMergedOutcome>
where
    B: ScoringBackend,
    P: FnMut(&[String]) -> Result<()>,
    F: FnMut(&Path) -> Result<B>,
{
    assert_not_production_bundle(&cfg.val_root, "val_root")?;
    if cfg.cohort_seeds.is_empty() {
        bail!("ValRunConfig requires at least one cohort seed");
    }
    if cfg.val_worker_seconds_budget > DEFAULT_VAL_BUDGET_SECONDS + 1e-9 {
        bail!(
            "val_worker_seconds_budget ({:.1}s) exceeds hard ceiling ({:.1}s)",
            cfg.val_worker_seconds_budget,
            DEFAULT_VAL_BUDGET_SECONDS
        );
    }

    fs::create_dir_all(&cfg.val_root)?;
    let parent_proj_sha = sha256_file(&cfg.parent_dir.join("projection.safetensors"))?;
    let child_proj_sha = sha256_file(&cfg.child_dir.join("projection.safetensors"))?;
    let parent_res = if cfg
        .parent_dir
        .join("context_residual.safetensors")
        .is_file()
    {
        load_compiled_residual(&cfg.parent_dir, None)?
    } else {
        None
    };
    let parent_res_sha = if cfg
        .parent_dir
        .join("context_residual.safetensors")
        .is_file()
    {
        Some(sha256_file(
            &cfg.parent_dir.join("context_residual.safetensors"),
        )?)
    } else {
        None
    };
    let child_res = if cfg.child_dir.join("context_residual.safetensors").is_file() {
        load_compiled_residual(&cfg.child_dir, None)?
    } else {
        None
    };
    let child_res_sha = if cfg.child_dir.join("context_residual.safetensors").is_file() {
        Some(sha256_file(
            &cfg.child_dir.join("context_residual.safetensors"),
        )?)
    } else {
        None
    };

    let mut forbidden: HashSet<String> = cfg.excluded_normalized_parents.iter().cloned().collect();
    let mut cohort_meta = Vec::with_capacity(cfg.cohort_seeds.len());
    let mut cohort_pools: Vec<Vec<PoolEntry>> = Vec::with_capacity(cfg.cohort_seeds.len());

    for (idx, &seed) in cfg.cohort_seeds.iter().enumerate() {
        let raw_pool = build_pool(&PoolConfig {
            seed,
            train: 0,
            val: cfg
                .episodes_per_cohort
                .saturating_mul(2)
                .max(cfg.episodes_per_cohort + 8),
            test: 0,
            runtime_random_test: 0,
            sample: cfg.sample.clone(),
            single_agent_test: false,
        })
        .map_err(|e| anyhow::anyhow!("VAL build_pool cohort-{idx} failed: {e}"))?;

        let filtered = filter_zero_overlap(&raw_pool.entries, &forbidden, true);
        if filtered.kept_indices.len() < cfg.episodes_per_cohort {
            bail!(
                "VAL cohort-{idx} zero-overlap yielded only {} episodes, needed {}",
                filtered.kept_indices.len(),
                cfg.episodes_per_cohort
            );
        }
        let entries: Vec<PoolEntry> = filtered
            .kept_indices
            .into_iter()
            .take(cfg.episodes_per_cohort)
            .map(|i| raw_pool.entries[i].clone())
            .collect();
        for e in &entries {
            forbidden.insert(normalized_parent(&e.scenario));
        }
        let pdir = cfg.val_root.join(format!("pool-{idx}"));
        fs::create_dir_all(&pdir)?;
        let mut jsonl = String::new();
        for e in &entries {
            jsonl.push_str(&serde_json::to_string(e)?);
            jsonl.push('\n');
        }
        fs::write(pdir.join("entries.jsonl"), jsonl)?;
        let psha = sha256_file(&pdir.join("entries.jsonl"))?;
        cohort_meta.push(json!({
            "index": idx,
            "seed": seed,
            "pool": format!("pool-{idx}"),
            "pool_sha256": psha,
            "episodes": entries.len(),
        }));
        cohort_pools.push(entries);
    }

    let plan = json!({
        "format": "rwkv-clm-fleet-val-plan/1",
        "parent_sha256": parent_proj_sha,
        "child_sha256": child_proj_sha,
        "parent_residual_sha256": parent_res_sha,
        "child_residual_sha256": child_res_sha,
        "alpha_threshold": cfg.alpha_threshold,
        "rust_parity_defer": cfg.rust_parity_defer,
        "cohorts": cohort_meta,
        "teacher_calls": 0,
        "optimizer_updates": 0,
    });
    let plan_sha = write_json_frozen(&cfg.val_root.join("plan.json"), &plan)?;

    // Optional Phase 1: pre-embed all unique candidate texts across all VAL cohorts in one
    // batched pass before loading the rollout model(s).
    if let Some(ref mut embed_fn) = pre_embed {
        let mut all_entries = Vec::new();
        for pool in &cohort_pools {
            all_entries.extend(pool.iter().cloned());
        }
        let all_texts = pool_texts(&all_entries, crate::backend::DEFAULT_CANDIDATE_TEMPLATE)
            .map_err(|e| anyhow::anyhow!("VAL pool_texts failed: {e}"))?;
        embed_fn(&all_texts)?;
    }

    // Load rollout backend ONCE (or twice if parent & child have distinct projections) and reuse
    // cleanly across all cohorts and arms (`clear_episode_state` + residual swap).
    let shared_projection = parent_proj_sha == child_proj_sha;
    let mut parent_scorer = PolicyScorer::new(make_backend(&cfg.parent_dir)?, None, None)?;
    let mut child_scorer = if shared_projection {
        None
    } else {
        Some(PolicyScorer::new(
            make_backend(&cfg.child_dir)?,
            None,
            None,
        )?)
    };

    let mut merge_rows = Vec::with_capacity(cohort_pools.len());
    for (idx, entries) in cohort_pools.iter().enumerate() {
        let cdir = cfg.val_root.join(format!("cohort-{idx}"));
        fs::create_dir_all(&cdir)?;
        let order = if idx.is_multiple_of(2) {
            ["parent", "child"]
        } else {
            ["child", "parent"]
        };

        let mut report_shas = serde_json::Map::new();
        let mut arm_multi: BTreeMap<&str, BTreeMap<String, bool>> = BTreeMap::new();
        let mut arm_solo: BTreeMap<&str, BTreeMap<String, bool>> = BTreeMap::new();

        for arm in order {
            let res = if arm == "parent" {
                parent_res.clone()
            } else {
                child_res.clone()
            };
            let scorer = if arm == "parent" || shared_projection {
                &mut parent_scorer
            } else {
                child_scorer.as_mut().expect("child_scorer initialized")
            };
            scorer.residual = res;
            scorer.clear_episode_state();
            let mut m_map = BTreeMap::new();
            let mut s_map = BTreeMap::new();
            let mut m_rows = Vec::with_capacity(entries.len());
            let mut s_rows = Vec::with_capacity(entries.len());

            for entry in entries {
                let wcfg = WorldConfig {
                    policy: PolicyMode::External,
                    comm: CommMode::Rules,
                    memory: MemoryMode::Adapter,
                    interventions: entry.interventions.clone(),
                    seed: entry.seed,
                    rust_parity_defer: cfg.rust_parity_defer,
                    ..WorldConfig::default()
                }
                .with_knobs(&entry.knobs);

                // Strictly aggregate-only: capture_decisions = false, capture_snapshots = false!
                let (m_rep, _, _, _, _) = scorer.run_episode(
                    &entry.uid,
                    entry.seed,
                    &entry.category,
                    entry.subregime.as_deref(),
                    &entry.scenario,
                    "multi",
                    "val",
                    wcfg.clone(),
                    false,
                    false,
                )?;
                m_map.insert(entry.uid.clone(), m_rep.success);
                m_rows.push(json!({"uid": m_rep.uid, "success": m_rep.success}));

                let (s_rep, _, _, _, _) = scorer.run_episode(
                    &entry.uid,
                    entry.seed,
                    &entry.category,
                    entry.subregime.as_deref(),
                    &entry.scenario,
                    "solo",
                    "val",
                    wcfg,
                    false,
                    false,
                )?;
                s_map.insert(entry.uid.clone(), s_rep.success);
                s_rows.push(json!({"uid": s_rep.uid, "success": s_rep.success}));
            }

            let arm_sha = write_json_frozen(
                &cdir.join(format!("{arm}.json")),
                &json!({
                    "projection_sha256": if arm == "parent" { &parent_proj_sha } else { &child_proj_sha },
                    "context_residual_sha256": if arm == "parent" { &parent_res_sha } else { &child_res_sha },
                    "split": "val",
                    "conditions": {
                        "multi": m_rows,
                        "solo": s_rows,
                    },
                    "teacher_calls": 0,
                    "optimizer_updates": 0,
                }),
            )?;
            report_shas.insert(arm.to_string(), Value::String(arm_sha));
            arm_multi.insert(arm, m_map);
            arm_solo.insert(arm, s_map);
        }

        write_json_frozen(
            &cdir.join("binding.json"),
            &json!({
                "cohort": cohort_meta[idx],
                "order": order,
                "plan_sha256": plan_sha,
                "reports": report_shas,
                "rust_parity_defer": cfg.rust_parity_defer,
                "context_residual": {
                    "parent": parent_res_sha,
                    "child": child_res_sha,
                },
                "val_trajectories_read": 0,
                "teacher_calls": 0,
                "optimizer_updates": 0,
            }),
        )?;

        merge_rows.push(CohortMergeRow {
            index: idx,
            seed: cfg.cohort_seeds[idx],
            multi: compare_success_maps(&arm_multi["parent"], &arm_multi["child"])?,
            solo: compare_success_maps(&arm_solo["parent"], &arm_solo["child"])?,
        });
    }

    let outcome = merge_val_cohort_rows(
        merge_rows,
        cfg.alpha_threshold,
        &[],
        0.0,
        plan_sha,
        parent_proj_sha,
        child_proj_sha,
        parent_res_sha,
        child_res_sha,
    )?;
    write_json_frozen(
        &cfg.val_root.join("outcome.json"),
        &serde_json::to_value(&outcome)?,
    )?;
    Ok(outcome)
}

/// Derive and verify an immutable `CandidateBundle` from a selected candidate slot without ever
/// mutating `runs/coord/r2/best/bundle`.
pub fn derive_and_verify_candidate_bundle(
    source_bundle: &Path,
    dest_bundle: &Path,
    residual_weights: &Path,
    residual_meta: &Path,
    training_metadata: &Value,
    repo_root: Option<&Path>,
) -> Result<Value> {
    assert_not_production_bundle(dest_bundle, "dest_bundle")?;
    let residual_bytes = fs::read(residual_weights)
        .with_context(|| format!("read residual weights {}", residual_weights.display()))?;
    let meta_val: Value = serde_json::from_str(
        &fs::read_to_string(residual_meta)
            .with_context(|| format!("read residual meta {}", residual_meta.display()))?,
    )?;
    let cfg_obj = meta_val.get("config").unwrap_or(&meta_val);
    let dim = cfg_obj.get("dim").and_then(Value::as_u64).unwrap_or(512) as usize;
    let rank = cfg_obj.get("rank").and_then(Value::as_u64).unwrap_or(8) as usize;
    let seed = cfg_obj.get("seed").and_then(Value::as_u64).unwrap_or(0);
    let routes: Vec<String> = cfg_obj
        .get("routes")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_else(|| vec!["multi_root".to_string(), "helper".to_string()]);
    let res_cfg = rsi_governance::bundle::ResidualRevisionConfig {
        format: rsi_governance::bundle::CONTEXT_RESIDUAL_FORMAT.to_string(),
        dim,
        rank,
        routes,
        seed: seed as i64,
    };
    let derived = CandidateBundle::derive_candidate(
        source_bundle,
        dest_bundle,
        &residual_bytes,
        &res_cfg,
        training_metadata,
        repo_root,
    )?;
    let verified = CandidateBundle::verify_candidate(source_bundle, dest_bundle, repo_root)?;
    Ok(json!({
        "derived": derived,
        "verified": verified,
        "source_untouched": true,
    }))
}
