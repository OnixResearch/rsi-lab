//! Pure-Rust zero-teacher weight-compiler round orchestrator (`optimizer_updates = 0`,
//! `teacher_calls = 0`, Round 8+ Option A Compounding RSI Gate, AGENTS.md).
//!
//! Orchestrates a complete weight-space programming iteration:
//! 1. Zero-overlap TRAIN/VAL pool audit against prior exposed parent scenarios (`world::filter_pool_zero_overlap`).
//! 2. Multi-candidate trust-region parameter sweep via `rayon` parallel iterators (`compiler::compile_head_checkpoint`).
//! 3. Deterministic TRAIN selection: maximizes `target_flips` subject to `solo_losses == 0` (tie-break by smallest `delta_l2`).
//! 4. Pre-VAL freeze: persists `selected_child_sha256` strictly before VAL cohort evaluation.
//! 5. VAL evaluation: evaluates paired cohorts via Round 8+ Option A Compounding RSI Gate (`gate::evaluate_option_a_gate`).
//! 6. Custody audit & receipt: computes custody tree digest (`custody::tree_digest`) and canonical SHA-256 round receipt.
//! 7. Safety enforcement: prevents modification of any production runtime bundle path (`runs/coord/r2/best/bundle`).

use crate::compiler::{self, CompileHeadRequest, CompileHeadResult, MarginPair};
use crate::custody::{self, TreeDigest};
use crate::gate::{self, OptionAGateInput, OptionAGateVerdict};
use crate::world::{self, PoolFilterRequest};
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Production runtime bundle path forbidden from modification during compiler rounds.
pub const FORBIDDEN_PRODUCTION_BUNDLE: &str = "runs/coord/r2/best/bundle";

/// Configuration specification for an individual candidate in the sweep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateSweepSpec {
    pub slot: usize,
    pub cap_abs: f64,
    #[serde(default)]
    pub checkpoint_dir: Option<PathBuf>,
}

impl CandidateSweepSpec {
    pub fn from_cap_sweep(caps: &[f64]) -> Vec<Self> {
        caps.iter()
            .enumerate()
            .map(|(slot, &cap_abs)| Self {
                slot,
                cap_abs,
                checkpoint_dir: None,
            })
            .collect()
    }
}

/// Execution outcome of an individual compiled candidate checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateOutcome {
    pub slot: usize,
    pub cap_abs: f64,
    pub checkpoint_dir: PathBuf,
    pub target_flips: usize,
    pub total_targets: usize,
    pub solo_preserved: usize,
    pub solo_losses: usize,
    pub total_solos: usize,
    pub delta_l2: f64,
    pub optimizer_updates: usize,
    pub teacher_calls: usize,
    pub child_sha256: Option<String>,
    pub trust_region_active: bool,
    pub eligible: bool,
}

/// Input configuration for a full zero-teacher compiler round.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoundConfig {
    #[serde(default)]
    pub round: usize,
    pub parent_dir: PathBuf,
    pub work_dir: PathBuf,
    #[serde(default)]
    pub train_scenarios: Vec<serde_json::Value>,
    #[serde(default)]
    pub val_scenarios: Vec<serde_json::Value>,
    #[serde(default)]
    pub prior_exposed_parents: Vec<String>,
    #[serde(default)]
    pub targets: Vec<MarginPair>,
    #[serde(default)]
    pub solos: Vec<MarginPair>,
    #[serde(default)]
    pub cap_sweep: Vec<f64>,
    #[serde(default)]
    pub candidate_specs: Vec<CandidateSweepSpec>,
    #[serde(default)]
    pub energy_ratio: Option<f64>,
    #[serde(default)]
    pub max_svd_rank: Option<usize>,
    #[serde(default)]
    pub tier1_exact_count: Option<usize>,
    #[serde(default)]
    pub val_gate_input: Option<OptionAGateInput>,
}

/// Final summary report of a completed compiler round.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoundReport {
    pub round: usize,
    pub parent_dir: PathBuf,
    pub work_dir: PathBuf,
    pub train_pool_size: usize,
    pub val_pool_size: usize,
    pub train_val_overlap: usize,
    pub prior_exposed_count: usize,
    pub candidate_outcomes: Vec<CandidateOutcome>,
    pub selected_slot: Option<usize>,
    pub selected_child_sha256: Option<String>,
    pub pre_val_freeze_sha256: Option<String>,
    pub child_tree_digest: Option<TreeDigest>,
    pub gate_verdict: Option<OptionAGateVerdict>,
    pub round_receipt_sha256: String,
    pub teacher_calls: usize,
    pub optimizer_updates: usize,
}

fn assert_safe_path(path: &Path, role: &str) -> Result<()> {
    let p_str = path.to_string_lossy();
    if p_str.contains(FORBIDDEN_PRODUCTION_BUNDLE) {
        bail!(
            "safety check failed: {} path '{}' targets production runtime bundle '{}'",
            role,
            p_str,
            FORBIDDEN_PRODUCTION_BUNDLE
        );
    }
    Ok(())
}

fn check_safety(cfg: &RoundConfig) -> Result<()> {
    assert_safe_path(&cfg.work_dir, "work_dir")?;
    assert_safe_path(&cfg.parent_dir, "parent_dir")?;
    for spec in &cfg.candidate_specs {
        if let Some(ref p) = spec.checkpoint_dir {
            assert_safe_path(p, "candidate checkpoint_dir")?;
        }
    }
    Ok(())
}

/// Execute a complete zero-teacher weight-space compiler round.
pub fn run_compiler_round(cfg: &RoundConfig) -> Result<RoundReport> {
    // 0. Safety boundary verification: never modify any production bundle path
    check_safety(cfg)?;

    fs::create_dir_all(&cfg.work_dir)
        .with_context(|| format!("create work_dir {}", cfg.work_dir.display()))?;

    // 1. Zero-overlap pool audit: filter TRAIN & VAL against prior exposed parents
    let train_pool_res = world::filter_pool_zero_overlap(&PoolFilterRequest {
        scenarios: cfg.train_scenarios.clone(),
        forbidden_normalized_parents: cfg.prior_exposed_parents.clone(),
    })
    .context("filter train pool zero-overlap")?;

    let val_pool_res = world::filter_pool_zero_overlap(&PoolFilterRequest {
        scenarios: cfg.val_scenarios.clone(),
        forbidden_normalized_parents: cfg.prior_exposed_parents.clone(),
    })
    .context("filter val pool zero-overlap")?;

    // Check overlap between TRAIN and VAL pools
    let train_np_set: HashSet<&str> = train_pool_res
        .normalized_parents
        .iter()
        .map(|s| s.as_str())
        .collect();
    let val_np_set: HashSet<&str> = val_pool_res
        .normalized_parents
        .iter()
        .map(|s| s.as_str())
        .collect();

    let train_val_overlap = train_np_set.intersection(&val_np_set).count();
    if train_val_overlap > 0 {
        bail!(
            "zero-overlap audit failed: TRAIN and VAL pools share {} normalized_parent identities (train_val_overlap must be 0)",
            train_val_overlap
        );
    }

    // 2. Candidate sweep: parallel compilation over candidate specs
    let specs = if !cfg.candidate_specs.is_empty() {
        cfg.candidate_specs.clone()
    } else if !cfg.cap_sweep.is_empty() {
        CandidateSweepSpec::from_cap_sweep(&cfg.cap_sweep)
    } else {
        bail!("round configuration must specify cap_sweep or candidate_specs");
    };

    let mut outcomes: Vec<CandidateOutcome> = specs
        .par_iter()
        .map(|spec| -> Result<CandidateOutcome> {
            let cand_dir = match &spec.checkpoint_dir {
                Some(p) => p.clone(),
                None => cfg.work_dir.join(format!("candidate-{}", spec.slot)),
            };
            assert_safe_path(&cand_dir, "candidate checkpoint_dir")?;
            fs::create_dir_all(&cand_dir)?;

            let compile_req = CompileHeadRequest {
                targets: cfg.targets.clone(),
                solos: cfg.solos.clone(),
                cap_abs: spec.cap_abs,
                energy_ratio: cfg.energy_ratio.unwrap_or(0.99),
                max_svd_rank: cfg.max_svd_rank,
                tier1_exact_count: cfg.tier1_exact_count,
            };

            let res: CompileHeadResult = compiler::compile_head_checkpoint(
                &cfg.parent_dir,
                Some(&cand_dir),
                &compile_req,
            )
            .with_context(|| {
                format!(
                    "compile candidate slot {} (cap_abs={})",
                    spec.slot, spec.cap_abs
                )
            })?;

            if res.optimizer_updates != 0 || res.teacher_calls != 0 {
                bail!(
                    "zero-teacher mandate violated in slot {}: optimizer_updates={}, teacher_calls={}",
                    spec.slot,
                    res.optimizer_updates,
                    res.teacher_calls
                );
            }

            let eligible = res.solo_losses == 0;
            Ok(CandidateOutcome {
                slot: spec.slot,
                cap_abs: spec.cap_abs,
                checkpoint_dir: cand_dir,
                target_flips: res.target_flips,
                total_targets: res.total_targets,
                solo_preserved: res.solo_preserved,
                solo_losses: res.solo_losses,
                total_solos: res.total_solos,
                delta_l2: res.delta_l2,
                optimizer_updates: res.optimizer_updates,
                teacher_calls: res.teacher_calls,
                child_sha256: res.child_sha256,
                trust_region_active: res.trust_region_active,
                eligible,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    outcomes.sort_by_key(|c| c.slot);

    // 3. TRAIN selection: maximize target_flips subject to solo_losses == 0 (tie-break by smallest delta_l2)
    let eligible: Vec<&CandidateOutcome> = outcomes.iter().filter(|c| c.solo_losses == 0).collect();
    if eligible.is_empty() {
        bail!("no candidate met solo retention requirement (solo_losses == 0)");
    }

    let selected = eligible
        .iter()
        .copied()
        .max_by(|a, b| {
            // 1. Primary: maximize target_flips
            match a.target_flips.cmp(&b.target_flips) {
                std::cmp::Ordering::Equal => {}
                ord => return ord,
            }
            // 2. Secondary: minimize delta_l2 (smaller delta_l2 is better)
            match b.delta_l2.total_cmp(&a.delta_l2) {
                std::cmp::Ordering::Equal => {}
                ord => return ord,
            }
            // 3. Deterministic tie-break: smaller slot
            b.slot.cmp(&a.slot)
        })
        .unwrap()
        .clone();

    let selected_child_sha256 = selected.child_sha256.clone().ok_or_else(|| {
        anyhow::anyhow!(
            "selected candidate slot {} has no child_sha256",
            selected.slot
        )
    })?;
    let pre_val_freeze_sha256 = selected_child_sha256.clone();

    // Freeze selected child strictly before VAL evaluation
    let freeze_file = cfg.work_dir.join("pre_val_freeze.json");
    let freeze_payload = serde_json::json!({
        "round": cfg.round,
        "selected_slot": selected.slot,
        "selected_child_sha256": pre_val_freeze_sha256,
        "cap_abs": selected.cap_abs,
        "target_flips": selected.target_flips,
        "solo_losses": selected.solo_losses,
        "delta_l2": selected.delta_l2,
        "frozen_before_val": true,
    });
    fs::write(&freeze_file, serde_json::to_string_pretty(&freeze_payload)?)?;

    // 4. VAL Option A Gate: evaluate paired VAL cohorts if provided
    let gate_verdict = if let Some(gate_in) = &cfg.val_gate_input {
        let mut input = gate_in.clone();
        if input.child_id.is_none() {
            input.child_id = Some(pre_val_freeze_sha256.clone());
        }
        if input.round == 0 {
            input.round = cfg.round;
        }
        Some(gate::evaluate_option_a_gate(&input)?)
    } else {
        None
    };

    // 5. Custody digest of selected child directory if present
    let child_tree_digest = if selected.checkpoint_dir.exists() {
        Some(custody::tree_digest(&selected.checkpoint_dir)?)
    } else {
        None
    };

    // 6. Deterministic canonical round receipt SHA-256
    let receipt_payload = serde_json::json!({
        "round": cfg.round,
        "parent_dir": cfg.parent_dir.to_string_lossy(),
        "selected_slot": selected.slot,
        "selected_child_sha256": selected_child_sha256,
        "pre_val_freeze_sha256": pre_val_freeze_sha256,
        "train_pool_size": train_pool_res.kept_indices.len(),
        "val_pool_size": val_pool_res.kept_indices.len(),
        "train_val_overlap": train_val_overlap,
        "child_tree_digest": child_tree_digest,
        "gate_verdict": gate_verdict,
        "teacher_calls": 0,
        "optimizer_updates": 0,
    });
    let round_receipt_sha256 = world::canonical_json_sha256(&receipt_payload)?;

    let receipt_path = cfg.work_dir.join("round_receipt.json");
    fs::write(
        &receipt_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "round_receipt_sha256": &round_receipt_sha256,
            "receipt": &receipt_payload,
        }))?,
    )?;

    Ok(RoundReport {
        round: cfg.round,
        parent_dir: cfg.parent_dir.clone(),
        work_dir: cfg.work_dir.clone(),
        train_pool_size: train_pool_res.kept_indices.len(),
        val_pool_size: val_pool_res.kept_indices.len(),
        train_val_overlap,
        prior_exposed_count: cfg.prior_exposed_parents.len(),
        candidate_outcomes: outcomes,
        selected_slot: Some(selected.slot),
        selected_child_sha256: Some(selected_child_sha256),
        pre_val_freeze_sha256: Some(pre_val_freeze_sha256),
        child_tree_digest,
        gate_verdict,
        round_receipt_sha256,
        teacher_calls: 0,
        optimizer_updates: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::MarginPair;
    use crate::gate::{CohortOutcome, OptionAGateInput};
    use crate::safetensors::{SafeTensorsFile, TensorData};
    use std::collections::BTreeMap;

    fn create_test_projection_checkpoint(dir: &Path) -> Result<String> {
        fs::create_dir_all(dir)?;
        let mut tensors = BTreeMap::new();
        // inp: 4 x 3
        tensors.insert(
            "head.inp.weight".into(),
            TensorData::from_f32(
                vec![4, 3],
                &[
                    0.3, -0.4, 0.5, -0.2, 0.7, 0.1, 0.6, 0.2, -0.3, -0.5, 0.4, 0.8,
                ],
            )?,
        );
        tensors.insert(
            "head.inp.bias".into(),
            TensorData::from_f32(vec![4], &[0.1, -0.2, 0.05, 0.3])?,
        );
        // norms.0: 4
        tensors.insert(
            "head.norms.0.weight".into(),
            TensorData::from_f32(vec![4], &[1.0; 4])?,
        );
        tensors.insert(
            "head.norms.0.bias".into(),
            TensorData::from_f32(vec![4], &[0.0; 4])?,
        );
        // hidden.0: 4 x 4
        tensors.insert(
            "head.hidden.0.weight".into(),
            TensorData::from_f32(
                vec![4, 4],
                &[
                    0.2, -0.3, 0.4, 0.1, -0.5, 0.6, 0.2, -0.1, 0.3, 0.1, -0.4, 0.5, 0.1, -0.2, 0.3,
                    0.4,
                ],
            )?,
        );
        tensors.insert(
            "head.hidden.0.bias".into(),
            TensorData::from_f32(vec![4], &[-0.1, 0.2, 0.0, 0.15])?,
        );
        // out: 2 x 4
        tensors.insert(
            "head.out.weight".into(),
            TensorData::from_f32(vec![2, 4], &[0.5, -0.4, 0.3, 0.2, -0.3, 0.6, -0.1, 0.4])?,
        );
        tensors.insert(
            "head.out.bias".into(),
            TensorData::from_f32(vec![2], &[0.05, -0.05])?,
        );
        // logit_scale: 1
        tensors.insert("logit_scale".into(), TensorData::from_f32(vec![1], &[5.0])?);

        let sha = SafeTensorsFile::save(&dir.join("projection.safetensors"), &tensors)?;
        fs::write(
            dir.join("projection.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "projection_sha256": sha,
                "head_cfg": {
                    "feature_dim": 3,
                    "proj_dim": 2,
                    "width": 4,
                    "depth": 3,
                }
            }))?,
        )?;
        Ok(sha)
    }

    fn sample_scenario(name: &str, seed: u64, agent_id: &str, topic: &str) -> serde_json::Value {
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
                    "topics": [topic],
                    "latency_ms": 10,
                    "documents": [
                        {"id": "d1", "media_type": "text/plain", "text": "value=42"}
                    ]
                }
            ],
            "tasks": [
                {
                    "id": "t1",
                    "assignee": agent_id,
                    "question": format!("What is {topic}?"),
                    "facts": [
                        {"key": topic, "topic": topic, "query": topic}
                    ],
                    "answer_template": format!("{{{topic}}}"),
                    "expected": {topic: "42"},
                    "communication_useful": false,
                    "assign_at_start": true
                }
            ],
            "events": [],
            "timeout_ms": 20000
        })
    }

    fn sample_passing_val_gate() -> OptionAGateInput {
        let cohort_means = [0.05, 0.06, 0.04, 0.05, 0.07, 0.03, 0.04, 0.05];
        let cohorts = cohort_means
            .iter()
            .enumerate()
            .map(|(idx, &m)| CohortOutcome::from_mean_delta(idx, m))
            .collect();
        OptionAGateInput {
            round: 8,
            parent_id: Some("parent_test".into()),
            child_id: None,
            cohorts,
            solo_deltas: vec![0.01, 0.0, 0.02],
            child_solo_scores: vec![],
            parent_solo_scores: vec![],
            paired_solo_losses: Some(0),
        }
    }

    fn sample_failing_val_gate() -> OptionAGateInput {
        let cohort_means = [-0.05, -0.06, -0.04, -0.05, -0.07, -0.03, -0.04, -0.05];
        let cohorts = cohort_means
            .iter()
            .enumerate()
            .map(|(idx, &m)| CohortOutcome::from_mean_delta(idx, m))
            .collect();
        OptionAGateInput {
            round: 8,
            parent_id: Some("parent_test".into()),
            child_id: None,
            cohorts,
            solo_deltas: vec![-0.1, -0.2],
            child_solo_scores: vec![],
            parent_solo_scores: vec![],
            paired_solo_losses: Some(4),
        }
    }

    #[test]
    fn test_end_to_end_synthetic_round_execution_pass() {
        let base_dir = std::env::temp_dir().join(format!("rsi_round_pass_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        let parent_dir = base_dir.join("parent");
        let work_dir = base_dir.join("work");
        let _parent_sha = create_test_projection_checkpoint(&parent_dir).unwrap();

        let train_sc = sample_scenario("train_sc_1", 101, "agent_t", "topic_train");
        let val_sc = sample_scenario("val_sc_1", 202, "agent_v", "topic_val");

        let cfg = RoundConfig {
            round: 8,
            parent_dir,
            work_dir: work_dir.clone(),
            train_scenarios: vec![train_sc],
            val_scenarios: vec![val_sc],
            prior_exposed_parents: vec!["previously_seen_sha".into()],
            targets: vec![MarginPair {
                x: vec![0.8, -0.5, 0.3],
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.05,
                is_tier1: None,
            }],
            solos: vec![MarginPair {
                x: vec![-0.4, 0.7, -0.2],
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.01,
                is_tier1: Some(true),
            }],
            cap_sweep: vec![0.02, 0.10, 0.20],
            candidate_specs: vec![],
            energy_ratio: Some(0.99),
            max_svd_rank: None,
            tier1_exact_count: None,
            val_gate_input: Some(sample_passing_val_gate()),
        };

        let report = run_compiler_round(&cfg).unwrap();

        // 1. Mandatory zero-teacher mandate
        assert_eq!(report.teacher_calls, 0);
        assert_eq!(report.optimizer_updates, 0);

        // 2. Zero-overlap audit
        assert_eq!(report.train_val_overlap, 0);
        assert_eq!(report.train_pool_size, 1);
        assert_eq!(report.val_pool_size, 1);

        // 3. Selection & pre-VAL freeze
        assert!(report.selected_slot.is_some());
        assert!(report.selected_child_sha256.is_some());
        assert_eq!(report.selected_child_sha256, report.pre_val_freeze_sha256);
        let freeze_file = work_dir.join("pre_val_freeze.json");
        assert!(freeze_file.exists());
        let freeze_content = fs::read_to_string(&freeze_file).unwrap();
        assert!(freeze_content.contains(&report.pre_val_freeze_sha256.clone().unwrap()));

        // 4. Candidates evaluated
        assert_eq!(report.candidate_outcomes.len(), 3);
        for c in &report.candidate_outcomes {
            assert_eq!(c.teacher_calls, 0);
            assert_eq!(c.optimizer_updates, 0);
            assert!(c.checkpoint_dir.exists());
        }

        // 5. Custody digest
        let tree_dig = report.child_tree_digest.as_ref().unwrap();
        assert!(tree_dig.exists);
        assert_eq!(tree_dig.dir, Some(true));

        // 6. Option A Gate pass
        let gate = report.gate_verdict.as_ref().unwrap();
        assert!(gate.advance);
        assert_eq!(gate.round, 8);

        // 7. Deterministic round receipt
        assert_eq!(report.round_receipt_sha256.len(), 64);
        assert!(work_dir.join("round_receipt.json").exists());

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_train_val_overlap_rejection() {
        let base_dir =
            std::env::temp_dir().join(format!("rsi_round_overlap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        let parent_dir = base_dir.join("parent");
        let work_dir = base_dir.join("work");
        create_test_projection_checkpoint(&parent_dir).unwrap();

        // Identical scenario in both TRAIN and VAL
        let shared_sc = sample_scenario("shared_sc", 999, "agent_shared", "topic_shared");

        let cfg = RoundConfig {
            round: 8,
            parent_dir,
            work_dir,
            train_scenarios: vec![shared_sc.clone()],
            val_scenarios: vec![shared_sc],
            prior_exposed_parents: vec![],
            targets: vec![],
            solos: vec![],
            cap_sweep: vec![0.05],
            candidate_specs: vec![],
            energy_ratio: None,
            max_svd_rank: None,
            tier1_exact_count: None,
            val_gate_input: None,
        };

        let err = run_compiler_round(&cfg).unwrap_err();
        let err_msg = err.to_string();
        assert!(
            err_msg.contains("zero-overlap audit failed") && err_msg.contains("train_val_overlap"),
            "expected zero-overlap error, got: {err_msg}"
        );

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_candidate_selection_tie_breaking_and_solo_loss_exclusion() {
        let base_dir =
            std::env::temp_dir().join(format!("rsi_round_select_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        let parent_dir = base_dir.join("parent");
        let work_dir = base_dir.join("work");
        create_test_projection_checkpoint(&parent_dir).unwrap();

        let cfg = RoundConfig {
            round: 9,
            parent_dir,
            work_dir,
            train_scenarios: vec![],
            val_scenarios: vec![],
            prior_exposed_parents: vec![],
            targets: vec![MarginPair {
                x: vec![0.8, -0.5, 0.3],
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.05,
                is_tier1: None,
            }],
            solos: vec![MarginPair {
                x: vec![-0.4, 0.7, -0.2],
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.01,
                is_tier1: Some(true),
            }],
            // Sweep multiple caps: 0.05, 0.10, 0.15, 0.20
            cap_sweep: vec![0.05, 0.10, 0.15, 0.20],
            candidate_specs: vec![],
            energy_ratio: Some(0.99),
            max_svd_rank: None,
            tier1_exact_count: None,
            val_gate_input: None,
        };

        let report = run_compiler_round(&cfg).unwrap();
        assert!(report.selected_slot.is_some());
        let sel_slot = report.selected_slot.unwrap();
        let sel_cand = report
            .candidate_outcomes
            .iter()
            .find(|c| c.slot == sel_slot)
            .unwrap();

        assert_eq!(sel_cand.solo_losses, 0);
        assert!(sel_cand.eligible);

        // Verify that if any candidate has solo_losses == 0 and more target_flips, or same target_flips with smaller delta_l2,
        // it was preferred over inferior ones
        for c in &report.candidate_outcomes {
            if c.slot != sel_slot && c.solo_losses == 0 {
                if c.target_flips == sel_cand.target_flips {
                    assert!(
                        sel_cand.delta_l2 <= c.delta_l2,
                        "selected candidate must have smaller or equal delta_l2 (sel={}, other={})",
                        sel_cand.delta_l2,
                        c.delta_l2
                    );
                } else {
                    assert!(
                        sel_cand.target_flips >= c.target_flips,
                        "selected candidate must have >= target_flips"
                    );
                }
            }
        }

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_option_a_gate_reject_round() {
        let base_dir =
            std::env::temp_dir().join(format!("rsi_round_gate_rej_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        let parent_dir = base_dir.join("parent");
        let work_dir = base_dir.join("work");
        create_test_projection_checkpoint(&parent_dir).unwrap();

        let cfg = RoundConfig {
            round: 8,
            parent_dir,
            work_dir,
            train_scenarios: vec![],
            val_scenarios: vec![],
            prior_exposed_parents: vec![],
            targets: vec![MarginPair {
                x: vec![0.8, -0.5, 0.3],
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.05,
                is_tier1: None,
            }],
            solos: vec![],
            cap_sweep: vec![0.10],
            candidate_specs: vec![],
            energy_ratio: None,
            max_svd_rank: None,
            tier1_exact_count: None,
            val_gate_input: Some(sample_failing_val_gate()),
        };

        let report = run_compiler_round(&cfg).unwrap();
        let verdict = report.gate_verdict.unwrap();
        assert!(!verdict.advance);
        assert_eq!(verdict.verdict, "REJECT");
        assert!(!verdict.failed_clauses.is_empty());

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_deterministic_round_receipt() {
        let base_dir =
            std::env::temp_dir().join(format!("rsi_round_receipt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        let parent_dir = base_dir.join("parent");
        let work_dir1 = base_dir.join("work1");
        let work_dir2 = base_dir.join("work2");
        create_test_projection_checkpoint(&parent_dir).unwrap();

        let mut cfg1 = RoundConfig {
            round: 8,
            parent_dir: parent_dir.clone(),
            work_dir: work_dir1,
            train_scenarios: vec![],
            val_scenarios: vec![],
            prior_exposed_parents: vec![],
            targets: vec![MarginPair {
                x: vec![0.8, -0.5, 0.3],
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.05,
                is_tier1: None,
            }],
            solos: vec![],
            cap_sweep: vec![0.05, 0.10],
            candidate_specs: vec![],
            energy_ratio: Some(0.99),
            max_svd_rank: None,
            tier1_exact_count: None,
            val_gate_input: Some(sample_passing_val_gate()),
        };

        let report1 = run_compiler_round(&cfg1).unwrap();

        cfg1.work_dir = work_dir2;
        let report2 = run_compiler_round(&cfg1).unwrap();

        assert_eq!(report1.selected_child_sha256, report2.selected_child_sha256);
        assert_eq!(report1.round_receipt_sha256, report2.round_receipt_sha256);

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_pre_val_freeze_ordering() {
        let base_dir =
            std::env::temp_dir().join(format!("rsi_round_freeze_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        let parent_dir = base_dir.join("parent");
        let work_dir = base_dir.join("work");
        create_test_projection_checkpoint(&parent_dir).unwrap();

        let cfg = RoundConfig {
            round: 8,
            parent_dir,
            work_dir: work_dir.clone(),
            train_scenarios: vec![],
            val_scenarios: vec![],
            prior_exposed_parents: vec![],
            targets: vec![MarginPair {
                x: vec![0.8, -0.5, 0.3],
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.05,
                is_tier1: None,
            }],
            solos: vec![],
            cap_sweep: vec![0.05, 0.10],
            candidate_specs: vec![],
            energy_ratio: Some(0.99),
            max_svd_rank: None,
            tier1_exact_count: None,
            val_gate_input: Some(sample_passing_val_gate()),
        };

        let report = run_compiler_round(&cfg).unwrap();

        // Check pre_val_freeze.json existence and content
        let freeze_path = work_dir.join("pre_val_freeze.json");
        assert!(freeze_path.exists());
        let freeze_data: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&freeze_path).unwrap()).unwrap();

        assert_eq!(
            freeze_data["selected_child_sha256"].as_str().unwrap(),
            report.pre_val_freeze_sha256.as_deref().unwrap()
        );
        assert_eq!(freeze_data["frozen_before_val"], true);
        assert_eq!(freeze_data["selected_slot"], report.selected_slot.unwrap());

        // Receipt must also capture pre_val_freeze_sha256 identically
        assert_eq!(report.pre_val_freeze_sha256, report.selected_child_sha256);

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn test_production_bundle_safety_violation() {
        let base_dir =
            std::env::temp_dir().join(format!("rsi_round_prod_rej_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        let parent_dir = base_dir.join("parent");
        let work_dir = base_dir.join("nested/runs/coord/r2/best/bundle");

        let cfg = RoundConfig {
            round: 8,
            parent_dir,
            work_dir,
            train_scenarios: vec![],
            val_scenarios: vec![],
            prior_exposed_parents: vec![],
            targets: vec![],
            solos: vec![],
            cap_sweep: vec![0.05],
            candidate_specs: vec![],
            energy_ratio: None,
            max_svd_rank: None,
            tier1_exact_count: None,
            val_gate_input: None,
        };

        let err = run_compiler_round(&cfg).unwrap_err();
        assert!(
            err.to_string()
                .contains("targets production runtime bundle")
        );

        let _ = fs::remove_dir_all(&base_dir);
    }
}
