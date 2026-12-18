#![forbid(unsafe_code)]

//! Fast DEV-only Wave `W8` Mechanism Trial (`wave-w8-dev-trial`):
//! Tests Astra 6.2 & Fable 5.2's unanimous post-W7-Rev6 causal hypothesis on a fresh,
//! strictly DEV-only `DEV_GUARD_128` split (`16`/family = `8` sigA + `8` sigB across matched
//! pairs, `seed_base = 20261215`, `salt = "w8_dev_guard_128_v1"` — NEVER touches `EVAL_FRESH`!):
//!
//! - `"w7_orig"`: Exact W7 baseline (`4` epochs of `40` misses + `16` chat = `56` slots/epoch,
//!   `slot[k] = k % 56`, `224` slots / `28` steps at `grad_accum = 8`).
//! - `"coding_replay"`: Interleaved coding-replay mix (`40` misses x `2` = `80` slots, `40`
//!   verified first-shot `G0` coding passes x `2` = `80` slots, `16` chat `REPLAY_SELF_16` x `4`
//!   = `64` slots = `224` slots total), interleaved WITHIN every `ga = 8` window: `4` cycles of
//!   (`6` windows of `[3 miss, 3 pass, 2 chat]` + `1` window of `[2 miss, 2 pass, 4 chat]`).
//! - `"zero_pass_cf"`: Exact causal counterfactual — identical `224`-slot interleaved schedule,
//!   examples, order, and LoRA init as `"coding_replay"`, except every `pass_40` sample has
//!   `loss_mask = vec![false; full.len() - 1]` (zero gradient from coding passes, isolating
//!   half-miss-dose vs coding-pass replay).
//!
//! Each arm evaluates BOTH `merge_scale = 1.0` and `merge_scale = 0.5` (with `PCA_ANCHOR_36`,
//! restoring `base_snap` between scales) on `OOF_200`, `DEV_GUARD_128`, and `exposed_40` install.

use crate::w6_ladder::spec::W6Family;
use crate::w7_rustcore::{W7Split, W7StructKey, W7Task, generate_w7_task};
use crate::weight_rsi_w7::{W7Stage2aShardReport, W7TaskEvalRow};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

#[cfg(feature = "cuda")]
use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::pnull_oof_stress_w3::build_w3_oof_200;
#[cfg(feature = "cuda")]
use crate::pnull_seq_pca_w4::build_w4_generic_chat_72;
#[cfg(feature = "cuda")]
use crate::w6_ladder::stats::{
    compute_three_state_transition_matrix, compute_w6_family_breadth, compute_w6_paired_stats,
};
#[cfg(feature = "cuda")]
use crate::weight_pilot_w5::eval_oof_200_qwen3_raw;
#[cfg(feature = "cuda")]
use crate::weight_rsi_w7::stages_1::{eval_w7_tasks_greedy_b16, generate_w7_uniform_b16_with_cap};
#[cfg(feature = "cuda")]
use crate::weight_rsi_w7::{
    W7DiscoveryRecord, W7Spec, binary_sha256_hex, build_w7_dev_train, git_head_and_clean,
    hash_w7_task_pool, sha256_file_hex,
};
#[cfg(feature = "cuda")]
use serde_json::json;
#[cfg(feature = "cuda")]
use std::time::Instant;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_qwen3_engine::{
    Qwen3AnchorNullspaceBasis, Qwen3CachedPrefixSample, Qwen3DeepLoraConfig,
    build_qwen3_anchor_nullspace_basis, cache_qwen3_prefix_samples,
    capture_qwen3_anchor_activations, eval_qwen3_cached_samples_nll, eval_qwen3_lora_cached_nll,
    merge_qwen3_lora_into_model, train_qwen3_deep_lora_scheduled_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::TrainingSample;
#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, Qwen3Tokenizer, ResidentQwen3Encoder, SwarmGpuEngine};

pub const W8_DEV_GUARD_128_SEED_BASE: u64 = 20261215;
pub const W8_DEV_GUARD_128_SALT: &str = "w8_dev_guard_128_v1";
pub const W8_VALID_ARMS: [&str; 3] = ["w7_orig", "coding_replay", "zero_pass_cf"];

#[derive(Debug, Clone)]
pub struct WaveW8DevTrialConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub stage2a_merged_path: PathBuf,
    pub shard_paths: Vec<PathBuf>,
    pub arm: String,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
}

/// Strictly DEV-only disjoint guard pool: `128` tasks (`16`/family = `8` sigA + `8` sigB across
/// matched pairs, `seed_base = 20261215`, `salt = "w8_dev_guard_128_v1"`).
pub fn build_w8_dev_guard_128() -> Vec<W7Task> {
    let per_sig = 8usize;
    let mut out = Vec::with_capacity(128);
    for fam in W6Family::ALL {
        let mut slot_idx = 0usize;
        for sig_idx in 0..2 {
            let mp = W7StructKey::matched_pairs_for_sig(sig_idx); // 48 matched pairs (8 cores x 6 xforms)
            for j in 0..per_sig {
                let key = mp[(j * 6 + (j + sig_idx * 3) % 6) % mp.len()];
                let mut t = generate_w7_task(
                    W8_DEV_GUARD_128_SEED_BASE,
                    W8_DEV_GUARD_128_SALT,
                    W7Split::DevProbe,
                    fam,
                    key,
                    slot_idx,
                );
                t.id = format!(
                    "w8_dev_guard128_{}_{}_{:03}",
                    fam.code().to_lowercase(),
                    key.label(),
                    slot_idx
                );
                out.push(t);
                slot_idx += 1;
            }
        }
    }
    out
}

/// Load and deduplicate all first-shot passing `G0` evaluation rows across Stage 2a shard files.
pub fn load_stage2a_passing_rows(shard_paths: &[PathBuf]) -> Result<Vec<W7TaskEvalRow>> {
    if shard_paths.is_empty() {
        bail!("wave-w8-dev-trial requires at least one --shard path");
    }
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();
    let mut passing: Vec<W7TaskEvalRow> = Vec::new();
    for sp in shard_paths {
        let raw = fs::read_to_string(sp)
            .with_context(|| format!("read Stage 2a shard {}", sp.display()))?;
        let shard: W7Stage2aShardReport = serde_json::from_str(&raw)
            .with_context(|| format!("parse W7Stage2aShardReport {}", sp.display()))?;
        for row in shard.g0_eval_rows {
            if !seen_ids.insert(row.task_id.clone()) {
                bail!("duplicate task_id `{}` across Stage 2a shards", row.task_id);
            }
            if row.passed {
                if row.raw_token_ids.is_empty() {
                    bail!(
                        "passing G0 row `{}` in {} has empty raw_token_ids",
                        row.task_id,
                        sp.display()
                    );
                }
                passing.push(row);
            }
        }
    }
    passing.sort_by(|a, b| a.task_id.cmp(&b.task_id));
    Ok(passing)
}

/// Deterministically select `target_n` (`40`) verified first-shot `G0` coding passes via
/// `(family, sig_class)` round-robin so every stratum with any `G0` pass is represented evenly.
pub fn select_pass_40_stratified(
    passing_rows: &[W7TaskEvalRow],
    target_n: usize,
) -> Result<Vec<W7TaskEvalRow>> {
    if passing_rows.len() < target_n {
        bail!(
            "insufficient G0 passing rows for pass_{target_n}: found only {}",
            passing_rows.len()
        );
    }
    let mut by_stratum: BTreeMap<(String, String), Vec<W7TaskEvalRow>> = BTreeMap::new();
    for row in passing_rows {
        by_stratum
            .entry((row.family.clone(), row.sig_class.clone()))
            .or_default()
            .push(row.clone());
    }
    for rows in by_stratum.values_mut() {
        rows.sort_by(|a, b| a.task_id.cmp(&b.task_id));
    }

    let strata_keys: Vec<(String, String)> = by_stratum.keys().cloned().collect();
    let mut cursors: BTreeMap<(String, String), usize> =
        strata_keys.iter().map(|k| (k.clone(), 0usize)).collect();

    let mut selected: Vec<W7TaskEvalRow> = Vec::with_capacity(target_n);
    while selected.len() < target_n {
        let mut progressed = false;
        for key in &strata_keys {
            if selected.len() >= target_n {
                break;
            }
            let cur = cursors.get_mut(key).expect("stratum cursor exists");
            let bucket = &by_stratum[key];
            if *cur < bucket.len() {
                selected.push(bucket[*cur].clone());
                *cur += 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    if selected.len() != target_n {
        bail!(
            "stratified selection produced {} passes, expected {}",
            selected.len(),
            target_n
        );
    }
    Ok(selected)
}

/// Build the exact `224`-slot (`28` windows x `grad_accum = 8`) training schedule for `arm`:
/// - `"w7_orig"`: buffer `[miss_40 (0..40), chat_16 (40..56)]`, `slot[k] = k % 56`.
/// - `"coding_replay"` / `"zero_pass_cf"`: buffer `[miss_40 (0..40), pass_40 (40..80), chat_16 (80..96)]`,
///   `4` cycles of (`6` windows of `[3 miss, 3 pass, 2 chat]` + `1` window of `[2 miss, 2 pass, 4 chat]`).
pub fn build_w8_slot_schedule(
    arm: &str,
    n_miss: usize,
    n_pass: usize,
    n_chat: usize,
) -> Result<Vec<usize>> {
    match arm {
        "w7_orig" => {
            if n_miss != 40 || n_chat != 16 {
                bail!("w7_orig expects n_miss=40 and n_chat=16 (got {n_miss}, {n_chat})");
            }
            let slots_per_epoch = n_miss + n_chat;
            let schedule: Vec<usize> = (0..224).map(|k| k % slots_per_epoch).collect();
            Ok(schedule)
        }
        "coding_replay" | "zero_pass_cf" => {
            if n_miss != 40 || n_pass != 40 || n_chat != 16 {
                bail!(
                    "{arm} expects n_miss=40, n_pass=40, n_chat=16 (got {n_miss}, {n_pass}, {n_chat})"
                );
            }
            let pass_off = n_miss;
            let chat_off = n_miss + n_pass;
            let mut schedule = Vec::with_capacity(224);
            let mut m_cur = 0usize;
            let mut p_cur = 0usize;
            let mut c_cur = 0usize;

            for _cycle in 0..4usize {
                for win in 0..7usize {
                    let (wm, wp, wc) = if win < 6 { (3, 3, 2) } else { (2, 2, 4) };
                    for _ in 0..wm {
                        schedule.push(m_cur % n_miss);
                        m_cur += 1;
                    }
                    for _ in 0..wp {
                        schedule.push(pass_off + (p_cur % n_pass));
                        p_cur += 1;
                    }
                    for _ in 0..wc {
                        schedule.push(chat_off + (c_cur % n_chat));
                        c_cur += 1;
                    }
                }
            }

            // Hard assertions: exact 224 slots, every miss 2x, every pass 2x, every chat 4x,
            // and zero chat-only windows.
            if schedule.len() != 224 {
                bail!("schedule len {} != 224", schedule.len());
            }
            let mut counts = vec![0usize; n_miss + n_pass + n_chat];
            for &idx in &schedule {
                counts[idx] += 1;
            }
            for (i, &c) in counts[0..n_miss].iter().enumerate() {
                if c != 2 {
                    bail!("miss sample {i} scheduled {c}x, expected 2x");
                }
            }
            for (i, &c) in counts[pass_off..chat_off].iter().enumerate() {
                if c != 2 {
                    bail!("pass sample {i} scheduled {c}x, expected 2x");
                }
            }
            for (i, &c) in counts[chat_off..].iter().enumerate() {
                if c != 4 {
                    bail!("chat sample {i} scheduled {c}x, expected 4x");
                }
            }
            for (w_idx, win) in schedule.chunks_exact(8).enumerate() {
                let n_m = win.iter().filter(|&&x| x < pass_off).count();
                let n_p = win
                    .iter()
                    .filter(|&&x| x >= pass_off && x < chat_off)
                    .count();
                let n_c = win.iter().filter(|&&x| x >= chat_off).count();
                if n_m == 0 || n_p == 0 || n_c == 0 {
                    bail!("window {w_idx} is degenerate (miss={n_m}, pass={n_p}, chat={n_c})");
                }
            }
            Ok(schedule)
        }
        other => bail!(
            "invalid --arm `{other}`: expected one of {:?}",
            W8_VALID_ARMS
        ),
    }
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w8_dev_trial(_cfg: &WaveW8DevTrialConfig) -> Result<Value> {
    bail!("wave-w8-dev-trial requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w8_dev_trial(cfg: &WaveW8DevTrialConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W8 DEV mechanism trial is default-off: pass --enable-experiment");
    }
    if !W8_VALID_ARMS.contains(&cfg.arm.as_str()) {
        bail!(
            "invalid --arm `{}`: expected one of {:?}",
            cfg.arm,
            W8_VALID_ARMS
        );
    }

    let t_total = Instant::now();
    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(None);
    let binary_sha = binary_sha256_hex();
    let tok_sha = sha256_file_hex(&cfg.model_dir.join("tokenizer.json")).unwrap_or_default();

    // 1. Build strictly DEV-only disjoint DEV_GUARD_128 (NEVER touches EVAL_FRESH!).
    let dev_guard_128 = build_w8_dev_guard_128();
    let dev_guard_pool_sha = hash_w7_task_pool(&dev_guard_128);
    let guard_fams: Vec<W6Family> = dev_guard_128.iter().map(|t| t.family).collect();

    // 2. Rebuild DEV_TRAIN (256) to map task_id -> W7Task for prompt encoding.
    let dev_train = build_w7_dev_train(&spec);
    let dev_train_pool_sha = hash_w7_task_pool(&dev_train);
    let task_by_id: BTreeMap<&str, &W7Task> =
        dev_train.iter().map(|t| (t.id.as_str(), t)).collect();

    // 3. Load exposed_40 verified G0 misses from stage2a_merged + pass_40 first-shot G0 passes from shards.
    let merged_raw = fs::read_to_string(&cfg.stage2a_merged_path)
        .with_context(|| format!("read stage2a-merged {}", cfg.stage2a_merged_path.display()))?;
    let merged_val: Value = serde_json::from_str(&merged_raw)
        .with_context(|| format!("parse stage2a-merged {}", cfg.stage2a_merged_path.display()))?;
    let exposed: Vec<W7DiscoveryRecord> = serde_json::from_value(
        merged_val
            .get("exposed_40")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("stage2a-merged missing `exposed_40`"))?,
    )?;
    let lc = &spec.lora_consolidation;
    let exposed_n = lc.unique_coding_tasks_exact;
    if exposed.len() != exposed_n {
        bail!("exposed_40 len {} != expected {}", exposed.len(), exposed_n);
    }

    let mut exposed_tasks: Vec<W7Task> = Vec::with_capacity(exposed_n);
    let mut miss_targets: Vec<String> = Vec::with_capacity(exposed_n);
    for rec in &exposed {
        let t = task_by_id
            .get(rec.task_id.as_str())
            .copied()
            .ok_or_else(|| anyhow::anyhow!("exposed task `{}` not in DEV_TRAIN", rec.task_id))?;
        let sol = rec.verified_fenced_solution.clone().ok_or_else(|| {
            anyhow::anyhow!("exposed task `{}` missing verified solution", rec.task_id)
        })?;
        exposed_tasks.push(t.clone());
        miss_targets.push(sol);
    }

    let all_g0_passing = load_stage2a_passing_rows(&cfg.shard_paths)?;
    let pass_40 = select_pass_40_stratified(&all_g0_passing, exposed_n)?;
    let mut pass_tasks: Vec<W7Task> = Vec::with_capacity(exposed_n);
    let mut pass_strata_counts: BTreeMap<String, usize> = BTreeMap::new();
    for row in &pass_40 {
        let t = task_by_id
            .get(row.task_id.as_str())
            .copied()
            .ok_or_else(|| anyhow::anyhow!("pass_40 task `{}` not in DEV_TRAIN", row.task_id))?;
        pass_tasks.push(t.clone());
        *pass_strata_counts
            .entry(format!("{}_{}", row.family, row.sig_class))
            .or_insert(0) += 1;
    }

    // 4. Load Qwen3-8B + lm_head, snapshot base upper weights, build PCA_ANCHOR_36 & REPLAY_SELF_16.
    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let mut base_snap = model
        .snapshot_upper_weights(lc.layer_start, lc.layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot base upper weights: {e}"))?;
    base_snap.lm_head = None;
    let base_sha = base_snap.sha256_hex(&spec.base_model.base_rev_id);
    let load_secs = t_load.elapsed().as_secs_f64();

    let tokenizer = Qwen3Tokenizer::load(&cfg.model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load Qwen3 tokenizer: {e}"))?;
    let chat72 = build_w4_generic_chat_72();

    let t_pca = Instant::now();
    let pca_samples: Vec<TrainingSample> = chat72[0..lc.pca_anchor_count]
        .iter()
        .filter_map(|c| {
            let p = format!(
                "<|im_start|>user\n{}<|im_end|>\n{}",
                c.user_prompt, spec.base_model.prompt_suffix_required
            );
            let tokens = tokenizer.encode_with_special(&p);
            if tokens.len() < 2 {
                None
            } else {
                let loss_mask = vec![true; tokens.len() - 1];
                Some(TrainingSample { tokens, loss_mask })
            }
        })
        .collect();
    let anchor_acts = capture_qwen3_anchor_activations(
        &mut model,
        &pca_samples,
        lc.layer_start,
        lc.layer_end,
        lc.pca_max_rows,
    )
    .map_err(|e| anyhow::anyhow!("capture PCA anchor activations: {e}"))?;
    let pca_basis: Qwen3AnchorNullspaceBasis = build_qwen3_anchor_nullspace_basis(
        &anchor_acts,
        lc.pca_max_rows,
        lc.pca_max_rows,
        lc.pca_energy_keep,
    );
    let pca_secs = t_pca.elapsed().as_secs_f64();

    let t_rep = Instant::now();
    let replay_prompts: Vec<String> = chat72[36..36 + lc.replay_self_count]
        .iter()
        .map(|c| {
            format!(
                "<|im_start|>user\n{}<|im_end|>\n{}",
                c.user_prompt, spec.base_model.prompt_suffix_required
            )
        })
        .collect();
    let replay_zeros = vec![0u64; replay_prompts.len()];
    let (replay_outs, _) = generate_w7_uniform_b16_with_cap(
        &mut model,
        &spec,
        &replay_prompts,
        spec.benchmark.max_answer_tokens,
        0.0,
        1.0,
        0,
        &replay_zeros,
    )?;
    let mut replay_samples = Vec::with_capacity(replay_prompts.len());
    for (p, out) in replay_prompts.iter().zip(replay_outs.iter()) {
        let p_ids = tokenizer.encode_with_special(p);
        let pl = p_ids.len();
        let mut full = p_ids;
        full.extend_from_slice(&out.token_ids);
        full.push(spec.base_model.eos_token_ids[0]);
        if full.len() > spec.benchmark.max_train_seq_len {
            full.truncate(spec.benchmark.max_train_seq_len);
        }
        if full.len() >= 2 {
            let mut loss_mask = vec![false; full.len() - 1];
            for pos in pl.saturating_sub(1)..(full.len() - 1) {
                loss_mask[pos] = true;
            }
            replay_samples.push(TrainingSample {
                tokens: full,
                loss_mask,
            });
        }
    }
    if replay_samples.len() != lc.unique_replay_slots_per_epoch {
        bail!(
            "REPLAY_SELF_16 count {} != expected {}",
            replay_samples.len(),
            lc.unique_replay_slots_per_epoch
        );
    }
    let replay_secs = t_rep.elapsed().as_secs_f64();

    // 5. Evaluate G0_base greedy on DEV_GUARD_128 + OOF_200.
    let oof_probes = build_w3_oof_200();
    let (base_oof_vec, base_oof_secs) =
        eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
    let base_oof_solved = base_oof_vec.iter().filter(|&&b| b).count();

    let (guard_g0_rows, guard_g0_summary) =
        eval_w7_tasks_greedy_b16(&mut model, &spec, &dev_guard_128, &cfg.rustc_bin)?;
    let guard_g0_passes = guard_g0_summary.solved;
    let guard_g0_misses = dev_guard_128.len().saturating_sub(guard_g0_passes);
    let p_g0: Vec<bool> = guard_g0_rows.iter().map(|r| r.passed).collect();
    let c_g0: Vec<&str> = guard_g0_rows
        .iter()
        .map(|r| r.error_code.as_str())
        .collect();

    eprintln!(
        "[wave-w8-dev-trial {}] G0_base: guard={}/{} (misses={}, passes={}) oof={}/200 (load={:.1}s pca={:.1}s rep={:.1}s guard_gpu={:.1}s)",
        cfg.arm,
        guard_g0_passes,
        dev_guard_128.len(),
        guard_g0_misses,
        guard_g0_passes,
        base_oof_solved,
        load_secs,
        pca_secs,
        replay_secs,
        guard_g0_summary.active_gpu_secs,
    );

    // 6. Encode miss_40 (Stage 2b identical) and pass_40 (prompt + row.raw_token_ids + eos).
    let eos_id = spec.base_model.eos_token_ids[0];
    let mut miss_samples = Vec::with_capacity(exposed_n);
    let mut max_seq_observed = 0usize;
    for (task, sol) in exposed_tasks.iter().zip(miss_targets.iter()) {
        let prompt = task.build_qwen3_prompt(&spec.base_model.prompt_suffix_required);
        let p_ids = tokenizer.encode_with_special(&prompt);
        let pl = p_ids.len();
        let mut r_ids = tokenizer.encode_with_special(sol);
        r_ids.push(eos_id);
        let mut full = p_ids;
        full.extend(r_ids);
        max_seq_observed = max_seq_observed.max(full.len());
        if full.len() > spec.benchmark.max_train_seq_len {
            bail!(
                "miss_40 sample overflow ({} > {}) on task {}",
                full.len(),
                spec.benchmark.max_train_seq_len,
                task.id
            );
        }
        let mut loss_mask = vec![false; full.len() - 1];
        for pos in pl.saturating_sub(1)..(full.len() - 1) {
            loss_mask[pos] = true;
        }
        miss_samples.push(TrainingSample {
            tokens: full,
            loss_mask,
        });
    }

    let mut pass_samples = Vec::with_capacity(exposed_n);
    for (task, row) in pass_tasks.iter().zip(pass_40.iter()) {
        let prompt = task.build_qwen3_prompt(&spec.base_model.prompt_suffix_required);
        let p_ids = tokenizer.encode_with_special(&prompt);
        let pl = p_ids.len();
        let mut full = p_ids;
        full.extend_from_slice(&row.raw_token_ids);
        full.push(eos_id);
        max_seq_observed = max_seq_observed.max(full.len());
        if full.len() > spec.benchmark.max_train_seq_len {
            bail!(
                "pass_40 sample overflow ({} > {}) on task {}",
                full.len(),
                spec.benchmark.max_train_seq_len,
                task.id
            );
        }
        let mut loss_mask = vec![false; full.len() - 1];
        if cfg.arm != "zero_pass_cf" {
            for pos in pl.saturating_sub(1)..(full.len() - 1) {
                loss_mask[pos] = true;
            }
        }
        pass_samples.push(TrainingSample {
            tokens: full,
            loss_mask,
        });
    }
    for rs in &replay_samples {
        max_seq_observed = max_seq_observed.max(rs.tokens.len());
    }

    // Cache prefix hidden states on base_snap while preserving exact index alignment!
    // Note: `cache_qwen3_prefix_samples` skips samples with empty `mask_positions`, so for
    // `zero_pass_cf` we explicitly place 40 zero-mask `Qwen3CachedPrefixSample` placeholders at
    // indices `40..80` so `train_qwen3_deep_lora_scheduled_rust_cuda` skips them in-place with
    // zero gradient while keeping exact 96-sample indexing matching `coding_replay`.
    let t_cache = Instant::now();
    let cached_miss = cache_qwen3_prefix_samples(&mut model, &miss_samples, lc.layer_start)
        .map_err(|e| anyhow::anyhow!("cache miss_40: {e}"))?;
    if cached_miss.len() != exposed_n {
        bail!(
            "cached_miss len {} != expected {}",
            cached_miss.len(),
            exposed_n
        );
    }
    let miss_pre_nll =
        eval_qwen3_cached_samples_nll(&model, &cached_miss, lc.layer_start, lc.layer_end)
            .map_err(|e| anyhow::anyhow!("eval miss_pre_nll: {e}"))?;

    let cached_chat = cache_qwen3_prefix_samples(&mut model, &replay_samples, lc.layer_start)
        .map_err(|e| anyhow::anyhow!("cache REPLAY_SELF_16: {e}"))?;
    if cached_chat.len() != lc.unique_replay_slots_per_epoch {
        bail!(
            "cached_chat len {} != expected {}",
            cached_chat.len(),
            lc.unique_replay_slots_per_epoch
        );
    }

    let mut pass_pre_nll_opt: Option<f64> = None;
    let cached_all: Vec<Qwen3CachedPrefixSample> = match cfg.arm.as_str() {
        "w7_orig" => {
            let mut v = Vec::with_capacity(cached_miss.len() + cached_chat.len());
            v.extend(cached_miss);
            v.extend(cached_chat);
            v
        }
        "coding_replay" => {
            let cached_pass = cache_qwen3_prefix_samples(&mut model, &pass_samples, lc.layer_start)
                .map_err(|e| anyhow::anyhow!("cache pass_40: {e}"))?;
            if cached_pass.len() != exposed_n {
                bail!(
                    "cached_pass len {} != expected {}",
                    cached_pass.len(),
                    exposed_n
                );
            }
            let p_nll =
                eval_qwen3_cached_samples_nll(&model, &cached_pass, lc.layer_start, lc.layer_end)
                    .map_err(|e| anyhow::anyhow!("eval pass_pre_nll: {e}"))?;
            pass_pre_nll_opt = Some(p_nll);
            let mut v =
                Vec::with_capacity(cached_miss.len() + cached_pass.len() + cached_chat.len());
            v.extend(cached_miss);
            v.extend(cached_pass);
            v.extend(cached_chat);
            v
        }
        "zero_pass_cf" => {
            for (i, ps) in pass_samples.iter().enumerate() {
                if ps.loss_mask.iter().any(|&m| m) {
                    bail!("zero_pass_cf invariant violated: pass sample {i} has active loss_mask");
                }
            }
            let mut v = Vec::with_capacity(cached_miss.len() + exposed_n + cached_chat.len());
            v.extend(cached_miss);
            for _ in 0..exposed_n {
                v.push(Qwen3CachedPrefixSample {
                    x_in: Vec::new(),
                    seq_len: 1,
                    mask_positions: Vec::new(),
                    targets: Vec::new(),
                });
            }
            v.extend(cached_chat);
            v
        }
        _ => unreachable!(),
    };
    let cache_secs = t_cache.elapsed().as_secs_f64();

    let slot_schedule = build_w8_slot_schedule(
        &cfg.arm,
        exposed_n,
        if cfg.arm == "w7_orig" { 0 } else { exposed_n },
        replay_samples.len(),
    )?;

    let lora_cfg = Qwen3DeepLoraConfig {
        layer_start: lc.layer_start,
        layer_end: lc.layer_end,
        rank: lc.rank,
        alpha: lc.alpha,
        lr: lc.lr,
        min_lr: lc.min_lr,
        weight_decay: lc.weight_decay,
        grad_clip_norm: lc.grad_clip_norm,
        grad_accum_steps: lc.grad_accum_steps,
        max_steps: lc.max_steps,
        seed: lc.lora_init_seed,
        ..Qwen3DeepLoraConfig::default()
    };

    // 7. Train single LoRA adapter and measure miss_lora_nll.
    let t_train = Instant::now();
    let (mut adapter, train_rep) = train_qwen3_deep_lora_scheduled_rust_cuda(
        &model,
        &cached_all,
        &slot_schedule,
        &cached_all[..2.min(cached_all.len())],
        &lora_cfg,
    )
    .map_err(|e| anyhow::anyhow!("train {}: {e}", cfg.arm))?;
    let train_secs = t_train.elapsed().as_secs_f64();

    let t_lora_nll = Instant::now();
    let miss_lora_nll = eval_qwen3_lora_cached_nll(&model, &cached_all[0..exposed_n], &mut adapter)
        .map_err(|e| anyhow::anyhow!("eval miss_lora_nll: {e}"))?;
    let pass_lora_nll_opt = if cfg.arm == "coding_replay" {
        Some(
            eval_qwen3_lora_cached_nll(&model, &cached_all[exposed_n..2 * exposed_n], &mut adapter)
                .map_err(|e| anyhow::anyhow!("eval pass_lora_nll: {e}"))?,
        )
    } else {
        None
    };
    let lora_nll_secs = t_lora_nll.elapsed().as_secs_f64();

    // 8. Evaluate BOTH merge_scale = 1.0 AND merge_scale = 0.5 (with PCA_ANCHOR_36, restoring base_snap between!).
    let scales: [(f32, &str); 2] = [(1.0, "scale_1_0"), (0.5, "scale_0_5")];
    let mut scale_reports: BTreeMap<String, Value> = BTreeMap::new();

    for (scale, scale_key) in scales {
        model
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore base_snap before {scale_key}: {e}"))?;

        let t_merge = Instant::now();
        let merge_rep = merge_qwen3_lora_into_model(&mut model, &adapter, Some(&pca_basis), scale)
            .map_err(|e| anyhow::anyhow!("merge {scale_key}: {e}"))?;
        let merge_secs = t_merge.elapsed().as_secs_f64();

        let t_post_nll = Instant::now();
        let miss_post_nll = eval_qwen3_cached_samples_nll(
            &model,
            &cached_all[0..exposed_n],
            lc.layer_start,
            lc.layer_end,
        )
        .map_err(|e| anyhow::anyhow!("eval miss_post_nll {scale_key}: {e}"))?;
        let pass_post_nll_opt = if cfg.arm == "coding_replay" {
            Some(
                eval_qwen3_cached_samples_nll(
                    &model,
                    &cached_all[exposed_n..2 * exposed_n],
                    lc.layer_start,
                    lc.layer_end,
                )
                .map_err(|e| anyhow::anyhow!("eval pass_post_nll {scale_key}: {e}"))?,
            )
        } else {
            None
        };
        let post_nll_secs = t_post_nll.elapsed().as_secs_f64();

        let base_minus_lora_nll = miss_pre_nll - miss_lora_nll;
        let miss_nll_drop_frac = if miss_pre_nll > 1e-9 {
            (miss_pre_nll - miss_post_nll) / miss_pre_nll
        } else {
            0.0
        };
        let rel_merge_err = if base_minus_lora_nll.abs() > 1e-9 {
            (miss_lora_nll - miss_post_nll).abs() / base_minus_lora_nll.abs()
        } else {
            f64::INFINITY
        };

        // OOF_200 retention
        let (oof_vec, oof_secs) =
            eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
        let oof_solved = oof_vec.iter().filter(|&&b| b).count();
        let oof_gross_losses = base_oof_vec
            .iter()
            .zip(oof_vec.iter())
            .filter(|&(&b, &a)| b && !a)
            .count();
        let oof_net_delta = (oof_solved as i64) - (base_oof_solved as i64);

        // Greedy eval on DEV_GUARD_128
        let (guard_rows, guard_summary) =
            eval_w7_tasks_greedy_b16(&mut model, &spec, &dev_guard_128, &cfg.rustc_bin)?;
        let p_arm: Vec<bool> = guard_rows.iter().map(|r| r.passed).collect();
        let c_arm: Vec<&str> = guard_rows.iter().map(|r| r.error_code.as_str()).collect();
        let paired = compute_w6_paired_stats(&p_arm, &p_g0);
        let win_rate_on_g0_misses = if guard_g0_misses > 0 {
            (paired.n10_wins as f64) / (guard_g0_misses as f64)
        } else {
            0.0
        };
        let loss_rate_on_g0_passes = if guard_g0_passes > 0 {
            (paired.n01_losses as f64) / (guard_g0_passes as f64)
        } else {
            0.0
        };
        let transition_3x3 = compute_three_state_transition_matrix(&c_arm, &c_g0);
        let family_breadth = compute_w6_family_breadth(&guard_fams, &p_arm, &p_g0);

        // Exposed install eval on exposed_40
        let (_inst_rows, inst_summary) =
            eval_w7_tasks_greedy_b16(&mut model, &spec, &exposed_tasks, &cfg.rustc_bin)?;

        eprintln!(
            "[wave-w8-dev-trial {} s={:.1}] guard={}/{} (W={} L={} net={:+} p1={:.4} p2={:.4} | win_on_miss={:.1}% loss_on_pass={:.1}%) install={}/{} ({:.1}%) oof={}/200 (gross={}) frob={:.3} nll={:.3}->{:.3} (drop={:.1}% rel_err={:.3})",
            cfg.arm,
            scale,
            guard_summary.solved,
            guard_summary.total,
            paired.n10_wins,
            paired.n01_losses,
            paired.net_diff,
            paired.mcnemar_p1,
            paired.mcnemar_p2,
            win_rate_on_g0_misses * 100.0,
            loss_rate_on_g0_passes * 100.0,
            inst_summary.solved,
            inst_summary.total,
            inst_summary.pass_rate * 100.0,
            oof_solved,
            oof_gross_losses,
            merge_rep.total_bf16_delta_frob,
            miss_pre_nll,
            miss_post_nll,
            miss_nll_drop_frac * 100.0,
            rel_merge_err,
        );

        scale_reports.insert(
            scale_key.to_string(),
            json!({
                "merge_scale": scale,
                "delta_frob": merge_rep.total_bf16_delta_frob,
                "miss_post_nll": miss_post_nll,
                "miss_nll_drop_frac": miss_nll_drop_frac,
                "rel_merge_err": if rel_merge_err.is_finite() { json!(rel_merge_err) } else { Value::Null },
                "pass_post_nll": pass_post_nll_opt,
                "oof_200": {
                    "solved": oof_solved,
                    "gross_losses": oof_gross_losses,
                    "net_delta": oof_net_delta,
                    "gpu_secs": oof_secs,
                },
                "dev_guard_128": {
                    "solved": guard_summary.solved,
                    "total": guard_summary.total,
                    "pass_rate": guard_summary.pass_rate,
                    "wins": paired.n10_wins,
                    "losses": paired.n01_losses,
                    "net_diff": paired.net_diff,
                    "mcnemar_p1": paired.mcnemar_p1,
                    "mcnemar_p2": paired.mcnemar_p2,
                    "win_rate_on_g0_misses": win_rate_on_g0_misses,
                    "loss_rate_on_g0_passes": loss_rate_on_g0_passes,
                    "paired_stats": paired,
                    "three_state_transition": transition_3x3,
                    "family_breadth": family_breadth,
                    "summary": guard_summary,
                },
                "exposed_install": {
                    "solved": inst_summary.solved,
                    "total": inst_summary.total,
                    "pass_rate": inst_summary.pass_rate,
                    "summary": inst_summary,
                },
                "timings": {
                    "merge_secs": merge_secs,
                    "post_nll_secs": post_nll_secs,
                    "oof_gpu_secs": oof_secs,
                    "guard_gpu_secs": guard_summary.active_gpu_secs,
                    "guard_cpu_secs": guard_summary.cpu_verify_secs,
                    "install_gpu_secs": inst_summary.active_gpu_secs,
                    "install_cpu_secs": inst_summary.cpu_verify_secs,
                },
            }),
        );
    }

    // Restore base weights cleanly before exit.
    model
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("final restore base_snap: {e}"))?;

    let wall_secs = t_total.elapsed().as_secs_f64();

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w8-dev-trial/1",
        "scope": "DEV_ONLY_ZERO_EVAL_FRESH_TOUCH",
        "arm": cfg.arm,
        "provenance": {
            "spec_sha256": spec_sha,
            "git_commit": git_commit,
            "git_tree_clean": git_tree_clean,
            "binary_sha256": binary_sha,
            "base_weights_sha256": base_sha,
            "tokenizer_sha256": tok_sha,
            "dev_train_pool_sha256": dev_train_pool_sha,
            "dev_guard_128_pool_sha256": dev_guard_pool_sha,
            "dev_guard_128_seed_base": W8_DEV_GUARD_128_SEED_BASE,
            "dev_guard_128_salt": W8_DEV_GUARD_128_SALT,
        },
        "data": {
            "exposed_40_task_ids": exposed.iter().map(|r| r.task_id.as_str()).collect::<Vec<_>>(),
            "all_g0_passing_count": all_g0_passing.len(),
            "pass_40_task_ids": pass_40.iter().map(|r| r.task_id.as_str()).collect::<Vec<_>>(),
            "pass_40_strata_counts": pass_strata_counts,
            "pass_40_unique_strata": pass_strata_counts.len(),
            "replay_self_count": replay_samples.len(),
            "max_train_seq_len_observed": max_seq_observed,
            "slot_schedule_len": slot_schedule.len(),
        },
        "lora_train": {
            "layer_start": lc.layer_start,
            "layer_end": lc.layer_end,
            "rank": lc.rank,
            "alpha": lc.alpha,
            "lr": lc.lr,
            "min_lr": lc.min_lr,
            "grad_accum_steps": lc.grad_accum_steps,
            "max_steps": lc.max_steps,
            "seed": lc.lora_init_seed,
            "optimizer_updates": train_rep.optimizer_updates,
            "total_samples_processed": train_rep.total_samples_processed,
            "total_masked_tokens_processed": train_rep.total_masked_tokens_processed,
            "miss_pre_nll": miss_pre_nll,
            "miss_lora_nll": miss_lora_nll,
            "pass_pre_nll": pass_pre_nll_opt,
            "pass_lora_nll": pass_lora_nll_opt,
            "train_secs": train_secs,
            "lora_nll_secs": lora_nll_secs,
        },
        "g0_base": {
            "oof_200_solved": base_oof_solved,
            "oof_200_gpu_secs": base_oof_secs,
            "dev_guard_128_solved": guard_g0_passes,
            "dev_guard_128_passes": guard_g0_passes,
            "dev_guard_128_misses": guard_g0_misses,
            "dev_guard_128_per_family": guard_g0_summary.per_family,
            "dev_guard_128_error_histogram": guard_g0_summary.error_histogram,
            "dev_guard_128_summary": guard_g0_summary,
        },
        "scales": scale_reports,
        "timings": {
            "load_secs": load_secs,
            "pca_secs": pca_secs,
            "replay_secs": replay_secs,
            "cache_secs": cache_secs,
            "train_secs": train_secs,
            "wall_secs": wall_secs,
        },
    }));

    if let Some(p) = cfg.out_path.parent()
        && !p.as_os_str().is_empty()
    {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;

    Ok(report)
}

// ===========================================================================
// CPU Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_rsi_w7::{
        DEFAULT_W7_SPEC_PATH, W7Spec, build_w7_calib_64, build_w7_dev_smoke, build_w7_dev_train,
    };

    #[test]
    fn test_w8_interleaved_schedule_counts() {
        let sched_cr = build_w8_slot_schedule("coding_replay", 40, 40, 16)
            .expect("build coding_replay schedule");
        let sched_cf = build_w8_slot_schedule("zero_pass_cf", 40, 40, 16)
            .expect("build zero_pass_cf schedule");
        assert_eq!(
            sched_cr, sched_cf,
            "zero_pass_cf must use exact same 224-slot schedule as coding_replay"
        );
        assert_eq!(sched_cr.len(), 224);

        let mut counts = [0usize; 96];
        let mut total_miss = 0usize;
        let mut total_pass = 0usize;
        let mut total_chat = 0usize;
        for &idx in &sched_cr {
            counts[idx] += 1;
            if idx < 40 {
                total_miss += 1;
            } else if idx < 80 {
                total_pass += 1;
            } else {
                total_chat += 1;
            }
        }
        assert_eq!(total_miss, 80, "expected 80 miss slots");
        assert_eq!(total_pass, 80, "expected 80 pass slots");
        assert_eq!(total_chat, 64, "expected 64 chat slots");

        for (i, &c) in counts[0..40].iter().enumerate() {
            assert_eq!(c, 2, "miss {i} should appear exactly 2x");
        }
        for (i, &c) in counts[40..80].iter().enumerate() {
            assert_eq!(c, 2, "pass {i} should appear exactly 2x");
        }
        for (i, &c) in counts[80..96].iter().enumerate() {
            assert_eq!(c, 4, "chat {i} should appear exactly 4x");
        }

        // Verify per-window interleaving and zero chat-only windows.
        for (w, chunk) in sched_cr.chunks_exact(8).enumerate() {
            let wm = chunk.iter().filter(|&&x| x < 40).count();
            let wp = chunk.iter().filter(|&&x| (40..80).contains(&x)).count();
            let wc = chunk.iter().filter(|&&x| x >= 80).count();
            assert!(wm > 0 && wp > 0, "window {w} must contain miss and pass");
            assert_ne!(wc, 8, "window {w} must not be chat-only");
            if w % 7 < 6 {
                assert_eq!((wm, wp, wc), (3, 3, 2), "window {w} pattern mismatch");
            } else {
                assert_eq!((wm, wp, wc), (2, 2, 4), "window {w} tail pattern mismatch");
            }
        }

        // Verify w7_orig baseline schedule too.
        let sched_orig =
            build_w8_slot_schedule("w7_orig", 40, 0, 16).expect("build w7_orig schedule");
        assert_eq!(sched_orig.len(), 224);
        for (k, &idx) in sched_orig.iter().enumerate() {
            assert_eq!(idx, k % 56);
        }
    }

    #[test]
    fn test_w8_dev_guard_128_structure_and_disjointness() {
        let guard = build_w8_dev_guard_128();
        assert_eq!(guard.len(), 128);

        let mut per_fam: BTreeMap<&str, usize> = BTreeMap::new();
        let mut per_stratum: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        let mut guard_ids: BTreeSet<&str> = BTreeSet::new();
        let mut guard_specs: BTreeSet<(&str, &str)> = BTreeSet::new();

        for t in &guard {
            assert!(
                !t.struct_key.is_ood_struct(),
                "DEV_GUARD_128 must use matched pairs only"
            );
            *per_fam.entry(t.family.code()).or_insert(0) += 1;
            *per_stratum
                .entry((t.family.code(), t.sig_class.as_str()))
                .or_insert(0) += 1;
            assert!(guard_ids.insert(t.id.as_str()), "duplicate guard task id");
            assert!(
                guard_specs.insert((t.signature.as_str(), t.spec_bullets.as_str())),
                "duplicate guard spec"
            );
        }
        assert_eq!(per_fam.len(), 8);
        for (&fam, &cnt) in &per_fam {
            assert_eq!(cnt, 16, "family {fam} should have 16 tasks");
        }
        assert_eq!(per_stratum.len(), 16);
        for (&(fam, sig), &cnt) in &per_stratum {
            assert_eq!(cnt, 8, "stratum {fam}/{sig} should have 8 tasks");
        }

        // Verify strict disjointness from W7 DEV splits (DEV_SMOKE, CALIB_64, DEV_TRAIN).
        let manifest_rel = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/prereg/sprint23_wave_w7_rustcore8_spec.json");
        let spec_path = if manifest_rel.exists() {
            manifest_rel
        } else {
            PathBuf::from(DEFAULT_W7_SPEC_PATH)
        };
        let (spec, _) = W7Spec::load(&spec_path).expect("load W7 spec");
        for dev_pool in [
            build_w7_dev_smoke(&spec),
            build_w7_calib_64(&spec),
            build_w7_dev_train(&spec),
        ] {
            for t in &dev_pool {
                assert!(
                    !guard_ids.contains(t.id.as_str()),
                    "guard id overlaps DEV pool: {}",
                    t.id
                );
                assert!(
                    !guard_specs.contains(&(t.signature.as_str(), t.spec_bullets.as_str())),
                    "guard spec overlaps DEV pool: {}",
                    t.id
                );
            }
        }
    }

    #[test]
    fn test_select_pass_40_stratified_rev6_distribution() {
        // Exact Rev 6 passing distribution across 16 (family, sig_class) strata = 87 rows.
        let dist: [(&str, &str, usize); 16] = [
            ("F01", "F01_sigA", 8),
            ("F01", "F01_sigB", 4),
            ("F02", "F02_sigA", 5),
            ("F02", "F02_sigB", 10),
            ("F03", "F03_sigA", 7),
            ("F03", "F03_sigB", 4),
            ("F04", "F04_sigA", 7),
            ("F04", "F04_sigB", 5),
            ("F05", "F05_sigA", 9),
            ("F05", "F05_sigB", 4),
            ("F06", "F06_sigA", 1),
            ("F06", "F06_sigB", 1),
            ("F07", "F07_sigA", 1),
            ("F07", "F07_sigB", 1),
            ("F08", "F08_sigA", 10),
            ("F08", "F08_sigB", 10),
        ];
        let mut rows = Vec::new();
        for (fam, sig, cnt) in dist {
            for k in 0..cnt {
                rows.push(W7TaskEvalRow {
                    task_id: format!("w7_dev_{fam}_{sig}_{k:02}"),
                    split: "dev_train".to_string(),
                    family: fam.to_string(),
                    sig_class: sig.to_string(),
                    struct_key: "s0_c0_x2".to_string(),
                    cell_key: format!("{fam}:s0_c0_x2"),
                    is_ood_struct: false,
                    passed: true,
                    error_code: "OK".to_string(),
                    pub_passed: 6,
                    hid_passed: 14,
                    hidden_executed: true,
                    nonce_attested: true,
                    prompt_tokens: 900,
                    generated_tokens: 100,
                    raw_token_ids: vec![73594, 35788, 198, 73594],
                    stop_reason: "RustFence".to_string(),
                    length_stopped: false,
                    forbidden_think_token_count: 0,
                    unexpected_special_token_count: 0,
                    has_fenced_rust_block: true,
                    verify_detail: "OK".to_string(),
                });
            }
        }
        assert_eq!(rows.len(), 87);

        let sel_fwd = select_pass_40_stratified(&rows, 40).expect("select pass_40 forward");
        let mut rev = rows.clone();
        rev.reverse();
        let sel_rev = select_pass_40_stratified(&rev, 40).expect("select pass_40 reversed");
        assert_eq!(sel_fwd.len(), 40);
        assert_eq!(
            sel_fwd
                .iter()
                .map(|r| r.task_id.as_str())
                .collect::<Vec<_>>(),
            sel_rev
                .iter()
                .map(|r| r.task_id.as_str())
                .collect::<Vec<_>>(),
            "stratified pass_40 selection must be order-independent"
        );

        let mut per_stratum: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        for r in &sel_fwd {
            *per_stratum
                .entry((r.family.as_str(), r.sig_class.as_str()))
                .or_insert(0) += 1;
        }
        assert_eq!(per_stratum.len(), 16, "all 16 strata must be represented");
        assert_eq!(per_stratum[&("F06", "F06_sigA")], 1);
        assert_eq!(per_stratum[&("F06", "F06_sigB")], 1);
        assert_eq!(per_stratum[&("F07", "F07_sigA")], 1);
        assert_eq!(per_stratum[&("F07", "F07_sigB")], 1);
        for (fam, sig, cnt) in dist {
            if cnt >= 3 {
                assert_eq!(per_stratum[&(fam, sig)], 3);
            }
        }
    }

    #[test]
    fn test_load_live_rev6_shards_pass_40_if_present() {
        let base =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/evidence/wave_w7_rev6");
        let shards = vec![
            base.join("stage2a_shard0.json"),
            base.join("stage2a_shard1.json"),
            base.join("stage2a_shard2.json"),
        ];
        if !shards.iter().all(|p| p.exists()) {
            return;
        }
        let passing = load_stage2a_passing_rows(&shards).expect("load live rev6 shards");
        assert_eq!(passing.len(), 87, "expected 87 passing rows in rev6 shards");
        let pass_40 = select_pass_40_stratified(&passing, 40).expect("select pass_40 from rev6");
        assert_eq!(pass_40.len(), 40);
        let strata: BTreeSet<(&str, &str)> = pass_40
            .iter()
            .map(|r| (r.family.as_str(), r.sig_class.as_str()))
            .collect();
        assert_eq!(strata.len(), 16, "all 16 family x sig strata represented");
    }
}
