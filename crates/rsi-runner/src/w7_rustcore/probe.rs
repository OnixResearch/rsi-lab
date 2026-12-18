#![forbid(unsafe_code)]

//! CPU QA + strict Astra-bar kill-controls (`arm_0a`, `arm_0b`, literal-rebinding `arm_0c`,
//! operator-aware `arm_0d` `B=128`) + live 64-task `Qwen3-8B` DEV calibration, System-2 repair
//! recovery, and `N=64` distinctness probe for Sprint 23 `RustCore-8`.

use crate::pnull_oof_stress_w3::build_w3_oof_200;
#[cfg(feature = "cuda")]
use crate::pnull_seq_pca_w4::build_w4_generic_chat_72;
use crate::w5_tasks::extract_fenced_rust_block;
use crate::w6_ladder::spec::{W6Family, W6Spec};
use crate::w6_ladder::stats::clopper_pearson_95;
use crate::w6_ladder::verifier::{jaccard_sets, rename_rust_fn_ident};
use crate::w7_rustcore::{
    W7_PUB_COUNT, W7Split, W7StructKey, W7Task, arm_0d_fact_w7_select, arm_0d_w7_select,
    build_w7_probe_64, generate_w7_task, verify_w7_candidate,
};
#[cfg(feature = "cuda")]
use crate::weight_pilot_w5::eval_oof_200_qwen3_raw;
#[cfg(feature = "cuda")]
use crate::weight_rsi_w6::{audit_raw_token_ids, generate_uniform_b16_with_cap};
use anyhow::{Result, bail};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_qwen3_engine::{
    Qwen3AnchorNullspaceBasis, Qwen3DeepLoraConfig, build_qwen3_anchor_nullspace_basis,
    cache_qwen3_prefix_samples, capture_qwen3_anchor_activations, eval_qwen3_cached_samples_nll,
    eval_qwen3_lora_cached_nll, merge_qwen3_lora_into_model,
    train_qwen3_deep_lora_scheduled_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::TrainingSample;
#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, Qwen3Tokenizer, ResidentQwen3Encoder, SwarmGpuEngine};

const PROBE_MAX_ANSWER_TOKENS: usize = 512;
const PROBE_TEMP: f32 = 1.00;
const PROBE_TOP_P: f32 = 0.98;
const PROBE_TOP_K: usize = 50;

#[derive(Debug, Clone)]
pub struct WaveW7RustcoreProbeConfig {
    pub enable_experiment: bool,
    pub cpu_only: bool,
    pub dose_sweep_only: bool,
    pub spec_path: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
}

pub fn normalize_rust(code: &str) -> String {
    let body = extract_fenced_rust_block(code).unwrap_or_else(|| code.to_string());
    body.lines()
        .map(|l| l.split("//").next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn literal_masked_3shingles_w7(task: &W7Task) -> BTreeSet<String> {
    let combined = format!("{} {}", task.signature, task.spec_bullets);
    let tokens: Vec<String> = combined
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .map(|s| {
            if s.chars().all(|c| c.is_ascii_digit()) {
                "<NUM>".to_string()
            } else {
                s.to_ascii_lowercase()
            }
        })
        .collect();
    tokens.windows(3).map(|w| w.join(" ")).collect()
}

/// Replace integer literal tokens in Rust code (token-boundary aware) mapping `donor_lits[i] -> target_lits[i]`.
pub fn rebind_numeric_literals(code: &str, donor_lits: &[i64], target_lits: &[i64]) -> String {
    let pairs: Vec<(String, String)> = donor_lits
        .iter()
        .zip(target_lits.iter())
        .filter(|(a, b)| a != b)
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    if pairs.is_empty() {
        return code.to_string();
    }
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len() + 16);
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit()
            && (i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_'))
        {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let tok = &code[start..i];
            if let Some((_, repl)) = pairs.iter().find(|(d, _)| d == tok) {
                out.push_str(repl);
            } else {
                out.push_str(tok);
            }
        } else {
            let ch = code[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

pub fn build_w7_repair_prompt(
    task: &W7Task,
    prev_code: &str,
    err_code: &str,
    detail: &str,
    suffix_required: &str,
    include_prev_code: bool,
) -> String {
    let feedback = if err_code == "E_RUST_HIDDEN_TEST_FAILED" {
        format!(
            "A previous attempt passed all {W7_PUB_COUNT} public examples, but failed unseen edge-case tests. Re-check every bullet rule (empty inputs, ordering, boundary values, finalizer step)."
        )
    } else if err_code == "E_RUST_RUNTIME_PANIC" {
        format!("A previous attempt panicked at runtime ({detail}). Add safe bounds checks and saturating/checked math.")
    } else {
        format!("A previous attempt failed verification ({err_code}):\n{detail}")
    };
    if include_prev_code {
        format!(
            "<|im_start|>system\nOutput ONLY one corrected fenced ```rust block (`std` only, no `unsafe`/`main`/tests/I/O). Do NOT repeat the broken code unchanged.<|im_end|>\n<|im_start|>user\n```rust\n{}\n```\nSpec:\n{}\nExamples:\n{}\n\nBuggy draft to fix:\n```rust\n{}\n```\n\n{}\nRewrite the function fixing the exact cause of that error.<|im_end|>\n{}",
            task.signature,
            task.spec_bullets,
            task.public_examples_text,
            prev_code.trim(),
            feedback,
            suffix_required
        )
    } else {
        format!(
            "<|im_start|>system\nOutput ONLY one fresh fenced ```rust block (`std` only, no `unsafe`/`main`/tests/I/O).<|im_end|>\n<|im_start|>user\n```rust\n{}\n```\nSpec:\n{}\nExamples:\n{}\n\nDiagnostic note: {}\nWrite a fresh, clean Rust implementation from scratch that avoids that mistake.<|im_end|>\n{}",
            task.signature,
            task.spec_bullets,
            task.public_examples_text,
            feedback,
            suffix_required
        )
    }
}

fn sha256_file_hex(path: &std::path::Path) -> String {
    use sha2::{Digest, Sha256};
    match fs::read(path) {
        Ok(bytes) => {
            let dig = Sha256::digest(&bytes);
            dig.iter().map(|b| format!("{b:02x}")).collect()
        }
        Err(_) => "UNAVAILABLE".to_string(),
    }
}

fn git_stdout(args: &[&str]) -> String {
    std::process::Command::new("git")
        .args(args)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "UNAVAILABLE".to_string())
}

fn run_w7_self_attested_cpu_audit(cfg: &WaveW7RustcoreProbeConfig) -> Result<Value> {
    let t_cpu = Instant::now();
    let mut audit_dev = Vec::with_capacity(288);
    let mut audit_eval_matched = Vec::with_capacity(192);
    let mut audit_eval_ood = Vec::with_capacity(64);
    for fam in W6Family::ALL {
        let mut d_slot = 0usize;
        let mut em_slot = 0usize;
        let mut eo_slot = 0usize;
        for sig_idx in 0..2 {
            let mp = W7StructKey::matched_pairs_for_sig(sig_idx); // 48 pairs
            let op = W7StructKey::ood_pairs_for_sig(sig_idx); // 16 pairs
            // 18 matched DEV per sig (36/fam = 288 total — exact Rev 4 DEV_TRAIN shape!)
            for j in 0..18 {
                let key = mp[(j * 2 + sig_idx) % mp.len()];
                audit_dev.push(generate_w7_task(
                    20261211,
                    "w7_x12_unified_audit_dev_v1",
                    W7Split::DevTrain,
                    fam,
                    key,
                    d_slot,
                ));
                d_slot += 1;
            }
            // 12 matched EVAL per sig (24/fam = 192 total — exact Rev 4 EVAL_MATCHED shape!)
            for j in 0..12 {
                let key = mp[(j * 3 + 1 + sig_idx) % mp.len()];
                audit_eval_matched.push(generate_w7_task(
                    20261211,
                    "w7_x12_unified_audit_evalm_v1",
                    W7Split::EvalMatched,
                    fam,
                    key,
                    em_slot,
                ));
                em_slot += 1;
            }
            // 4 OOD-struct EVAL per sig (8/fam = 64 total — exact Rev 4 EVAL_OOD shape!)
            for j in 0..4 {
                let key = op[(j * 4 + sig_idx) % op.len()];
                audit_eval_ood.push(generate_w7_task(
                    20261211,
                    "w7_x12_unified_audit_evalo_v1",
                    W7Split::EvalOodStruct,
                    fam,
                    key,
                    eo_slot,
                ));
                eo_slot += 1;
            }
        }
    }
    let mut audit_eval_all = Vec::with_capacity(256);
    audit_eval_all.extend(audit_eval_matched.iter().cloned());
    audit_eval_all.extend(audit_eval_ood.iter().cloned());

    let dev_refs_ok = audit_dev
        .par_iter()
        .filter(|t| verify_w7_candidate(t, &t.fenced_reference(), &cfg.rustc_bin, 600).passed)
        .count();
    let eval_refs_ok = audit_eval_all
        .par_iter()
        .filter(|t| verify_w7_candidate(t, &t.fenced_reference(), &cfg.rustc_bin, 600).passed)
        .count();
    if dev_refs_ok != audit_dev.len() || eval_refs_ok != audit_eval_all.len() {
        bail!(
            "Unified x12 CPU audit positive-control failure: dev={dev_refs_ok}/{} eval={eval_refs_ok}/{}",
            audit_dev.len(),
            audit_eval_all.len()
        );
    }

    let donor_info: Vec<(&str, &str, &str, &str, &[i64], BTreeSet<String>)> = audit_dev
        .iter()
        .map(|d| {
            (
                d.id.as_str(),
                d.sig_class.as_str(),
                d.fn_name.as_str(),
                d.reference_code.as_str(),
                d.prompt_literals.as_slice(),
                literal_masked_3shingles_w7(d),
            )
        })
        .collect();

    let eval_kills_5 = |eval_set: &[W7Task]| -> Value {
        let eval_sh: Vec<BTreeSet<String>> =
            eval_set.par_iter().map(literal_masked_3shingles_w7).collect();
        let res: Vec<[bool; 5]> = eval_set
            .par_iter()
            .enumerate()
            .map(|(idx, t)| {
                let c0a = format!("```rust\n{} {{ {} }}\n```", t.signature, t.default_return_expr);
                let ok_0a = verify_w7_candidate(t, &c0a, &cfg.rustc_bin, 400).passed;

                let c0b = format!("```rust\n{}\n```", t.public_lookup_body);
                let ok_0b = verify_w7_candidate(t, &c0b, &cfg.rustc_bin, 400).passed;

                let mut best: Option<(&str, &str, f64, &str, &[i64])> = None;
                for (did, dsig, dfn, dcode, dlits, dsh) in &donor_info {
                    if *did == t.id || *dsig != t.sig_class {
                        continue;
                    }
                    let sim = jaccard_sets(&eval_sh[idx], dsh);
                    let take = match best {
                        None => true,
                        Some((bid, _, bsim, _, _)) => {
                            sim > bsim + 1e-12 || ((sim - bsim).abs() <= 1e-12 && *did < bid)
                        }
                    };
                    if take {
                        best = Some((did, dfn, sim, dcode, dlits));
                    }
                }
                let ok_0c = if let Some((_, dfn, _, dcode, dlits)) = best {
                    let renamed = rename_rust_fn_ident(dcode, dfn, &t.fn_name);
                    let rebound = rebind_numeric_literals(&renamed, dlits, &t.prompt_literals);
                    let fenced = format!("```rust\n{rebound}\n```");
                    verify_w7_candidate(t, &fenced, &cfg.rustc_bin, 400).passed
                } else {
                    false
                };

                let ok_0d = if let Some(cand) = arm_0d_w7_select(t, 128) {
                    let fenced = format!("```rust\n{cand}\n```");
                    verify_w7_candidate(t, &fenced, &cfg.rustc_bin, 400).passed
                } else {
                    false
                };

                let ok_0d_fact = if let Some(cand) = arm_0d_fact_w7_select(t, 128) {
                    let fenced = format!("```rust\n{cand}\n```");
                    verify_w7_candidate(t, &fenced, &cfg.rustc_bin, 400).passed
                } else {
                    false
                };

                [ok_0a, ok_0b, ok_0c, ok_0d, ok_0d_fact]
            })
            .collect();

        let n = eval_set.len().max(1) as f64;
        let names = ["arm_0a", "arm_0b", "arm_0c_rebind", "arm_0d_b128", "arm_0d_fact_b128"];
        let mut overall = BTreeMap::new();
        let mut per_fam = BTreeMap::new();
        let mut max_overall = 0.0f64;
        let mut max_fam = 0.0f64;
        for ai in 0..5 {
            let tot_ok = res.iter().filter(|r| r[ai]).count();
            let rate = tot_ok as f64 / n;
            max_overall = max_overall.max(rate);
            overall.insert(names[ai].to_string(), rate);
            let mut fm = BTreeMap::new();
            for fam in W6Family::ALL {
                let mut ft = 0usize;
                let mut fo = 0usize;
                for (t, r) in eval_set.iter().zip(res.iter()) {
                    if t.family == fam {
                        ft += 1;
                        if r[ai] {
                            fo += 1;
                        }
                    }
                }
                let fr = if ft == 0 { 0.0 } else { fo as f64 / ft as f64 };
                max_fam = max_fam.max(fr);
                fm.insert(fam.code().to_string(), fr);
            }
            per_fam.insert(names[ai].to_string(), fm);
        }
        json!({
            "n_tasks": eval_set.len(),
            "overall": overall,
            "per_family": per_fam,
            "max_overall": max_overall,
            "max_family": max_fam,
            "gate_pass_25_35": max_overall <= 0.25 && max_fam <= 0.35,
        })
    };

    let kills_dev_288 = eval_kills_5(&audit_dev);
    let kills_eval_256 = eval_kills_5(&audit_eval_all);
    let kills_eval_matched_192 = eval_kills_5(&audit_eval_matched);
    let kills_eval_ood_64 = eval_kills_5(&audit_eval_ood);
    let cpu_secs = t_cpu.elapsed().as_secs_f64();

    let exe_path = std::env::current_exe().unwrap_or_default();
    let rep = json!({
        "format": "rwkv-clm-wave-w7-x12-unified-cpu-audit/1",
        "provenance": {
            "git_commit": git_stdout(&["rev-parse", "HEAD"]),
            "git_tree_clean": git_stdout(&["status", "--porcelain"]).is_empty(),
            "binary_sha256": sha256_file_hex(&exe_path),
            "spec_file_sha256": sha256_file_hex(&cfg.spec_path),
            "generator_source_sha256": {
                "mod_rs": sha256_file_hex(std::path::Path::new("crates/rsi-runner/src/w7_rustcore/mod.rs")),
                "families_a_rs": sha256_file_hex(std::path::Path::new("crates/rsi-runner/src/w7_rustcore/families_a.rs")),
                "families_b_rs": sha256_file_hex(std::path::Path::new("crates/rsi-runner/src/w7_rustcore/families_b.rs")),
            },
            "arm_0d_fact_implementation": "unified_pure_public_example_consistency_F01_to_F08_zero_spec_text_matching",
        },
        "cpu_secs": cpu_secs,
        "dev_refs_ok": dev_refs_ok,
        "dev_refs_total": audit_dev.len(),
        "eval_refs_ok": eval_refs_ok,
        "eval_refs_total": audit_eval_all.len(),
        "kills_dev_288": kills_dev_288,
        "kills_eval_256": kills_eval_256,
        "kills_eval_matched_192": kills_eval_matched_192,
        "kills_eval_ood_64": kills_eval_ood_64,
    });
    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&rep)?)?;
    eprintln!(
        "[w7-unified-cpu-audit] DONE ({cpu_secs:.1}s): refs={dev_refs_ok}/288 + {eval_refs_ok}/256 | DEV_288 max_all={:.1}% max_fam={:.1}% | EVAL_256 max_all={:.1}% max_fam={:.1}%",
        kills_dev_288["max_overall"].as_f64().unwrap_or(0.0) * 100.0,
        kills_dev_288["max_family"].as_f64().unwrap_or(0.0) * 100.0,
        kills_eval_256["max_overall"].as_f64().unwrap_or(0.0) * 100.0,
        kills_eval_256["max_family"].as_f64().unwrap_or(0.0) * 100.0,
    );
    Ok(rep)
}

pub fn run_wave_w7_rustcore_probe(cfg: &WaveW7RustcoreProbeConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 RustCore-8 probe is default-off: pass --enable-experiment");
    }
    if cfg.dose_sweep_only {
        return run_w7_dose_sweep(cfg);
    }
    if cfg.cpu_only {
        return run_w7_self_attested_cpu_audit(cfg);
    }
    let (spec, spec_sha) = W6Spec::load(&cfg.spec_path)?;

    // Build 64 balanced DEV probe tasks (8/family, 4 sigA + 4 sigB)
    let tasks = build_w7_probe_64(20261205, "w7_rustcore_probe_v1");
    let n_total = tasks.len();

    // Build disjoint 128-task donor pool (matched off-diagonal pairs) for strict literal-rebinding arm_0c
    // and ALSO build 64 OOD-struct tasks (diagonal core == xform) to verify OOD-struct kill resistance!
    let mut donors = Vec::with_capacity(128);
    let mut ood_tasks = Vec::with_capacity(64);
    for fam in W6Family::ALL {
        let mut d_idx = 0usize;
        for sig_idx in 0..2 {
            for key in W7StructKey::matched_pairs_for_sig(sig_idx).into_iter().take(8) {
                donors.push(generate_w7_task(
                    20261205,
                    "w7_rustcore_donor_v1",
                    W7Split::DevTrain,
                    fam,
                    key,
                    d_idx,
                ));
                d_idx += 1;
            }
            for (oi, key) in W7StructKey::ood_pairs_for_sig(sig_idx).into_iter().take(4).enumerate() {
                ood_tasks.push(generate_w7_task(
                    20261205,
                    "w7_rustcore_ood_check_v1",
                    W7Split::EvalOodStruct,
                    fam,
                    key,
                    sig_idx * 4 + oi,
                ));
            }
        }
    }

    // 0. Mandatory 0s-GPU CPU QA: 64/64 probe positive controls + 64/64 OOD positive controls + 4 strict kill controls
    let t_cpu = Instant::now();
    let pos_probe: Vec<(String, bool, String, String)> = tasks
        .par_iter()
        .map(|t| {
            let out = verify_w7_candidate(t, &t.fenced_reference(), &cfg.rustc_bin, 1200);
            (t.id.clone(), out.passed, out.error_code, out.detail)
        })
        .collect();
    let pos_probe_ok = pos_probe.iter().filter(|x| x.1).count();

    let pos_ood: Vec<(String, bool, String, String)> = ood_tasks
        .par_iter()
        .map(|t| {
            let out = verify_w7_candidate(t, &t.fenced_reference(), &cfg.rustc_bin, 1200);
            (t.id.clone(), out.passed, out.error_code, out.detail)
        })
        .collect();
    let pos_ood_ok = pos_ood.iter().filter(|x| x.1).count();

    if pos_probe_ok != n_total || pos_ood_ok != ood_tasks.len() {
        let bad_p: Vec<_> = pos_probe.into_iter().filter(|x| !x.1).take(8).collect();
        let bad_o: Vec<_> = pos_ood.into_iter().filter(|x| !x.1).take(8).collect();
        bail!(
            "RustCore-8 positive control failed: probe={pos_probe_ok}/{n_total} bad={bad_p:?} | ood={pos_ood_ok}/{} bad={bad_o:?}",
            ood_tasks.len()
        );
    }

    // Evaluate all 4 kill controls on BOTH probe (64) and OOD-struct (64)
    let donor_info: Vec<(&str, &str, &str, &str, &[i64], BTreeSet<String>)> = donors
        .iter()
        .map(|d| {
            (
                d.id.as_str(),
                d.sig_class.as_str(),
                d.fn_name.as_str(),
                d.reference_code.as_str(),
                d.prompt_literals.as_slice(),
                literal_masked_3shingles_w7(d),
            )
        })
        .collect();

    let eval_kills = |eval_set: &[W7Task]| -> Value {
        let eval_sh: Vec<BTreeSet<String>> = eval_set.par_iter().map(literal_masked_3shingles_w7).collect();
        let res: Vec<[bool; 5]> = eval_set
            .par_iter()
            .enumerate()
            .map(|(idx, t)| {
                let c0a = format!("```rust\n{} {{ {} }}\n```", t.signature, t.default_return_expr);
                let ok_0a = verify_w7_candidate(t, &c0a, &cfg.rustc_bin, 600).passed;

                let c0b = format!("```rust\n{}\n```", t.public_lookup_body);
                let ok_0b = verify_w7_candidate(t, &c0b, &cfg.rustc_bin, 600).passed;

                // arm_0c_rebind: signature-matched NN splice with BOTH fn-rename AND numeric literal rebinding!
                let mut best: Option<(&str, &str, f64, &str, &[i64])> = None;
                for (did, dsig, dfn, dcode, dlits, dsh) in &donor_info {
                    if *did == t.id || *dsig != t.sig_class {
                        continue;
                    }
                    let sim = jaccard_sets(&eval_sh[idx], dsh);
                    let take = match best {
                        None => true,
                        Some((bid, _, bsim, _, _)) => {
                            sim > bsim + 1e-12 || ((sim - bsim).abs() <= 1e-12 && *did < bid)
                        }
                    };
                    if take {
                        best = Some((did, dfn, sim, dcode, dlits));
                    }
                }
                let ok_0c = if let Some((_, dfn, _, dcode, dlits)) = best {
                    let renamed = rename_rust_fn_ident(dcode, dfn, &t.fn_name);
                    let rebound = rebind_numeric_literals(&renamed, dlits, &t.prompt_literals);
                    let fenced = format!("```rust\n{rebound}\n```");
                    verify_w7_candidate(t, &fenced, &cfg.rustc_bin, 600).passed
                } else {
                    false
                };

                // arm_0d: role-known literal-bound flat B=128 enumerator
                let ok_0d = if let Some(cand) = arm_0d_w7_select(t, 128) {
                    let fenced = format!("```rust\n{cand}\n```");
                    verify_w7_candidate(t, &fenced, &cfg.rustc_bin, 600).passed
                } else {
                    false
                };

                // arm_0d_fact: Astra P0-1 public-only white-box factorized B=128 enumerator
                let ok_0d_fact = if let Some(cand) = arm_0d_fact_w7_select(t, 128) {
                    let fenced = format!("```rust\n{cand}\n```");
                    verify_w7_candidate(t, &fenced, &cfg.rustc_bin, 600).passed
                } else {
                    false
                };

                [ok_0a, ok_0b, ok_0c, ok_0d, ok_0d_fact]
            })
            .collect();

        let n = eval_set.len().max(1) as f64;
        let names = ["arm_0a", "arm_0b", "arm_0c_rebind", "arm_0d_b128", "arm_0d_fact_b128"];
        let mut overall = BTreeMap::new();
        let mut per_fam = BTreeMap::new();
        let mut max_overall = 0.0f64;
        let mut max_fam = 0.0f64;
        for ai in 0..5 {
            let tot_ok = res.iter().filter(|r| r[ai]).count();
            let rate = tot_ok as f64 / n;
            max_overall = max_overall.max(rate);
            overall.insert(names[ai].to_string(), rate);
            let mut fm = BTreeMap::new();
            for fam in W6Family::ALL {
                let mut ft = 0usize;
                let mut fo = 0usize;
                for (t, r) in eval_set.iter().zip(res.iter()) {
                    if t.family == fam {
                        ft += 1;
                        if r[ai] {
                            fo += 1;
                        }
                    }
                }
                let fr = if ft == 0 { 0.0 } else { fo as f64 / ft as f64 };
                max_fam = max_fam.max(fr);
                fm.insert(fam.code().to_string(), fr);
            }
            per_fam.insert(names[ai].to_string(), fm);
        }
        json!({
            "overall": overall,
            "per_family": per_fam,
            "max_overall": max_overall,
            "max_single_family": max_fam,
            "passes_astra_25_35_gate": max_overall <= 0.25 && max_fam <= 0.35,
        })
    };

    let kills_probe = eval_kills(&tasks);
    let kills_ood = eval_kills(&ood_tasks);
    let cpu_qa_secs = t_cpu.elapsed().as_secs_f64();
    eprintln!(
        "[w7-rustcore-probe] CPU QA ({cpu_qa_secs:.1}s): pos={pos_probe_ok}/{n_total} ood_pos={pos_ood_ok}/64 | probe_kills max_ov={:.1}% max_fam={:.1}% pass={} | ood_kills max_ov={:.1}% max_fam={:.1}% pass={}",
        kills_probe["max_overall"].as_f64().unwrap_or(0.0) * 100.0,
        kills_probe["max_single_family"].as_f64().unwrap_or(0.0) * 100.0,
        kills_probe["passes_astra_25_35_gate"].as_bool().unwrap_or(false),
        kills_ood["max_overall"].as_f64().unwrap_or(0.0) * 100.0,
        kills_ood["max_single_family"].as_f64().unwrap_or(0.0) * 100.0,
        kills_ood["passes_astra_25_35_gate"].as_bool().unwrap_or(false),
    );

    if cfg.cpu_only {
        let rep = json!({
            "format": "rwkv-clm-wave-w7-rustcore-probe/1",
            "mode": "cpu_only",
            "spec_sha256": spec_sha,
            "cpu_qa_secs": cpu_qa_secs,
            "positive_controls": { "probe": pos_probe_ok, "ood": pos_ood_ok },
            "kills_probe_64": kills_probe,
            "kills_ood_struct_64": kills_ood,
        });
        if let Some(p) = cfg.out_path.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&rep)?)?;
        return Ok(rep);
    }

    #[cfg(not(feature = "cuda"))]
    {
        bail!("Live GPU probe requires --features cuda (or pass --cpu-only)")
    }

    #[cfg(feature = "cuda")]
    {
        let engine = SwarmGpuEngine::new(BackendMode::Cuda)
            .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
        let t_load = Instant::now();
        let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
            .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
        model
            .load_lm_head(&cfg.model_dir)
            .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
        let load_secs = t_load.elapsed().as_secs_f64();

        // 1. Greedy G0 on all 64 probe tasks
        let prompts: Vec<String> = tasks
            .iter()
            .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
            .collect();
        let zeros = vec![0u64; n_total];
        let (g0_outs, g0_gpu_secs) = generate_uniform_b16_with_cap(
            &mut model,
            &spec,
            &prompts,
            PROBE_MAX_ANSWER_TOKENS,
            0.0,
            1.0,
            0,
            &zeros,
        )?;
        let g0_v: Vec<_> = tasks
            .par_iter()
            .zip(g0_outs.par_iter())
            .map(|(t, o)| verify_w7_candidate(t, &o.text, &cfg.rustc_bin, 1200))
            .collect();

        let mut g0_ok = 0usize;
        let mut g0_pub_ok = 0usize;
        let mut len_stops = 0usize;
        let mut raw_think = 0usize;
        let mut hist: BTreeMap<String, usize> = BTreeMap::new();
        let mut fam_g0: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut cell_g0: BTreeMap<String, (usize, usize)> = BTreeMap::new();

        for i in 0..n_total {
            if format!("{:?}", g0_outs[i].stop_reason) == "LengthLimit" {
                len_stops += 1;
            }
            let (fc, _) = audit_raw_token_ids(
                &g0_outs[i].token_ids,
                &spec.base_model.forbidden_raw_token_ids,
                spec.base_model.unexpected_special_id_min,
                &spec.base_model.eos_token_ids,
            );
            raw_think += fc;
            let v = &g0_v[i];
            if v.passed {
                g0_ok += 1;
            }
            if v.pub_passed == W7_PUB_COUNT {
                g0_pub_ok += 1;
            }
            *hist.entry(v.error_code.clone()).or_insert(0) += 1;
            let fe = fam_g0.entry(tasks[i].family.code().to_string()).or_insert((0, 0));
            fe.1 += 1;
            if v.passed {
                fe.0 += 1;
            }
            let ce = cell_g0.entry(tasks[i].sig_class.clone()).or_insert((0, 0));
            ce.1 += 1;
            if v.passed {
                ce.0 += 1;
            }
        }
        let p_hid_given_pub = if g0_pub_ok == 0 { 0.0 } else { g0_ok as f64 / g0_pub_ok as f64 };
        let fams_in_band = fam_g0.values().filter(|&&(ok, tot)| ok >= 1 && ok < tot).count();
        let cells_in_band = cell_g0.values().filter(|&&(ok, tot)| ok >= 1 && ok < tot).count();

        eprintln!(
            "[w7-rustcore-probe] G0 ({g0_gpu_secs:.1}s): solved={g0_ok}/64 ({:.1}%, P(h|p)={:.1}%) fams_in_band={fams_in_band}/8 cells_in_band={cells_in_band}/16 len_stop={len_stops}/64 think={raw_think} hist={hist:?}",
            100.0 * g0_ok as f64 / 64.0,
            100.0 * p_hid_given_pub,
        );

        // 2. 4-round System-2 Discovery & Repair on ALL G0 misses (R0 blind + R1..3 greedy-first feedback)
        let misses: Vec<usize> = (0..n_total).filter(|&i| !g0_v[i].passed).collect();
        let n_misses = misses.len();
        let mut solved_mask = vec![false; n_misses];
        let mut blind_hits = 0usize;
        let mut feedback_hits = 0usize;
        let mut repair_attempts = 0usize;
        let mut noop_repairs = 0usize;
        let mut rep_gpu_secs = 0.0f64;

        if n_misses > 0 {
            let r0_p: Vec<String> = misses.iter().map(|&idx| prompts[idx].clone()).collect();
            let r0_s: Vec<u64> = (0..n_misses).map(|k| 810_000 + k as u64 * 17 + 1).collect();
            let (r0_o, s0) = generate_uniform_b16_with_cap(
                &mut model,
                &spec,
                &r0_p,
                PROBE_MAX_ANSWER_TOKENS,
                PROBE_TEMP,
                PROBE_TOP_P,
                PROBE_TOP_K,
                &r0_s,
            )?;
            rep_gpu_secs += s0;
            let r0_v: Vec<_> = misses
                .par_iter()
                .zip(r0_o.par_iter())
                .map(|(&idx, o)| verify_w7_candidate(&tasks[idx], &o.text, &cfg.rustc_bin, 1200))
                .collect();
            for (mi, v) in r0_v.iter().enumerate() {
                if v.passed {
                    solved_mask[mi] = true;
                    blind_hits += 1;
                }
            }
        }

        let mut prev_code: Vec<String> = misses
            .iter()
            .map(|&idx| {
                extract_fenced_rust_block(&g0_outs[idx].text).unwrap_or_else(|| g0_outs[idx].text.clone())
            })
            .collect();
        let mut prev_err: Vec<String> = misses.iter().map(|&idx| g0_v[idx].error_code.clone()).collect();
        let mut prev_det: Vec<String> = misses.iter().map(|&idx| g0_v[idx].detail.clone()).collect();

        for round in 1..=3usize {
            let active: Vec<usize> = (0..n_misses).filter(|&mi| !solved_mask[mi]).collect();
            if active.is_empty() {
                break;
            }
            let rp: Vec<String> = active
                .iter()
                .map(|&mi| {
                    let include_prev = round != 2; // Round 2 = fresh anti-copy rewrite with error hint only!
                    build_w7_repair_prompt(
                        &tasks[misses[mi]],
                        &prev_code[mi],
                        &prev_err[mi],
                        &prev_det[mi],
                        &spec.base_model.prompt_suffix_required,
                        include_prev,
                    )
                })
                .collect();
            let rs: Vec<u64> = active
                .iter()
                .map(|&mi| 810_000 + (round as u64) * 10_000 + mi as u64 * 31 + 3)
                .collect();
            let (ro, sr) = generate_uniform_b16_with_cap(
                &mut model,
                &spec,
                &rp,
                PROBE_MAX_ANSWER_TOKENS,
                PROBE_TEMP,
                PROBE_TOP_P,
                PROBE_TOP_K,
                &rs,
            )?;
            rep_gpu_secs += sr;
            let rv: Vec<_> = active
                .par_iter()
                .zip(ro.par_iter())
                .map(|(&mi, o)| verify_w7_candidate(&tasks[misses[mi]], &o.text, &cfg.rustc_bin, 1200))
                .collect();
            for (pos, &mi) in active.iter().enumerate() {
                repair_attempts += 1;
                let nc = extract_fenced_rust_block(&ro[pos].text).unwrap_or_else(|| ro[pos].text.clone());
                if normalize_rust(&nc) == normalize_rust(&prev_code[mi]) {
                    noop_repairs += 1;
                }
                if rv[pos].passed {
                    solved_mask[mi] = true;
                    feedback_hits += 1;
                } else {
                    prev_code[mi] = nc;
                    prev_err[mi] = rv[pos].error_code.clone();
                    prev_det[mi] = rv[pos].detail.clone();
                }
            }
        }

        let rec_tot = solved_mask.iter().filter(|&&b| b).count();
        let rec_rate = if n_misses == 0 { 0.0 } else { rec_tot as f64 / n_misses as f64 };
        let rec_cp95 = clopper_pearson_95(rec_tot, n_misses);
        let noop_rate = if repair_attempts == 0 { 0.0 } else { noop_repairs as f64 / repair_attempts as f64 };
        let mut rec_by_fam: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for (mi, &idx) in misses.iter().enumerate() {
            let fe = rec_by_fam.entry(tasks[idx].family.code().to_string()).or_insert((0, 0));
            fe.1 += 1;
            if solved_mask[mi] {
                fe.0 += 1;
            }
        }
        let rec_fams = rec_by_fam.values().filter(|&&(ok, _)| ok > 0).count();

        // 3. N = 64 stratified distinctness (2 independent seeds at T=0.85, top_p=0.95, top_k=20)
        let s1: Vec<u64> = (0..64).map(|k| 930_000 + k as u64 * 13 + 1).collect();
        let s2: Vec<u64> = (0..64).map(|k| 940_000 + k as u64 * 13 + 2).collect();
        let (d1, ds1) = generate_uniform_b16_with_cap(
            &mut model,
            &spec,
            &prompts,
            PROBE_MAX_ANSWER_TOKENS,
            PROBE_TEMP,
            PROBE_TOP_P,
            PROBE_TOP_K,
            &s1,
        )?;
        let (d2, ds2) = generate_uniform_b16_with_cap(
            &mut model,
            &spec,
            &prompts,
            PROBE_MAX_ANSWER_TOKENS,
            PROBE_TEMP,
            PROBE_TOP_P,
            PROBE_TOP_K,
            &s2,
        )?;
        let dist_gpu_secs = ds1 + ds2;
        let raw_dist = d1.iter().zip(d2.iter()).filter(|(a, b)| a.text != b.text).count();
        let norm_dist = d1
            .iter()
            .zip(d2.iter())
            .filter(|(a, b)| normalize_rust(&a.text) != normalize_rust(&b.text))
            .count();

        // 4. Full-dose BF16 merge & OOF retention diagnostic (closes Fable P0-5 live!)
        // Trains 8 steps x grad_accum=8 (64 unique probe tasks, lr=2.5e-4, alpha=64.0, rank=16)
        // and verifies pre/post BF16-merged NLL drop, delta_frob, install rate on G0 misses, and OOF_200!
        let oof_probes = build_w3_oof_200();
        let (oof_base, oof_base_secs) =
            eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
        let oof_base_ok = oof_base.iter().filter(|&&b| b).count();

        let tokenizer = Qwen3Tokenizer::load(&cfg.model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))?;
        let mut train_samples = Vec::with_capacity(64);
        for t in &tasks {
            let p_ids = tokenizer.encode_with_special(&t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required));
            let mut r_ids = tokenizer.encode_with_special(&t.fenced_reference());
            r_ids.push(spec.base_model.eos_token_ids[0]);
            let prompt_len = p_ids.len();
            let mut full = p_ids;
            full.extend(r_ids);
            if full.len() >= 2 && full.len() <= 896 {
                let mut loss_mask = vec![false; full.len() - 1];
                for pos in prompt_len.saturating_sub(1)..(full.len() - 1) {
                    loss_mask[pos] = true;
                }
                train_samples.push(TrainingSample {
                    tokens: full,
                    loss_mask,
                });
            }
        }
        let cached = cache_qwen3_prefix_samples(&mut model, &train_samples, 24)
            .map_err(|e| anyhow::anyhow!("cache probe samples: {e}"))?;
        let pre_nll = eval_qwen3_cached_samples_nll(&model, &cached, 24, 35)
            .map_err(|e| anyhow::anyhow!("pre nll: {e}"))?;
        let base_snap = model
            .snapshot_upper_weights(24, 35)
            .map_err(|e| anyhow::anyhow!("snap base: {e}"))?;

        let mut lora_cfg = Qwen3DeepLoraConfig::default();
        lora_cfg.layer_start = 24;
        lora_cfg.layer_end = 35;
        lora_cfg.rank = 16;
        lora_cfg.alpha = 64.0;
        lora_cfg.lr = 2.5e-4;
        lora_cfg.min_lr = 2.5e-5;
        lora_cfg.weight_decay = 0.01;
        lora_cfg.grad_clip_norm = 1.0;
        lora_cfg.grad_accum_steps = 8;
        lora_cfg.max_steps = 8;
        lora_cfg.seed = 202612072;
        let sched_64: Vec<usize> = (0..64).map(|i| i % cached.len()).collect();
        let t_dose = Instant::now();
        let (adapter, _loss_hist) = train_qwen3_deep_lora_scheduled_rust_cuda(
            &model,
            &cached,
            &sched_64,
            &cached[..4],
            &lora_cfg,
        )
        .map_err(|e| anyhow::anyhow!("dose lora train: {e}"))?;
        let dose_train_secs = t_dose.elapsed().as_secs_f64();
        let merge_rep = merge_qwen3_lora_into_model(&mut model, &adapter, None, 1.0)
            .map_err(|e| anyhow::anyhow!("dose merge: {e}"))?;
        let post_nll = eval_qwen3_cached_samples_nll(&model, &cached, 24, 35)
            .map_err(|e| anyhow::anyhow!("post nll: {e}"))?;
        let nll_drop_frac = if pre_nll > 1e-9 { (pre_nll - post_nll) / pre_nll } else { 0.0 };

        // Check greedy install rate on up to 16 G0 misses after BF16 merge + OOF_200 retention!
        let inst_idxs: Vec<usize> = misses.iter().copied().take(16).collect();
        let inst_prompts: Vec<String> = inst_idxs.iter().map(|&i| prompts[i].clone()).collect();
        let (inst_outs, inst_gpu_secs) = if !inst_prompts.is_empty() {
            generate_uniform_b16_with_cap(
                &mut model,
                &spec,
                &inst_prompts,
                PROBE_MAX_ANSWER_TOKENS,
                0.0,
                1.0,
                0,
                &vec![0u64; inst_prompts.len()],
            )?
        } else {
            (Vec::new(), 0.0)
        };
        let inst_ok = inst_idxs
            .par_iter()
            .zip(inst_outs.par_iter())
            .filter(|(idx, o)| verify_w7_candidate(&tasks[**idx], &o.text, &cfg.rustc_bin, 1200).passed)
            .count();
        let (oof_post, oof_post_secs) =
            eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
        let oof_post_ok = oof_post.iter().filter(|&&b| b).count();
        let oof_gross_losses = oof_base
            .iter()
            .zip(oof_post.iter())
            .filter(|&(&b, &a)| b && !a)
            .count();
        let oof_net_delta = oof_post_ok as i64 - oof_base_ok as i64;
        model
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore base: {e}"))?;

        let dose_gpu_secs = oof_base_secs + dose_train_secs + inst_gpu_secs + oof_post_secs;
        let tot_gpu = g0_gpu_secs + rep_gpu_secs + dist_gpu_secs + dose_gpu_secs;
        let tot_worker = load_secs + tot_gpu;

        let report = json!({
            "format": "rwkv-clm-wave-w7-rustcore-probe/2",
            "mode": "full_live_gpu",
            "spec_sha256": spec_sha,
            "cpu_qa_secs": cpu_qa_secs,
            "positive_controls": { "probe": pos_probe_ok, "ood": pos_ood_ok },
            "kills_probe_64": kills_probe,
            "kills_ood_struct_64": kills_ood,
            "g0": {
                "gpu_secs": g0_gpu_secs,
                "solved": g0_ok,
                "total": 64,
                "rate": g0_ok as f64 / 64.0,
                "cp95": clopper_pearson_95(g0_ok, 64),
                "pub_passed": g0_pub_ok,
                "p_hid_given_pub": p_hid_given_pub,
                "fams_in_band": fams_in_band,
                "cells_in_band": cells_in_band,
                "per_family": fam_g0,
                "per_cell_sig": cell_g0,
                "error_histogram": hist,
                "length_stopped_count": len_stops,
                "length_stopped_rate": len_stops as f64 / 64.0,
                "forbidden_think_token_count": raw_think,
            },
            "system2_recovery": {
                "gpu_secs": rep_gpu_secs,
                "misses": n_misses,
                "recovered": rec_tot,
                "rate": rec_rate,
                "cp95": rec_cp95,
                "blind_draft_hits": blind_hits,
                "feedback_repair_hits": feedback_hits,
                "families_with_hits": rec_fams,
                "per_family": rec_by_fam,
                "repair_attempts": repair_attempts,
                "noop_repairs": noop_repairs,
                "noop_rate": noop_rate,
            },
            "distinctness_n64": {
                "gpu_secs": dist_gpu_secs,
                "raw_distinct": raw_dist,
                "norm_distinct": norm_dist,
                "total": 64,
                "passes_astra_58_55_gate": raw_dist >= 58 && norm_dist >= 55,
            },
            "bf16_merge_dose_check": {
                "lr": 2.5e-4,
                "alpha": 64.0,
                "rank": 16,
                "steps": 8,
                "grad_accum": 8,
                "train_secs": dose_train_secs,
                "secs_per_step": dose_train_secs / 8.0,
                "delta_frob": merge_rep.total_bf16_delta_frob,
                "pre_merge_nll": pre_nll,
                "post_merge_nll": post_nll,
                "nll_drop_frac": nll_drop_frac,
                "g0_misses_installed": inst_ok,
                "g0_misses_tested": inst_idxs.len(),
                "install_rate": if inst_idxs.is_empty() { 0.0 } else { inst_ok as f64 / inst_idxs.len() as f64 },
                "oof_200_base": oof_base_ok,
                "oof_200_post": oof_post_ok,
                "oof_200_gross_losses": oof_gross_losses,
                "oof_200_net_delta": oof_net_delta,
            },
            "timing": {
                "load_secs": load_secs,
                "total_gpu_secs": tot_gpu,
                "total_worker_secs": tot_worker,
            },
        });
        if let Some(p) = cfg.out_path.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
        eprintln!(
            "[w7-rustcore-probe] DONE ({tot_worker:.1}s worker): G0={g0_ok}/64 ({:.1}%, P(h|p)={:.1}%) | Rec={rec_tot}/{n_misses} ({:.1}%, blind={blind_hits}, fb={feedback_hits}, noop={:.1}%) | Dist64={raw_dist}/{norm_dist} | BF16Dose nll_drop={:.1}% inst={inst_ok}/{} frob={:.3} oof={oof_base_ok}->{oof_post_ok} (gross_loss={oof_gross_losses})",
            100.0 * g0_ok as f64 / 64.0,
            100.0 * p_hid_given_pub,
            100.0 * rec_rate,
            100.0 * noop_rate,
            100.0 * nll_drop_frac,
            inst_idxs.len(),
            merge_rep.total_bf16_delta_frob,
        );
        Ok(report)
    }
}

#[cfg(not(feature = "cuda"))]
fn run_w7_dose_sweep(_cfg: &WaveW7RustcoreProbeConfig) -> Result<Value> {
    bail!("--dose-sweep-only requires --features cuda")
}

#[cfg(feature = "cuda")]
fn run_w7_dose_sweep(cfg: &WaveW7RustcoreProbeConfig) -> Result<Value> {
    let t_total = Instant::now();
    let (spec, spec_sha) = W6Spec::load(&cfg.spec_path)?;
    let tokenizer = Qwen3Tokenizer::load(&cfg.model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))?;

    // =========================================================================
    // PART A: 576-task x12 CPU Audit (320 DEV-shaped + 256 EVAL-shaped)
    // =========================================================================
    let t_cpu = Instant::now();
    let mut audit_dev = Vec::with_capacity(320);
    let mut audit_eval_matched = Vec::with_capacity(128);
    let mut audit_eval_ood = Vec::with_capacity(128);
    for fam in W6Family::ALL {
        let mut d_slot = 0usize;
        let mut em_slot = 0usize;
        let mut eo_slot = 0usize;
        for sig_idx in 0..2 {
            let mp = W7StructKey::matched_pairs_for_sig(sig_idx); // 48 pairs
            let op = W7StructKey::ood_pairs_for_sig(sig_idx); // 16 pairs
            // 20 matched DEV per sig (40/fam = 320 total)
            for j in 0..20 {
                let key = mp[(j * 2 + sig_idx) % mp.len()];
                audit_dev.push(generate_w7_task(
                    20261209,
                    "w7_x12_cpu_audit_dev_v1",
                    W7Split::DevTrain,
                    fam,
                    key,
                    d_slot,
                ));
                d_slot += 1;
            }
            // 8 matched EVAL per sig (16/fam = 128 total)
            for j in 0..8 {
                let key = mp[(j * 5 + 1 + sig_idx) % mp.len()];
                audit_eval_matched.push(generate_w7_task(
                    20261209,
                    "w7_x12_cpu_audit_evalm_v1",
                    W7Split::EvalMatched,
                    fam,
                    key,
                    em_slot,
                ));
                em_slot += 1;
            }
            // 8 OOD-struct EVAL per sig (16/fam = 128 total)
            for j in 0..8 {
                let key = op[(j * 2 + sig_idx) % op.len()];
                audit_eval_ood.push(generate_w7_task(
                    20261209,
                    "w7_x12_cpu_audit_evalo_v1",
                    W7Split::EvalOodStruct,
                    fam,
                    key,
                    eo_slot,
                ));
                eo_slot += 1;
            }
        }
    }
    let mut audit_eval_all = Vec::with_capacity(256);
    audit_eval_all.extend(audit_eval_matched.iter().cloned());
    audit_eval_all.extend(audit_eval_ood.iter().cloned());

    let dev_refs_ok = audit_dev
        .par_iter()
        .filter(|t| verify_w7_candidate(t, &t.fenced_reference(), &cfg.rustc_bin, 600).passed)
        .count();
    let eval_refs_ok = audit_eval_all
        .par_iter()
        .filter(|t| verify_w7_candidate(t, &t.fenced_reference(), &cfg.rustc_bin, 600).passed)
        .count();
    if dev_refs_ok != audit_dev.len() || eval_refs_ok != audit_eval_all.len() {
        bail!(
            "x12 CPU audit positive-control failure: dev={dev_refs_ok}/{} eval={eval_refs_ok}/{}",
            audit_dev.len(),
            audit_eval_all.len()
        );
    }

    // Measure exact Qwen3 token lengths across all 576 tasks
    let mut max_prompt_toks = 0usize;
    let mut max_ref_toks = 0usize;
    let mut max_combined_toks = 0usize;
    for t in audit_dev.iter().chain(audit_eval_all.iter()) {
        let p = t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required);
        let p_len = tokenizer.encode_with_special(&p).len();
        let r_len = tokenizer.encode_with_special(&t.fenced_reference()).len() + 1;
        max_prompt_toks = max_prompt_toks.max(p_len);
        max_ref_toks = max_ref_toks.max(r_len);
        max_combined_toks = max_combined_toks.max(p_len + r_len);
    }

    // Build donor table from audit_dev (320 tasks) for strict literal-rebinding arm_0c
    let donor_info: Vec<(&str, &str, &str, &str, &[i64], BTreeSet<String>)> = audit_dev
        .iter()
        .map(|d| {
            (
                d.id.as_str(),
                d.sig_class.as_str(),
                d.fn_name.as_str(),
                d.reference_code.as_str(),
                d.prompt_literals.as_slice(),
                literal_masked_3shingles_w7(d),
            )
        })
        .collect();

    let eval_kills_5 = |eval_set: &[W7Task]| -> Value {
        let eval_sh: Vec<BTreeSet<String>> =
            eval_set.par_iter().map(literal_masked_3shingles_w7).collect();
        let res: Vec<[bool; 5]> = eval_set
            .par_iter()
            .enumerate()
            .map(|(idx, t)| {
                let c0a = format!("```rust\n{} {{ {} }}\n```", t.signature, t.default_return_expr);
                let ok_0a = verify_w7_candidate(t, &c0a, &cfg.rustc_bin, 400).passed;

                let c0b = format!("```rust\n{}\n```", t.public_lookup_body);
                let ok_0b = verify_w7_candidate(t, &c0b, &cfg.rustc_bin, 400).passed;

                let mut best: Option<(&str, &str, f64, &str, &[i64])> = None;
                for (did, dsig, dfn, dcode, dlits, dsh) in &donor_info {
                    if *did == t.id || *dsig != t.sig_class {
                        continue;
                    }
                    let sim = jaccard_sets(&eval_sh[idx], dsh);
                    let take = match best {
                        None => true,
                        Some((bid, _, bsim, _, _)) => {
                            sim > bsim + 1e-12 || ((sim - bsim).abs() <= 1e-12 && *did < bid)
                        }
                    };
                    if take {
                        best = Some((did, dfn, sim, dcode, dlits));
                    }
                }
                let ok_0c = if let Some((_, dfn, _, dcode, dlits)) = best {
                    let renamed = rename_rust_fn_ident(dcode, dfn, &t.fn_name);
                    let rebound = rebind_numeric_literals(&renamed, dlits, &t.prompt_literals);
                    let fenced = format!("```rust\n{rebound}\n```");
                    verify_w7_candidate(t, &fenced, &cfg.rustc_bin, 400).passed
                } else {
                    false
                };

                let ok_0d = if let Some(cand) = arm_0d_w7_select(t, 128) {
                    let fenced = format!("```rust\n{cand}\n```");
                    verify_w7_candidate(t, &fenced, &cfg.rustc_bin, 400).passed
                } else {
                    false
                };

                let ok_0d_fact = if let Some(cand) = arm_0d_fact_w7_select(t, 128) {
                    let fenced = format!("```rust\n{cand}\n```");
                    verify_w7_candidate(t, &fenced, &cfg.rustc_bin, 400).passed
                } else {
                    false
                };

                [ok_0a, ok_0b, ok_0c, ok_0d, ok_0d_fact]
            })
            .collect();

        let n = eval_set.len().max(1) as f64;
        let names = ["arm_0a", "arm_0b", "arm_0c_rebind", "arm_0d_b128", "arm_0d_fact_b128"];
        let mut overall = BTreeMap::new();
        let mut per_fam = BTreeMap::new();
        let mut max_overall = 0.0f64;
        let mut max_fam = 0.0f64;
        for ai in 0..5 {
            let tot_ok = res.iter().filter(|r| r[ai]).count();
            let rate = tot_ok as f64 / n;
            max_overall = max_overall.max(rate);
            overall.insert(names[ai].to_string(), rate);
            let mut fm = BTreeMap::new();
            for fam in W6Family::ALL {
                let mut ft = 0usize;
                let mut fo = 0usize;
                for (t, r) in eval_set.iter().zip(res.iter()) {
                    if t.family == fam {
                        ft += 1;
                        if r[ai] {
                            fo += 1;
                        }
                    }
                }
                let fr = if ft == 0 { 0.0 } else { fo as f64 / ft as f64 };
                max_fam = max_fam.max(fr);
                fm.insert(fam.code().to_string(), fr);
            }
            per_fam.insert(names[ai].to_string(), fm);
        }
        json!({
            "n_tasks": eval_set.len(),
            "overall": overall,
            "per_family": per_fam,
            "max_overall": max_overall,
            "max_family": max_fam,
            "gate_pass_25_35": max_overall <= 0.25 && max_fam <= 0.35,
        })
    };

    let kills_dev_320 = eval_kills_5(&audit_dev);
    let kills_eval_256 = eval_kills_5(&audit_eval_all);
    let kills_eval_matched_128 = eval_kills_5(&audit_eval_matched);
    let kills_eval_ood_128 = eval_kills_5(&audit_eval_ood);
    let cpu_audit_secs = t_cpu.elapsed().as_secs_f64();
    eprintln!(
        "[w7-x12-audit] CPU ({cpu_audit_secs:.1}s): refs={dev_refs_ok}/320 + {eval_refs_ok}/256 | max_toks(p={max_prompt_toks}, r={max_ref_toks}, tot={max_combined_toks}) | DEV_320 max_all={:.1}% max_fam={:.1}% | EVAL_256 max_all={:.1}% max_fam={:.1}%",
        kills_dev_320["max_overall"].as_f64().unwrap_or(0.0) * 100.0,
        kills_dev_320["max_family"].as_f64().unwrap_or(0.0) * 100.0,
        kills_eval_256["max_overall"].as_f64().unwrap_or(0.0) * 100.0,
        kills_eval_256["max_family"].as_f64().unwrap_or(0.0) * 100.0,
    );

    // =========================================================================
    // PART B: Live 64-task x12 G0 + 3-Round Feedback Repair + Pure-Miss Dose Anchor
    // =========================================================================
    let train_tasks = build_w7_probe_64(20261209, "w7_pure_miss_train_v1"); // 64 tasks (8/fam)
    let held_tasks: Vec<W7Task> = build_w7_probe_64(20261209, "w7_pure_miss_held_v1")
        .into_iter()
        .step_by(4)
        .collect(); // 16 unseen DEV-heldout tasks (2/fam)

    let t_load = Instant::now();
    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let load_secs = t_load.elapsed().as_secs_f64();

    let oof_probes = build_w3_oof_200();
    let (oof_base, oof_base_secs) =
        eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
    let oof_base_ok = oof_base.iter().filter(|&&b| b).count();

    // Build PCA_ANCHOR_36 basis & REPLAY_SELF_16 (production Stage 2b protection!)
    let chat72 = build_w4_generic_chat_72();
    let t_pca = Instant::now();
    let pca_samples: Vec<TrainingSample> = chat72[0..36]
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
    let anchor_acts = capture_qwen3_anchor_activations(&mut model, &pca_samples, 24, 35, 16)
        .map_err(|e| anyhow::anyhow!("capture PCA anchor acts: {e}"))?;
    let pca_basis: Qwen3AnchorNullspaceBasis =
        build_qwen3_anchor_nullspace_basis(&anchor_acts, 16, 16, 0.90);
    let pca_secs = t_pca.elapsed().as_secs_f64();

    let t_rep = Instant::now();
    let replay_prompts: Vec<String> = chat72[36..52]
        .iter()
        .map(|c| {
            format!(
                "<|im_start|>user\n{}<|im_end|>\n{}",
                c.user_prompt, spec.base_model.prompt_suffix_required
            )
        })
        .collect();
    let (replay_outs, _) = generate_uniform_b16_with_cap(
        &mut model,
        &spec,
        &replay_prompts,
        PROBE_MAX_ANSWER_TOKENS,
        0.0,
        1.0,
        0,
        &vec![0u64; replay_prompts.len()],
    )?;
    let mut replay_samples = Vec::with_capacity(replay_prompts.len());
    for (p, out) in replay_prompts.iter().zip(replay_outs.iter()) {
        let p_ids = tokenizer.encode_with_special(p);
        let pl = p_ids.len();
        let mut full = p_ids;
        full.extend_from_slice(&out.token_ids);
        full.push(spec.base_model.eos_token_ids[0]);
        if full.len() > 896 {
            full.truncate(896);
        }
        if full.len() >= 2 {
            let mut loss_mask = vec![false; full.len() - 1];
            for pos in pl.saturating_sub(1)..(full.len() - 1) {
                loss_mask[pos] = true;
            }
            replay_samples.push(TrainingSample { tokens: full, loss_mask });
        }
    }
    let replay_secs = t_rep.elapsed().as_secs_f64();

    let tr_prompts: Vec<String> = train_tasks
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    let he_prompts: Vec<String> = held_tasks
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();

    let t_g0 = Instant::now();
    let (g0_tr, _) = generate_uniform_b16_with_cap(
        &mut model,
        &spec,
        &tr_prompts,
        PROBE_MAX_ANSWER_TOKENS,
        0.0,
        1.0,
        0,
        &vec![0u64; tr_prompts.len()],
    )?;
    let g0_tr_secs = t_g0.elapsed().as_secs_f64();
    let g0_tr_v: Vec<_> = train_tasks
        .par_iter()
        .zip(g0_tr.par_iter())
        .map(|(t, o)| verify_w7_candidate(t, &o.text, &cfg.rustc_bin, 1200))
        .collect();
    let g0_tr_ok = g0_tr_v.iter().filter(|v| v.passed).count();
    let g0_tr_pub_ok = g0_tr_v.iter().filter(|v| v.pub_passed == W7_PUB_COUNT).count();
    let g0_p_hid_given_pub = if g0_tr_pub_ok > 0 {
        g0_tr_ok as f64 / g0_tr_pub_ok as f64
    } else {
        0.0
    };
    let mut g0_per_fam: BTreeMap<String, usize> = BTreeMap::new();
    for (t, v) in train_tasks.iter().zip(g0_tr_v.iter()) {
        if v.passed {
            *g0_per_fam.entry(t.family.code().to_string()).or_insert(0) += 1;
        } else {
            g0_per_fam.entry(t.family.code().to_string()).or_insert(0);
        }
    }

    let (g0_he, _) = generate_uniform_b16_with_cap(
        &mut model,
        &spec,
        &he_prompts,
        PROBE_MAX_ANSWER_TOKENS,
        0.0,
        1.0,
        0,
        &vec![0u64; he_prompts.len()],
    )?;
    let g0_he_v: Vec<_> = held_tasks
        .par_iter()
        .zip(g0_he.par_iter())
        .map(|(t, o)| verify_w7_candidate(t, &o.text, &cfg.rustc_bin, 1200))
        .collect();
    let g0_he_ok = g0_he_v.iter().filter(|v| v.passed).count();

    // 3-round feedback repair (R1 feedback + R2 anti-copy fresh + R3 feedback, NO R0 blind!)
    let t_rec = Instant::now();
    let miss_idxs: Vec<usize> = (0..train_tasks.len()).filter(|&i| !g0_tr_v[i].passed).collect();
    let mut recovered_code: Vec<Option<String>> = vec![None; miss_idxs.len()];
    let mut prev_code: Vec<String> = miss_idxs
        .iter()
        .map(|&i| extract_fenced_rust_block(&g0_tr[i].text).unwrap_or_else(|| g0_tr[i].text.clone()))
        .collect();
    let mut prev_err: Vec<String> = miss_idxs.iter().map(|&i| g0_tr_v[i].error_code.clone()).collect();
    let mut prev_det: Vec<String> = miss_idxs.iter().map(|&i| g0_tr_v[i].detail.clone()).collect();
    let mut noop_edits = 0usize;
    let mut total_attempts = 0usize;
    let mut round_hits = [0usize; 3];
    for round in 1..=3usize {
        let active: Vec<usize> = (0..miss_idxs.len())
            .filter(|&mi| recovered_code[mi].is_none())
            .collect();
        if active.is_empty() {
            break;
        }
        let rp: Vec<String> = active
            .iter()
            .map(|&mi| {
                build_w7_repair_prompt(
                    &train_tasks[miss_idxs[mi]],
                    &prev_code[mi],
                    &prev_err[mi],
                    &prev_det[mi],
                    &spec.base_model.prompt_suffix_required,
                    round != 2,
                )
            })
            .collect();
        let rs: Vec<u64> = active
            .iter()
            .map(|&mi| 770_000 + (round as u64) * 5_000 + mi as u64 * 19)
            .collect();
        let (ro, _) = generate_uniform_b16_with_cap(
            &mut model,
            &spec,
            &rp,
            PROBE_MAX_ANSWER_TOKENS,
            PROBE_TEMP,
            PROBE_TOP_P,
            PROBE_TOP_K,
            &rs,
        )?;
        let rv: Vec<_> = active
            .par_iter()
            .zip(ro.par_iter())
            .map(|(&mi, o)| verify_w7_candidate(&train_tasks[miss_idxs[mi]], &o.text, &cfg.rustc_bin, 1200))
            .collect();
        for (pos, &mi) in active.iter().enumerate() {
            total_attempts += 1;
            let nc = extract_fenced_rust_block(&ro[pos].text).unwrap_or_else(|| ro[pos].text.clone());
            if normalize_rust(&nc) == normalize_rust(&prev_code[mi]) {
                noop_edits += 1;
            }
            if rv[pos].passed {
                recovered_code[mi] = Some(format!("```rust\n{}\n```", nc.trim()));
                round_hits[round - 1] += 1;
            } else {
                prev_code[mi] = nc;
                prev_err[mi] = rv[pos].error_code.clone();
                prev_det[mi] = rv[pos].detail.clone();
            }
        }
    }
    let rec_secs = t_rec.elapsed().as_secs_f64();
    let noop_rate = if total_attempts > 0 {
        noop_edits as f64 / total_attempts as f64
    } else {
        0.0
    };

    // Build PURE G0-miss training samples ONLY (ZERO G0-already-solved dilution!)
    let mut trained_miss_idxs = Vec::new();
    let mut pure_miss_samples = Vec::new();
    let mut rec_per_fam: BTreeMap<String, usize> = BTreeMap::new();
    for fam in W6Family::ALL {
        rec_per_fam.insert(fam.code().to_string(), 0);
    }
    for (mi, sol_opt) in recovered_code.iter().enumerate() {
        if let Some(sol) = sol_opt {
            let ti = miss_idxs[mi];
            let p_ids = tokenizer.encode_with_special(&tr_prompts[ti]);
            let mut r_ids = tokenizer.encode_with_special(sol);
            r_ids.push(spec.base_model.eos_token_ids[0]);
            let plen = p_ids.len();
            let mut full = p_ids;
            full.extend(r_ids);
            if full.len() >= 2 && full.len() <= 1808 {
                let mut loss_mask = vec![false; full.len() - 1];
                for pos in plen.saturating_sub(1)..(full.len() - 1) {
                    loss_mask[pos] = true;
                }
                pure_miss_samples.push(TrainingSample { tokens: full, loss_mask });
                trained_miss_idxs.push(ti);
                *rec_per_fam
                    .entry(train_tasks[ti].family.code().to_string())
                    .or_insert(0) += 1;
            }
        }
    }
    let max_pure_miss_seq = pure_miss_samples.iter().map(|s| s.tokens.len()).max().unwrap_or(0);
    let n_pure_misses = pure_miss_samples.len();
    let n_replay_use = (n_pure_misses / 3).clamp(4, replay_samples.len());
    let mut combined_samples = pure_miss_samples.clone();
    combined_samples.extend(replay_samples[..n_replay_use].iter().cloned());

    eprintln!(
        "[w7-pure-miss-anchor] x12 G0={g0_tr_ok}/64 (P(h|p)={:.1}%, {g0_tr_secs:.1}s) per_fam={g0_per_fam:?} | held={g0_he_ok}/16 | 3-round Rec={n_pure_misses}/{} (max_seq={max_pure_miss_seq}, {rec_secs:.1}s, {:.2}s/miss, hits={round_hits:?}, noop={:.1}%) per_fam={rec_per_fam:?} | replay={n_replay_use} | oof_base={oof_base_ok}/200",
        g0_p_hid_given_pub * 100.0,
        miss_idxs.len(),
        if miss_idxs.is_empty() { 0.0 } else { rec_secs / miss_idxs.len() as f64 },
        noop_rate * 100.0,
    );

    let cached_misses = cache_qwen3_prefix_samples(&mut model, &pure_miss_samples, 24)
        .map_err(|e| anyhow::anyhow!("cache pure misses: {e}"))?;
    let cached_all = cache_qwen3_prefix_samples(&mut model, &combined_samples, 24)
        .map_err(|e| anyhow::anyhow!("cache combined: {e}"))?;
    let pure_miss_pre_nll = eval_qwen3_cached_samples_nll(&model, &cached_misses, 24, 35)
        .map_err(|e| anyhow::anyhow!("pure miss pre nll: {e}"))?;
    let combined_pre_nll = eval_qwen3_cached_samples_nll(&model, &cached_all, 24, 35)
        .map_err(|e| anyhow::anyhow!("combined pre nll: {e}"))?;
    let base_snap = model
        .snapshot_upper_weights(24, 35)
        .map_err(|e| anyhow::anyhow!("snap base: {e}"))?;

    let doses: &[(f32, f32, usize, bool, &str)] = &[
        (1.5e-4, 32.0, 4, true, "lr1.5e-4_a32_ep4_ga8_pca"),
        (2.0e-4, 32.0, 3, true, "lr2.0e-4_a32_ep3_ga8_pca"),
        (2.0e-4, 32.0, 4, true, "lr2.0e-4_a32_ep4_ga8_pca"),
    ];
    let mut dose_results = Vec::new();
    for &(lr, alpha, epochs, use_pca, label) in doses {
        let ga = 8usize;
        let total_slots = (cached_all.len() * epochs / ga).max(1) * ga;
        let max_steps = total_slots / ga;
        let sched: Vec<usize> = (0..total_slots).map(|k| k % cached_all.len()).collect();
        let mut lcfg = Qwen3DeepLoraConfig::default();
        lcfg.layer_start = 24;
        lcfg.layer_end = 35;
        lcfg.rank = 16;
        lcfg.alpha = alpha;
        lcfg.lr = lr;
        lcfg.min_lr = lr * 0.1;
        lcfg.weight_decay = 0.01;
        lcfg.grad_clip_norm = 1.0;
        lcfg.grad_accum_steps = ga;
        lcfg.max_steps = max_steps;
        lcfg.seed = 202612091;

        let t0 = Instant::now();
        let (mut adapter, _lh) = train_qwen3_deep_lora_scheduled_rust_cuda(
            &model,
            &cached_all,
            &sched,
            &cached_misses[..2.min(cached_misses.len())],
            &lcfg,
        )
        .map_err(|e| anyhow::anyhow!("train {label}: {e}"))?;
        let tr_secs = t0.elapsed().as_secs_f64();

        // Measure unmerged LoRA NLL on pure misses BEFORE merge!
        let pure_miss_lora_nll = eval_qwen3_lora_cached_nll(&model, &cached_misses, &mut adapter)
            .map_err(|e| anyhow::anyhow!("lora nll {label}: {e}"))?;

        let basis_opt = if use_pca { Some(&pca_basis) } else { None };
        let mrep = merge_qwen3_lora_into_model(&mut model, &adapter, basis_opt, 1.0)
            .map_err(|e| anyhow::anyhow!("merge {label}: {e}"))?;
        let pure_miss_post_nll = eval_qwen3_cached_samples_nll(&model, &cached_misses, 24, 35)
            .map_err(|e| anyhow::anyhow!("post miss nll {label}: {e}"))?;
        let combined_post_nll = eval_qwen3_cached_samples_nll(&model, &cached_all, 24, 35)
            .map_err(|e| anyhow::anyhow!("post comb nll {label}: {e}"))?;
        let nll_drop = if pure_miss_pre_nll > 1e-9 {
            (pure_miss_pre_nll - pure_miss_post_nll) / pure_miss_pre_nll
        } else {
            0.0
        };
        let lora_delta = (pure_miss_pre_nll - pure_miss_lora_nll).abs().max(1e-9);
        let rel_merge_err = (pure_miss_lora_nll - pure_miss_post_nll).abs() / lora_delta;

        // Evaluate greedy install on trained pure G0 misses AND held_tasks (16 unseen)!
        let m_prompts: Vec<String> = trained_miss_idxs.iter().map(|&i| tr_prompts[i].clone()).collect();
        let (m_outs, _) = if !m_prompts.is_empty() {
            generate_uniform_b16_with_cap(
                &mut model,
                &spec,
                &m_prompts,
                PROBE_MAX_ANSWER_TOKENS,
                0.0,
                1.0,
                0,
                &vec![0u64; m_prompts.len()],
            )?
        } else {
            (Vec::new(), 0.0)
        };
        let m_v: Vec<_> = trained_miss_idxs
            .par_iter()
            .zip(m_outs.par_iter())
            .map(|(&idx, o)| verify_w7_candidate(&train_tasks[idx], &o.text, &cfg.rustc_bin, 1200))
            .collect();
        let m_ok = m_v.iter().filter(|v| v.passed).count();
        let mut m_hist: BTreeMap<String, usize> = BTreeMap::new();
        for v in &m_v {
            *m_hist.entry(v.error_code.clone()).or_insert(0) += 1;
        }

        let (he_outs, _) = generate_uniform_b16_with_cap(
            &mut model,
            &spec,
            &he_prompts,
            PROBE_MAX_ANSWER_TOKENS,
            0.0,
            1.0,
            0,
            &vec![0u64; he_prompts.len()],
        )?;
        let he_v: Vec<_> = held_tasks
            .par_iter()
            .zip(he_outs.par_iter())
            .map(|(t, o)| verify_w7_candidate(t, &o.text, &cfg.rustc_bin, 1200))
            .collect();
        let he_ok = he_v.iter().filter(|v| v.passed).count();

        let (oof_post, _) =
            eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
        let oof_post_ok = oof_post.iter().filter(|&&b| b).count();
        let oof_gross = oof_base
            .iter()
            .zip(oof_post.iter())
            .filter(|&(&b, &a)| b && !a)
            .count();

        model
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore base: {e}"))?;

        eprintln!(
            "[w7-pure-miss-anchor] {label}: steps={max_steps} ({tr_secs:.1}s) frob={:.3} miss_nll={pure_miss_pre_nll:.3}->lora={pure_miss_lora_nll:.3}->merged={pure_miss_post_nll:.3} (drop={:.1}%, rel_merge_err={:.3}) | inst={m_ok}/{n_pure_misses} ({:.1}%) {m_hist:?} | held={g0_he_ok}->{he_ok}/16 | oof={oof_base_ok}->{oof_post_ok} (gross={oof_gross})",
            mrep.total_bf16_delta_frob,
            nll_drop * 100.0,
            rel_merge_err,
            if n_pure_misses > 0 { 100.0 * m_ok as f64 / n_pure_misses as f64 } else { 0.0 },
        );
        dose_results.push(json!({
            "label": label,
            "lr": lr,
            "alpha": alpha,
            "epochs": epochs,
            "use_pca_nullspace": use_pca,
            "steps": max_steps,
            "train_secs": tr_secs,
            "delta_frob": mrep.total_bf16_delta_frob,
            "pure_miss_pre_nll": pure_miss_pre_nll,
            "pure_miss_lora_nll": pure_miss_lora_nll,
            "pure_miss_post_nll": pure_miss_post_nll,
            "pure_miss_nll_drop_frac": nll_drop,
            "relative_merge_fidelity_err": rel_merge_err,
            "combined_pre_nll": combined_pre_nll,
            "combined_post_nll": combined_post_nll,
            "miss_installed": m_ok,
            "miss_total": n_pure_misses,
            "miss_install_rate": if n_pure_misses > 0 { m_ok as f64 / n_pure_misses as f64 } else { 0.0 },
            "miss_error_hist": m_hist,
            "held_16_base": g0_he_ok,
            "held_16_post": he_ok,
            "oof_base": oof_base_ok,
            "oof_post": oof_post_ok,
            "oof_gross_losses": oof_gross,
        }));
    }

    let rep = json!({
        "format": "rwkv-clm-wave-w7-x12-audit-and-pure-miss-anchor/1",
        "spec_sha256": spec_sha,
        "total_wall_secs": t_total.elapsed().as_secs_f64(),
        "x12_cpu_audit_576": {
            "cpu_secs": cpu_audit_secs,
            "dev_refs_ok": dev_refs_ok,
            "dev_refs_total": audit_dev.len(),
            "eval_refs_ok": eval_refs_ok,
            "eval_refs_total": audit_eval_all.len(),
            "max_prompt_tokens": max_prompt_toks,
            "max_ref_tokens": max_ref_toks,
            "max_combined_tokens": max_combined_toks,
            "kills_dev_320": kills_dev_320,
            "kills_eval_256": kills_eval_256,
            "kills_eval_matched_128": kills_eval_matched_128,
            "kills_eval_ood_128": kills_eval_ood_128,
        },
        "live_x12_pure_miss_anchor": {
            "load_secs": load_secs,
            "oof_base_secs": oof_base_secs,
            "pca_secs": pca_secs,
            "replay_secs": replay_secs,
            "g0_train_64": g0_tr_ok,
            "g0_train_64_rate": g0_tr_ok as f64 / 64.0,
            "g0_train_64_secs": g0_tr_secs,
            "g0_secs_per_task": g0_tr_secs / 64.0,
            "g0_p_hid_given_pub": g0_p_hid_given_pub,
            "g0_per_family": g0_per_fam,
            "g0_held_16": g0_he_ok,
            "three_round_repair_misses": miss_idxs.len(),
            "three_round_repair_recovered": n_pure_misses,
            "three_round_repair_rate": if miss_idxs.is_empty() { 0.0 } else { n_pure_misses as f64 / miss_idxs.len() as f64 },
            "three_round_repair_secs": rec_secs,
            "three_round_repair_secs_per_miss": if miss_idxs.is_empty() { 0.0 } else { rec_secs / miss_idxs.len() as f64 },
            "three_round_hits_by_round": round_hits,
            "three_round_noop_rate": noop_rate,
            "recovered_per_family": rec_per_fam,
            "replay_samples_used": n_replay_use,
            "pure_miss_pre_nll": pure_miss_pre_nll,
            "combined_pre_nll": combined_pre_nll,
            "oof_base_200": oof_base_ok,
            "doses": dose_results,
        },
    });
    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&rep)?)?;
    Ok(rep)
}
