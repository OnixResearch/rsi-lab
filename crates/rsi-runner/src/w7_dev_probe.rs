#![forbid(unsafe_code)]

//! Narrow DEV-only empirical calibration & recovery probe (`wave-w7-dev-probe`) on `gb10-node-3`
//! prior to Sprint 23 Wave `W7` Stage-0 preregistration.
//!
//! Zero training, zero `EVAL_FRESH` tasks, zero existing-campaign `α` spent.
//! Measures on 128 DEV tasks (`Half A` = exact W6 `CALIB_64` preset-0 functions with plain bullet
//! specs + 7 representative public examples / 16 hidden; `Half B` = 64 fresh `extra_boundary_guards=0`
//! tasks with plain bullet specs + 7 public / 16 hidden):
//! 1. `G0` greedy (`max_answer_tokens = 512`, `think = false`) pass rates, `P(hidden | public)`,
//!    16-cell (`8 families x 2 signatures`) coverage, and `Half B - Half A` dose response.
//! 2. 4-round System-2 recovery (`T = 0.85, top_p = 0.95, top_k = 20`): Round 0 blind-draft hits
//!    vs Rounds 1..3 greedy-first feedback repair hits, plus no-op repair rate and per-family breadth.
//! 3. `N = 64` stratified within-task distinctness (`Half B` x 2 independent seeds at `T = 0.85`).

use crate::w5_tasks::extract_fenced_rust_block;
use crate::w6_ladder::families::{W6Task, build_w6_dev_splits, generate_single_task};
use crate::w6_ladder::spec::{W6Family, W6KnobPreset, W6Spec, W6Split};
use crate::w6_ladder::stats::clopper_pearson_95;
use crate::w6_ladder::verifier::verify_w6_candidate_counts;
#[cfg(feature = "cuda")]
use crate::weight_rsi_w6::{audit_raw_token_ids, generate_uniform_b16_with_cap};
use anyhow::{Result, bail};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentQwen3Encoder, SwarmGpuEngine};

const PROBE_PROMOTE_N: usize = 4; // 3 original + 4 fixed adversarial = 7 public, 16 hidden (23 total)
const PROBE_PUB_EXPECTED: usize = 3 + PROBE_PROMOTE_N;
const PROBE_HID_EXPECTED: usize = 20 - PROBE_PROMOTE_N;
const PROBE_MAX_ANSWER_TOKENS: usize = 512;
const PROBE_TEMP: f32 = 0.85;
const PROBE_TOP_P: f32 = 0.95;
const PROBE_TOP_K: usize = 20;

#[derive(Debug, Clone)]
pub struct WaveW7DevProbeConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
}

fn normalize_rust(code: &str) -> String {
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

fn rewrite_spec_to_plain_bullets(task: &W6Task) -> String {
    let mut s = task.spec_prose.clone();
    // Fix exact wording traps caught in Sprint 22 W6 CALIB_64 audit
    s = s.replace(
        "unsigned 7-bit LEB128",
        "unsigned little-endian 7-bit LEB128 (LSB-first: place each byte's low 7 bits `b & 0x7f` at bit shifts `0, 7, 14, ...`; bit `0x80 == 1` means another byte follows)",
    );
    s = s.replace(
        "7-bit LEB128",
        "little-endian 7-bit LEB128 (LSB-first: emit low 7 bits first, setting `0x80` on every byte except the last)",
    );
    s = s.replace(
        "ZigZag-map `((v<<1)^(v>>63)) as u64`",
        "ZigZag-map signed `v: i64` via arithmetic shift `((v << 1) ^ (v >> 63)) as u64` (so `0->0, -1->1, 1->2, -2->3`)",
    );
    s = s.replace(
        "ZigZag `((v<<1)^(v>>63)) as u64`",
        "ZigZag signed `v: i64` via arithmetic shift `((v << 1) ^ (v >> 63)) as u64` (so `0->0, -1->1, 1->2, -2->3`)",
    );
    s = s.replace(
        "payload_byte_sum",
        "sum of ONLY the payload bytes inside each frame (do NOT include tag or len bytes in the sum)",
    );
    s = s.replace(
        "Byte-unstuff `buf` (`0xFF 0x00`->`0xFF`, `0xFF 0x01`->`0x00`, other/EOF `0xFF`->`None`)",
        "Scan `buf` byte-by-byte: any plain byte `!= 0xFF` passes through unchanged as its own byte value; ONLY byte `0xFF` starts a 2-byte escape (`0xFF 0x00` -> `0xFF`, `0xFF 0x01` -> `0x00`, any other second byte or trailing `0xFF` at EOF -> return `None`)",
    );
    if task.template_id.starts_with("F06_B") {
        s.push_str(" A trailing delimiter byte `d` produces a final empty field (kept or dropped per the zero-length rule).");
    }
    if task.template_id == "F08_A2_watermark" {
        s = s.replace(
            "positive credits gain `+",
            "for each credit (`d > 0`), add `d + ",
        );
        s = s.replace(
            "`, debits pay fee `",
            "` ONCE to `bal` (do NOT multiply); for each debit (`d <= 0`), add `d - ",
        );
        s = s.replace(
            "`, skipping overflow or `next<fl`.",
            "` to `bal` (i.e. `bal + d - fee`, checking overflow and skipping any posting whose `next < fl`).",
        );
    }
    if task.template_id == "F08_A1_acct_bal" {
        s = s.replace(
            "credits add `d+",
            "for `d > 0` add `d + ",
        );
        s = s.replace(
            "`, debits apply `d-",
            "` once; for `d <= 0` add `d - ",
        );
    }

    // Format into crisp bullet lines on sentence boundaries
    let mut bullets = Vec::new();
    for part in s.split(". ") {
        let trimmed = part.trim().trim_end_matches('.');
        if !trimmed.is_empty() {
            bullets.push(format!("- {trimmed}."));
        }
    }
    bullets.join("\n")
}

/// Promote the first `PROBE_PROMOTE_N` fixed adversarial assertions from `hidden_test_body` into
/// `public_test_body` and `public_examples_text` (total assertions unchanged: `7 + 16 = 23`).
fn render_w7_probe_task(mut task: W6Task) -> Result<W6Task> {
    let mut hid_pairs: Vec<(String, String)> = Vec::new();
    for line in task.hidden_test_body.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("if ") {
            if let Some(inner) = rest.strip_suffix("{h+=1;}") {
                if let Some((call_expr, exp_expr)) = inner.split_once("==") {
                    hid_pairs.push((call_expr.to_string(), exp_expr.to_string()));
                }
            }
        }
    }
    if hid_pairs.len() != 20 {
        bail!(
            "task {} expected 20 hidden assertions, parsed {}",
            task.id,
            hid_pairs.len()
        );
    }

    let promoted = &hid_pairs[0..PROBE_PROMOTE_N];
    let remaining = &hid_pairs[PROBE_PROMOTE_N..];

    // Append promoted assertions into public_test_body before trailing `p`
    let mut pub_lines: Vec<String> = task.public_test_body.lines().map(|l| l.to_string()).collect();
    if pub_lines.last().map(|s| s.trim()) == Some("p") {
        pub_lines.pop();
    }
    let mut pub_examples = task.public_examples_text.clone();
    for (offset, (c, e)) in promoted.iter().enumerate() {
        let idx = 3 + offset;
        pub_lines.push(format!(
            "{{let g={c};let x={e};if g==x{{p+=1;}}else{{println!(\"PUB_FAIL_DIAG:{idx}:{{:?}}:{{:?}}\",x,g);}}}}"
        ));
        pub_examples.push_str(&format!("\n{}. `{c}`==`{e}`", idx + 1));
    }
    pub_lines.push("p".to_string());
    task.public_test_body = pub_lines.join("\n");
    task.public_examples_text = pub_examples;

    let mut new_hid = String::from("let mut h=0;\n");
    for (c, e) in remaining {
        new_hid.push_str(&format!("if {c}=={e}{{h+=1;}}\n"));
    }
    new_hid.push_str("h");
    task.hidden_test_body = new_hid;
    task.spec_prose = rewrite_spec_to_plain_bullets(&task);
    Ok(task)
}

fn build_probe_repair_prompt(
    task: &W6Task,
    prev_code: &str,
    err_code: &str,
    detail: &str,
    suffix_required: &str,
) -> String {
    let feedback = if err_code == "E_RUST_HIDDEN_TEST_FAILED" {
        "Your function passed all 7 public examples, but failed unseen edge-case tests. Re-check every bullet rule (empty inputs, overflow/checked math, ordering, caps/limits, negative/zero boundaries) and return the corrected function.".to_string()
    } else if err_code == "E_RUST_RUNTIME_PANIC" {
        format!("Your function panicked at runtime ({detail}). Use checked/saturating math and safe bounds checks.")
    } else {
        format!("Verification error ({err_code}):\n{detail}")
    };
    format!(
        "<|im_start|>system\nOutput ONLY one corrected fenced ```rust block (`std` only, no `unsafe`/`main`/tests/I/O).<|im_end|>\n<|im_start|>user\n```rust\n{}\n```\nSpec:\n{}\nExamples:\n{}\n\nPrevious attempt:\n```rust\n{}\n```\n\n{}\nFix the bug and output ONLY the complete corrected fenced ```rust function.<|im_end|>\n{}",
        task.signature,
        task.spec_prose,
        task.public_examples_text,
        prev_code.trim(),
        feedback,
        suffix_required
    )
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w7_dev_probe(_cfg: &WaveW7DevProbeConfig) -> Result<Value> {
    bail!("wave-w7-dev-probe requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w7_dev_probe(cfg: &WaveW7DevProbeConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 DEV probe is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W6Spec::load(&cfg.spec_path)?;

    // Build Half A (exact W6 CALIB_64 preset 0 functions, extra_boundary_guards = 1)
    let dev_p0 = build_w6_dev_splits(&spec, 0)?;
    let half_a_raw: Vec<W6Task> = dev_p0
        .into_iter()
        .filter(|t| t.split == W6Split::Calib64)
        .collect();
    let half_a: Vec<W6Task> = half_a_raw
        .into_iter()
        .map(render_w7_probe_task)
        .collect::<Result<Vec<_>>>()?;

    // Build Half B (64 fresh DEV functions with extra_boundary_guards = 0, exact 1 per matched tuple)
    let preset_g0 = W6KnobPreset {
        index: 0,
        name: "w7_probe_half_b_guards0".to_string(),
        edge_complexity_tier: 0,
        extra_boundary_guards: 0,
        max_operand_scale: 500,
    };
    let matched = spec.matched_tuples();
    let mut half_b = Vec::with_capacity(64);
    for fam in W6Family::ALL {
        for (ti, &tup) in matched.iter().enumerate() {
            let t = generate_single_task(
                &spec,
                &preset_g0,
                W6Split::Calib64,
                fam,
                tup,
                ti,
                "w7_probe_half_b_v1",
            )?;
            half_b.push(render_w7_probe_task(t)?);
        }
    }

    let mut all_tasks: Vec<W6Task> = Vec::with_capacity(128);
    all_tasks.extend(half_a);
    all_tasks.extend(half_b);
    let n_total = all_tasks.len();

    // 0. Mandatory 0s-GPU 128/128 positive control check BEFORE loading model!
    let t_pos = Instant::now();
    let pos_results: Vec<(String, bool, String)> = all_tasks
        .par_iter()
        .map(|t| {
            let out = verify_w6_candidate_counts(
                t,
                &t.fenced_reference(),
                &cfg.rustc_bin,
                1200,
                PROBE_PUB_EXPECTED,
                PROBE_HID_EXPECTED,
            );
            (t.id.clone(), out.passed, out.error_code)
        })
        .collect();
    let pos_passed = pos_results.iter().filter(|x| x.1).count();
    let pos_cpu_secs = t_pos.elapsed().as_secs_f64();
    eprintln!(
        "[w7-dev-probe] CPU positive controls: {pos_passed}/{n_total} ({pos_cpu_secs:.1}s CPU)"
    );
    if pos_passed != n_total {
        let bad: Vec<_> = pos_results.into_iter().filter(|x| !x.1).take(10).collect();
        bail!("Positive control failed on probe tasks: {bad:?}");
    }

    // Load Qwen3-8B BF16 once
    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let load_secs = t_load.elapsed().as_secs_f64();

    // 1. Greedy G0 evaluation on all 128 tasks (max_answer_tokens = 512, think = false)
    let prompts: Vec<String> = all_tasks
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

    let g0_verifies: Vec<_> = all_tasks
        .par_iter()
        .zip(g0_outs.par_iter())
        .map(|(t, o)| {
            verify_w6_candidate_counts(
                t,
                &o.text,
                &cfg.rustc_bin,
                1200,
                PROBE_PUB_EXPECTED,
                PROBE_HID_EXPECTED,
            )
        })
        .collect();

    let mut len_stops = 0usize;
    let mut raw_think_toks = 0usize;
    let mut half_a_ok = 0usize;
    let mut half_b_ok = 0usize;
    let mut half_a_pub_ok = 0usize;
    let mut half_b_pub_ok = 0usize;
    let mut hist_a: BTreeMap<String, usize> = BTreeMap::new();
    let mut hist_b: BTreeMap<String, usize> = BTreeMap::new();
    let mut cell_g0: BTreeMap<String, (usize, usize)> = BTreeMap::new(); // sig_class -> (solved, total)
    let mut fam_g0: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for i in 0..n_total {
        let len_stop = format!("{:?}", g0_outs[i].stop_reason) == "LengthLimit";
        if len_stop {
            len_stops += 1;
        }
        let (f_cnt, _u_cnt) = audit_raw_token_ids(
            &g0_outs[i].token_ids,
            &spec.base_model.forbidden_raw_token_ids,
            spec.base_model.unexpected_special_id_min,
            &spec.base_model.eos_token_ids,
        );
        raw_think_toks += f_cnt;
        let v = &g0_verifies[i];
        let pub_full = v.pub_passed == PROBE_PUB_EXPECTED;
        if i < 64 {
            if v.passed {
                half_a_ok += 1;
            }
            if pub_full {
                half_a_pub_ok += 1;
            }
            *hist_a.entry(v.error_code.clone()).or_insert(0) += 1;
        } else {
            if v.passed {
                half_b_ok += 1;
            }
            if pub_full {
                half_b_pub_ok += 1;
            }
            *hist_b.entry(v.error_code.clone()).or_insert(0) += 1;
        }
        let ce = cell_g0.entry(all_tasks[i].sig_class.clone()).or_insert((0, 0));
        ce.1 += 1;
        if v.passed {
            ce.0 += 1;
        }
        let fe = fam_g0.entry(all_tasks[i].family.code().to_string()).or_insert((0, 0));
        fe.1 += 1;
        if v.passed {
            fe.0 += 1;
        }
    }
    let pooled_ok = half_a_ok + half_b_ok;
    let pooled_pub_ok = half_a_pub_ok + half_b_pub_ok;
    let p_hid_given_pub_a = if half_a_pub_ok == 0 { 0.0 } else { half_a_ok as f64 / half_a_pub_ok as f64 };
    let p_hid_given_pub_b = if half_b_pub_ok == 0 { 0.0 } else { half_b_ok as f64 / half_b_pub_ok as f64 };
    let p_hid_given_pub_all = if pooled_pub_ok == 0 { 0.0 } else { pooled_ok as f64 / pooled_pub_ok as f64 };
    let cells_in_band = cell_g0
        .values()
        .filter(|&&(ok, tot)| ok >= 1 && ok < tot)
        .count();

    eprintln!(
        "[w7-dev-probe] G0 ({g0_gpu_secs:.1}s): HalfA={half_a_ok}/64 ({:.1}%, P(h|p)={:.1}%) HalfB={half_b_ok}/64 ({:.1}%, P(h|p)={:.1}%) Pooled={pooled_ok}/128 ({:.1}%, P(h|p)={:.1}%) cells_in_band={cells_in_band}/16 len_stop={len_stops}/128 think={raw_think_toks}",
        100.0 * half_a_ok as f64 / 64.0,
        100.0 * p_hid_given_pub_a,
        100.0 * half_b_ok as f64 / 64.0,
        100.0 * p_hid_given_pub_b,
        100.0 * pooled_ok as f64 / 128.0,
        100.0 * p_hid_given_pub_all,
    );

    // 2. 4-round System-2 Discovery & Repair on ALL G0 misses (T=0.85, top_p=0.95, top_k=20)
    // Round 0 = blind sampled draft (measures blind hits separately)
    // Round 1 = feedback-guided repair starting directly from G0 greedy failure + exact feedback
    // Round 2..3 = feedback-guided repair chaining from previous repair failure
    let miss_indices: Vec<usize> = (0..n_total).filter(|&i| !g0_verifies[i].passed).collect();
    let n_misses = miss_indices.len();
    let mut solved_mask = vec![false; n_misses];
    let mut solved_round: Vec<Option<usize>> = vec![None; n_misses];
    let mut blind_hits = 0usize;
    let mut feedback_hits = 0usize;
    let mut repair_attempts_total = 0usize;
    let mut noop_repairs_total = 0usize;
    let mut rep_gpu_secs = 0.0f64;

    // Round 0: Blind sampled draft on all G0 misses
    if n_misses > 0 {
        let r0_prompts: Vec<String> = miss_indices.iter().map(|&idx| prompts[idx].clone()).collect();
        let r0_seeds: Vec<u64> = (0..n_misses).map(|k| 700_000 + k as u64 * 17 + 1).collect();
        let (r0_outs, s0) = generate_uniform_b16_with_cap(
            &mut model,
            &spec,
            &r0_prompts,
            PROBE_MAX_ANSWER_TOKENS,
            PROBE_TEMP,
            PROBE_TOP_P,
            PROBE_TOP_K,
            &r0_seeds,
        )?;
        rep_gpu_secs += s0;
        let r0_v: Vec<_> = miss_indices
            .par_iter()
            .zip(r0_outs.par_iter())
            .map(|(&idx, o)| {
                verify_w6_candidate_counts(
                    &all_tasks[idx],
                    &o.text,
                    &cfg.rustc_bin,
                    1200,
                    PROBE_PUB_EXPECTED,
                    PROBE_HID_EXPECTED,
                )
            })
            .collect();
        for (mi, v) in r0_v.iter().enumerate() {
            if v.passed {
                solved_mask[mi] = true;
                solved_round[mi] = Some(0);
                blind_hits += 1;
            }
        }
    }

    // Initialize repair state from G0 greedy failure (so Round 1 is greedy-first feedback repair!)
    let mut prev_code: Vec<String> = miss_indices
        .iter()
        .map(|&idx| {
            extract_fenced_rust_block(&g0_outs[idx].text).unwrap_or_else(|| g0_outs[idx].text.clone())
        })
        .collect();
    let mut prev_err: Vec<String> = miss_indices
        .iter()
        .map(|&idx| g0_verifies[idx].error_code.clone())
        .collect();
    let mut prev_detail: Vec<String> = miss_indices
        .iter()
        .map(|&idx| g0_verifies[idx].detail.clone())
        .collect();

    for round in 1..=3usize {
        let active: Vec<usize> = (0..n_misses).filter(|&mi| !solved_mask[mi]).collect();
        if active.is_empty() {
            break;
        }
        let r_prompts: Vec<String> = active
            .iter()
            .map(|&mi| {
                let idx = miss_indices[mi];
                build_probe_repair_prompt(
                    &all_tasks[idx],
                    &prev_code[mi],
                    &prev_err[mi],
                    &prev_detail[mi],
                    &spec.base_model.prompt_suffix_required,
                )
            })
            .collect();
        let r_seeds: Vec<u64> = active
            .iter()
            .map(|&mi| 700_000 + (round as u64) * 10_000 + mi as u64 * 31 + 3)
            .collect();
        let (r_outs, sr) = generate_uniform_b16_with_cap(
            &mut model,
            &spec,
            &r_prompts,
            PROBE_MAX_ANSWER_TOKENS,
            PROBE_TEMP,
            PROBE_TOP_P,
            PROBE_TOP_K,
            &r_seeds,
        )?;
        rep_gpu_secs += sr;
        let r_v: Vec<_> = active
            .par_iter()
            .zip(r_outs.par_iter())
            .map(|(&mi, o)| {
                let idx = miss_indices[mi];
                verify_w6_candidate_counts(
                    &all_tasks[idx],
                    &o.text,
                    &cfg.rustc_bin,
                    1200,
                    PROBE_PUB_EXPECTED,
                    PROBE_HID_EXPECTED,
                )
            })
            .collect();
        for (pos, &mi) in active.iter().enumerate() {
            repair_attempts_total += 1;
            let new_code = extract_fenced_rust_block(&r_outs[pos].text)
                .unwrap_or_else(|| r_outs[pos].text.clone());
            if normalize_rust(&new_code) == normalize_rust(&prev_code[mi]) {
                noop_repairs_total += 1;
            }
            if r_v[pos].passed {
                solved_mask[mi] = true;
                solved_round[mi] = Some(round);
                feedback_hits += 1;
            } else {
                prev_code[mi] = new_code;
                prev_err[mi] = r_v[pos].error_code.clone();
                prev_detail[mi] = r_v[pos].detail.clone();
            }
        }
    }

    let recovered_total = solved_mask.iter().filter(|&&b| b).count();
    let rec_a = miss_indices
        .iter()
        .enumerate()
        .filter(|&(mi, &idx)| idx < 64 && solved_mask[mi])
        .count();
    let misses_a = 64 - half_a_ok;
    let rec_b = miss_indices
        .iter()
        .enumerate()
        .filter(|&(mi, &idx)| idx >= 64 && solved_mask[mi])
        .count();
    let misses_b = 64 - half_b_ok;
    let rec_rate = if n_misses == 0 { 0.0 } else { recovered_total as f64 / n_misses as f64 };
    let rec_cp95 = clopper_pearson_95(recovered_total, n_misses);
    let noop_rate = if repair_attempts_total == 0 {
        0.0
    } else {
        noop_repairs_total as f64 / repair_attempts_total as f64
    };

    let mut rec_by_fam: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (mi, &idx) in miss_indices.iter().enumerate() {
        let fe = rec_by_fam
            .entry(all_tasks[idx].family.code().to_string())
            .or_insert((0, 0));
        fe.1 += 1;
        if solved_mask[mi] {
            fe.0 += 1;
        }
    }
    let rec_fams_with_hits = rec_by_fam.values().filter(|&&(ok, _)| ok > 0).count();

    // 3. N = 64 stratified within-task distinctness check on Half B (2 independent seeds at T=0.85)
    let hb_prompts = &prompts[64..128];
    let d1_seeds: Vec<u64> = (0..64).map(|k| 910_000 + k as u64 * 13 + 1).collect();
    let d2_seeds: Vec<u64> = (0..64).map(|k| 920_000 + k as u64 * 13 + 2).collect();
    let (d1_outs, d1_secs) = generate_uniform_b16_with_cap(
        &mut model,
        &spec,
        hb_prompts,
        PROBE_MAX_ANSWER_TOKENS,
        PROBE_TEMP,
        PROBE_TOP_P,
        PROBE_TOP_K,
        &d1_seeds,
    )?;
    let (d2_outs, d2_secs) = generate_uniform_b16_with_cap(
        &mut model,
        &spec,
        hb_prompts,
        PROBE_MAX_ANSWER_TOKENS,
        PROBE_TEMP,
        PROBE_TOP_P,
        PROBE_TOP_K,
        &d2_seeds,
    )?;
    let dist_gpu_secs = d1_secs + d2_secs;
    let raw_dist_64 = d1_outs
        .iter()
        .zip(d2_outs.iter())
        .filter(|(a, b)| a.text != b.text)
        .count();
    let norm_dist_64 = d1_outs
        .iter()
        .zip(d2_outs.iter())
        .filter(|(a, b)| normalize_rust(&a.text) != normalize_rust(&b.text))
        .count();

    let total_gpu_secs = g0_gpu_secs + rep_gpu_secs + dist_gpu_secs;
    let total_worker_secs = load_secs + total_gpu_secs;

    let report = json!({
        "format": "rwkv-clm-wave-w7-dev-probe/1",
        "spec_sha256": spec_sha,
        "scope": "DEV-only empirical calibration & recovery diagnostic (0 training, 0 EVAL_FRESH, 0.0 existing-campaign alpha)",
        "config": {
            "pub_expected": PROBE_PUB_EXPECTED,
            "hid_expected": PROBE_HID_EXPECTED,
            "max_answer_tokens": PROBE_MAX_ANSWER_TOKENS,
            "sampling_temp": PROBE_TEMP,
            "sampling_top_p": PROBE_TOP_P,
            "sampling_top_k": PROBE_TOP_K,
        },
        "positive_controls": { "passed": pos_passed, "total": n_total, "cpu_secs": pos_cpu_secs },
        "g0": {
            "gpu_secs": g0_gpu_secs,
            "half_a_guards1": {
                "solved": half_a_ok,
                "total": 64,
                "rate": half_a_ok as f64 / 64.0,
                "cp95": clopper_pearson_95(half_a_ok, 64),
                "pub_passed": half_a_pub_ok,
                "p_hid_given_pub": p_hid_given_pub_a,
                "error_histogram": hist_a,
                "paired_delta_vs_w6_7_of_64": half_a_ok as i64 - 7,
            },
            "half_b_guards0": {
                "solved": half_b_ok,
                "total": 64,
                "rate": half_b_ok as f64 / 64.0,
                "cp95": clopper_pearson_95(half_b_ok, 64),
                "pub_passed": half_b_pub_ok,
                "p_hid_given_pub": p_hid_given_pub_b,
                "error_histogram": hist_b,
            },
            "pooled_128": {
                "solved": pooled_ok,
                "total": 128,
                "rate": pooled_ok as f64 / 128.0,
                "cp95": clopper_pearson_95(pooled_ok, 128),
                "pub_passed": pooled_pub_ok,
                "p_hid_given_pub": p_hid_given_pub_all,
                "dose_half_b_minus_half_a_pp": 100.0 * (half_b_ok as f64 - half_a_ok as f64) / 64.0,
                "cells_in_1_to_7_of_8": cells_in_band,
                "per_cell_sig": cell_g0,
                "per_family": fam_g0,
            },
            "length_stopped_count": len_stops,
            "length_stopped_rate": len_stops as f64 / 128.0,
            "forbidden_think_token_count": raw_think_toks,
        },
        "system2_recovery": {
            "gpu_secs": rep_gpu_secs,
            "misses_total": n_misses,
            "recovered_total": recovered_total,
            "recovery_rate": rec_rate,
            "recovery_cp95": rec_cp95,
            "blind_draft_hits_round0": blind_hits,
            "feedback_repair_hits_rounds1_to_3": feedback_hits,
            "half_a_recovered": rec_a,
            "half_a_misses": misses_a,
            "half_a_recovery_rate": if misses_a == 0 { 0.0 } else { rec_a as f64 / misses_a as f64 },
            "half_b_recovered": rec_b,
            "half_b_misses": misses_b,
            "half_b_recovery_rate": if misses_b == 0 { 0.0 } else { rec_b as f64 / misses_b as f64 },
            "families_with_recoveries": rec_fams_with_hits,
            "per_family_recovery": rec_by_fam,
            "repair_attempts_total": repair_attempts_total,
            "noop_repairs_total": noop_repairs_total,
            "noop_repair_rate": noop_rate,
        },
        "distinctness_n64_half_b": {
            "gpu_secs": dist_gpu_secs,
            "raw_distinct": raw_dist_64,
            "norm_distinct": norm_dist_64,
            "total": 64,
            "raw_rate": raw_dist_64 as f64 / 64.0,
            "norm_rate": norm_dist_64 as f64 / 64.0,
            "passes_astra_58_55_gate": raw_dist_64 >= 58 && norm_dist_64 >= 55,
        },
        "timing": {
            "load_secs": load_secs,
            "total_gpu_secs": total_gpu_secs,
            "total_worker_secs": total_worker_secs,
        },
    });

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[w7-dev-probe] DONE ({total_worker_secs:.1}s worker): G0 HalfA={half_a_ok}/64 HalfB={half_b_ok}/64 Pooled={pooled_ok}/128 P(h|p)={:.1}% | Rec={recovered_total}/{n_misses} ({:.1}%, blind={blind_hits}, fb={feedback_hits}, noop={:.1}%) | Dist64={raw_dist_64}/64 raw, {norm_dist_64}/64 norm",
        100.0 * p_hid_given_pub_all,
        100.0 * rec_rate,
        100.0 * noop_rate,
    );
    Ok(report)
}
