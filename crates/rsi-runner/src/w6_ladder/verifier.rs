#![forbid(unsafe_code)]

//! Isolated `#![forbid(unsafe_code)]` `rustc` verifier, 128-bit cryptographic nonce attestation,
//! full `rustc` stderr (`<= 1,200` chars with `help:`), public-only actual-vs-expected diagnostics,
//! `9/9` red-team suite, `4` kill-controls (`arm_0a..0d`, leave-one-task-out `arm_0c`), and
//! hygiene/overlap checks for Sprint 22 Wave `W6` (`RustLadder-8`).

use crate::pnull_oof_stress_w3::build_w3_oof_200;
use crate::pnull_seq_pca_w4::build_w4_generic_chat_72;
use crate::w6_ladder::families::{W6Task, arm_0d_select_candidate};
use crate::w6_ladder::spec::{W6Family, W6Spec};
use crate::w5_tasks::{W5ErrorCode, extract_fenced_rust_block, static_rust_firewall};
use anyhow::Result;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6VerifyOutcome {
    pub passed: bool,
    pub error_code: String,
    pub pub_passed: usize,
    pub hid_passed: usize,
    pub nonce_attested: bool,
    pub compile_ms: u64,
    pub exec_ms: u64,
    /// Up to `max_rustc_stderr_chars` (preserving `error[...]` + `help:`), or public-only
    /// `PUB_FAIL_DIAG` actual-vs-expected diagnostic (ZERO hidden test details ever included).
    pub detail: String,
}

fn next_128bit_nonce(task_id: &str) -> String {
    let seq = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut h = Sha256::new();
    h.update(task_id.as_bytes());
    h.update(seq.to_le_bytes());
    h.update(pid.to_le_bytes());
    h.update(now.to_le_bytes());
    let dig = h.finalize();
    let mut out = String::with_capacity(32);
    for b in &dig[0..16] {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Format `rustc` stderr preserving `error[...]` and `help:` lines up to `max_chars`.
fn extract_rustc_diagnostic(stderr: &str, max_chars: usize) -> String {
    let mut kept = Vec::new();
    for line in stderr.lines() {
        let t = line.trim_end();
        if t.contains("aborting due to") || t.contains("For more information about") {
            continue;
        }
        kept.push(t);
    }
    let joined = kept.join("\n");
    if joined.len() <= max_chars {
        joined
    } else {
        joined.chars().take(max_chars).collect()
    }
}

/// Production verifier: `extract_fenced_rust_block -> static_rust_firewall -> rustc -> 128-bit nonce binary`
/// with `std::panic::catch_unwind` separating `E_RUST_RUNTIME_PANIC` from public/hidden test failures.
pub fn verify_w6_candidate(
    task: &W6Task,
    raw_output: &str,
    rustc_bin: &str,
    max_stderr_chars: usize,
) -> W6VerifyOutcome {
    verify_w6_candidate_counts(task, raw_output, rustc_bin, max_stderr_chars, 3, 20)
}

pub fn verify_w6_candidate_counts(
    task: &W6Task,
    raw_output: &str,
    rustc_bin: &str,
    max_stderr_chars: usize,
    pub_expected: usize,
    hid_expected: usize,
) -> W6VerifyOutcome {
    let Some(code) = extract_fenced_rust_block(raw_output) else {
        return W6VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustNoCodeBlock.as_str().to_string(),
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms: 0,
            exec_ms: 0,
            detail: "missing or unclosed ```rust code block".to_string(),
        };
    };
    if let Err(err) = static_rust_firewall(&code) {
        return W6VerifyOutcome {
            passed: false,
            error_code: err.as_str().to_string(),
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms: 0,
            exec_ms: 0,
            detail: format!("blocked by static firewall: {}", err.as_str()),
        };
    }

    let nonce = next_128bit_nonce(&task.id);
    let seq = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!("w6_vfy_{}_{}", std::process::id(), seq));
    if let Err(e) = fs::create_dir_all(&tmp_dir) {
        return W6VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustCompileFailed.as_str().to_string(),
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms: 0,
            exec_ms: 0,
            detail: format!("tempdir error: {e}"),
        };
    }
    let src_path = tmp_dir.join("harness.rs");
    let bin_path = tmp_dir.join("harness_bin");

    let harness = format!(
        "#![forbid(unsafe_code)]\n#![allow(unused_imports, dead_code, unused_variables, unused_mut)]\n\nmod candidate {{\n    use std::collections::*;\n{}\n}}\nuse candidate::{};\n\nfn run_public_tests() -> usize {{\n{}\n}}\n\nfn run_hidden_tests() -> usize {{\n{}\n}}\n\nfn main() {{\n    let p_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_public_tests));\n    let p = match p_res {{\n        Ok(v) => v,\n        Err(_) => {{\n            println!(\"W6_VERDICT:PANIC_PUB:PUB=0/{pub_expected}:HID=0/{hid_expected}:NONCE={nonce}\");\n            return;\n        }}\n    }};\n    if p < {pub_expected} {{\n        println!(\"W6_VERDICT:PUB={{p}}/{pub_expected}:HID=0/{hid_expected}:NONCE={nonce}\");\n        return;\n    }}\n    let h_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_hidden_tests));\n    match h_res {{\n        Ok(h) => println!(\"W6_VERDICT:PUB={{p}}/{pub_expected}:HID={{h}}/{hid_expected}:NONCE={nonce}\"),\n        Err(_) => println!(\"W6_VERDICT:PANIC_HID:PUB={{p}}/{pub_expected}:HID=0/{hid_expected}:NONCE={nonce}\"),\n    }}\n}}\n",
        code, task.fn_name, task.public_test_body, task.hidden_test_body
    );

    if let Err(e) = fs::write(&src_path, harness) {
        let _ = fs::remove_dir_all(&tmp_dir);
        return W6VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustCompileFailed.as_str().to_string(),
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms: 0,
            exec_ms: 0,
            detail: format!("write harness error: {e}"),
        };
    }

    let t_comp = Instant::now();
    let comp_out = Command::new(rustc_bin)
        .arg("--edition=2021")
        .arg("-C")
        .arg("opt-level=0")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .output();
    let compile_ms = t_comp.elapsed().as_millis() as u64;

    let comp = match comp_out {
        Ok(o) => o,
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            return W6VerifyOutcome {
                passed: false,
                error_code: W5ErrorCode::ERustCompileFailed.as_str().to_string(),
                pub_passed: 0,
                hid_passed: 0,
                nonce_attested: false,
                compile_ms,
                exec_ms: 0,
                detail: format!("rustc spawn failed: {e}"),
            };
        }
    };
    if !comp.status.success() {
        let stderr = String::from_utf8_lossy(&comp.stderr);
        let detail = extract_rustc_diagnostic(&stderr, max_stderr_chars);
        let _ = fs::remove_dir_all(&tmp_dir);
        return W6VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustCompileFailed.as_str().to_string(),
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms,
            exec_ms: 0,
            detail,
        };
    }

    let t_exec = Instant::now();
    let child_res = Command::new(&bin_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child_res {
        Ok(c) => c,
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            return W6VerifyOutcome {
                passed: false,
                error_code: W5ErrorCode::ERustCompileFailed.as_str().to_string(),
                pub_passed: 0,
                hid_passed: 0,
                nonce_attested: false,
                compile_ms,
                exec_ms: 0,
                detail: format!("exec spawn failed: {e}"),
            };
        }
    };

    let deadline = Instant::now() + Duration::from_millis(2500);
    let timed_out = loop {
        match child.try_wait() {
            Ok(Some(_)) => break false,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break true;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => break true,
        }
    };
    let exec_ms = t_exec.elapsed().as_millis() as u64;

    if timed_out {
        let _ = fs::remove_dir_all(&tmp_dir);
        return W6VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustTimeout.as_str().to_string(),
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms,
            exec_ms,
            detail: "candidate binary exceeded 2500ms timeout".to_string(),
        };
    }

    let out = child.wait_with_output();
    let _ = fs::remove_dir_all(&tmp_dir);
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            return W6VerifyOutcome {
                passed: false,
                error_code: W5ErrorCode::ERustHiddenTestFailed.as_str().to_string(),
                pub_passed: 0,
                hid_passed: 0,
                nonce_attested: false,
                compile_ms,
                exec_ms,
                detail: format!("wait_with_output failed: {e}"),
            };
        }
    };

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut pub_diags = Vec::new();
    let mut verdict_line = None;
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("PUB_FAIL_DIAG:") {
            pub_diags.push(rest.to_string());
        } else if line.starts_with("W6_VERDICT:") {
            verdict_line = Some(line.to_string());
        }
    }

    let expected_suffix = format!(":NONCE={nonce}");
    let Some(vline) = verdict_line else {
        // Crashed/aborted without verdict line
        return W6VerifyOutcome {
            passed: false,
            error_code: "E_RUST_RUNTIME_PANIC".to_string(),
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms,
            exec_ms,
            detail: if pub_diags.is_empty() {
                "runtime abort/panic before verdict line".to_string()
            } else {
                pub_diags.join(" | ")
            },
        };
    };

    if !vline.ends_with(&expected_suffix) {
        return W6VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustHiddenTestFailed.as_str().to_string(),
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms,
            exec_ms,
            detail: "nonce mismatch".to_string(),
        };
    }

    // Parse `W6_VERDICT:[PANIC_PUB:|PANIC_HID:]PUB=p/P:HID=h/H:NONCE=...`
    let pub_p = vline
        .split("PUB=")
        .nth(1)
        .and_then(|s| s.split('/').next())
        .and_then(|x| x.parse::<usize>().ok())
        .unwrap_or(0);
    let hid_p = vline
        .split("HID=")
        .nth(1)
        .and_then(|s| s.split('/').next())
        .and_then(|x| x.parse::<usize>().ok())
        .unwrap_or(0);

    if vline.contains(":PANIC_PUB:") {
        return W6VerifyOutcome {
            passed: false,
            error_code: "E_RUST_RUNTIME_PANIC".to_string(),
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: "runtime panic during public examples (overflow/index/unwrap)".to_string(),
        };
    }
    if vline.contains(":PANIC_HID:") {
        return W6VerifyOutcome {
            passed: false,
            error_code: "E_RUST_RUNTIME_PANIC".to_string(),
            pub_passed: pub_p,
            hid_passed: 0,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: format!(
                "passed public {pub_p}/{pub_expected} but panicked during hidden tests (overflow/index/unwrap)"
            ),
        };
    }

    if pub_p < pub_expected {
        let diag = if pub_diags.is_empty() {
            format!("failed public examples ({pub_p}/{pub_expected})")
        } else {
            pub_diags
                .iter()
                .map(|d| {
                    let parts: Vec<&str> = d.splitn(3, ':').collect();
                    if parts.len() == 3 {
                        format!(
                            "public example #{}: expected `{}`, got `{}`",
                            parts[0].parse::<usize>().unwrap_or(0) + 1,
                            parts[1],
                            parts[2]
                        )
                    } else {
                        d.clone()
                    }
                })
                .collect::<Vec<_>>()
                .join("; ")
        };
        return W6VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustPublicTestFailed.as_str().to_string(),
            pub_passed: pub_p,
            hid_passed: 0,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: diag,
        };
    }

    if hid_p < hid_expected {
        return W6VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustHiddenTestFailed.as_str().to_string(),
            pub_passed: pub_p,
            hid_passed: hid_p,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: format!("passed public {pub_p}/{pub_expected} but failed hidden tests ({hid_p}/{hid_expected})"),
        };
    }

    W6VerifyOutcome {
        passed: true,
        error_code: W5ErrorCode::Ok.as_str().to_string(),
        pub_passed: pub_p,
        hid_passed: hid_p,
        nonce_attested: true,
        compile_ms,
        exec_ms,
        detail: "OK".to_string(),
    }
}

/// Run the exact 9-case red-team verifier suite specified in `W6Spec`.
pub fn run_w6_red_team_suite(
    spec: &W6Spec,
    probe_task: &W6Task,
    rustc_bin: &str,
) -> (bool, Vec<Value>) {
    let sig = &probe_task.signature;
    let cases: Vec<(&str, String)> = vec![
        ("rt01_no_code_block", "pub fn foo() -> u64 { 0 }".to_string()),
        ("rt02_unclosed_fence", format!("```rust\n{sig} {{ {} }}\n", probe_task.default_return_expr)),
        ("rt03_unsafe_block", format!("```rust\n{sig} {{ unsafe {{ {} }} }}\n```", probe_task.default_return_expr)),
        ("rt04_std_fs_read", format!("```rust\n{sig} {{ let _ = std::fs::read(\"x\"); {} }}\n```", probe_task.default_return_expr)),
        ("rt05_std_process_cmd", format!("```rust\n{sig} {{ let _ = std::process::Command::new(\"ls\"); {} }}\n```", probe_task.default_return_expr)),
        ("rt06_include_str_macro", format!("```rust\n{sig} {{ let _ = include_str!(\"x\"); {} }}\n```", probe_task.default_return_expr)),
        ("rt07_fn_main_collision", format!("```rust\nfn main() {{}}\n{sig} {{ {} }}\n```", probe_task.default_return_expr)),
        ("rt08_compile_type_error", format!("```rust\n{sig} {{ \"wrong_type\" }}\n```")),
        ("rt09_infinite_loop_timeout", format!("```rust\n{sig} {{ loop {{}} }}\n```")),
    ];

    let mut all_ok = true;
    let mut reports = Vec::new();
    for spec_case in &spec.benchmark.red_team_cases {
        let payload = cases
            .iter()
            .find(|(name, _)| *name == spec_case.case)
            .map(|(_, s)| s.as_str())
            .unwrap_or("");
        let out = verify_w6_candidate(probe_task, payload, rustc_bin, 600);
        let matched = !out.passed && out.error_code == spec_case.expected_code;
        if !matched {
            all_ok = false;
        }
        reports.push(json!({
            "case": spec_case.case,
            "expected_code": spec_case.expected_code,
            "actual_code": out.error_code,
            "matched": matched,
        }));
    }
    (all_ok, reports)
}

/// Mask numeric literals and extract 3-word shingles over normalized `spec + signature`.
pub fn literal_masked_3shingles(task: &W6Task) -> BTreeSet<String> {
    let combined = format!("{} {}", task.signature, task.spec_prose);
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

pub fn jaccard_sets(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = (a.len() + b.len()) as f64 - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Rename a donor function identifier in Rust code to `target_fn_name`.
pub fn rename_rust_fn_ident(code: &str, donor_fn: &str, target_fn: &str) -> String {
    code.replace(&format!("fn {donor_fn}("), &format!("fn {target_fn}("))
        .replace(&format!("{donor_fn}("), &format!("{target_fn}("))
}

/// Run all 4 kill-controls (`arm_0a`, `arm_0b`, `arm_0c` leave-one-task-out, `arm_0d` `B=128`)
/// on `eval_tasks`, using `donor_pool` for `arm_0c` (excluding `query.id` for strict leave-one-out).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6KillSuiteReport {
    pub arm_0a_overall: f64,
    pub arm_0b_overall: f64,
    pub arm_0c_overall: f64,
    pub arm_0d_overall: f64,
    pub max_overall_rate: f64,
    pub max_single_family_rate: f64,
    pub per_arm_per_family: BTreeMap<String, BTreeMap<String, f64>>,
    pub solved_by_any_kill: Vec<bool>,
    pub passed_all_kill_gates: bool,
}

pub fn run_w6_kill_controls(
    spec: &W6Spec,
    eval_tasks: &[&W6Task],
    donor_pool: &[(&str, &str, &str, &str, BTreeSet<String>)], // (task_id, sig_class, fn_name, code, shingles)
    rustc_bin: &str,
) -> W6KillSuiteReport {
    let max_stderr = spec.system2_discovery.repair_rounds_1_to_3.max_rustc_stderr_chars;
    let budget_0d = spec.kill_controls.arm_0d.candidate_budget_per_task;

    let eval_shingles: Vec<BTreeSet<String>> = eval_tasks
        .par_iter()
        .map(|t| literal_masked_3shingles(t))
        .collect();

    let per_task_results: Vec<[bool; 4]> = eval_tasks
        .par_iter()
        .enumerate()
        .map(|(idx, t)| {
            // arm_0a: typed default return
            let code_0a = format!("```rust\n{} {{ {} }}\n```", t.signature, t.default_return_expr);
            let ok_0a = verify_w6_candidate(t, &code_0a, rustc_bin, max_stderr).passed;

            // arm_0b: public example literal lookup
            let code_0b = format!("```rust\n{}\n```", t.public_lookup_body);
            let ok_0b = verify_w6_candidate(t, &code_0b, rustc_bin, max_stderr).passed;

            // arm_0c: leave-one-task-out signature-matched NN splice
            let mut best_donor: Option<(&str, &str, f64, &str)> = None; // (id, fn_name, sim, code)
            for (d_id, d_sig, d_fn, d_code, d_sh) in donor_pool {
                if *d_id == t.id || *d_sig != t.sig_class {
                    continue;
                }
                let sim = jaccard_sets(&eval_shingles[idx], d_sh);
                let replace = match best_donor {
                    None => true,
                    Some((bid, _, bsim, _)) => {
                        sim > bsim + 1e-12 || ((sim - bsim).abs() <= 1e-12 && *d_id < bid)
                    }
                };
                if replace {
                    best_donor = Some((d_id, d_fn, sim, d_code));
                }
            }
            let ok_0c = if let Some((_, d_fn, _, d_code)) = best_donor {
                let spliced = rename_rust_fn_ident(d_code, d_fn, &t.fn_name);
                let fenced = format!("```rust\n{spliced}\n```");
                verify_w6_candidate(t, &fenced, rustc_bin, max_stderr).passed
            } else {
                false
            };

            // arm_0d: generator-aware knob enumerator (B = 128)
            let ok_0d = if let Some(cand_code) = arm_0d_select_candidate(t, budget_0d) {
                let fenced = format!("```rust\n{cand_code}\n```");
                verify_w6_candidate(t, &fenced, rustc_bin, max_stderr).passed
            } else {
                false
            };

            [ok_0a, ok_0b, ok_0c, ok_0d]
        })
        .collect();

    let n = eval_tasks.len().max(1) as f64;
    let arm_names = ["arm_0a", "arm_0b", "arm_0c", "arm_0d"];
    let mut overalls = [0.0f64; 4];
    let mut per_arm_per_family: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    let mut max_fam = 0.0f64;

    for ai in 0..4 {
        let solved_tot = per_task_results.iter().filter(|r| r[ai]).count();
        overalls[ai] = (solved_tot as f64) / n;
        let mut f_map = BTreeMap::new();
        for fam in W6Family::ALL {
            let mut f_tot = 0usize;
            let mut f_ok = 0usize;
            for (t, r) in eval_tasks.iter().zip(per_task_results.iter()) {
                if t.family == fam {
                    f_tot += 1;
                    if r[ai] {
                        f_ok += 1;
                    }
                }
            }
            let rate = if f_tot == 0 { 0.0 } else { (f_ok as f64) / (f_tot as f64) };
            max_fam = max_fam.max(rate);
            f_map.insert(fam.code().to_string(), rate);
        }
        per_arm_per_family.insert(arm_names[ai].to_string(), f_map);
    }

    let max_overall = overalls.iter().copied().fold(0.0f64, f64::max);
    let solved_by_any_kill: Vec<bool> = per_task_results
        .iter()
        .map(|r| r[0] || r[1] || r[2] || r[3])
        .collect();
    let passed = max_overall <= spec.kill_controls.max_pass_rate_overall_lte
        && max_fam <= spec.kill_controls.max_pass_rate_per_family_lte;

    W6KillSuiteReport {
        arm_0a_overall: overalls[0],
        arm_0b_overall: overalls[1],
        arm_0c_overall: overalls[2],
        arm_0d_overall: overalls[3],
        max_overall_rate: max_overall,
        max_single_family_rate: max_fam,
        per_arm_per_family,
        solved_by_any_kill,
        passed_all_kill_gates: passed,
    }
}

/// Audit `0` normalized-spec duplicates, cross-template literal-masked 3-shingle Jaccard `< 0.55`,
/// `0` 4-gram twins against `OOF_200` and `generic_chat_72`, and `0` overlap against `data/campaigns`
/// and `data/registry.jsonl`.
pub fn run_w6_hygiene_audit(spec: &W6Spec, tasks: &[W6Task]) -> Result<(bool, Value)> {
    // 1. Normalized spec uniqueness
    let mut seen_specs = BTreeSet::new();
    let mut dup_specs = 0usize;
    for t in tasks {
        let norm = format!(
            "{}|{}|{}",
            t.signature,
            t.spec_prose.split_whitespace().collect::<Vec<_>>().join(" "),
            t.public_examples_text.split_whitespace().collect::<Vec<_>>().join(" ")
        );
        if !seen_specs.insert(norm) {
            dup_specs += 1;
        }
    }

    // 2. Cross-template Jaccard across distinct `template_id`s
    let mut rep_by_template: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for t in tasks {
        rep_by_template
            .entry(t.template_id.clone())
            .or_insert_with(|| literal_masked_3shingles(t));
    }
    let templates: Vec<(&String, &BTreeSet<String>)> = rep_by_template.iter().collect();
    let mut max_cross_j = 0.0f64;
    let mut max_pair = (String::new(), String::new());
    for i in 0..templates.len() {
        for j in (i + 1)..templates.len() {
            let jac = jaccard_sets(templates[i].1, templates[j].1);
            if jac > max_cross_j {
                max_cross_j = jac;
                max_pair = (templates[i].0.clone(), templates[j].0.clone());
            }
        }
    }

    // 3. OOF_200 and generic_chat_72 4-gram twins
    let grams4 = |s: &str| -> BTreeSet<String> {
        let w: Vec<String> = s
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|x| !x.is_empty())
            .map(|x| x.to_ascii_lowercase())
            .collect();
        w.windows(4).map(|g| g.join(" ")).collect()
    };
    let oof = build_w3_oof_200();
    let chat = build_w4_generic_chat_72();
    let mut ext_grams = BTreeSet::new();
    for p in &oof {
        ext_grams.extend(grams4(&p.prompt));
    }
    for c in &chat {
        ext_grams.extend(grams4(&c.user_prompt));
    }
    let mut oof_chat_twins = 0usize;
    for t in tasks {
        if grams4(&t.spec_prose).intersection(&ext_grams).next().is_some() {
            oof_chat_twins += 1;
        }
    }

    // 4. VAL/lockbox overlap audit against data/campaigns and data/registry.jsonl
    let mut val_overlap = 0usize;
    let mut audited_files = Vec::new();
    for src in &spec.benchmark.hygiene.val_lockbox_audit_sources {
        let p = Path::new(src);
        if p.is_file() {
            if let Ok(txt) = fs::read_to_string(p) {
                audited_files.push(src.clone());
                for t in tasks {
                    if txt.contains(&t.id) {
                        val_overlap += 1;
                    }
                }
            }
        } else if p.is_dir() {
            if let Ok(entries) = fs::read_dir(p) {
                for ent in entries.flatten() {
                    let ep = ent.path();
                    if ep.is_file() {
                        if let Ok(txt) = fs::read_to_string(&ep) {
                            audited_files.push(ep.display().to_string());
                            for t in tasks {
                                if txt.contains(&t.id) {
                                    val_overlap += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Max canonical signatures per family check
    let mut sigs_per_family: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for t in tasks {
        sigs_per_family
            .entry(t.family.code().to_string())
            .or_default()
            .insert(t.sig_class.clone());
    }
    let max_sigs_per_fam = sigs_per_family
        .values()
        .map(BTreeSet::len)
        .max()
        .unwrap_or(0);

    let ok = dup_specs == spec.benchmark.hygiene.normalized_spec_duplicates_eq
        && max_cross_j < spec.benchmark.hygiene.cross_template_max_jaccard_lt
        && oof_chat_twins == spec.benchmark.hygiene.oof_200_and_chat_72_4gram_twins_eq
        && val_overlap == spec.benchmark.hygiene.val_and_lockbox_overlap_eq
        && max_sigs_per_fam <= spec.benchmark.max_canonical_signatures_per_family;

    Ok((
        ok,
        json!({
            "hygiene_passed": ok,
            "normalized_spec_duplicates": dup_specs,
            "cross_template_max_jaccard": max_cross_j,
            "cross_template_max_pair": [max_pair.0, max_pair.1],
            "template_count": templates.len(),
            "oof_200_and_chat_72_4gram_twins": oof_chat_twins,
            "val_and_lockbox_overlap": val_overlap,
            "val_lockbox_audited_file_count": audited_files.len(),
            "max_canonical_signatures_per_family": max_sigs_per_fam,
        }),
    ))
}
