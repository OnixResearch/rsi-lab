#![forbid(unsafe_code)]

//! Sprint 23 `RustCore-8` (`F01..F08`) clean compositional Rust benchmark & live DEV probe.
//!
//! Design principles (incorporating Fable 5.2 + Astra 6.2 Sprint 22 W6 post-mortem):
//! - Clean 1-transform + 1-core-algorithm idiomatic Rust functions (12-30 lines, plain bullet specs,
//!   zero contrived 5-rule protocol pileups).
//! - Structural composition grid: `4 core_id x 4 xform_id` per signature (`16` structural pairs per
//!   signature, `32` per family, `256` across 8 families). Off-diagonal (`core != xform`, 12 pairs)
//!   are `Matched`; diagonal (`core == xform`, 4 pairs) are `OodStruct` (held-out structural pairs
//!   never co-occurring in `DEV_TRAIN` even though every `core` and `xform` appears individually).
//! - Representative exchangeable tests: `6` public examples (normal + boundary + active rule witnesses)
//!   + `14` hidden tests from the same distribution (`20` total assertions, 128-bit nonce attested,
//!   `catch_unwind` separating `E_RUST_RUNTIME_PANIC`).
//! - Strict kill-controls (`arm_0a` stub, `arm_0b` public lookup, `arm_0c` leave-one-out donor splice
//!   with fn-rename + numeric literal rebinding, `arm_0d` generator-aware `B=128` enumerator).

use crate::w5_tasks::{W5ErrorCode, extract_fenced_rust_block, static_rust_firewall};
use crate::w6_ladder::families::TaskRng;
use crate::w6_ladder::spec::W6Family;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub mod families_a;
pub mod families_b;
pub mod probe;

pub const W7_PUB_COUNT: usize = 6;
pub const W7_HID_COUNT: usize = 14;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum W7Split {
    DevProbe,
    DevTrain,
    EvalMatched,
    EvalOodStruct,
}

impl W7Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DevProbe => "DEV_PROBE",
            Self::DevTrain => "DEV_TRAIN",
            Self::EvalMatched => "EVAL_MATCHED",
            Self::EvalOodStruct => "EVAL_OOD_STRUCT",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct W7StructKey {
    pub sig_idx: usize,  // 0 = sigA, 1 = sigB
    pub core_id: usize,  // 0..8
    pub xform_id: usize, // 0..8
}

impl W7StructKey {
    /// Held-out structural combinations (`16` of `64` pairs per signature: `core == xform` or `(core+1)%8 == xform`).
    /// Every `core_id` (`0..8`) and every `xform_id` (`0..8`) appears `6` times in `Matched` and `2` times in `OodStruct`!
    pub fn is_ood_struct(self) -> bool {
        self.core_id == self.xform_id || (self.core_id + 1) % 8 == self.xform_id
    }

    pub fn label(self) -> String {
        format!("s{}_c{}_x{}", self.sig_idx, self.core_id, self.xform_id)
    }

    pub fn matched_pairs_for_sig(sig_idx: usize) -> Vec<Self> {
        let mut out = Vec::with_capacity(48);
        for c in 0..8 {
            for x in 0..8 {
                let k = Self { sig_idx, core_id: c, xform_id: x };
                if !k.is_ood_struct() {
                    out.push(k);
                }
            }
        }
        out
    }

    pub fn ood_pairs_for_sig(sig_idx: usize) -> Vec<Self> {
        let mut out = Vec::with_capacity(16);
        for c in 0..8 {
            for x in 0..8 {
                let k = Self { sig_idx, core_id: c, xform_id: x };
                if k.is_ood_struct() {
                    out.push(k);
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct W7Task {
    pub id: String,
    pub split: W7Split,
    pub family: W6Family,
    pub struct_key: W7StructKey,
    pub template_id: String,
    pub sig_class: String,
    pub fn_name: String,
    pub signature: String,
    /// Plain-English bullet-list specification (1 transform + 1 core algorithm).
    pub spec_bullets: String,
    /// `6` representative public examples covering normal + boundary + active rule.
    pub public_examples_text: String,
    /// Clean, idiomatic reference Rust implementation (12-30 lines).
    pub reference_code: String,
    /// `6` public test assertions (`let mut p=0; ... p`).
    pub public_test_body: String,
    /// `14` hidden test assertions (`let mut h=0; ... h`).
    pub hidden_test_body: String,
    pub default_return_expr: String,
    pub public_lookup_body: String,
    /// Numeric constants embedded in the prompt (for strict literal-rebinding `arm_0c` / `arm_0d`).
    pub prompt_literals: Vec<i64>,
}

impl W7Task {
    pub fn build_qwen3_prompt(&self, suffix_required: &str) -> String {
        format!(
            "<|im_start|>system\nOutput ONLY one fenced ```rust block (`std` only, no `unsafe`/`main`/tests/I/O).<|im_end|>\n<|im_start|>user\n```rust\n{}\n```\nSpec:\n{}\nExamples:\n{}<|im_end|>\n{}",
            self.signature,
            self.spec_bullets,
            self.public_examples_text,
            suffix_required
        )
    }

    pub fn fenced_reference(&self) -> String {
        format!("```rust\n{}\n```", self.reference_code.trim())
    }

    pub fn cell_key(&self) -> String {
        format!("{}_{}", self.family.code(), self.struct_key.label())
    }
}

// ===========================================================================
// Shared formatting & test-body helpers for `families_a` and `families_b`
// ===========================================================================

pub fn fmt_u8_slice(v: &[u8]) -> String {
    format!("&[{}]", v.iter().map(|x| format!("{x}u8")).collect::<Vec<_>>().join(","))
}

pub fn fmt_vec_u8(v: &[u8]) -> String {
    format!("vec![{}]", v.iter().map(|x| format!("{x}u8")).collect::<Vec<_>>().join(","))
}

pub fn fmt_i64_slice(v: &[i64]) -> String {
    format!("&[{}]", v.iter().map(|x| format!("{x}i64")).collect::<Vec<_>>().join(","))
}

pub fn fmt_vec_i64(v: &[i64]) -> String {
    format!("vec![{}]", v.iter().map(|x| format!("{x}i64")).collect::<Vec<_>>().join(","))
}

pub fn fmt_i64_pairs(v: &[(i64, i64)]) -> String {
    format!(
        "&[{}]",
        v.iter().map(|(a, b)| format!("({a}i64,{b}i64)")).collect::<Vec<_>>().join(",")
    )
}

pub fn fmt_vec_i64_pairs(v: &[(i64, i64)]) -> String {
    format!(
        "vec![{}]",
        v.iter().map(|(a, b)| format!("({a}i64,{b}i64)")).collect::<Vec<_>>().join(",")
    )
}

pub fn fmt_edges(v: &[(usize, usize, i64)]) -> String {
    format!(
        "&[{}]",
        v.iter().map(|(u, w, c)| format!("({u}usize,{w}usize,{c}i64)")).collect::<Vec<_>>().join(",")
    )
}

pub fn fmt_ops(v: &[(u8, i64)]) -> String {
    format!(
        "&[{}]",
        v.iter().map(|(op, x)| format!("({op}u8,{x}i64)")).collect::<Vec<_>>().join(",")
    )
}

pub fn build_pub_body(calls: &[(String, String)]) -> String {
    let mut s = String::from("let mut p=0;\n");
    for (idx, (c, e)) in calls.iter().enumerate() {
        s.push_str(&format!(
            "{{let g={c};let x={e};if g==x{{p+=1;}}else{{println!(\"PUB_FAIL_DIAG:{idx}:{{:?}}:{{:?}}\",x,g);}}}}\n"
        ));
    }
    s.push_str("p");
    s
}

pub fn build_hid_body(calls: &[(String, String)]) -> String {
    let mut s = String::from("let mut h=0;\n");
    for (c, e) in calls {
        s.push_str(&format!("if {c}=={e}{{h+=1;}}\n"));
    }
    s.push_str("h");
    s
}

pub fn format_pub_examples(calls: &[(String, String)]) -> String {
    calls
        .iter()
        .enumerate()
        .map(|(i, (c, e))| format!("{}. `{c}` == `{e}`", i + 1))
        .collect::<Vec<_>>()
        .join("\n")
}

// ===========================================================================
// Generator dispatch
// ===========================================================================

pub fn generate_w7_task(
    seed_base: u64,
    salt: &str,
    split: W7Split,
    family: W6Family,
    key: W7StructKey,
    slot_idx: usize,
) -> W7Task {
    let mut rng = TaskRng::from_parts(seed_base, salt, family, slot_idx);
    match family {
        W6Family::F01 => families_a::gen_f01(split, key, slot_idx, &mut rng),
        W6Family::F02 => families_a::gen_f02(split, key, slot_idx, &mut rng),
        W6Family::F03 => families_a::gen_f03(split, key, slot_idx, &mut rng),
        W6Family::F04 => families_a::gen_f04(split, key, slot_idx, &mut rng),
        W6Family::F05 => families_b::gen_f05(split, key, slot_idx, &mut rng),
        W6Family::F06 => families_b::gen_f06(split, key, slot_idx, &mut rng),
        W6Family::F07 => families_b::gen_f07(split, key, slot_idx, &mut rng),
        W6Family::F08 => families_b::gen_f08(split, key, slot_idx, &mut rng),
    }
}

/// Build `64` balanced DEV probe tasks (`8` per family: `4` sigA + `4` sigB across distinct
/// matched `(core_id, xform_id)` pairs covering all `8` cores and all `8` xforms per family).
pub fn build_w7_probe_64(seed_base: u64, salt: &str) -> Vec<W7Task> {
    let mut out = Vec::with_capacity(64);
    for fam in W6Family::ALL {
        let mut idx = 0usize;
        for sig_idx in 0..2 {
            // 4 matched pairs per sig: sigA uses cores 0,2,4,6; sigB uses cores 1,3,5,7
            for step in 0..4 {
                let c = step * 2 + sig_idx;
                let x = (c + 3) % 8; // guaranteed matched (not c and not (c+1)%8)
                let key = W7StructKey {
                    sig_idx,
                    core_id: c,
                    xform_id: x,
                };
                out.push(generate_w7_task(seed_base, salt, W7Split::DevProbe, fam, key, idx));
                idx += 1;
            }
        }
    }
    out
}

// ===========================================================================
// Nonce-attested `catch_unwind` isolated `rustc` verifier (`6` pub + `14` hid)
// ===========================================================================

static W7_NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_w7_nonce(task_id: &str) -> String {
    let seq = W7_NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut h = Sha256::new();
    h.update(b"w7-rustcore-nonce-v1");
    h.update(task_id.as_bytes());
    h.update(seq.to_le_bytes());
    h.update((std::process::id() as u64).to_le_bytes());
    let dig = h.finalize();
    dig[0..16].iter().map(|b| format!("{b:02x}")).collect()
}

fn trim_rustc_stderr(stderr: &str, max_chars: usize) -> String {
    let mut kept = Vec::new();
    for line in stderr.lines() {
        let l = line.trim_end();
        if l.starts_with("error")
            || l.starts_with("help:")
            || l.starts_with("note:")
            || l.contains("-->")
            || l.contains('|')
        {
            kept.push(l);
        }
    }
    let joined = kept.join("\n");
    if joined.len() <= max_chars {
        joined
    } else {
        joined.chars().take(max_chars).collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7VerifyOutcome {
    pub passed: bool,
    pub error_code: String,
    pub pub_passed: usize,
    pub hid_passed: usize,
    pub hidden_executed: bool,
    pub nonce_attested: bool,
    pub compile_ms: u64,
    pub exec_ms: u64,
    pub detail: String,
}

pub fn verify_w7_candidate(
    task: &W7Task,
    raw_output: &str,
    rustc_bin: &str,
    max_stderr_chars: usize,
) -> W7VerifyOutcome {
    verify_w7_candidate_ex(task, raw_output, rustc_bin, max_stderr_chars, false)
}

/// Full verifier with optional `run_hidden_always` (used for `arm_4` placebo bipartite matching
/// so every matched donor->recipient edge executes all `14` hidden tests with nonce attestation).
pub fn verify_w7_candidate_ex(
    task: &W7Task,
    raw_output: &str,
    rustc_bin: &str,
    max_stderr_chars: usize,
    run_hidden_always: bool,
) -> W7VerifyOutcome {
    let fail_empty = |code: String, detail: String, compile_ms: u64, exec_ms: u64| W7VerifyOutcome {
        passed: false,
        error_code: code,
        pub_passed: 0,
        hid_passed: 0,
        hidden_executed: false,
        nonce_attested: false,
        compile_ms,
        exec_ms,
        detail,
    };
    let Some(code) = extract_fenced_rust_block(raw_output) else {
        return fail_empty(
            W5ErrorCode::ERustNoCodeBlock.as_str().to_string(),
            "missing or unclosed ```rust code block".to_string(),
            0,
            0,
        );
    };
    if let Err(err) = static_rust_firewall(&code) {
        return fail_empty(
            err.as_str().to_string(),
            format!("blocked by static firewall: {}", err.as_str()),
            0,
            0,
        );
    }

    let nonce = next_w7_nonce(&task.id);
    let seq = W7_NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!("w7_vfy_{}_{}", std::process::id(), seq));
    if let Err(e) = fs::create_dir_all(&tmp_dir) {
        return fail_empty(
            W5ErrorCode::ERustCompileFailed.as_str().to_string(),
            format!("tempdir error: {e}"),
            0,
            0,
        );
    }
    let src_path = tmp_dir.join("harness.rs");
    let bin_path = tmp_dir.join("harness_bin");

    let early_ret = if run_hidden_always {
        String::new()
    } else {
        format!(
            "    if p < {W7_PUB_COUNT} {{ println!(\"W7_VERDICT:PUB={{p}}/{W7_PUB_COUNT}:HID=0/{W7_HID_COUNT}:HEXEC=0:NONCE={nonce}\"); return; }}\n"
        )
    };

    let harness = format!(
        "#![forbid(unsafe_code)]\n#![allow(unused_imports, dead_code, unused_variables, unused_mut)]\n\nmod candidate {{\n    use std::collections::*;\n{}\n}}\nuse candidate::{};\n\nfn run_public_tests() -> usize {{\n{}\n}}\n\nfn run_hidden_tests() -> usize {{\n{}\n}}\n\nfn main() {{\n    let p_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_public_tests));\n    let p = match p_res {{\n        Ok(v) => v,\n        Err(_) => {{\n            if {run_hidden_always} {{\n                let h_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_hidden_tests));\n                match h_res {{\n                    Ok(h) => println!(\"W7_VERDICT:PANIC_PUB:PUB=0/{W7_PUB_COUNT}:HID={{h}}/{W7_HID_COUNT}:HEXEC=1:NONCE={nonce}\"),\n                    Err(_) => println!(\"W7_VERDICT:PANIC_HID:PUB=0/{W7_PUB_COUNT}:HID=0/{W7_HID_COUNT}:HEXEC=1:NONCE={nonce}\"),\n                }}\n            }} else {{\n                println!(\"W7_VERDICT:PANIC_PUB:PUB=0/{W7_PUB_COUNT}:HID=0/{W7_HID_COUNT}:HEXEC=0:NONCE={nonce}\");\n            }}\n            return;\n        }}\n    }};\n{early_ret}    let h_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_hidden_tests));\n    match h_res {{\n        Ok(h) => println!(\"W7_VERDICT:PUB={{p}}/{W7_PUB_COUNT}:HID={{h}}/{W7_HID_COUNT}:HEXEC=1:NONCE={nonce}\"),\n        Err(_) => println!(\"W7_VERDICT:PANIC_HID:PUB={{p}}/{W7_PUB_COUNT}:HID=0/{W7_HID_COUNT}:HEXEC=1:NONCE={nonce}\"),\n    }}\n}}\n",
        code, task.fn_name, task.public_test_body, task.hidden_test_body
    );

    if let Err(e) = fs::write(&src_path, harness) {
        let _ = fs::remove_dir_all(&tmp_dir);
        return fail_empty(
            W5ErrorCode::ERustCompileFailed.as_str().to_string(),
            format!("write harness error: {e}"),
            0,
            0,
        );
    }

    let t_comp = Instant::now();
    let comp = match Command::new(rustc_bin)
        .arg("--edition=2021")
        .arg("-C")
        .arg("opt-level=0")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            return fail_empty(
                W5ErrorCode::ERustCompileFailed.as_str().to_string(),
                format!("rustc spawn failed: {e}"),
                t_comp.elapsed().as_millis() as u64,
                0,
            );
        }
    };
    let compile_ms = t_comp.elapsed().as_millis() as u64;
    if !comp.status.success() {
        let stderr = String::from_utf8_lossy(&comp.stderr);
        let detail = trim_rustc_stderr(&stderr, max_stderr_chars);
        let _ = fs::remove_dir_all(&tmp_dir);
        return fail_empty(
            W5ErrorCode::ERustCompileFailed.as_str().to_string(),
            detail,
            compile_ms,
            0,
        );
    }

    let t_exec = Instant::now();
    let mut child = match Command::new(&bin_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            return fail_empty(
                W5ErrorCode::ERustCompileFailed.as_str().to_string(),
                format!("exec spawn failed: {e}"),
                compile_ms,
                0,
            );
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
        return fail_empty(
            W5ErrorCode::ERustTimeout.as_str().to_string(),
            "candidate binary exceeded 2500ms timeout".to_string(),
            compile_ms,
            exec_ms,
        );
    }

    let out = child.wait_with_output();
    let _ = fs::remove_dir_all(&tmp_dir);
    let Ok(out) = out else {
        return fail_empty(
            "E_RUST_RUNTIME_PANIC".to_string(),
            "wait_with_output failed".to_string(),
            compile_ms,
            exec_ms,
        );
    };

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut pub_diags = Vec::new();
    let mut verdict_line = None;
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("PUB_FAIL_DIAG:") {
            pub_diags.push(rest.to_string());
        } else if line.starts_with("W7_VERDICT:") {
            verdict_line = Some(line.to_string());
        }
    }

    let expected_suffix = format!(":NONCE={nonce}");
    let Some(vline) = verdict_line else {
        return fail_empty(
            "E_RUST_RUNTIME_PANIC".to_string(),
            "runtime abort before verdict line".to_string(),
            compile_ms,
            exec_ms,
        );
    };
    if !vline.ends_with(&expected_suffix) {
        return fail_empty(
            W5ErrorCode::ERustHiddenTestFailed.as_str().to_string(),
            "nonce mismatch".to_string(),
            compile_ms,
            exec_ms,
        );
    }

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
    let hidden_executed = vline.contains(":HEXEC=1:");

    if vline.contains(":PANIC_PUB:") {
        return W7VerifyOutcome {
            passed: false,
            error_code: "E_RUST_RUNTIME_PANIC".to_string(),
            pub_passed: 0,
            hid_passed: hid_p,
            hidden_executed,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: "runtime panic during public examples".to_string(),
        };
    }
    if vline.contains(":PANIC_HID:") {
        return W7VerifyOutcome {
            passed: false,
            error_code: "E_RUST_RUNTIME_PANIC".to_string(),
            pub_passed: pub_p,
            hid_passed: 0,
            hidden_executed,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: format!("passed public {pub_p}/{W7_PUB_COUNT} but panicked during hidden tests"),
        };
    }
    if pub_p < W7_PUB_COUNT {
        let diag = if pub_diags.is_empty() {
            format!("failed public examples ({pub_p}/{W7_PUB_COUNT})")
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
        return W7VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustPublicTestFailed.as_str().to_string(),
            pub_passed: pub_p,
            hid_passed: hid_p,
            hidden_executed,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: diag,
        };
    }
    if hid_p < W7_HID_COUNT {
        return W7VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustHiddenTestFailed.as_str().to_string(),
            pub_passed: pub_p,
            hid_passed: hid_p,
            hidden_executed,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: format!(
                "passed public {pub_p}/{W7_PUB_COUNT} but failed hidden tests ({hid_p}/{W7_HID_COUNT})"
            ),
        };
    }

    W7VerifyOutcome {
        passed: true,
        error_code: "OK".to_string(),
        pub_passed: pub_p,
        hid_passed: hid_p,
        hidden_executed,
        nonce_attested: true,
        compile_ms,
        exec_ms,
        detail: "OK".to_string(),
    }
}

/// Strict Astra-bar `arm_0d` (`B=128`) operator-aware, literal-rebinding enumerator dispatch.
pub fn arm_0d_w7_select(task: &W7Task, budget: usize) -> Option<String> {
    match task.family {
        W6Family::F01 | W6Family::F02 | W6Family::F03 | W6Family::F04 => {
            families_a::arm_0d_select(task, budget)
        }
        W6Family::F05 | W6Family::F06 | W6Family::F07 | W6Family::F08 => {
            families_b::arm_0d_select(task, budget)
        }
    }
}

/// Strict Astra-bar public-only white-box factorized solver (`B=128`) dispatch.
pub fn arm_0d_fact_w7_select(task: &W7Task, budget: usize) -> Option<String> {
    match task.family {
        W6Family::F01 | W6Family::F02 | W6Family::F03 | W6Family::F04 => {
            families_a::arm_0d_fact_select(task, budget)
        }
        W6Family::F05 | W6Family::F06 | W6Family::F07 | W6Family::F08 => {
            families_b::arm_0d_fact_select(task, budget)
        }
    }
}
