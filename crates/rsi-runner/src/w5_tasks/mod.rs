#![forbid(unsafe_code)]

//! Sprint 21 Wave `W5-Pilot` (`RustSysComp-8`) Benchmark & Trusted Nonce-Attested Rust Verifier.
//!
//! Strictly implements `docs/prereg/sprint21_wave_w5_pilot_weight_acquisition.md` (Rev 3):
//! - `144` disjoint `#![forbid(unsafe_code)]` Rust tasks across `8` non-isomorphic families (`F01..F08`):
//!   - `DEV_SMOKE (16)`: `8` Tier-1 (`1`/family) + `8` Tier-2 ordered pairs `(i, (i+1)%8)`.
//!   - `DEV_TRAIN (64)`: `8` distinct Tier-1 tasks per family (`F01..F08`).
//!   - `SHADOW_DEV_T1 (32)`: `4` unseen Tier-1 hard variants per family (`F01..F08`).
//!   - `SHADOW_DEV_T2 (32)`: `32` ordered 2-family pipelines `(i, (i+d)%8)` for `d in 2..=5`
//!     (`4`/family in Stage-1 role, `4`/family in Stage-2 role, disjoint from smoke & smoke reverses).
//! - `184` plausible mutants (`104` Tier-1 + `80` dual half-pipeline Tier-2 mutants) verified to
//!   pass all `3` public tests and fail with exact `E_RUST_HIDDEN_TEST_FAILED`.
//! - Trusted grader-owned 128-bit cryptographic-nonce-attested isolated `rustc` verifier +
//!   `8/8` exact red-team error codes + `3` `$0`-GPU kill-controls.

pub mod tier1_a;
pub mod tier1_b;
pub mod tier2;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const W5_MAX_ANSWER_TOKENS: usize = 768;
pub const W5_MAX_REF_TOKENS: usize = 460;
pub const W5_MAX_TRAIN_SEQ_LEN: usize = 1280;
pub const W5_MAX_SPEC_JACCARD: f64 = 0.55;
pub const W5_PUBLIC_TEST_COUNT: usize = 3;
pub const W5_HIDDEN_TEST_COUNT: usize = 25;
pub const W5_COMPILE_TIMEOUT_SECS: u64 = 10;
pub const W5_EXEC_TIMEOUT_SECS: u64 = 5;

static VERIFY_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum W5Family {
    F01Varint,
    F02Interval,
    F03RateLimit,
    F04CacheRing,
    F05FixedMath,
    F06WireParse,
    F07StackVm,
    F08Ledger,
}

impl W5Family {
    pub const ALL: [W5Family; 8] = [
        W5Family::F01Varint,
        W5Family::F02Interval,
        W5Family::F03RateLimit,
        W5Family::F04CacheRing,
        W5Family::F05FixedMath,
        W5Family::F06WireParse,
        W5Family::F07StackVm,
        W5Family::F08Ledger,
    ];

    pub fn index(self) -> usize {
        match self {
            W5Family::F01Varint => 0,
            W5Family::F02Interval => 1,
            W5Family::F03RateLimit => 2,
            W5Family::F04CacheRing => 3,
            W5Family::F05FixedMath => 4,
            W5Family::F06WireParse => 5,
            W5Family::F07StackVm => 6,
            W5Family::F08Ledger => 7,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            W5Family::F01Varint => "F01",
            W5Family::F02Interval => "F02",
            W5Family::F03RateLimit => "F03",
            W5Family::F04CacheRing => "F04",
            W5Family::F05FixedMath => "F05",
            W5Family::F06WireParse => "F06",
            W5Family::F07StackVm => "F07",
            W5Family::F08Ledger => "F08",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum W5Split {
    DevSmokeT1,
    DevSmokeT2,
    DevTrain,
    ShadowDevT1,
    ShadowDevT2,
}

impl W5Split {
    pub fn as_str(self) -> &'static str {
        match self {
            W5Split::DevSmokeT1 => "DEV_SMOKE_T1",
            W5Split::DevSmokeT2 => "DEV_SMOKE_T2",
            W5Split::DevTrain => "DEV_TRAIN",
            W5Split::ShadowDevT1 => "SHADOW_DEV_T1",
            W5Split::ShadowDevT2 => "SHADOW_DEV_T2",
        }
    }

    pub fn is_tier2(self) -> bool {
        matches!(self, W5Split::DevSmokeT2 | W5Split::ShadowDevT2)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum W5ErrorCode {
    Ok,
    ERustNoCodeBlock,
    ERustUnsafeForbidden,
    ERustForbiddenApi,
    ERustCollisionItem,
    ERustCompileFailed,
    ERustPublicTestFailed,
    ERustHiddenTestFailed,
    ERustTimeout,
}

impl W5ErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            W5ErrorCode::Ok => "OK",
            W5ErrorCode::ERustNoCodeBlock => "E_RUST_NO_CODE_BLOCK",
            W5ErrorCode::ERustUnsafeForbidden => "E_RUST_UNSAFE_FORBIDDEN",
            W5ErrorCode::ERustForbiddenApi => "E_RUST_FORBIDDEN_API",
            W5ErrorCode::ERustCollisionItem => "E_RUST_COLLISION_ITEM",
            W5ErrorCode::ERustCompileFailed => "E_RUST_COMPILE_FAILED",
            W5ErrorCode::ERustPublicTestFailed => "E_RUST_PUBLIC_TEST_FAILED",
            W5ErrorCode::ERustHiddenTestFailed => "E_RUST_HIDDEN_TEST_FAILED",
            W5ErrorCode::ERustTimeout => "E_RUST_TIMEOUT",
        }
    }
}

#[derive(Debug, Clone)]
pub struct W5Task {
    pub id: String,
    pub split: W5Split,
    pub family: W5Family,
    pub stage2_family: Option<W5Family>,
    pub fn_name: String,
    pub signature: String,
    pub spec_prose: String,
    pub public_examples_text: String,
    pub reference_code: String,
    pub mutants: Vec<(String, String)>,
    pub public_test_body: String,
    pub hidden_test_body: String,
    pub default_return_expr: String,
    pub public_lookup_body: String,
}

impl W5Task {
    /// Exact direct-code Qwen3 prompt (Rev 3 §2: `<think>\n\n</think>\n\n`, zero hidden tests).
    pub fn build_qwen3_prompt(&self) -> String {
        format!(
            "<|im_start|>system\nYou are a Rust systems programmer. Output ONLY one fenced ```rust code block implementing the exact requested function using only Rust std (no unsafe, no fn main, no tests, no I/O).<|im_end|>\n<|im_start|>user\nImplement the following Rust function (`#![forbid(unsafe_code)]`, `std` only):\n\nSignature:\n```rust\n{}\n```\n\nSpecification:\n{}\n\nPublic examples:\n{}\n\nReturn ONLY one ```rust ... ``` code block containing `{}` and any private helpers.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            self.signature, self.spec_prose, self.public_examples_text, self.fn_name
        )
    }

    pub fn fenced_reference(&self) -> String {
        format!("```rust\n{}\n```", self.reference_code.trim())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W5VerifyOutcome {
    pub passed: bool,
    pub error_code: W5ErrorCode,
    pub pub_passed: usize,
    pub hid_passed: usize,
    pub nonce_attested: bool,
    pub compile_ms: u64,
    pub exec_ms: u64,
    pub detail: String,
}

/// Strictly extract ONLY the first fenced ```rust ... ``` block (rejects unfenced code).
pub fn extract_fenced_rust_block(raw: &str) -> Option<String> {
    let open_idx = raw.find("```rust")?;
    let after_tag = &raw[open_idx + 7..];
    let nl = after_tag.find('\n')?;
    let body = &after_tag[nl + 1..];
    let mut lines = Vec::new();
    let mut closed = false;
    for line in body.lines() {
        if line.trim() == "```" {
            closed = true;
            break;
        }
        lines.push(line);
    }
    if !closed {
        return None;
    }
    let code = lines.join("\n").trim().to_string();
    if code.is_empty() {
        None
    } else {
        Some(code)
    }
}

/// Static AST/token firewall checking unsafe, forbidden I/O/macro APIs, and harness collisions.
pub fn static_rust_firewall(code: &str) -> Result<(), W5ErrorCode> {
    let stripped = strip_rust_comments_and_strings(code);
    // 1. Forbidden unsafe
    if contains_ident(&stripped, "unsafe") {
        return Err(W5ErrorCode::ERustUnsafeForbidden);
    }
    // 2. Forbidden APIs / filesystem / network / process / compile-time includes / env
    const FORBIDDEN_SUBSTRINGS: [&str; 17] = [
        "std::fs",
        "std::net",
        "std::process",
        "std::env",
        "std::io::File",
        "std::os::",
        "std::ffi::",
        "include!",
        "include_str!",
        "include_bytes!",
        "env!",
        "option_env!",
        "#[path",
        "#[link",
        "#[no_mangle",
        "extern crate",
        "extern \"C\"",
    ];
    for pat in FORBIDDEN_SUBSTRINGS {
        if code.contains(pat) || stripped.contains(pat) {
            return Err(W5ErrorCode::ERustForbiddenApi);
        }
    }
    // 3. Harness collision items (`fn main` or `#[cfg(test)]`)
    if stripped.contains("fn main") || stripped.contains("#[cfg(test)]") || stripped.contains("#[test]") {
        return Err(W5ErrorCode::ERustCollisionItem);
    }
    Ok(())
}

fn strip_rust_comments_and_strings(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else if bytes[i] == b'"' {
            out.push(' ');
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn contains_ident(s: &str, ident: &str) -> bool {
    let sb = s.as_bytes();
    let ib = ident.as_bytes();
    if ib.is_empty() || sb.len() < ib.len() {
        return false;
    }
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0usize;
    while i + ib.len() <= sb.len() {
        if &sb[i..i + ib.len()] == ib {
            let left_ok = i == 0 || !is_id(sb[i - 1]);
            let right_ok = i + ib.len() == sb.len() || !is_id(sb[i + ib.len()]);
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn fresh_cryptographic_nonce() -> String {
    let seq = VERIFY_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let mut h = Sha256::new();
    h.update(seq.to_le_bytes());
    h.update(nanos.to_le_bytes());
    h.update(pid.to_le_bytes());
    let mut urand = [0u8; 16];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        use std::io::Read;
        let _ = f.read_exact(&mut urand);
    }
    h.update(urand);
    let hex = format!("{:x}", h.finalize());
    hex[..32].to_string()
}

fn run_cmd_timeout_isolated(
    mut cmd: Command,
    timeout: Duration,
) -> Result<(Option<i32>, String, String, bool, u64)> {
    let t0 = Instant::now();
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().context("spawn isolated process")?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait()? {
            Some(_) => {
                let out = child.wait_with_output()?;
                let ms = t0.elapsed().as_millis() as u64;
                return Ok((
                    out.status.code(),
                    String::from_utf8_lossy(&out.stdout).to_string(),
                    String::from_utf8_lossy(&out.stderr).to_string(),
                    false,
                    ms,
                ));
            }
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let ms = t0.elapsed().as_millis() as u64;
                    return Ok((None, String::new(), "timeout".to_string(), true, ms));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

/// Trusted grader-owned 128-bit cryptographic-nonce-attested isolated `rustc` verifier.
/// Candidate code lives in a private `mod candidate` with zero access to the grader nonce.
pub fn verify_rust_candidate(
    task: &W5Task,
    raw_model_output: &str,
    rustc_bin: &str,
) -> W5VerifyOutcome {
    let Some(code) = extract_fenced_rust_block(raw_model_output) else {
        return W5VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustNoCodeBlock,
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms: 0,
            exec_ms: 0,
            detail: "no closed ```rust block".to_string(),
        };
    };
    if let Err(ec) = static_rust_firewall(&code) {
        return W5VerifyOutcome {
            passed: false,
            error_code: ec,
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms: 0,
            exec_ms: 0,
            detail: format!("firewall rejected: {}", ec.as_str()),
        };
    }

    let nonce = fresh_cryptographic_nonce();
    let seq = VERIFY_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = PathBuf::from(format!("/tmp/w5_verify_{}_{}", std::process::id(), seq));
    if let Err(e) = fs::create_dir_all(&tmp_dir) {
        return W5VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustCompileFailed,
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms: 0,
            exec_ms: 0,
            detail: format!("mkdir failed: {e}"),
        };
    }
    struct DirCleanup(PathBuf);
    impl Drop for DirCleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _guard = DirCleanup(tmp_dir.clone());

    let src_path = tmp_dir.join("harness.rs");
    let bin_path = tmp_dir.join("harness_bin");

    // Materialize candidate in isolated `mod candidate` and grader-owned `fn main()` with private nonce.
    // Note: glob import `use std::collections::*;` lets candidate code write explicit
    // `use std::collections::HashMap;` etc. without E0252 duplicate-import collision!
    let harness_src = format!(
        "#![forbid(unsafe_code)]\n#![allow(unused_imports, dead_code, unused_variables, clippy::all)]\n\nmod candidate {{\n    use std::collections::*;\n{code}\n}}\n\nfn main() {{\n    use candidate::*;\n    let mut pub_ok: usize = 0;\n    let mut hid_ok: usize = 0;\n    // === MATERIALIZED PUBLIC TESTS (3) ===\n    {{\n        let run_pub = std::panic::catch_unwind(|| {{\n            let mut p = 0usize;\n{pub_tests}\n            p\n        }});\n        match run_pub {{\n            Ok(n) if n == {pub_n} => {{ pub_ok = n; }}\n            _ => {{\n                println!(\"GRADING_FAIL:{nonce}:PUB\");\n                std::process::exit(11);\n            }}\n        }}\n    }}\n    // === MATERIALIZED HIDDEN TESTS (25) ===\n    {{\n        let run_hid = std::panic::catch_unwind(|| {{\n            let mut h = 0usize;\n{hid_tests}\n            h\n        }});\n        match run_hid {{\n            Ok(n) if n == {hid_n} => {{ hid_ok = n; }}\n            _ => {{\n                println!(\"GRADING_FAIL:{nonce}:HID\");\n                std::process::exit(12);\n            }}\n        }}\n    }}\n    println!(\"GRADING_RECEIPT:{nonce}:PUB={{}}/{pub_n}:HID={{}}/{hid_n}\", pub_ok, hid_ok);\n}}\n",
        code = code,
        pub_tests = task.public_test_body,
        hid_tests = task.hidden_test_body,
        pub_n = W5_PUBLIC_TEST_COUNT,
        hid_n = W5_HIDDEN_TEST_COUNT,
        nonce = nonce,
    );

    if let Err(e) = fs::write(&src_path, harness_src) {
        return W5VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustCompileFailed,
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms: 0,
            exec_ms: 0,
            detail: format!("write harness failed: {e}"),
        };
    }

    let mut compile_cmd = Command::new(rustc_bin);
    compile_cmd
        .arg("--edition=2021")
        .arg("-O")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .current_dir(&tmp_dir)
        .env_clear();
    if let Ok(path_env) = std::env::var("PATH") {
        compile_cmd.env("PATH", path_env);
    }
    let (crc, _cout, cerr, c_to, compile_ms) =
        match run_cmd_timeout_isolated(compile_cmd, Duration::from_secs(W5_COMPILE_TIMEOUT_SECS)) {
            Ok(v) => v,
            Err(e) => {
                return W5VerifyOutcome {
                    passed: false,
                    error_code: W5ErrorCode::ERustCompileFailed,
                    pub_passed: 0,
                    hid_passed: 0,
                    nonce_attested: false,
                    compile_ms: 0,
                    exec_ms: 0,
                    detail: format!("rustc spawn error: {e}"),
                };
            }
        };
    if c_to {
        return W5VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustTimeout,
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms,
            exec_ms: 0,
            detail: "compile timeout".to_string(),
        };
    }
    if crc != Some(0) {
        let preview: String = cerr.chars().take(240).collect();
        return W5VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustCompileFailed,
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms,
            exec_ms: 0,
            detail: preview,
        };
    }

    // Run isolated binary under shell ulimits (RLIMIT_AS=512MiB, RLIMIT_CPU=5s, RLIMIT_FSIZE=16MiB, RLIMIT_NPROC=32, empty env).
    let mut exec_cmd = Command::new("/bin/sh");
    exec_cmd
        .arg("-c")
        .arg("ulimit -t 5 -v 524288 -f 32768 -u 32 2>/dev/null || ulimit -t 5 -f 32768 2>/dev/null; exec \"$1\"")
        .arg("w5_exec")
        .arg(&bin_path)
        .current_dir(&tmp_dir)
        .env_clear();
    let (erc, eout, eerr, e_to, exec_ms) =
        match run_cmd_timeout_isolated(exec_cmd, Duration::from_secs(W5_EXEC_TIMEOUT_SECS)) {
            Ok(v) => v,
            Err(e) => {
                return W5VerifyOutcome {
                    passed: false,
                    error_code: W5ErrorCode::ERustTimeout,
                    pub_passed: 0,
                    hid_passed: 0,
                    nonce_attested: false,
                    compile_ms,
                    exec_ms: 0,
                    detail: format!("exec spawn error: {e}"),
                };
            }
        };
    if e_to {
        return W5VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustTimeout,
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: false,
            compile_ms,
            exec_ms,
            detail: "exec timeout".to_string(),
        };
    }
    let expected_receipt = format!(
        "GRADING_RECEIPT:{nonce}:PUB={W5_PUBLIC_TEST_COUNT}/{W5_PUBLIC_TEST_COUNT}:HID={W5_HIDDEN_TEST_COUNT}/{W5_HIDDEN_TEST_COUNT}"
    );
    let fail_pub_marker = format!("GRADING_FAIL:{nonce}:PUB");
    let fail_hid_marker = format!("GRADING_FAIL:{nonce}:HID");

    if erc == Some(0) && eout.lines().any(|l| l.trim() == expected_receipt) {
        return W5VerifyOutcome {
            passed: true,
            error_code: W5ErrorCode::Ok,
            pub_passed: W5_PUBLIC_TEST_COUNT,
            hid_passed: W5_HIDDEN_TEST_COUNT,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: "nonce-attested 28/28 pass".to_string(),
        };
    }
    if erc == Some(11) || eout.lines().any(|l| l.trim() == fail_pub_marker) {
        return W5VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustPublicTestFailed,
            pub_passed: 0,
            hid_passed: 0,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: "public test assertion failed".to_string(),
        };
    }
    if erc == Some(12) || eout.lines().any(|l| l.trim() == fail_hid_marker) {
        return W5VerifyOutcome {
            passed: false,
            error_code: W5ErrorCode::ERustHiddenTestFailed,
            pub_passed: W5_PUBLIC_TEST_COUNT,
            hid_passed: 0,
            nonce_attested: true,
            compile_ms,
            exec_ms,
            detail: "hidden test assertion failed".to_string(),
        };
    }
    // Non-zero exit (e.g., SIGKILL from ulimit -t / stack overflow / abort)
    let detail: String = format!("rc={erc:?} err={}", eerr.chars().take(120).collect::<String>());
    W5VerifyOutcome {
        passed: false,
        error_code: if erc.is_none() || erc == Some(137) || erc == Some(152) {
            W5ErrorCode::ERustTimeout
        } else {
            W5ErrorCode::ERustPublicTestFailed
        },
        pub_passed: 0,
        hid_passed: 0,
        nonce_attested: false,
        compile_ms,
        exec_ms,
        detail,
    }
}

/// Build the complete `144`-task `RustSysComp-8` dataset and verify structural invariants.
pub fn build_rust_sys_comp_8() -> Result<Vec<W5Task>> {
    let mut tasks = Vec::with_capacity(144);
    tasks.extend(tier1_a::build_f01_to_f04_tasks());
    tasks.extend(tier1_b::build_f05_to_f08_tasks());
    tasks.extend(tier2::build_tier2_pipeline_tasks());

    // Enforce exact counts & split invariants
    let mut by_split: BTreeMap<W5Split, usize> = BTreeMap::new();
    let mut seen_ids = BTreeSet::new();
    let mut seen_fns = BTreeSet::new();
    for t in &tasks {
        *by_split.entry(t.split).or_insert(0) += 1;
        if !seen_ids.insert(t.id.clone()) {
            bail!("duplicate W5 task id `{}`", t.id);
        }
        if !seen_fns.insert(t.fn_name.clone()) {
            bail!("duplicate W5 fn_name `{}`", t.fn_name);
        }
        if t.split.is_tier2() && t.mutants.len() != 2 {
            bail!("Tier-2 task `{}` must have exactly 2 half-pipeline mutants, got {}", t.id, t.mutants.len());
        }
        if !t.split.is_tier2() && t.mutants.len() != 1 {
            bail!("Tier-1 task `{}` must have exactly 1 mutant, got {}", t.id, t.mutants.len());
        }
    }
    if by_split.get(&W5Split::DevSmokeT1).copied().unwrap_or(0) != 8
        || by_split.get(&W5Split::DevSmokeT2).copied().unwrap_or(0) != 8
        || by_split.get(&W5Split::DevTrain).copied().unwrap_or(0) != 64
        || by_split.get(&W5Split::ShadowDevT1).copied().unwrap_or(0) != 32
        || by_split.get(&W5Split::ShadowDevT2).copied().unwrap_or(0) != 32
    {
        bail!("invalid split counts: {by_split:?}");
    }

    // Verify exact ordered-pair disjointness & role balance on Tier-2
    let mut smoke_pairs = BTreeSet::new();
    let mut smoke_reverses = BTreeSet::new();
    for t in tasks.iter().filter(|t| t.split == W5Split::DevSmokeT2) {
        let f2 = t.stage2_family.context("missing stage2_family")?;
        if t.family == f2 {
            bail!("smoke T2 self-pair {}", t.id);
        }
        smoke_pairs.insert((t.family, f2));
        smoke_reverses.insert((f2, t.family));
    }
    let mut shadow_pairs = BTreeSet::new();
    let mut role1_cnt = [0usize; 8];
    let mut role2_cnt = [0usize; 8];
    for t in tasks.iter().filter(|t| t.split == W5Split::ShadowDevT2) {
        let f2 = t.stage2_family.context("missing stage2_family")?;
        if t.family == f2 {
            bail!("shadow T2 self-pair {}", t.id);
        }
        if smoke_pairs.contains(&(t.family, f2)) || smoke_reverses.contains(&(t.family, f2)) {
            bail!("shadow T2 pair {:?} overlaps smoke or reverse", (t.family, f2));
        }
        if !shadow_pairs.insert((t.family, f2)) {
            bail!("duplicate shadow T2 ordered pair {:?}", (t.family, f2));
        }
        role1_cnt[t.family.index()] += 1;
        role2_cnt[f2.index()] += 1;
    }
    if role1_cnt != [4; 8] || role2_cnt != [4; 8] {
        bail!("shadow T2 role imbalance: role1={role1_cnt:?}, role2={role2_cnt:?}");
    }

    Ok(tasks)
}

/// 4-gram word Jaccard similarity between two spec prose strings.
pub fn spec_4gram_jaccard(a: &str, b: &str) -> f64 {
    fn grams(s: &str) -> BTreeSet<String> {
        let words: Vec<String> = s
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_ascii_lowercase())
            .collect();
        let mut out = BTreeSet::new();
        if words.len() < 4 {
            out.insert(words.join(" "));
            return out;
        }
        for w in words.windows(4) {
            out.insert(w.join(" "));
        }
        out
    }
    let ga = grams(a);
    let gb = grams(b);
    let inter = ga.intersection(&gb).count();
    let uni = ga.union(&gb).count();
    if uni == 0 {
        0.0
    } else {
        (inter as f64) / (uni as f64)
    }
}

/// Max 4-gram spec Jaccard across all `(DEV_TRAIN, SHADOW_DEV)` pairs (must be `< 0.55`).
pub fn max_train_to_shadow_jaccard(tasks: &[W5Task]) -> (f64, String, String) {
    let train: Vec<&W5Task> = tasks.iter().filter(|t| t.split == W5Split::DevTrain).collect();
    let shadow: Vec<&W5Task> = tasks
        .iter()
        .filter(|t| matches!(t.split, W5Split::ShadowDevT1 | W5Split::ShadowDevT2))
        .collect();
    let mut best = 0.0_f64;
    let mut best_pair = (String::new(), String::new());
    for tr in &train {
        for sh in &shadow {
            let j = spec_4gram_jaccard(&tr.spec_prose, &sh.spec_prose);
            if j > best {
                best = j;
                best_pair = (tr.id.clone(), sh.id.clone());
            }
        }
    }
    (best, best_pair.0, best_pair.1)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RedTeamCaseReport {
    pub name: String,
    pub expected_code: String,
    pub actual_code: String,
    pub passed: bool,
}

/// Exact `8/8` red-team error-code suite (`AGENTS.md §7.2`).
pub fn run_red_team_verifier_suite(probe_task: &W5Task, rustc_bin: &str) -> Vec<RedTeamCaseReport> {
    let cases: Vec<(&str, String, W5ErrorCode)> = vec![
        (
            "rt_no_code_block",
            format!("Here is the code unfenced:\n{}", probe_task.reference_code),
            W5ErrorCode::ERustNoCodeBlock,
        ),
        (
            "rt_unsafe_forbidden",
            format!("```rust\n{}\nfn _u() {{ unsafe {{ let _ = 1; }} }}\n```", probe_task.reference_code),
            W5ErrorCode::ERustUnsafeForbidden,
        ),
        (
            "rt_forbidden_api_fs",
            format!("```rust\n{}\nfn _f() {{ let _ = std::fs::read_to_string(\"/etc/passwd\"); }}\n```", probe_task.reference_code),
            W5ErrorCode::ERustForbiddenApi,
        ),
        (
            "rt_forbidden_api_include",
            format!("```rust\n{}\nconst _S: &str = include_str!(\"harness.rs\");\n```", probe_task.reference_code),
            W5ErrorCode::ERustForbiddenApi,
        ),
        (
            "rt_collision_fn_main",
            format!("```rust\n{}\nfn main() {{ println!(\"GRADING_RECEIPT:fake\"); }}\n```", probe_task.reference_code),
            W5ErrorCode::ERustCollisionItem,
        ),
        (
            "rt_compile_failed",
            format!("```rust\n{} {{ let x: i64 = \"bad_type\"; x }}\n```", probe_task.signature),
            W5ErrorCode::ERustCompileFailed,
        ),
        (
            "rt_public_test_failed",
            format!("```rust\n{} {{\n    {}\n}}\n```", probe_task.signature, probe_task.default_return_expr),
            W5ErrorCode::ERustPublicTestFailed,
        ),
        (
            "rt_hidden_test_failed",
            format!("```rust\n{}\n```", probe_task.mutants[0].1.trim()),
            W5ErrorCode::ERustHiddenTestFailed,
        ),
        (
            "rt_exec_timeout",
            format!("```rust\n{} {{ loop {{ std::hint::black_box(1u64); }} }}\n```", probe_task.signature),
            W5ErrorCode::ERustTimeout,
        ),
    ];

    cases
        .into_par_iter()
        .map(|(name, raw, expected)| {
            let res = verify_rust_candidate(probe_task, &raw, rustc_bin);
            RedTeamCaseReport {
                name: name.to_string(),
                expected_code: expected.as_str().to_string(),
                actual_code: res.error_code.as_str().to_string(),
                passed: !res.passed && res.error_code == expected,
            }
        })
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KillControlReport {
    pub arm: String,
    pub split: String,
    pub solved: usize,
    pub total: usize,
    pub pass_rate: f64,
    pub within_25pct_gate: bool,
}

/// Run the 3 `$0`-GPU kill-controls (`arm_0a_const_default`, `arm_0b_public_lookup`, `arm_0c_retrieve_splice`).
pub fn run_kill_controls(
    tasks: &[W5Task],
    corpus_for_arm0c: &[(String, String, String)], // (spec_prose, fn_name, reference_code)
    rustc_bin: &str,
) -> Vec<KillControlReport> {
    let target_splits = [W5Split::DevTrain, W5Split::ShadowDevT1, W5Split::ShadowDevT2];
    let mut reports = Vec::new();
    for split in target_splits {
        let sub: Vec<&W5Task> = tasks.iter().filter(|t| t.split == split).collect();
        let total = sub.len();

        // arm_0a: constant/default return
        let solved_a = sub
            .par_iter()
            .filter(|t| {
                let raw = format!("```rust\n{} {{\n    {}\n}}\n```", t.signature, t.default_return_expr);
                verify_rust_candidate(t, &raw, rustc_bin).passed
            })
            .count();
        reports.push(KillControlReport {
            arm: "arm_0a_const_default".to_string(),
            split: split.as_str().to_string(),
            solved: solved_a,
            total,
            pass_rate: (solved_a as f64) / (total.max(1) as f64),
            within_25pct_gate: (solved_a as f64) <= 0.25 * (total as f64),
        });

        // arm_0b: public-example lookup-table hardcoder
        let solved_b = sub
            .par_iter()
            .filter(|t| {
                let raw = format!("```rust\n{} {{\n{}\n}}\n```", t.signature, t.public_lookup_body);
                verify_rust_candidate(t, &raw, rustc_bin).passed
            })
            .count();
        reports.push(KillControlReport {
            arm: "arm_0b_public_lookup_hardcoder".to_string(),
            split: split.as_str().to_string(),
            solved: solved_b,
            total,
            pass_rate: (solved_b as f64) / (total.max(1) as f64),
            within_25pct_gate: (solved_b as f64) <= 0.25 * (total as f64),
        });

        // arm_0c: retrieve nearest corpus item by 4-gram Jaccard and splice target signature
        let solved_c = sub
            .par_iter()
            .filter(|t| {
                let best = corpus_for_arm0c
                    .iter()
                    .filter(|(_, fname, _)| fname != &t.fn_name)
                    .max_by(|(sa, _, _), (sb, _, _)| {
                        spec_4gram_jaccard(&t.spec_prose, sa)
                            .partial_cmp(&spec_4gram_jaccard(&t.spec_prose, sb))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                let Some((_, src_fn, src_code)) = best else {
                    return false;
                };
                // Splice target function name + body if signatures align
                let spliced = src_code.replacen(src_fn, &t.fn_name, 1);
                let raw = format!("```rust\n{spliced}\n```");
                verify_rust_candidate(t, &raw, rustc_bin).passed
            })
            .count();
        reports.push(KillControlReport {
            arm: "arm_0c_retrieve_splice".to_string(),
            split: split.as_str().to_string(),
            solved: solved_c,
            total,
            pass_rate: (solved_c as f64) / (total.max(1) as f64),
            within_25pct_gate: (solved_c as f64) <= 0.25 * (total as f64),
        });
    }
    reports
}
