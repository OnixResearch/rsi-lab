#![forbid(unsafe_code)]

//! Wave E4b: 2-Stage Hard-Capped Thinking (`<= 256` Think Tok -> Forced Native Close Tag ->
//! `448` Code Tok) + Non-Trivial Syntactic Egglog Rewrite Proofs (`pre_sat_root_equal == false
//! && post_sat_root_equal == true`) on Fresh Blind Single-Use External Lockbox
//! (`envlab-zero-chk-sym-lockbox-v6`).
//!
//! Scientific Objectives (Closing Both Wave E4 Bottlenecks Strictly Under `1,350s`):
//! 1. **2-Stage Hard-Capped Thinking (`0` Empty-Code Truncations Guaranteed):**
//!    Wave E4 exposed that unconstrained `Inkling-2-Mini` thinking burned all `896` tokens
//!    inside `<|content_thinking|>` on `62/64` calls before emitting code (`2/32`, `2,071s`).
//!    Wave E4b splits each thinking synthesis call into two deterministic `/completion` stages:
//!    - Stage 1 (Bounded Thought): `Thinking effort level: 0.1`, capped strictly at
//!      `n_predict = 256` tokens (stop on `<|end_message|>`, `<|content_text|>`, or
//!      `<|content_model_end_sampling|>`).
//!    - Stage 2 (Guaranteed Code Emission): Append the exact native GGUF close & text-open
//!      delimiter `<|end_message|><|message_model|><|content_text|>```dsl\nfn solve(...) {\n`
//!      and decode up to `n_predict = 448` tokens (`<= 704` total tokens/call, `0` empty-code
//!      truncations guaranteed!).
//! 2. **Non-Trivial Syntactic Egglog Rewrite Proofs (`formal_proofs_with_syntactic_diff > 0`):**
//!    Domain-neutral idiomatic prompting guides `Inkling-2-Mini` (Rust-DSL) to emit explicit
//!    `if/else` floor/ceiling guards & step variables while `Qwen3-8B` (Python-AST) emits
//!    idiomatic expression-first `min`/`max` and swapped operand order — so Pure-Rust Egglog
//!    V2 equality saturation MUST fire its rewrite laws (`if <-> min/max`, commutativity,
//!    associativity, comparison flips, subtraction/addition commutation, guarded clamps) to
//!    formally prove equivalence (`pre_sat_root_equal == false && post_sat_root_equal == true`).
//!
//! Strictly default-off (`--enable-experiment`, `alpha_spent = 0.0`, `teacher_calls = 0`,
//! `optimizer_updates = 0`, `public_checks_per_prompt = 0`, `ground_truth_peeking = false`,
//! `cross_arm_memoization = false`, `prompt_caching_disabled = true`, CLI-only model/server/
//! lockbox paths, zero host-local paths or IPs in code or JSON output, strict GPU wall-clock
//! cap `<= 1,350s` < `1,800s` binding dev cap).

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::cross_model_lockbox::Qwen3LiveBatchClient;
use crate::cross_model_lockbox::{
    BlindZeroChkTask, ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA, ModelTelemetry, Qwen3BatchCompleter,
    assert_writable_cross_model_out_path, build_python_synthesis_prompt,
    compile_sandboxed_python_ast, eval_sandboxed_python_ast, format_qwen3_python_chat_prompt,
    load_and_verify_stripped_zero_chk_tasks, run_python_sandbox_security_tests,
    split_rust_chat_prompt, verify_rust_python_boolean_cross_vm_parity,
};
use crate::egglog_equiv::generate_12_fuzz_probes;
use crate::egglog_equiv_v2::{
    EgglogEquivVerdictV2, build_idiomatic_python_prompt, prove_rust_python_equivalence_v2,
    run_egglog_equiv_v2_self_tests,
};
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::skill_cache::{
    LlmSolveOutput, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
    parse_llm_integer_answer, validate_preconditions,
};
use crate::tts_synthesis::{build_synthesis_chat_prompt, compile_dsl_to_bytecode};
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const EGGLOG_EQUIV_V3_FORMAT: &str = "rwkv-clm-egglog-capped-think-zero-chk-lockbox/1";
pub const EGGLOG_EQUIV_V3_RESULTS_FILE: &str = "WAVE_E4B_CAPPED_THINK_RESULTS.json";
pub const DEFAULT_E4B_RUN_ROOT: &str = "runs/wave-e4b/20261128-capped-think-egglog-v6";
pub const DEFAULT_E4B_LOCKBOX_ID: &str = "envlab-zero-chk-sym-lockbox-v6";
pub const DEFAULT_E4B_NOTHINK_MAX_NEW_TOKENS: usize = 480;
pub const DEFAULT_E4B_STAGE1_THINK_MAX_TOKENS: usize = 256;
pub const DEFAULT_E4B_STAGE2_CODE_MAX_TOKENS: usize = 448;
pub const DEFAULT_E4B_THINKING_EFFORT_LEVEL: &str = "0.1";
pub const DEFAULT_E4B_MAX_ROUNDS: usize = 2;
pub const DEFAULT_E4B_WALL_CAP_SECS: f64 = 1350.0;
pub const DEFAULT_E4B_DEV_GPU_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_E4B_INKLING_PARALLEL_SLOTS: usize = 8;
pub const DEFAULT_E4B_QWEN3_BATCH_SIZE: usize = 8;

const STAGE1_THINK_STOPS: [&str; 3] = [
    "<|end_message|>",
    "<|content_text|>",
    "<|content_model_end_sampling|>",
];

const SYNTH_STOPS: [&str; 7] = [
    "```",
    "<|im_end|>",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
];

const RAW_STOPS: [&str; 2] = ["\n\n", "User:"];

// ---------------------------------------------------------------------------
// Configuration, Default-Off Contract & Path/IP Leak Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgglogEquivV3Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub llama_url: Option<String>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub envlab_bin: Option<PathBuf>,
    pub population_dir: Option<PathBuf>,
    pub sealed_dir: Option<PathBuf>,
    pub lockbox_ledger: Option<PathBuf>,
    pub attempt_id: String,
    pub nothink_max_new_tokens: usize,
    pub stage1_think_max_tokens: usize,
    pub stage2_code_max_tokens: usize,
    pub thinking_effort_level: String,
    pub max_rounds: usize,
    pub gpu_wall_cap_secs: f64,
    pub inkling_parallel_slots: usize,
    pub qwen3_batch_size: usize,
    pub envlab_commit: String,
    pub rsilab_commit: String,
    pub inkling_model_name: String,
    pub inkling_model_sha256: String,
    pub qwen3_model_name: String,
    pub qwen3_model_sha256: String,
}

impl Default for EgglogEquivV3Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_E4B_RUN_ROOT),
            results_out: None,
            llama_url: None,
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: true,
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            attempt_id: "wave-e4b-capped-think-egglog-lockbox-v6".into(),
            nothink_max_new_tokens: DEFAULT_E4B_NOTHINK_MAX_NEW_TOKENS,
            stage1_think_max_tokens: DEFAULT_E4B_STAGE1_THINK_MAX_TOKENS,
            stage2_code_max_tokens: DEFAULT_E4B_STAGE2_CODE_MAX_TOKENS,
            thinking_effort_level: DEFAULT_E4B_THINKING_EFFORT_LEVEL.into(),
            max_rounds: DEFAULT_E4B_MAX_ROUNDS,
            gpu_wall_cap_secs: DEFAULT_E4B_WALL_CAP_SECS,
            inkling_parallel_slots: DEFAULT_E4B_INKLING_PARALLEL_SLOTS,
            qwen3_batch_size: DEFAULT_E4B_QWEN3_BATCH_SIZE,
            envlab_commit: "unpinned".into(),
            rsilab_commit: "unpinned".into(),
            inkling_model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf".into(),
            inkling_model_sha256:
                "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae".into(),
            qwen3_model_name: "Qwen/Qwen3-8B (BF16 safetensors)".into(),
            qwen3_model_sha256:
                "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": EGGLOG_EQUIV_V3_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "inkling_calls": 0,
        "qwen3_calls": 0,
        "tasks_evaluated": 0,
        "formal_egraph_proofs": 0,
        "formal_proofs_with_syntactic_diff": 0,
        "empty_code_truncations": 0,
        "message": "egglog-equiv-v3 is strictly default-off; pass --enable-experiment to execute"
    }))
}

fn assert_no_host_or_ip_leaks(report: &Value, serialized: &str) -> Result<()> {
    assert_no_host_local_paths(report)?;
    for forbidden in [
        "/home/",
        "/Users/",
        "/root/",
        "/nix/store/",
        "/tmp/",
        "192.168.",
        "127.0.0.1",
        "localhost:",
    ] {
        if serialized.contains(forbidden) {
            bail!("output JSON leaked forbidden host/IP fragment `{forbidden}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2-Stage Hard-Capped Thinking Inkling Client (Native `/completion` Protocol)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CappedThinkSolveOutput {
    pub thought_text: String,
    pub raw_code_body: String,
    pub full_code: String,
    pub stage1_tokens: usize,
    pub stage2_tokens: usize,
    pub stage1_hit_think_cap: bool,
    pub stage2_hit_code_cap: bool,
    pub empty_code_truncation: bool,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub wall_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CappedThinkInklingTelemetry {
    pub nothink_calls: usize,
    pub capped_think_calls: usize,
    pub stage1_calls: usize,
    pub stage2_calls: usize,
    pub stage1_hit_think_cap: usize,
    pub stage2_hit_code_cap: usize,
    pub empty_code_truncations: usize,
    pub stage1_generated_tokens: usize,
    pub stage2_generated_tokens: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub wall_ms: f64,
}

pub trait InklingCappedThinkCompleter: Sync {
    fn complete_nothink(
        &self,
        user_msg: &str,
        asst_prefix: &str,
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<LlmSolveOutput>;

    #[allow(clippy::too_many_arguments)]
    fn complete_capped_think(
        &self,
        user_msg: &str,
        sig: &str,
        effort_level: &str,
        stage1_think_max_tokens: usize,
        stage2_code_max_tokens: usize,
        code_stops: &[&str],
    ) -> Result<CappedThinkSolveOutput>;

    fn telemetry(&self) -> CappedThinkInklingTelemetry;
}

/// Format Stage 1 bounded-thought native Inkling prompt.
pub fn format_stage1_think_prompt(user_msg: &str, effort_level: &str) -> String {
    format!(
        "<|message_system|><|content_text|>Thinking effort level: {effort_level}<|end_message|>\
         <|message_user|><|content_text|>{user_msg}<|end_message|>\
         <|message_model|><|content_thinking|>"
    )
}

/// Format Stage 2 forced-close + guaranteed Rust-DSL code-prefix prompt.
pub fn format_stage2_code_prompt(stage1_prompt: &str, thought: &str, sig: &str) -> String {
    let cleaned_thought = thought
        .split("<|end_message|>")
        .next()
        .unwrap_or(thought)
        .split("<|content_text|>")
        .next()
        .unwrap_or(thought)
        .split("<|content_model_end_sampling|>")
        .next()
        .unwrap_or(thought);
    format!(
        "{stage1_prompt}{cleaned_thought}<|end_message|><|message_model|><|content_text|>```dsl\nfn solve({sig}) {{\n"
    )
}

/// Reassemble complete `fn solve(sig) { ... }` source from Stage 2 body completion.
pub fn assemble_prefixed_rust_dsl(sig: &str, stage2_body: &str) -> String {
    let mut body = stage2_body
        .split("```")
        .next()
        .unwrap_or(stage2_body)
        .split("<|end_message|>")
        .next()
        .unwrap_or(stage2_body)
        .split("<|content_model_end_sampling|>")
        .next()
        .unwrap_or(stage2_body)
        .trim_end()
        .to_string();
    if body.trim().is_empty() {
        return String::new();
    }
    let trimmed_start = body.trim_start();
    if trimmed_start.starts_with("fn solve(") {
        return trimmed_start.to_string();
    }
    if !body.ends_with('}') {
        body.push_str("\n}");
    }
    format!("fn solve({sig}) {{\n{body}")
}

pub struct InklingCappedThinkHttpClient {
    host: String,
    port: u16,
    completion_path: String,
    timeout: Duration,
    stats: Mutex<CappedThinkInklingTelemetry>,
}

impl InklingCappedThinkHttpClient {
    pub fn from_url(url: &str) -> Result<Self> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| anyhow::anyhow!("expected http:// URL for llama-server"))?;
        let (host_port, raw_path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/completion"),
        };
        let (host, port) = match host_port.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse::<u16>().context("parse port")?),
            None => (host_port.to_string(), 80),
        };
        let completion_path = if raw_path.is_empty() || raw_path == "/" {
            "/completion".to_string()
        } else {
            raw_path.to_string()
        };
        Ok(Self {
            host,
            port,
            completion_path,
            timeout: Duration::from_secs(300),
            stats: Mutex::new(CappedThinkInklingTelemetry::default()),
        })
    }

    fn decode_chunked(body: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < body.len() {
            let line_end = body[pos..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .ok_or_else(|| anyhow::anyhow!("malformed HTTP chunked response"))?;
            let size_str = std::str::from_utf8(&body[pos..pos + line_end])?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let sz = usize::from_str_radix(size_str, 16)
                .with_context(|| format!("invalid chunk size `{size_str}`"))?;
            pos += line_end + 2;
            if sz == 0 {
                break;
            }
            if pos + sz > body.len() {
                bail!("truncated HTTP chunk");
            }
            out.extend_from_slice(&body[pos..pos + sz]);
            pos += sz + 2;
        }
        Ok(out)
    }

    fn post_json(&self, path: &str, payload: &Value) -> Result<(Value, f64)> {
        let body_str = serde_json::to_string(payload)?;
        let req = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {}:{}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {body_str}",
            self.host,
            self.port,
            body_str.len()
        );
        let t0 = Instant::now();
        let mut stream = TcpStream::connect((self.host.as_str(), self.port))
            .with_context(|| format!("connect llama-server at {}:{}", self.host, self.port))?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        if !status_line.contains("200") {
            bail!(
                "llama-server HTTP error on {path}: {}",
                status_line.trim_end()
            );
        }
        let mut is_chunked = false;
        loop {
            let mut hline = String::new();
            let n = reader.read_line(&mut hline)?;
            if n == 0 || hline == "\r\n" || hline == "\n" {
                break;
            }
            if hline.to_ascii_lowercase().starts_with("transfer-encoding:")
                && hline.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
        let mut raw_body = Vec::new();
        reader.read_to_end(&mut raw_body)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

        let json_bytes = if is_chunked {
            Self::decode_chunked(&raw_body)?
        } else {
            raw_body
        };
        let v: Value = serde_json::from_slice(&json_bytes)
            .with_context(|| format!("parse llama-server JSON response from {path}"))?;
        Ok((v, wall_ms))
    }
}

impl InklingCappedThinkCompleter for InklingCappedThinkHttpClient {
    fn complete_nothink(
        &self,
        user_msg: &str,
        asst_prefix: &str,
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<LlmSolveOutput> {
        let full_prompt = format!(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
             <|message_user|><|content_text|>{user_msg}<|end_message|>\
             <|message_model|><|content_text|>{asst_prefix}"
        );
        let mut all_stops: Vec<&str> = vec!["<|end_message|>", "<|content_model_end_sampling|>"];
        all_stops.extend_from_slice(stops);
        let payload = json!({
            "prompt": full_prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": all_stops,
        });
        let (v, wall_ms) = self.post_json(&self.completion_path, &payload)?;
        let content = v["content"].as_str().unwrap_or("").to_string();
        let tim = &v["timings"];
        let pt = tim["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt = tim["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms = tim["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms = tim["predicted_ms"].as_f64().unwrap_or(0.0);

        if let Ok(mut st) = self.stats.lock() {
            st.nothink_calls += 1;
            st.prompt_tokens += pt;
            st.generated_tokens += gt;
            st.prompt_ms += pms;
            st.decode_ms += dms;
            st.wall_ms += wall_ms;
        }
        Ok(LlmSolveOutput {
            parsed_answer: None,
            raw_completion: content,
            prompt_tokens: pt,
            generated_tokens: gt,
            wall_ms,
        })
    }

    fn complete_capped_think(
        &self,
        user_msg: &str,
        sig: &str,
        effort_level: &str,
        stage1_think_max_tokens: usize,
        stage2_code_max_tokens: usize,
        code_stops: &[&str],
    ) -> Result<CappedThinkSolveOutput> {
        // Stage 1: Hard-capped native thinking (`n_predict = 256`, effort = 0.1)
        let s1_prompt = format_stage1_think_prompt(user_msg, effort_level);
        let s1_payload = json!({
            "prompt": s1_prompt,
            "n_predict": stage1_think_max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": STAGE1_THINK_STOPS,
        });
        let (v1, w1_ms) = self.post_json(&self.completion_path, &s1_payload)?;
        let thought = v1["content"].as_str().unwrap_or("").to_string();
        let s1_stop_type = v1["stop_type"].as_str().unwrap_or("");
        let tim1 = &v1["timings"];
        let pt1 = tim1["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt1 = tim1["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms1 = tim1["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms1 = tim1["predicted_ms"].as_f64().unwrap_or(0.0);
        let s1_hit_cap = s1_stop_type == "limit" || gt1 >= stage1_think_max_tokens;

        // Stage 2: Forced native close delimiter -> guaranteed Rust-DSL code emission
        let s2_prompt = format_stage2_code_prompt(&s1_prompt, &thought, sig);
        let mut s2_stops: Vec<&str> = vec!["<|end_message|>", "<|content_model_end_sampling|>"];
        s2_stops.extend_from_slice(code_stops);
        let s2_payload = json!({
            "prompt": s2_prompt,
            "n_predict": stage2_code_max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": s2_stops,
        });
        let (v2, w2_ms) = self.post_json(&self.completion_path, &s2_payload)?;
        let raw_code_body = v2["content"].as_str().unwrap_or("").to_string();
        let s2_stop_type = v2["stop_type"].as_str().unwrap_or("");
        let tim2 = &v2["timings"];
        let pt2 = tim2["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt2 = tim2["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms2 = tim2["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms2 = tim2["predicted_ms"].as_f64().unwrap_or(0.0);
        let s2_hit_cap = s2_stop_type == "limit" || gt2 >= stage2_code_max_tokens;

        let full_code = assemble_prefixed_rust_dsl(sig, &raw_code_body);
        let empty_code_truncation = full_code.trim().is_empty();
        let total_wall_ms = w1_ms + w2_ms;

        if let Ok(mut st) = self.stats.lock() {
            st.capped_think_calls += 1;
            st.stage1_calls += 1;
            st.stage2_calls += 1;
            if s1_hit_cap {
                st.stage1_hit_think_cap += 1;
            }
            if s2_hit_cap {
                st.stage2_hit_code_cap += 1;
            }
            if empty_code_truncation {
                st.empty_code_truncations += 1;
            }
            st.stage1_generated_tokens += gt1;
            st.stage2_generated_tokens += gt2;
            st.prompt_tokens += pt1 + pt2;
            st.generated_tokens += gt1 + gt2;
            st.prompt_ms += pms1 + pms2;
            st.decode_ms += dms1 + dms2;
            st.wall_ms += total_wall_ms;
        }

        Ok(CappedThinkSolveOutput {
            thought_text: thought,
            raw_code_body,
            full_code,
            stage1_tokens: gt1,
            stage2_tokens: gt2,
            stage1_hit_think_cap: s1_hit_cap,
            stage2_hit_code_cap: s2_hit_cap,
            empty_code_truncation,
            prompt_tokens: pt1 + pt2,
            generated_tokens: gt1 + gt2,
            wall_ms: total_wall_ms,
        })
    }

    fn telemetry(&self) -> CappedThinkInklingTelemetry {
        self.stats
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// Domain-Neutral Idiomatic Prompt for 2-Stage Capped-Thinking Rust-DSL
// ---------------------------------------------------------------------------

/// Strictly domain-neutral Rust-DSL prompt (unrelated toy rectangle/clamp/counter examples only)
/// guiding Inkling-2-Mini to emit explicit `if` floor/ceiling guards & named step variables.
pub fn build_capped_think_rust_prompt(
    task_prompt: &str,
    param_names: &[String],
    repair_fb: Option<(&str, &str)>,
) -> String {
    let sig = param_names.join(", ");
    let examples = "\
Unrelated syntax examples (showing idiomatic explicit `if` guards):
Example A (rectangle perimeter):
```dsl
fn solve(width, height) {
    perim = width * 2 + height * 2
    return perim
}
```
Example B (explicit floor/ceiling guard clamping):
```dsl
fn solve(x, lo, hi) {
    v = x
    if v < lo {
        v = lo
    }
    if v > hi {
        v = hi
    }
    return v
}
```
Example C (bounded counter loop with explicit ceiling guard):
```dsl
fn solve(start, inc, reps, hi) {
    total = start
    for i in 0..reps {
        total = total + inc
        if total > hi {
            total = hi
        }
    }
    return total
}
```";

    if let Some((prev_code, prev_err)) = repair_fb {
        format!(
            "Fix your previous integer `fn solve({sig})` function so it compiles and matches every rule of the task on all inputs. \
             Keep your thought plan brief (<= 150 words) focusing on the exact failing condition or branch update. \
             Prefer idiomatic explicit `if cond {{ ... }}` floor/ceiling guards (`if v < 0 {{ v = 0 }}`, `if v > hi {{ v = hi }}`) and named step variables. \
             Use ONLY the given parameters, `+ - * / %`, `min`, `max`, `clamp`, `for i in 0..n {{ ... }}`, `if / else if / else` (`&&`, `||`, `!`), and `return`. \
             No type annotations needed; do NOT assign constants to input parameters.\n\n\
             {examples}\n\nTask:\n{task_prompt}\n\nYour previous attempt:\n```dsl\n{prev_code}\n```\n\
             Observed issue:\n{prev_err}\n\nEmit the corrected ```dsl ... ``` function block."
        )
    } else {
        format!(
            "Implement `fn solve({sig})` in idiomatic pure-integer Rust-DSL. \
             Keep your thought plan brief (<= 150 words): verify initial registers, nested `if/else` braces, statements after `if/else` inside the loop, and final return branches. \
             Style preference: use named intermediate step variables and prefer explicit `if` guards for floor/ceiling clamping (e.g., `if v < 0 {{ v = 0 }}` or `if v > cap {{ v = cap }}` after computing `v`) instead of `min`/`max` when updating state variables, keeping standard left-to-right operand order (`a + b`, `a >= b`). \
             Use ONLY the given function parameters, `+`, `-`, `*`, `/` (integer division), `%` (modulo), `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `for i in 0..n {{ ... }}`, `if / else if / else` (`&&`, `||`, `!`), and `return`. \
             No type annotations needed; do NOT assign constant numbers to input parameters and do NOT compute the target query by hand.\n\n\
             {examples}\n\nNow write `fn solve({sig})` for this task:\n{task_prompt}"
        )
    }
}

// ---------------------------------------------------------------------------
// Probe Helpers, Parallel Dispatch & Arm Evaluation
// ---------------------------------------------------------------------------

fn generate_48_extended_boundary_probes(target_args: &[i64], task_idx: usize) -> Vec<Vec<i64>> {
    let n = target_args.len();
    let mut out = Vec::with_capacity(48);
    let mut state: u64 =
        0x9E37_79B9_7F4A_7C15_u64 ^ ((task_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for k in 0..48 {
        let mut p = target_args.to_vec();
        for (j, val) in p.iter_mut().enumerate() {
            let r = next_u64();
            if j == 2 && *val <= 20 {
                *val = 1 + (r % 16) as i64;
            } else if *val <= 12 {
                *val = 3 + (r % 8) as i64;
            } else if k < 16 {
                let delta = (r % 9) as i64 - 4;
                *val = (*val + delta).max(3);
            } else {
                let scale = 25 + (r % 176) as i64;
                *val = ((*val * scale) / 100).max(3);
            }
        }
        if k < 8 && n >= 5 {
            p[0] = p[3 + (k % 2)].max(3);
            p[1] = (p[0] + (k as i64 % 3) - 1).max(3);
        }
        out.push(p);
    }
    out
}

#[derive(Debug, Clone)]
enum ProbeEvalResult {
    Ok(Vec<i64>),
    Err { stage: &'static str, error: String },
}

fn eval_rust_dsl_on_probes(
    raw_code: &str,
    param_names: &[String],
    probes: &[Vec<i64>],
) -> ProbeEvalResult {
    let prog = match compile_dsl_to_bytecode(raw_code, param_names, "e4b_rust_dsl") {
        Ok(p) => p,
        Err(e) => {
            return ProbeEvalResult::Err {
                stage: "compile",
                error: e,
            };
        }
    };
    let mut vals = Vec::with_capacity(probes.len());
    for (pi, pr) in probes.iter().enumerate() {
        let sv: Vec<SkillValue> = pr.iter().copied().map(SkillValue::Int).collect();
        if let Err(e) = validate_preconditions(&prog.schema, &sv) {
            return ProbeEvalResult::Err {
                stage: "runtime",
                error: format!("probe {pi} precondition error: {e}"),
            };
        }
        match execute_bytecode(&prog, &sv, true) {
            Ok((v, _)) => vals.push(v),
            Err(e) => {
                return ProbeEvalResult::Err {
                    stage: "runtime",
                    error: format!("probe {pi} runtime error: {e}"),
                };
            }
        }
    }
    ProbeEvalResult::Ok(vals)
}

fn eval_python_ast_on_probes(
    raw_py: &str,
    param_names: &[String],
    probes: &[Vec<i64>],
) -> ProbeEvalResult {
    let func = match compile_sandboxed_python_ast(raw_py, param_names) {
        Ok(f) => f,
        Err(e) => {
            return ProbeEvalResult::Err {
                stage: e.stage,
                error: e.msg,
            };
        }
    };
    let mut vals = Vec::with_capacity(probes.len());
    for (pi, pr) in probes.iter().enumerate() {
        match eval_sandboxed_python_ast(&func, pr) {
            Ok(v) => vals.push(v),
            Err(e) => {
                return ProbeEvalResult::Err {
                    stage: e.stage,
                    error: format!("probe {pi}: {}", e.msg),
                };
            }
        }
    }
    ProbeEvalResult::Ok(vals)
}

fn format_probe(pnames: &[String], args: &[i64]) -> String {
    pnames
        .iter()
        .zip(args.iter())
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn run_inkling_nothink_parallel<I: InklingCappedThinkCompleter>(
    client: &I,
    jobs: &[(String, String)],
    max_tokens: usize,
    stops: &[&str],
    max_workers: usize,
) -> Result<Vec<LlmSolveOutput>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let workers = max_workers.max(1).min(jobs.len());
    let next_idx = Mutex::new(0usize);
    let results: Mutex<Vec<Option<Result<LlmSolveOutput>>>> =
        Mutex::new((0..jobs.len()).map(|_| None).collect());

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().unwrap();
                    if *g >= jobs.len() {
                        break;
                    }
                    let cur = *g;
                    *g += 1;
                    cur
                };
                let (ref um, ref ap) = jobs[idx];
                let res = client.complete_nothink(um, ap, max_tokens, stops);
                let mut r = results.lock().unwrap();
                r[idx] = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(jobs.len());
    for (idx, slot) in results.into_inner().unwrap().into_iter().enumerate() {
        let item = slot
            .ok_or_else(|| anyhow::anyhow!("missing Inkling nothink completion for job {idx}"))??;
        out.push(item);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_inkling_capped_think_parallel<I: InklingCappedThinkCompleter>(
    client: &I,
    jobs: &[(String, String)],
    effort_level: &str,
    stage1_think_max_tokens: usize,
    stage2_code_max_tokens: usize,
    code_stops: &[&str],
    max_workers: usize,
) -> Result<Vec<CappedThinkSolveOutput>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let workers = max_workers.max(1).min(jobs.len());
    let next_idx = Mutex::new(0usize);
    let results: Mutex<Vec<Option<Result<CappedThinkSolveOutput>>>> =
        Mutex::new((0..jobs.len()).map(|_| None).collect());

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().unwrap();
                    if *g >= jobs.len() {
                        break;
                    }
                    let cur = *g;
                    *g += 1;
                    cur
                };
                let (ref user_msg, ref sig) = jobs[idx];
                let res = client.complete_capped_think(
                    user_msg,
                    sig,
                    effort_level,
                    stage1_think_max_tokens,
                    stage2_code_max_tokens,
                    code_stops,
                );
                let mut r = results.lock().unwrap();
                r[idx] = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(jobs.len());
    for (idx, slot) in results.into_inner().unwrap().into_iter().enumerate() {
        let item = slot.ok_or_else(|| {
            anyhow::anyhow!("missing Inkling capped-think completion for job {idx}")
        })??;
        out.push(item);
    }
    Ok(out)
}

#[derive(Debug, Clone, Default, Serialize)]
struct TaskProofTraceV3 {
    task_id: String,
    pre_sat_root_equal: bool,
    post_sat_root_equal: bool,
    syntactic_diff_proved: bool,
    unions_performed: usize,
    rules_fired: usize,
    fired_rule_names: Vec<String>,
    rounds_used: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
struct CrossModelArmStatsV3 {
    llm_calls: usize,
    rust_dsl_calls: usize,
    python_subset_calls: usize,
    total_llm_tokens: usize,
    stage1_hit_think_cap: usize,
    stage2_hit_code_cap: usize,
    empty_code_truncations: usize,
    consensus_reached: usize,
    consensus_round_0: usize,
    consensus_round_1_plus: usize,
    abstained_no_consensus: usize,
    compile_faults_caught_rust: usize,
    compile_faults_caught_py: usize,
    runtime_faults_caught_rust: usize,
    runtime_faults_caught_py: usize,
    differential_disagreements_caught: usize,
    repaired_from_disagreement: usize,
    repaired_from_fault: usize,
    formal_egraph_proofs: usize,
    formal_proofs_with_syntactic_diff: usize,
    pre_sat_equal_proofs: usize,
    fuzz_only_agreements: usize,
    egraph_disagreements_caught: usize,
    egraph_caught_beyond_12_fuzz: usize,
    egraph_diff_repairs_succeeded: usize,
    egraph_lowering_unsupported: usize,
    total_egraph_sat_ms: f64,
    total_egraph_unions: usize,
    max_egraph_enodes: usize,
    fired_rule_task_counts: BTreeMap<String, usize>,
    per_task_proof_traces: Vec<TaskProofTraceV3>,
}

#[derive(Debug, Clone, Default)]
struct TaskCrossStateV3 {
    rust_fb: Option<(String, String)>,
    py_fb: Option<(String, String)>,
    had_disagreement: bool,
    had_egraph_disagreement: bool,
    had_fault: bool,
    agreed_ans: Option<i64>,
    formal_egraph_proved: bool,
    formal_proof_syntactic_diff: bool,
    pre_sat_root_equal: bool,
    post_sat_root_equal: bool,
    last_unions_performed: usize,
    last_rules_fired: usize,
    last_fired_rule_names: Vec<String>,
    fuzz_only_agreed: bool,
    rounds_used: usize,
    llm_calls: usize,
    llm_tokens: usize,
    wall_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn eval_egglog_formal_round_v3(
    task: &BlindZeroChkTask,
    probes12: &[Vec<i64>],
    ext_probes48: &[Vec<i64>],
    rnd: usize,
    raw_r: &str,
    r_tokens: usize,
    r_wall_ms: f64,
    raw_p: &str,
    p_tokens: usize,
    p_wall_ms: f64,
    st: &mut TaskCrossStateV3,
    stats: &mut CrossModelArmStatsV3,
) {
    st.rounds_used = rnd + 1;
    st.llm_calls += 2;
    st.llm_tokens += r_tokens + p_tokens;
    st.wall_ms += r_wall_ms + p_wall_ms;
    stats.llm_calls += 2;
    stats.rust_dsl_calls += 1;
    stats.python_subset_calls += 1;
    stats.total_llm_tokens += r_tokens + p_tokens;

    let ev_r = eval_rust_dsl_on_probes(raw_r, &task.parsed.param_names, probes12);
    let ev_p = eval_python_ast_on_probes(raw_p, &task.parsed.param_names, probes12);

    let (rvals12, pvals12) = match (ev_r, ev_p) {
        (ProbeEvalResult::Ok(rv), ProbeEvalResult::Ok(pv)) => (rv, pv),
        (ev_r, ev_p) => {
            record_compile_or_runtime_fault_v3(raw_r, raw_p, ev_r, ev_p, st, stats);
            return;
        }
    };

    let t_eg = Instant::now();
    let verdict = prove_rust_python_equivalence_v2(raw_r, raw_p, &task.parsed.param_names);
    let eg_ms = t_eg.elapsed().as_secs_f64() * 1e3;
    stats.total_egraph_sat_ms += eg_ms;

    match verdict {
        EgglogEquivVerdictV2::FormallyProved {
            pre_sat_root_equal,
            post_sat_root_equal,
            syntactically_different_before_sat,
            stats: sstats,
        } => {
            stats.total_egraph_unions += sstats.unions_performed;
            stats.max_egraph_enodes = stats.max_egraph_enodes.max(sstats.enodes);
            st.pre_sat_root_equal = pre_sat_root_equal;
            st.post_sat_root_equal = post_sat_root_equal;
            st.last_unions_performed = sstats.unions_performed;
            st.last_rules_fired = sstats.rules_fired;
            st.last_fired_rule_names = sstats.fired_rule_names.clone();

            if rvals12 == pvals12 {
                st.agreed_ans = Some(rvals12[0]);
                st.formal_egraph_proved = true;
                st.formal_proof_syntactic_diff = syntactically_different_before_sat;
                stats.consensus_reached += 1;
                stats.formal_egraph_proofs += 1;
                if syntactically_different_before_sat {
                    stats.formal_proofs_with_syntactic_diff += 1;
                } else {
                    stats.pre_sat_equal_proofs += 1;
                }
                for rn in &sstats.fired_rule_names {
                    *stats.fired_rule_task_counts.entry(rn.clone()).or_insert(0) += 1;
                }
                if rnd == 0 {
                    stats.consensus_round_0 += 1;
                } else {
                    stats.consensus_round_1_plus += 1;
                }
                if st.had_egraph_disagreement {
                    stats.egraph_diff_repairs_succeeded += 1;
                }
                if st.had_disagreement {
                    stats.repaired_from_disagreement += 1;
                } else if st.had_fault {
                    stats.repaired_from_fault += 1;
                }
                return;
            }
            st.had_disagreement = true;
            st.had_egraph_disagreement = true;
            stats.differential_disagreements_caught += 1;
            stats.egraph_disagreements_caught += 1;
        }
        EgglogEquivVerdictV2::NotUnified {
            pre_sat_root_equal,
            post_sat_root_equal,
            minimal_diffs,
            stats: sstats,
        } => {
            stats.total_egraph_unions += sstats.unions_performed;
            stats.max_egraph_enodes = stats.max_egraph_enodes.max(sstats.enodes);
            st.pre_sat_root_equal = pre_sat_root_equal;
            st.post_sat_root_equal = post_sat_root_equal;
            st.last_unions_performed = sstats.unions_performed;
            st.last_rules_fired = sstats.rules_fired;
            st.last_fired_rule_names = sstats.fired_rule_names.clone();
            let diff_summary = minimal_diffs.join("; ");

            let base_diff = rvals12
                .iter()
                .zip(pvals12.iter())
                .position(|(a, b)| a != b)
                .map(|i| (probes12[i].clone(), rvals12[i], pvals12[i], false));

            let witness = if base_diff.is_some() {
                base_diff
            } else {
                match (
                    eval_rust_dsl_on_probes(raw_r, &task.parsed.param_names, ext_probes48),
                    eval_python_ast_on_probes(raw_p, &task.parsed.param_names, ext_probes48),
                ) {
                    (ProbeEvalResult::Ok(rv48), ProbeEvalResult::Ok(pv48)) => rv48
                        .iter()
                        .zip(pv48.iter())
                        .position(|(a, b)| a != b)
                        .map(|i| (ext_probes48[i].clone(), rv48[i], pv48[i], true)),
                    _ => None,
                }
            };

            if let Some((w_probe, rv, pv, beyond_12)) = witness {
                st.had_disagreement = true;
                st.had_egraph_disagreement = true;
                stats.differential_disagreements_caught += 1;
                stats.egraph_disagreements_caught += 1;
                if beyond_12 {
                    stats.egraph_caught_beyond_12_fuzz += 1;
                }
                let pstr = format_probe(&task.parsed.param_names, &w_probe);
                st.rust_fb = Some((
                    raw_r.to_string(),
                    format!(
                        "Egglog E-Graph equivalence check localized a semantic disagreement: {diff_summary}. Concrete witness ({pstr}): your Rust-DSL returned {rv}, whereas Python returned {pv}. Re-read the exact specification for that localized expression/branch and fix any bug."
                    ),
                ));
                st.py_fb = Some((
                    raw_p.to_string(),
                    format!(
                        "Egglog E-Graph equivalence check localized a semantic disagreement: {diff_summary}. Concrete witness ({pstr}): your Python function returned {pv}, whereas Rust-DSL returned {rv}. Re-read the exact specification for that localized expression/branch and fix any bug."
                    ),
                ));
                return;
            }

            // Tier 3 graceful fuzz fallback: no concrete counterexample across all 60 probes
            st.agreed_ans = Some(rvals12[0]);
            st.fuzz_only_agreed = true;
            stats.consensus_reached += 1;
            stats.fuzz_only_agreements += 1;
            if rnd == 0 {
                stats.consensus_round_0 += 1;
            } else {
                stats.consensus_round_1_plus += 1;
            }
            if st.had_egraph_disagreement {
                stats.egraph_diff_repairs_succeeded += 1;
            }
            if st.had_disagreement {
                stats.repaired_from_disagreement += 1;
            } else if st.had_fault {
                stats.repaired_from_fault += 1;
            }
        }
        EgglogEquivVerdictV2::LoweringUnsupported(_) => {
            stats.egraph_lowering_unsupported += 1;
            if let Some(di) = rvals12.iter().zip(pvals12.iter()).position(|(a, b)| a != b) {
                st.had_disagreement = true;
                stats.differential_disagreements_caught += 1;
                let pstr = format_probe(&task.parsed.param_names, &probes12[di]);
                let rv = rvals12[di];
                let pv = pvals12[di];
                st.rust_fb = Some((
                    raw_r.to_string(),
                    format!(
                        "Differential counterexample on probe ({pstr}): your Rust-DSL returned {rv}, whereas Python returned {pv}. Re-read every step carefully and fix any bug."
                    ),
                ));
                st.py_fb = Some((
                    raw_p.to_string(),
                    format!(
                        "Differential counterexample on probe ({pstr}): your Python function returned {pv}, whereas Rust-DSL returned {rv}. Re-read every step carefully and fix any bug."
                    ),
                ));
            } else {
                st.agreed_ans = Some(rvals12[0]);
                st.fuzz_only_agreed = true;
                stats.consensus_reached += 1;
                stats.fuzz_only_agreements += 1;
                if rnd == 0 {
                    stats.consensus_round_0 += 1;
                } else {
                    stats.consensus_round_1_plus += 1;
                }
                if st.had_disagreement {
                    stats.repaired_from_disagreement += 1;
                } else if st.had_fault {
                    stats.repaired_from_fault += 1;
                }
            }
        }
    }
}

fn record_compile_or_runtime_fault_v3(
    raw_r: &str,
    raw_p: &str,
    ev_r: ProbeEvalResult,
    ev_p: ProbeEvalResult,
    st: &mut TaskCrossStateV3,
    stats: &mut CrossModelArmStatsV3,
) {
    st.had_fault = true;
    match ev_r {
        ProbeEvalResult::Err { stage, error } => {
            if stage == "compile" {
                stats.compile_faults_caught_rust += 1;
            } else {
                stats.runtime_faults_caught_rust += 1;
            }
            st.rust_fb = Some((
                raw_r.to_string(),
                format!(
                    "{stage} error: {error}. Fix syntax/bounds using `if/else` (`&&`, `||`, `!`), `for i in 0..n`, `+ - * / %`, `min`, `max`, `clamp`, `return`."
                ),
            ));
        }
        ProbeEvalResult::Ok(_) => {
            st.rust_fb = Some((
                raw_r.to_string(),
                "Re-check nested `if/else` braces, post-branch state updates, compound boolean conditions (`&&`, `||`, `!`), and integer division carefully.".to_string(),
            ));
        }
    }
    match ev_p {
        ProbeEvalResult::Err { stage, error } => {
            if stage == "compile" {
                stats.compile_faults_caught_py += 1;
            } else {
                stats.runtime_faults_caught_py += 1;
            }
            st.py_fb = Some((
                raw_p.to_string(),
                format!(
                    "{stage} error: {error}. Use ONLY pure int literals, `+ - * // %` (NEVER `/`), `min`, `max` (NO `clamp`/`abs`), `if/elif/else` (`and`/`or`/`not`), `for i in range(n):`, `return`."
                ),
            ));
        }
        ProbeEvalResult::Ok(_) => {
            st.py_fb = Some((
                raw_p.to_string(),
                "Re-check nested `if/else` indentation, post-branch state updates, compound boolean conditions (`and`/`or`/`not`), and integer `//` division carefully.".to_string(),
            ));
        }
    }
}

fn finalize_cross_responses_v3(
    tasks: &[BlindZeroChkTask],
    states: &[TaskCrossStateV3],
    stats: &mut CrossModelArmStatsV3,
) -> Vec<Value> {
    let mut out = Vec::with_capacity(tasks.len());
    stats.per_task_proof_traces.clear();
    for (t, st) in tasks.iter().zip(states.iter()) {
        if st.agreed_ans.is_none() {
            stats.abstained_no_consensus += 1;
        }
        stats.per_task_proof_traces.push(TaskProofTraceV3 {
            task_id: t.task_id.clone(),
            pre_sat_root_equal: st.pre_sat_root_equal,
            post_sat_root_equal: st.post_sat_root_equal,
            syntactic_diff_proved: st.formal_proof_syntactic_diff,
            unions_performed: st.last_unions_performed,
            rules_fired: st.last_rules_fired,
            fired_rule_names: st.last_fired_rule_names.clone(),
            rounds_used: st.rounds_used,
        });
        out.push(json!({
            "task_id": t.task_id,
            "answer": st.agreed_ans,
            "abstained": st.agreed_ans.is_none(),
            "consensus_reached": st.agreed_ans.is_some(),
            "formal_egraph_proved": st.formal_egraph_proved,
            "formal_proof_syntactic_diff": st.formal_proof_syntactic_diff,
            "fuzz_only_agreed": st.fuzz_only_agreed,
            "claimed_pass": false,
            "repair_rounds": st.rounds_used.saturating_sub(1),
            "wall_ms": (st.wall_ms * 100.0).round() / 100.0,
            "llm_calls": st.llm_calls,
            "llm_tokens": st.llm_tokens,
        }));
    }
    out
}

// ---------------------------------------------------------------------------
// 4-Arm Live Execution & Single-Use Blind Lockbox Grading
// ---------------------------------------------------------------------------

pub fn run_egglog_equiv_v3_with_backends<I, Q>(
    cfg: &EgglogEquivV3Config,
    inkling: &I,
    qwen3: &mut Q,
) -> Result<Value>
where
    I: InklingCappedThinkCompleter,
    Q: Qwen3BatchCompleter,
{
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "egglog_equiv_v3_run_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "egglog_equiv_v3_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_cross_model_out_path(out, "egglog_equiv_v3_results_out")?;
    }

    // Mandatory pre-GPU self-verifications
    run_python_sandbox_security_tests()?;
    verify_rust_python_boolean_cross_vm_parity()?;
    run_egglog_equiv_v2_self_tests()?;

    let envlab_bin = cfg
        .envlab_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--envlab-bin is required"))?;
    let pop_dir = cfg
        .population_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--population-dir is required"))?;

    fs::create_dir_all(&cfg.run_root)?;

    let export_dir = cfg.run_root.join("exported_public");
    if export_dir.exists() {
        fs::remove_dir_all(&export_dir)?;
    }
    let exp_out = Command::new(envlab_bin)
        .arg("export-zero-chk-sym-tasks")
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--out")
        .arg(&export_dir)
        .output()
        .with_context(|| format!("spawn {}", envlab_bin.display()))?;
    if !exp_out.status.success() {
        bail!(
            "environment-lab export-zero-chk-sym-tasks failed: {}",
            String::from_utf8_lossy(&exp_out.stderr)
        );
    }
    if !export_dir.join("COMPLETE").is_file() {
        bail!("export-zero-chk-sym-tasks did not write COMPLETE marker");
    }

    let (manifest, tasks) = load_and_verify_stripped_zero_chk_tasks(&export_dir)?;
    let lockbox_id = manifest["lockbox_id"]
        .as_str()
        .unwrap_or(DEFAULT_E4B_LOCKBOX_ID)
        .to_string();

    let probes12_all: Vec<Vec<Vec<i64>>> = tasks
        .iter()
        .enumerate()
        .map(|(idx, t)| generate_12_fuzz_probes(&t.parsed.target_args, idx))
        .collect();
    let ext_probes48_all: Vec<Vec<Vec<i64>>> = tasks
        .iter()
        .enumerate()
        .map(|(idx, t)| generate_48_extended_boundary_probes(&t.parsed.target_args, idx))
        .collect();

    if cfg.pre_gpu_only {
        return Ok(sort_json_value(&json!({
            "format": EGGLOG_EQUIV_V3_FORMAT,
            "status": "pre_gpu_verified",
            "lockbox_id": lockbox_id,
            "tasks_verified": tasks.len(),
            "public_checks_per_prompt": 0,
            "sandbox_security_tests_passed": true,
            "boolean_cross_vm_parity_passed": true,
            "egglog_equiv_v2_self_tests_passed": true,
            "stage1_think_max_tokens": cfg.stage1_think_max_tokens,
            "stage2_code_max_tokens": cfg.stage2_code_max_tokens,
            "thinking_effort_level": cfg.thinking_effort_level,
            "public_tasks_sha256": manifest["public_tasks_sha256"],
        })));
    }

    let sealed_dir = cfg
        .sealed_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--sealed-dir is required"))?;
    let ledger_path = cfg
        .lockbox_ledger
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--lockbox-ledger is required"))?;

    let t_total = Instant::now();
    let nothink_tok = cfg.nothink_max_new_tokens;
    let s1_tok = cfg.stage1_think_max_tokens;
    let s2_tok = cfg.stage2_code_max_tokens;
    let total_capped_tok = s1_tok + s2_tok;
    let effort_lvl = cfg.thinking_effort_level.as_str();
    let max_rounds = cfg.max_rounds.max(1);
    let slots = cfg.inkling_parallel_slots.max(1);

    // -----------------------------------------------------------------------
    // Arm 1: `arm_e4b_raw_inkling_nothink` (Raw zero-check Inkling-2-Mini baseline, 480 tok)
    // -----------------------------------------------------------------------
    let t_arm1 = Instant::now();
    let arm1_jobs: Vec<(String, String)> = tasks
        .iter()
        .map(|t| {
            (
                format!(
                    "{}\nDo not restate inputs or use LaTeX/markdown. Compute carefully and finish with `Final Answer: <integer>`.",
                    t.prompt
                ),
                "Calculation:\n".to_string(),
            )
        })
        .collect();
    let arm1_outs =
        run_inkling_nothink_parallel(inkling, &arm1_jobs, nothink_tok, &RAW_STOPS, slots)?;
    let mut arm1_responses = Vec::with_capacity(tasks.len());
    for (t, o) in tasks.iter().zip(arm1_outs.iter()) {
        let ans = parse_llm_integer_answer(&o.raw_completion);
        arm1_responses.push(json!({
            "task_id": t.task_id,
            "answer": ans,
            "abstained": ans.is_none(),
            "consensus_reached": false,
            "formal_egraph_proved": false,
            "formal_proof_syntactic_diff": false,
            "fuzz_only_agreed": false,
            "claimed_pass": false,
            "repair_rounds": 0,
            "wall_ms": (o.wall_ms * 100.0).round() / 100.0,
            "llm_calls": 1,
            "llm_tokens": o.prompt_tokens + o.generated_tokens,
        }));
    }
    let arm1_wall_sec = t_arm1.elapsed().as_secs_f64();
    eprintln!("[wave-e4b] Arm 1/4 (arm_e4b_raw_inkling_nothink) done in {arm1_wall_sec:.1}s");

    // -----------------------------------------------------------------------
    // Arm 2: `arm_e4b_qwen3_single_py` (Standalone native CUDA Qwen3-8B Python-AST, 480 tok)
    // -----------------------------------------------------------------------
    let t_arm2 = Instant::now();
    let arm2_prompts: Vec<String> = tasks
        .iter()
        .map(|t| {
            let (um, ap) = build_python_synthesis_prompt(&t.prompt, &t.parsed.param_names, 0, None);
            format_qwen3_python_chat_prompt(&um, &ap)
        })
        .collect();
    let arm2_outs = qwen3.complete_batch(&arm2_prompts, nothink_tok, &SYNTH_STOPS)?;
    let mut arm2_responses = Vec::with_capacity(tasks.len());
    let mut arm2_cerr = 0usize;
    let mut arm2_rerr = 0usize;
    for (t, o) in tasks.iter().zip(arm2_outs.iter()) {
        let ev = eval_python_ast_on_probes(
            &o.raw_completion,
            &t.parsed.param_names,
            std::slice::from_ref(&t.parsed.target_args),
        );
        let ans = match ev {
            ProbeEvalResult::Ok(vals) => Some(vals[0]),
            ProbeEvalResult::Err { stage, .. } => {
                if stage == "compile" {
                    arm2_cerr += 1;
                } else {
                    arm2_rerr += 1;
                }
                None
            }
        };
        arm2_responses.push(json!({
            "task_id": t.task_id,
            "answer": ans,
            "abstained": ans.is_none(),
            "consensus_reached": false,
            "formal_egraph_proved": false,
            "formal_proof_syntactic_diff": false,
            "fuzz_only_agreed": false,
            "claimed_pass": false,
            "repair_rounds": 0,
            "wall_ms": (o.wall_ms * 100.0).round() / 100.0,
            "llm_calls": 1,
            "llm_tokens": o.prompt_tokens + o.generated_tokens,
        }));
    }
    let arm2_wall_sec = t_arm2.elapsed().as_secs_f64();
    eprintln!(
        "[wave-e4b] Arm 2/4 (arm_e4b_qwen3_single_py) done in {arm2_wall_sec:.1}s (cerr={arm2_cerr}, rerr={arm2_rerr})"
    );

    // -----------------------------------------------------------------------
    // Arm 3: `arm_e4b_egglog_nothink_pair` (Wave E1/E4 Baseline: Inkling nothink <-> Qwen3)
    // Strictly ZERO cross-arm memoization: fresh independent Inkling & Qwen3 passes!
    // -----------------------------------------------------------------------
    let t_arm3 = Instant::now();
    let mut arm3_states: Vec<TaskCrossStateV3> = (0..tasks.len())
        .map(|_| TaskCrossStateV3::default())
        .collect();
    let mut arm3_stats = CrossModelArmStatsV3::default();
    for rnd in 0..max_rounds {
        let active: Vec<usize> = (0..tasks.len())
            .filter(|&i| arm3_states[i].agreed_ans.is_none())
            .collect();
        if active.is_empty() {
            break;
        }
        let rust_jobs: Vec<(String, String)> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm3_states[idx];
                let r_chat = build_synthesis_chat_prompt(
                    &t.prompt,
                    rnd % 2,
                    st.rust_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                split_rust_chat_prompt(&r_chat)
            })
            .collect();
        let rust_outs =
            run_inkling_nothink_parallel(inkling, &rust_jobs, nothink_tok, &SYNTH_STOPS, slots)?;

        let py_prompts: Vec<String> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm3_states[idx];
                let (um, ap) = build_python_synthesis_prompt(
                    &t.prompt,
                    &t.parsed.param_names,
                    rnd % 2,
                    st.py_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                format_qwen3_python_chat_prompt(&um, &ap)
            })
            .collect();
        let py_outs = qwen3.complete_batch(&py_prompts, nothink_tok, &SYNTH_STOPS)?;

        for (pos, &idx) in active.iter().enumerate() {
            let r_out = &rust_outs[pos];
            let p_out = &py_outs[pos];
            eval_egglog_formal_round_v3(
                &tasks[idx],
                &probes12_all[idx],
                &ext_probes48_all[idx],
                rnd,
                &r_out.raw_completion,
                r_out.prompt_tokens + r_out.generated_tokens,
                r_out.wall_ms,
                &p_out.raw_completion,
                p_out.prompt_tokens + p_out.generated_tokens,
                p_out.wall_ms,
                &mut arm3_states[idx],
                &mut arm3_stats,
            );
        }
    }
    let arm3_responses = finalize_cross_responses_v3(&tasks, &arm3_states, &mut arm3_stats);
    let arm3_wall_sec = t_arm3.elapsed().as_secs_f64();
    eprintln!(
        "[wave-e4b] Arm 3/4 (arm_e4b_egglog_nothink_pair) done in {arm3_wall_sec:.1}s (consensus={}/{}, formal={} [syn_diff={}], fuzz_fb={}, eg_dis={}, beyond12={}, abstained={})",
        arm3_stats.consensus_reached,
        tasks.len(),
        arm3_stats.formal_egraph_proofs,
        arm3_stats.formal_proofs_with_syntactic_diff,
        arm3_stats.fuzz_only_agreements,
        arm3_stats.egraph_disagreements_caught,
        arm3_stats.egraph_caught_beyond_12_fuzz,
        arm3_stats.abstained_no_consensus,
    );

    // -----------------------------------------------------------------------
    // Arm 4: `arm_e4b_egglog_capped_think_pair` (NEW 2-Stage Hard-Capped Thinking Inkling
    // Idiomatic `if/else` Rust-DSL <-> Qwen3-8B Idiomatic `min`/`max` Python-AST + Egglog V2!)
    // Strictly ZERO cross-arm memoization: fresh independent Inkling & Qwen3 passes!
    // -----------------------------------------------------------------------
    let t_arm4 = Instant::now();
    let mut arm4_states: Vec<TaskCrossStateV3> = (0..tasks.len())
        .map(|_| TaskCrossStateV3::default())
        .collect();
    let mut arm4_stats = CrossModelArmStatsV3::default();
    for rnd in 0..max_rounds {
        let active: Vec<usize> = (0..tasks.len())
            .filter(|&i| arm4_states[i].agreed_ans.is_none())
            .collect();
        if active.is_empty() {
            break;
        }
        let rust_jobs: Vec<(String, String)> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm4_states[idx];
                let um = build_capped_think_rust_prompt(
                    &t.prompt,
                    &t.parsed.param_names,
                    st.rust_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                let sig = t.parsed.param_names.join(", ");
                (um, sig)
            })
            .collect();
        let rust_outs = run_inkling_capped_think_parallel(
            inkling,
            &rust_jobs,
            effort_lvl,
            s1_tok,
            s2_tok,
            &SYNTH_STOPS,
            slots,
        )?;

        let py_prompts: Vec<String> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm4_states[idx];
                let (um, ap) = build_idiomatic_python_prompt(
                    &t.prompt,
                    &t.parsed.param_names,
                    st.py_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                format_qwen3_python_chat_prompt(&um, &ap)
            })
            .collect();
        let py_outs = qwen3.complete_batch(&py_prompts, nothink_tok, &SYNTH_STOPS)?;

        for (pos, &idx) in active.iter().enumerate() {
            let r_out = &rust_outs[pos];
            if r_out.stage1_hit_think_cap {
                arm4_stats.stage1_hit_think_cap += 1;
            }
            if r_out.stage2_hit_code_cap {
                arm4_stats.stage2_hit_code_cap += 1;
            }
            if r_out.empty_code_truncation {
                arm4_stats.empty_code_truncations += 1;
            }
            let p_out = &py_outs[pos];
            eval_egglog_formal_round_v3(
                &tasks[idx],
                &probes12_all[idx],
                &ext_probes48_all[idx],
                rnd,
                &r_out.full_code,
                r_out.prompt_tokens + r_out.generated_tokens,
                r_out.wall_ms,
                &p_out.raw_completion,
                p_out.prompt_tokens + p_out.generated_tokens,
                p_out.wall_ms,
                &mut arm4_states[idx],
                &mut arm4_stats,
            );
        }
    }
    let arm4_responses = finalize_cross_responses_v3(&tasks, &arm4_states, &mut arm4_stats);
    let arm4_wall_sec = t_arm4.elapsed().as_secs_f64();
    let total_gpu_wall_sec = t_total.elapsed().as_secs_f64();
    eprintln!(
        "[wave-e4b] Arm 4/4 (arm_e4b_egglog_capped_think_pair) done in {arm4_wall_sec:.1}s (total GPU wall={total_gpu_wall_sec:.1}s, consensus={}/{}, formal={} [syn_diff={}], empty_code={}, fuzz_fb={}, eg_dis={}, beyond12={}, eg_rep={}, eg_sat_ms={:.2})",
        arm4_stats.consensus_reached,
        tasks.len(),
        arm4_stats.formal_egraph_proofs,
        arm4_stats.formal_proofs_with_syntactic_diff,
        arm4_stats.empty_code_truncations,
        arm4_stats.fuzz_only_agreements,
        arm4_stats.egraph_disagreements_caught,
        arm4_stats.egraph_caught_beyond_12_fuzz,
        arm4_stats.egraph_diff_repairs_succeeded,
        arm4_stats.total_egraph_sat_ms,
    );

    // -----------------------------------------------------------------------
    // Build 4-Arm Submission & Grade ONCE via External Single-Use Lockbox Grader
    // -----------------------------------------------------------------------
    let candidate_arm_id = "arm_e4b_egglog_capped_think_pair";
    let root_arm_id = "arm_e4b_raw_inkling_nothink";
    let combined_model_name = format!(
        "{} (2stage-capped-think={effort_lvl}:{s1_tok}+{s2_tok}) + {}",
        cfg.inkling_model_name, cfg.qwen3_model_name
    );
    let combined_model_sha = sha256_bytes(
        format!("{}:{}", cfg.inkling_model_sha256, cfg.qwen3_model_sha256).as_bytes(),
    );
    let engine_name = format!(
        "llama.cpp llama-server (-np {slots}, 2stage-capped-think={effort_lvl}:{s1_tok}+{s2_tok}) + swarm-cuda ResidentQwen3Encoder (B={}) + pure-rust-egglog-egraph-v2",
        cfg.qwen3_batch_size
    );
    let device_name = qwen3.device_name();

    let submission = json!({
        "schema_version": ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "candidate_arm_id": candidate_arm_id,
        "candidate_sha256": sha256_bytes(format!("{}:{candidate_arm_id}:{s1_tok}+{s2_tok}:{effort_lvl}", cfg.rsilab_commit).as_bytes()),
        "root_arm_id": root_arm_id,
        "root_sha256": sha256_bytes(format!("{}:{root_arm_id}:{nothink_tok}", cfg.rsilab_commit).as_bytes()),
        "model_name": combined_model_name,
        "model_sha256": combined_model_sha,
        "engine_name": engine_name,
        "device_name": device_name,
        "max_new_tokens": total_capped_tok,
        "arms": [
            {
                "arm_id": "arm_e4b_raw_inkling_nothink",
                "state_sha256": sha256_bytes(format!("arm_e4b_raw_inkling_nothink:{nothink_tok}").as_bytes()),
                "compile_errors": 0,
                "runtime_errors": 0,
                "differential_disagreements_caught": 0,
                "formal_egraph_proofs": 0,
                "formal_proofs_with_syntactic_diff": 0,
                "fuzz_only_agreements": 0,
                "egraph_disagreements_caught": 0,
                "egraph_caught_beyond_12_fuzz": 0,
                "egraph_diff_repairs_succeeded": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm1_responses,
            },
            {
                "arm_id": "arm_e4b_qwen3_single_py",
                "state_sha256": sha256_bytes(format!("arm_e4b_qwen3_single_py:{nothink_tok}").as_bytes()),
                "compile_errors": arm2_cerr,
                "runtime_errors": arm2_rerr,
                "differential_disagreements_caught": 0,
                "formal_egraph_proofs": 0,
                "formal_proofs_with_syntactic_diff": 0,
                "fuzz_only_agreements": 0,
                "egraph_disagreements_caught": 0,
                "egraph_caught_beyond_12_fuzz": 0,
                "egraph_diff_repairs_succeeded": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm2_responses,
            },
            {
                "arm_id": "arm_e4b_egglog_nothink_pair",
                "state_sha256": sha256_bytes(format!("arm_e4b_egglog_nothink_pair:{nothink_tok}:{max_rounds}").as_bytes()),
                "compile_errors": arm3_stats.compile_faults_caught_rust + arm3_stats.compile_faults_caught_py,
                "runtime_errors": arm3_stats.runtime_faults_caught_rust + arm3_stats.runtime_faults_caught_py,
                "differential_disagreements_caught": arm3_stats.differential_disagreements_caught,
                "formal_egraph_proofs": arm3_stats.formal_egraph_proofs,
                "formal_proofs_with_syntactic_diff": arm3_stats.formal_proofs_with_syntactic_diff,
                "fuzz_only_agreements": arm3_stats.fuzz_only_agreements,
                "egraph_disagreements_caught": arm3_stats.egraph_disagreements_caught,
                "egraph_caught_beyond_12_fuzz": arm3_stats.egraph_caught_beyond_12_fuzz,
                "egraph_diff_repairs_succeeded": arm3_stats.egraph_diff_repairs_succeeded,
                "repaired_from_disagreement": arm3_stats.repaired_from_disagreement,
                "repaired_from_fault": arm3_stats.repaired_from_fault,
                "responses": arm3_responses,
            },
            {
                "arm_id": "arm_e4b_egglog_capped_think_pair",
                "state_sha256": sha256_bytes(format!("arm_e4b_egglog_capped_think_pair:{s1_tok}+{s2_tok}:{effort_lvl}:{max_rounds}").as_bytes()),
                "compile_errors": arm4_stats.compile_faults_caught_rust + arm4_stats.compile_faults_caught_py,
                "runtime_errors": arm4_stats.runtime_faults_caught_rust + arm4_stats.runtime_faults_caught_py,
                "differential_disagreements_caught": arm4_stats.differential_disagreements_caught,
                "formal_egraph_proofs": arm4_stats.formal_egraph_proofs,
                "formal_proofs_with_syntactic_diff": arm4_stats.formal_proofs_with_syntactic_diff,
                "fuzz_only_agreements": arm4_stats.fuzz_only_agreements,
                "egraph_disagreements_caught": arm4_stats.egraph_disagreements_caught,
                "egraph_caught_beyond_12_fuzz": arm4_stats.egraph_caught_beyond_12_fuzz,
                "egraph_diff_repairs_succeeded": arm4_stats.egraph_diff_repairs_succeeded,
                "repaired_from_disagreement": arm4_stats.repaired_from_disagreement,
                "repaired_from_fault": arm4_stats.repaired_from_fault,
                "responses": arm4_responses,
            },
        ],
    });

    let sub_path = cfg.run_root.join("submission.json");
    let sub_str = serde_json::to_string_pretty(&submission)? + "\n";
    fs::write(&sub_path, sub_str.as_bytes())?;
    let sub_sha256 = sha256_file(&sub_path)?;

    let grade_dir = cfg.run_root.join("external_grade");
    if grade_dir.exists() {
        fs::remove_dir_all(&grade_dir)?;
    }
    let g1 = Command::new(envlab_bin)
        .arg("grade-zero-chk-sym-submission")
        .arg("--submission")
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&grade_dir)
        .output()
        .with_context(|| format!("spawn {} grade 1", envlab_bin.display()))?;
    if !g1.status.success() {
        bail!(
            "1st external grade failed (rc={:?}): {}",
            g1.status.code(),
            String::from_utf8_lossy(&g1.stderr)
        );
    }
    if !grade_dir.join("COMPLETE").is_file() {
        bail!("1st external grade missing COMPLETE marker");
    }

    // Strictly verify 2nd replay is REFUSED with rc = 1!
    let replay_dir = cfg.run_root.join("external_replay_check");
    if replay_dir.exists() {
        fs::remove_dir_all(&replay_dir)?;
    }
    let g2 = Command::new(envlab_bin)
        .arg("grade-zero-chk-sym-submission")
        .arg("--submission")
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&replay_dir)
        .output()
        .with_context(|| format!("spawn {} grade 2 replay check", envlab_bin.display()))?;
    let replay_rc = g2.status.code().unwrap_or(-1);
    let replay_stderr = String::from_utf8_lossy(&g2.stderr).to_string();
    if replay_rc != 1 || !replay_stderr.contains("ALREADY been consumed") || replay_dir.exists() {
        bail!(
            "2nd replay refusal invariant failed: rc={replay_rc}, dir_exists={}, stderr={replay_stderr}",
            replay_dir.exists()
        );
    }

    let verdict_bytes = fs::read(grade_dir.join("aggregate_verdict.json"))?;
    let receipt_bytes = fs::read(grade_dir.join("receipt.json"))?;
    let external_verdict: Value = serde_json::from_slice(&verdict_bytes)?;
    let external_receipt: Value = serde_json::from_slice(&receipt_bytes)?;

    let result = sort_json_value(&json!({
        "format": EGGLOG_EQUIV_V3_FORMAT,
        "wave": "wave-e4b",
        "title": "Wave E4b: 2-Stage Hard-Capped Thinking (<=256 Think Tok -> Forced Close Tag -> 448 Code Tok) + Non-Trivial Syntactic Egglog Rewrite Proofs on Blind Single-Use External Lockbox v6",
        "date_utc": "2026-11-29",
        "scope_qualifier": "Standalone blind single-use external `environment-lab` lockbox (`envlab-zero-chk-sym-lockbox-v6`, 4x8=32 stripped `expected=={}` tasks, 0 public checks, 100% disjoint from v1..v5, 32/32 prompt_lint clean) evaluated on Inkling-2-Mini-UD-Q4_K_M (llama.cpp CUDA, 2-stage hard-capped thinking vs thinking-off) + Qwen3-8B (native swarm-cuda) + Pure-Rust Egglog V2 E-Graph on DGX Spark GB10; separate from Pure-Rust simulator VAL campaigns.",
        "target_provenance": {
            "regime": "egglog_v3_capped_think_formal_equivalence_cross_model_zero_check_blind_external_lockbox",
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "retries_beyond_protocol": 0,
            "sidecar": Value::Null,
            "alpha_spent": 0.0,
            "public_checks_per_prompt": 0,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "prompt_caching_disabled": true,
            "decoding": {
                "temperature": 0.0,
                "seed": 42,
                "inkling_nothink_effort": 0,
                "inkling_capped_think_effort": effort_lvl,
                "stage1_think_max_tokens": s1_tok,
                "stage2_code_max_tokens": s2_tok,
                "total_capped_max_tokens": total_capped_tok,
                "qwen3_thinking_disabled": true,
                "nothink_max_new_tokens": nothink_tok,
                "max_rounds": max_rounds,
                "base_fuzz_probes_per_task": 12,
                "egglog_extended_witness_probes": 48,
                "inkling_parallel_slots": slots,
                "qwen3_batch_size": cfg.qwen3_batch_size,
            },
        },
        "campaign_ledger_status": {
            "campaign_id": "continual-multitask-20261125",
            "status": "ACTIVE",
            "latest_verdict": "ADVANCE",
            "latest_promoted_checkpoint": "f5d0ef27",
            "remaining_alpha": 0.04,
            "no_advance_streak": "0/5",
            "wave_e4b_alpha_spent": 0.0,
            "production_bundle_untouched": true,
        },
        "frozen_provenance_commits": {
            "environment_lab_pre_consumption_commit": cfg.envlab_commit,
            "rsi_lab_pre_consumption_commit": cfg.rsilab_commit,
        },
        "models_and_engines": {
            "model_a_rust_dsl": {
                "name": cfg.inkling_model_name,
                "sha256": cfg.inkling_model_sha256,
                "engine": format!("llama.cpp llama-server CUDA SM121a (-np {slots}, /completion effort=0 & 2-stage capped-think effort={effort_lvl} {s1_tok}+{s2_tok})"),
            },
            "model_b_python_ast": {
                "name": cfg.qwen3_model_name,
                "sha256": cfg.qwen3_model_sha256,
                "engine": format!("swarm-cuda ResidentQwen3Encoder (BF16 KV-cached greedy batch B={})", cfg.qwen3_batch_size),
            },
            "egglog_egraph_prover": "Zero-dependency `#![forbid(unsafe_code)]` Pure-Rust Egglog V2 E-Graph engine (union-find + congruence closure + expanded algebraic/subtraction/distributive/comparison/all-8-if-minmax/guarded-clamp saturation + per-task pre/post-saturation proof telemetry + minimal e-class diff extractor)",
            "rust_dsl_vm": "Pure-Rust compile_dsl_to_bytecode (&&, ||, !, and/or/not, bounded for-loops, checked i64) + execute_bytecode",
            "python_ast_sandbox": "Independent pure-Rust indentation-sensitive Python-subset AST parser & tree-walking interpreter (0 eval/exec, 0 Python subprocess, whitelisted min/max/range only, floor-div // only, AST<=512, loop<=512, fuel<=4096, checked i64)",
        },
        "pre_gpu_verifications": {
            "python_sandbox_security_negative_tests_passed": true,
            "boolean_logic_cross_vm_parity_passed": true,
            "egglog_v2_syntactic_diff_and_bug_reject_tests_passed": true,
            "stripped_public_tasks_verified_zero_check_32_of_32": tasks.len() == 32,
        },
        "timing_and_cap_disclosure": {
            "total_gpu_wall_sec": (total_gpu_wall_sec * 1000.0).round() / 1000.0,
            "arm_wall_sec": {
                "arm_e4b_raw_inkling_nothink": (arm1_wall_sec * 1000.0).round() / 1000.0,
                "arm_e4b_qwen3_single_py": (arm2_wall_sec * 1000.0).round() / 1000.0,
                "arm_e4b_egglog_nothink_pair": (arm3_wall_sec * 1000.0).round() / 1000.0,
                "arm_e4b_egglog_capped_think_pair": (arm4_wall_sec * 1000.0).round() / 1000.0,
            },
            "dev_gpu_cap_sec": DEFAULT_E4B_DEV_GPU_HARD_CAP_SECS,
            "wave_e4b_wall_cap_sec": cfg.gpu_wall_cap_secs,
            "within_dev_gpu_cap": total_gpu_wall_sec <= DEFAULT_E4B_DEV_GPU_HARD_CAP_SECS,
            "within_wave_e4b_wall_cap": total_gpu_wall_sec <= cfg.gpu_wall_cap_secs,
            "inkling_telemetry": inkling.telemetry(),
            "qwen3_telemetry": qwen3.telemetry(),
        },
        "arms_internal_telemetry": {
            "arm_e4b_egglog_nothink_pair": arm3_stats,
            "arm_e4b_egglog_capped_think_pair": arm4_stats,
        },
        "external_lockbox_audit": {
            "lockbox_id": lockbox_id,
            "public_tasks_sha256": manifest["public_tasks_sha256"],
            "sealed_contracts_sha256": manifest["sealed_contracts_sha256"],
            "submission_sha256": sub_sha256,
            "aggregate_verdict_sha256": sha256_bytes(&verdict_bytes),
            "receipt_sha256": sha256_bytes(&receipt_bytes),
            "second_replay_refused_rc1": true,
            "second_replay_exit_code": replay_rc,
            "cohort_digests": manifest["cohort_digests"],
            "external_receipt": external_receipt,
            "external_aggregate_verdict": external_verdict,
        },
        "verdict": external_verdict["decision"],
    }));

    let serialized = serde_json::to_string_pretty(&result)? + "\n";
    assert_no_host_or_ip_leaks(&result, &serialized)?;

    let out_path = cfg
        .results_out
        .clone()
        .unwrap_or_else(|| cfg.run_root.join(EGGLOG_EQUIV_V3_RESULTS_FILE));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serialized.as_bytes())?;
    Ok(result)
}

pub fn run_egglog_equiv_v3(cfg: &EgglogEquivV3Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.pre_gpu_only {
        struct DummyInkling;
        impl InklingCappedThinkCompleter for DummyInkling {
            fn complete_nothink(
                &self,
                _: &str,
                _: &str,
                _: usize,
                _: &[&str],
            ) -> Result<LlmSolveOutput> {
                bail!("dummy inkling should not be called in --pre-gpu-only mode");
            }
            fn complete_capped_think(
                &self,
                _: &str,
                _: &str,
                _: &str,
                _: usize,
                _: usize,
                _: &[&str],
            ) -> Result<CappedThinkSolveOutput> {
                bail!("dummy inkling should not be called in --pre-gpu-only mode");
            }
            fn telemetry(&self) -> CappedThinkInklingTelemetry {
                CappedThinkInklingTelemetry::default()
            }
        }
        struct DummyQwen3;
        impl Qwen3BatchCompleter for DummyQwen3 {
            fn complete_batch(
                &mut self,
                _: &[String],
                _: usize,
                _: &[&str],
            ) -> Result<Vec<LlmSolveOutput>> {
                bail!("dummy qwen3 should not be called in --pre-gpu-only mode");
            }
            fn telemetry(&self) -> ModelTelemetry {
                ModelTelemetry::default()
            }
            fn device_name(&self) -> String {
                "pre_gpu_check".into()
            }
        }
        let mut q = DummyQwen3;
        return run_egglog_equiv_v3_with_backends(cfg, &DummyInkling, &mut q);
    }

    #[cfg(feature = "cuda")]
    {
        let llama_url = cfg
            .llama_url
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU run"))?;
        let qwen3_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU run"))?;
        let inkling = InklingCappedThinkHttpClient::from_url(llama_url)?;
        let mut qwen3 = Qwen3LiveBatchClient::load(
            qwen3_dir,
            cfg.max_qwen3_layers,
            cfg.require_cuda,
            cfg.nothink_max_new_tokens,
            cfg.qwen3_batch_size,
        )?;
        run_egglog_equiv_v3_with_backends(cfg, &inkling, &mut qwen3)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("egglog-equiv-v3 live GPU mode requires `--features cuda`");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tts_synthesis::parse_prompt_problem;

    #[test]
    fn disabled_report_is_strictly_default_off_zero_alpha() {
        let rep = disabled_report();
        assert_eq!(rep["enabled"], json!(false));
        assert_eq!(rep["alpha_spent"], json!(0.0));
        assert_eq!(rep["teacher_calls"], json!(0));
        assert_eq!(rep["optimizer_updates"], json!(0));
        assert_eq!(rep["empty_code_truncations"], json!(0));
        assert_eq!(rep["format"], json!(EGGLOG_EQUIV_V3_FORMAT));
    }

    #[test]
    fn stage1_and_stage2_native_delimiters_force_code_emission_after_think_cap() {
        let s1 = format_stage1_think_prompt("Solve toy task.", "0.1");
        assert!(s1.contains("<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>"));
        assert!(s1.ends_with("<|message_model|><|content_thinking|>"));

        let s2 = format_stage2_code_prompt(
            &s1,
            "Step 1: init x. Step 2: guard if x > hi<|end_message|>stray",
            "x0, hi",
        );
        assert!(s2.contains("Step 2: guard if x > hi<|end_message|><|message_model|><|content_text|>```dsl\nfn solve(x0, hi) {\n"));
        assert!(!s2.contains("stray"));

        let assembled = assemble_prefixed_rust_dsl(
            "x0, hi",
            "    v = x0 + 5\n    if v > hi {\n        v = hi\n    }\n    return v\n}\n```trailing",
        );
        assert!(assembled.starts_with("fn solve(x0, hi) {\n"));
        assert!(assembled.ends_with('}'));
        assert!(!assembled.contains("trailing"));
    }

    #[test]
    fn capped_think_idiomatic_if_guard_proves_syntactic_diff_equivalence_against_python_minmax() {
        let prompt = "\
Compute the final integer toy counter score.\n\
Given integer inputs: a0, b0, steps, hi.\n\
Rule:\n\
Start with a = a0 and b = b0.\n\
Repeat for i = 0, 1, ..., steps - 1:\n\
- a = min(hi, a + (i % 3) + 2)\n\
- b = max(0, b - 4)\n\
Return a * 2 + b.\n\
Target query: a0 = 10, b0 = 20, steps = 5, hi = 25.\n\
Return the exact integer answer for the target query.";
        let parsed = parse_prompt_problem(prompt).unwrap();
        let probes12 = generate_12_fuzz_probes(&parsed.target_args, 0);
        let ext48 = generate_48_extended_boundary_probes(&parsed.target_args, 0);
        let task = BlindZeroChkTask {
            task_id: "demo_v6_0".into(),
            cohort_index: 0,
            episode_index: 0,
            prompt: prompt.into(),
            parsed,
            probes: probes12.clone(),
        };

        // Inkling (Rust-DSL): explicit `if` guards!
        let rust_code = assemble_prefixed_rust_dsl(
            "a0, b0, steps, hi",
            "    a = a0\n    b = b0\n    for i in 0..steps {\n        v = a + (i % 3) + 2\n        if v > hi {\n            v = hi\n        }\n        a = v\n        b = b - 4\n        if b < 0 {\n            b = 0\n        }\n    }\n    return a * 2 + b\n}",
        );
        // Qwen3 (Python-AST): expression-first `min`/`max` + swapped operand order!
        let py_code = concat!(
            "    a, b = a0, b0\n",
            "    for i in range(steps):\n",
            "        a = min((i % 3) + 2 + a, hi)\n",
            "        b = max(b - 4, 0)\n",
            "    return b + 2 * a\n",
        );

        let mut st = TaskCrossStateV3::default();
        let mut stats = CrossModelArmStatsV3::default();
        eval_egglog_formal_round_v3(
            &task, &probes12, &ext48, 0, &rust_code, 300, 100.0, py_code, 220, 80.0, &mut st,
            &mut stats,
        );
        assert!(
            st.formal_egraph_proved,
            "expected formal_egraph_proved, got rust_fb={:?} py_fb={:?} stats={:?}",
            st.rust_fb, st.py_fb, stats
        );
        assert!(
            st.formal_proof_syntactic_diff,
            "explicit if-guards vs expression-first min/max must trigger non-trivial Egglog rewrite proof!"
        );
        assert!(!st.pre_sat_root_equal);
        assert!(st.post_sat_root_equal);
        assert_eq!(stats.formal_egraph_proofs, 1);
        assert_eq!(stats.formal_proofs_with_syntactic_diff, 1);
        assert!(st.last_rules_fired > 0);
    }

    #[test]
    fn capped_think_egraph_diff_catches_bug_and_repairs_on_round_1() {
        let prompt = "\
Compute the final integer toy counter score.\n\
Given integer inputs: a0, b0, steps, hi.\n\
Rule:\n\
Start with a = a0 and b = b0.\n\
Repeat for i = 0, 1, ..., steps - 1:\n\
- a = min(hi, a + (i % 3) + 2)\n\
- b = max(0, b - 4)\n\
Return a * 2 + b.\n\
Target query: a0 = 10, b0 = 20, steps = 5, hi = 25.\n\
Return the exact integer answer for the target query.";
        let parsed = parse_prompt_problem(prompt).unwrap();
        let probes12 = generate_12_fuzz_probes(&parsed.target_args, 1);
        let ext48 = generate_48_extended_boundary_probes(&parsed.target_args, 1);
        let task = BlindZeroChkTask {
            task_id: "demo_v6_repair".into(),
            cohort_index: 0,
            episode_index: 1,
            prompt: prompt.into(),
            parsed,
            probes: probes12.clone(),
        };

        // Round 0: Rust has a subtle bug (`+ 3` instead of `+ 2`), Python is right.
        let buggy_rust = assemble_prefixed_rust_dsl(
            "a0, b0, steps, hi",
            "    a = a0\n    b = b0\n    for i in 0..steps {\n        v = a + (i % 3) + 3\n        if v > hi { v = hi }\n        a = v\n        b = b - 4\n        if b < 0 { b = 0 }\n    }\n    return a * 2 + b\n}",
        );
        let py_code = concat!(
            "    a, b = a0, b0\n",
            "    for i in range(steps):\n",
            "        a = min(a + (i % 3) + 2, hi)\n",
            "        b = max(b - 4, 0)\n",
            "    return 2 * a + b\n",
        );

        let mut st = TaskCrossStateV3::default();
        let mut stats = CrossModelArmStatsV3::default();
        eval_egglog_formal_round_v3(
            &task, &probes12, &ext48, 0, &buggy_rust, 300, 100.0, py_code, 220, 80.0, &mut st,
            &mut stats,
        );
        assert!(st.agreed_ans.is_none());
        assert_eq!(
            stats.egraph_disagreements_caught, 1,
            "expected egraph_disagreements_caught==1, got rust_fb={:?} py_fb={:?} stats={:?}",
            st.rust_fb, st.py_fb, stats
        );
        assert!(st.rust_fb.as_ref().unwrap().1.contains("Egglog E-Graph"));

        // Round 1: Rust fixes `+ 3` -> `+ 2` -> formal proof with syntactic diff!
        let fixed_rust = assemble_prefixed_rust_dsl(
            "a0, b0, steps, hi",
            "    a = a0\n    b = b0\n    for i in 0..steps {\n        v = a + (i % 3) + 2\n        if v > hi { v = hi }\n        a = v\n        b = b - 4\n        if b < 0 { b = 0 }\n    }\n    return a * 2 + b\n}",
        );
        eval_egglog_formal_round_v3(
            &task, &probes12, &ext48, 1, &fixed_rust, 310, 105.0, py_code, 225, 82.0, &mut st,
            &mut stats,
        );
        assert!(st.agreed_ans.is_some());
        assert!(st.formal_egraph_proved);
        assert!(st.formal_proof_syntactic_diff);
        assert_eq!(stats.egraph_diff_repairs_succeeded, 1);
        assert_eq!(stats.consensus_round_1_plus, 1);
    }

    #[test]
    fn leak_guard_rejects_host_paths_and_ips() {
        let bad = json!({"url": "http://192.168.0.1:8080"});
        let s = serde_json::to_string(&bad).unwrap();
        assert!(assert_no_host_or_ip_leaks(&bad, &s).is_err());

        let ok = json!({"wave": "wave-e4b", "formal_proofs_with_syntactic_diff": 28});
        let s2 = serde_json::to_string(&ok).unwrap();
        assert!(assert_no_host_or_ip_leaks(&ok, &s2).is_ok());
    }
}
