#![forbid(unsafe_code)]

//! Imperative shell CLI (`rsi-noble-m2-rlvr`) for autonomous closed-loop RLVR & formal
//! admission verification against live Apple M2 Ultra `onix-noble-qwen3-serve` nodes.
//!
//! Speaks minimal HTTP/1.1 over `std::net::TcpStream` (zero extra crates), delegates all
//! fail-closed receipt verification to the pure FCIS core (`rsi_noble_core::rlvr_m2_ultra`),
//! and prints a BLAKE3-sealed promotion ledger (`rsi-noble-m2-rlvr-ledger/v1`).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use rsi_governance::custody::hex_lower;
use rsi_noble_core::{
    rollout_burst_floor_tok_s, verify_batch_parity_receipt, verify_gen68_health_receipt,
    verify_rlvr_receipt, verify_rollout_burst, verify_tool_exec_receipt, NobleBatchBenchReceipt,
    NobleRlvrAutotuneReceipt, NobleRolloutBurstSummary, NobleStoreHealthReceipt,
    NobleVerifyExecReceipt,
};
use serde_json::{json, Value};

#[derive(Debug)]
struct RawHttpReply {
    status: u16,
    body: Vec<u8>,
}

fn parse_host_port(endpoint: &str) -> Result<String, String> {
    let trimmed = endpoint
        .strip_prefix("http://")
        .unwrap_or(endpoint)
        .trim_end_matches('/');
    if trimmed.is_empty() || trimmed.contains('/') {
        return Err(format!(
            "invalid endpoint `{endpoint}` (expected host:port or http://host:port)"
        ));
    }
    Ok(trimmed.to_string())
}

fn http_request(
    host_port: &str,
    method: &str,
    path: &str,
    content_type: &str,
    body: &[u8],
) -> Result<RawHttpReply, String> {
    let mut stream = TcpStream::connect(host_port)
        .map_err(|e| format!("connect {host_port} failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(180)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write headers to {host_port}{path}: {e}"))?;
    if !body.is_empty() {
        stream
            .write_all(body)
            .map_err(|e| format!("write body to {host_port}{path}: {e}"))?;
    }
    stream
        .flush()
        .map_err(|e| format!("flush {host_port}{path}: {e}"))?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read response from {host_port}{path}: {e}"))?;

    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| format!("malformed HTTP response from {host_port}{path}"))?;
    let head = std::str::from_utf8(&raw[..split])
        .map_err(|e| format!("non-UTF8 HTTP headers from {host_port}{path}: {e}"))?;
    let status_line = head
        .lines()
        .next()
        .ok_or_else(|| format!("empty HTTP status line from {host_port}{path}"))?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("unparseable HTTP status `{status_line}`"))?;

    Ok(RawHttpReply {
        status,
        body: raw[split + 4..].to_vec(),
    })
}

fn find_u64_recursive(val: &Value, key: &str) -> Option<u64> {
    if let Value::Object(map) = val {
        if let Some(n) = map.get(key).and_then(Value::as_u64) {
            return Some(n);
        }
        for child in map.values() {
            if let Some(found) = find_u64_recursive(child, key) {
                return Some(found);
            }
        }
    }
    None
}

fn find_str_recursive<'a>(val: &'a Value, key: &str) -> Option<&'a str> {
    if let Value::Object(map) = val {
        if let Some(s) = map.get(key).and_then(Value::as_str) {
            return Some(s);
        }
        for child in map.values() {
            if let Some(found) = find_str_recursive(child, key) {
                return Some(found);
            }
        }
    }
    None
}

fn fetch_and_verify_gen68_health(hp: &str) -> Result<NobleStoreHealthReceipt, String> {
    let resp = http_request(hp, "GET", "/health", "application/json", b"")?;
    if resp.status != 200 {
        return Err(format!("{hp}/health HTTP {}", resp.status));
    }
    let root: Value =
        serde_json::from_slice(&resp.body).map_err(|e| format!("parse /health from {hp}: {e}"))?;
    let att = root
        .get("attestation")
        .ok_or_else(|| format!("{hp}/health missing `attestation`"))?;
    let receipt = NobleStoreHealthReceipt {
        status: root
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        model_id: root
            .get("model_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        manifest_blake3: find_str_recursive(&root, "manifest_blake3")
            .unwrap_or_default()
            .to_string(),
        castore_envelopes_verified: find_u64_recursive(&root, "castore_envelopes_verified")
            .unwrap_or(0),
        fn_nodes_bound_to_nfat: att
            .get("fn_nodes_bound_to_nfat")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        composed_fn_chains_admitted: att
            .get("composed_fn_chains_admitted")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        fn_fusions_admitted: att
            .get("fn_fusions_admitted")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        lean4_axioms_standard_only: att
            .get("lean4_axioms_standard_only")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        lms_pinned_nfat_match: att
            .get("lms_pinned_nfat_match")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        lms_pinned_metal_nfat_match: att
            .get("lms_pinned_metal_nfat_match")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        lms_pinned_ptx_nfat_match: att
            .get("lms_pinned_ptx_nfat_match")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        lms_pinned_gpu_vc_cert_match: att
            .get("lms_pinned_gpu_vc_cert_match")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        tamper_self_test_rejected: att
            .get("tamper_self_test_rejected")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        fn_chain_tamper_self_test_rejected: att
            .get("fn_chain_tamper_self_test_rejected")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        amx_wx_rx_executed: att
            .get("amx_wx_rx_executed")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        amx_wx_int4_lut_max_abs_err: att
            .get("amx_wx_int4_lut_max_abs_err")
            .and_then(Value::as_i64)
            .unwrap_or(-1) as i32,
        amx_wx_xnor_1bit_max_abs_err: att
            .get("amx_wx_xnor_1bit_max_abs_err")
            .and_then(Value::as_i64)
            .unwrap_or(-1) as i32,
    };
    verify_gen68_health_receipt(&receipt)
        .map_err(|e| format!("FAIL-CLOSED Gen 68 health check failed on {hp}: {e}"))?;
    Ok(receipt)
}

const ROLLOUT_TOPICS: [&str; 16] = [
    "quicksort in Python",
    "mergesort in Rust",
    "binary search in C",
    "LRU cache in Python",
    "BFS traversal in Go",
    "DFS traversal in Python",
    "min heap in Rust",
    "trie insert in Python",
    "ring buffer in C",
    "hash map in Rust",
    "matrix transpose in Python",
    "Dijkstra in Python",
    "topological sort in Go",
    "union find in Rust",
    "bloom filter in Python",
    "KMP string match in C",
];

fn run_rollout_burst(
    hp: &str,
    model_id: &str,
    batch_size: usize,
) -> Result<NobleRolloutBurstSummary, String> {
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(batch_size);
    for idx in 0..batch_size {
        let host = hp.to_string();
        let topic = ROLLOUT_TOPICS[idx % ROLLOUT_TOPICS.len()];
        handles.push(thread::spawn(move || -> Result<u64, String> {
            let body = json!({
                "model": "default",
                "messages": [{"role": "user", "content": format!("Write a clean implementation of {topic}.") }],
                "max_tokens": 48,
                "temperature": 0.0,
            })
            .to_string();
            let resp = http_request(
                &host,
                "POST",
                "/v1/chat/completions",
                "application/json",
                body.as_bytes(),
            )?;
            if resp.status != 200 {
                return Err(format!("slot {idx} HTTP {}", resp.status));
            }
            let val: Value = serde_json::from_slice(&resp.body)
                .map_err(|e| format!("slot {idx} json: {e}"))?;
            let toks = val
                .get("usage")
                .and_then(|u| u.get("completion_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            Ok(toks)
        }));
    }
    let mut completed = 0usize;
    let mut total_tokens = 0u64;
    for h in handles {
        let toks = h.join().map_err(|_| "rollout thread panicked".to_string())??;
        if toks > 0 {
            completed += 1;
            total_tokens += toks;
        }
    }
    let wall_seconds = t0.elapsed().as_secs_f64();
    let wall_tok_s = if wall_seconds > 0.0 {
        (total_tokens as f64) / wall_seconds
    } else {
        0.0
    };
    let summary = NobleRolloutBurstSummary {
        batch_size,
        completed,
        total_completion_tokens: total_tokens,
        wall_seconds: (wall_seconds * 1000.0).round() / 1000.0,
        wall_tok_s: (wall_tok_s * 100.0).round() / 100.0,
    };
    let min_tok_s = rollout_burst_floor_tok_s(model_id);
    verify_rollout_burst(&summary, min_tok_s)
        .map_err(|e| format!("FAIL-CLOSED rollout burst failed on {hp} ({model_id}): {e}"))?;
    Ok(summary)
}

fn run_endpoint_cycle(
    endpoint: &str,
    npkg_bytes: Option<&[u8]>,
    run_batch: bool,
    health_only: bool,
    rollout_burst: Option<usize>,
) -> Result<Value, String> {
    let hp = parse_host_port(endpoint)?;
    let health = fetch_and_verify_gen68_health(&hp)?;

    let burst_summary = if let Some(b) = rollout_burst {
        Some(run_rollout_burst(&hp, &health.model_id, b)?)
    } else {
        None
    };

    if health_only {
        return Ok(json!({
            "endpoint": endpoint,
            "gen68_health": health,
            "rollout_burst": burst_summary,
        }));
    }

    let att_resp = http_request(&hp, "GET", "/noble/attestation", "application/json", b"")?;
    if att_resp.status != 200 {
        return Err(format!("{hp}/noble/attestation HTTP {}", att_resp.status));
    }
    let att_json: Value = serde_json::from_slice(&att_resp.body)
        .map_err(|e| format!("parse attestation JSON from {hp}: {e}"))?;
    let shader_count = att_json
        .get("attestation")
        .and_then(|a| a.get("shaders"))
        .and_then(Value::as_array)
        .map(|a| a.len() as u64)
        .or_else(|| att_json.get("nfat_v3_shaders").and_then(Value::as_u64))
        .or_else(|| {
            att_json
                .get("shaders")
                .and_then(Value::as_array)
                .map(|a| a.len() as u64)
        })
        .unwrap_or(0);

    let tune_resp = http_request(&hp, "POST", "/v1/noble/autotune", "application/json", b"{}")?;
    if tune_resp.status != 200 {
        return Err(format!("{hp}/v1/noble/autotune HTTP {}", tune_resp.status));
    }
    let receipt: NobleRlvrAutotuneReceipt = serde_json::from_slice(&tune_resp.body)
        .map_err(|e| format!("parse autotune receipt from {hp}: {e}"))?;
    let (promoted_name, promoted_reward) = verify_rlvr_receipt(&receipt)
        .map_err(|e| format!("FAIL-CLOSED RLVR verification failed on {hp}: {e}"))?;

    let batch_summary = if run_batch {
        let b_resp =
            http_request(&hp, "POST", "/v1/noble/bench-batch", "application/json", b"{}")?;
        if b_resp.status != 200 {
            return Err(format!("{hp}/v1/noble/bench-batch HTTP {}", b_resp.status));
        }
        let b_rec: NobleBatchBenchReceipt = serde_json::from_slice(&b_resp.body)
            .map_err(|e| format!("parse bench-batch receipt from {hp}: {e}"))?;
        let summary = verify_batch_parity_receipt(&b_rec)
            .map_err(|e| format!("FAIL-CLOSED batch parity failed on {hp}: {e}"))?;
        Some(summary)
    } else {
        None
    };

    let tool_exec_summary = if let Some(valid_bytes) = npkg_bytes {
        let valid_body = json!({ "npkg_hex": hex_lower(valid_bytes) }).to_string();
        let pos = http_request(
            &hp,
            "POST",
            "/v1/noble/verify-and-exec",
            "application/json",
            valid_body.as_bytes(),
        )?;
        if pos.status != 200 {
            return Err(format!(
                "{hp}/v1/noble/verify-and-exec valid HTTP {}",
                pos.status
            ));
        }
        let exec_rec: NobleVerifyExecReceipt = serde_json::from_slice(&pos.body)
            .map_err(|e| format!("parse verify-and-exec receipt from {hp}: {e}"))?;
        verify_tool_exec_receipt(&exec_rec)
            .map_err(|e| format!("FAIL-CLOSED verify-and-exec audit failed on {hp}: {e}"))?;

        let mut tampered = valid_bytes.to_vec();
        if let Some(last) = tampered.last_mut() {
            *last ^= 0x01;
        }
        let tampered_body = json!({ "npkg_hex": hex_lower(&tampered) }).to_string();
        let neg = http_request(
            &hp,
            "POST",
            "/v1/noble/verify-and-exec",
            "application/json",
            tampered_body.as_bytes(),
        )?;
        if neg.status != 403 {
            return Err(format!(
                "FAIL-CLOSED SECURITY VIOLATION: tampered .npkg v3 returned HTTP {} instead of 403",
                neg.status
            ));
        }
        Some(json!({
            "valid_http_status": pos.status,
            "tampered_http_status": neg.status,
            "npkg_v3_blake3": exec_rec.npkg_v3_blake3,
            "lean4_replay_ms": exec_rec.lean4_replay_ms,
            "wx_rx_executed": exec_rec.wx_rx_executed,
        }))
    } else {
        None
    };

    Ok(json!({
        "endpoint": endpoint,
        "gen68_health": health,
        "model_type": receipt.model_type,
        "hidden_size": receipt.hidden_size,
        "kv_quant_q4": receipt.kv_quant_q4,
        "nfat_v3_shaders": shader_count,
        "rlvr_candidates_evaluated": receipt.candidates.len(),
        "promoted_schedule": promoted_name,
        "promoted_reward_tok_s": promoted_reward,
        "batch_parity": batch_summary,
        "rollout_burst": burst_summary,
        "verify_and_exec": tool_exec_summary,
    }))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut endpoints: Vec<String> = Vec::new();
    let mut npkg_path: Option<PathBuf> = None;
    let mut run_batch = true;
    let mut health_only = false;
    let mut rollout_burst: Option<usize> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" => {
                i += 1;
                let ep = args.get(i).ok_or("--endpoint requires an argument")?;
                endpoints.push(ep.clone());
            }
            "--npkg-path" => {
                i += 1;
                let p = args.get(i).ok_or("--npkg-path requires an argument")?;
                npkg_path = Some(PathBuf::from(p));
            }
            "--skip-batch" => {
                run_batch = false;
            }
            "--health-only" => {
                health_only = true;
            }
            "--rollout-burst" => {
                i += 1;
                let raw = args.get(i).ok_or("--rollout-burst requires N")?;
                let n: usize = raw
                    .parse()
                    .map_err(|e| format!("invalid --rollout-burst `{raw}`: {e}"))?;
                if n == 0 || n > 64 {
                    return Err("--rollout-burst must be within 1..=64".to_string());
                }
                rollout_burst = Some(n);
            }
            other => {
                return Err(format!(
                    "unknown arg `{other}` (usage: rsi-noble-m2-rlvr --endpoint http://127.0.0.1:13306 [--npkg-path path.npkg] [--skip-batch] [--health-only] [--rollout-burst N])"
                ));
            }
        }
        i += 1;
    }

    if endpoints.is_empty() {
        endpoints.push("http://127.0.0.1:13306".to_string());
    }

    let npkg_bytes = match npkg_path {
        Some(ref p) => {
            Some(std::fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?)
        }
        None => None,
    };

    let mut nodes = Vec::with_capacity(endpoints.len());
    for ep in &endpoints {
        nodes.push(run_endpoint_cycle(
            ep,
            npkg_bytes.as_deref(),
            run_batch,
            health_only,
            rollout_burst,
        )?);
    }

    let payload = json!({
        "schema": "rsi-noble-m2-rlvr-ledger/v1",
        "all_verified_fail_closed": true,
        "nodes": nodes,
    });
    let canonical =
        serde_json::to_string(&payload).map_err(|e| format!("serialize ledger: {e}"))?;
    let ledger_blake3 = blake3::hash(canonical.as_bytes()).to_hex().to_string();

    let sealed = json!({
        "schema": "rsi-noble-m2-rlvr-ledger/v1",
        "ledger_blake3": ledger_blake3,
        "all_verified_fail_closed": true,
        "nodes": payload["nodes"],
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&sealed).map_err(|e| format!("pretty ledger: {e}"))?
    );
    Ok(())
}
