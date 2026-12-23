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
use std::time::Duration;

use rsi_governance::custody::hex_lower;
use rsi_noble_core::{
    verify_batch_parity_receipt, verify_rlvr_receipt, verify_tool_exec_receipt,
    NobleBatchBenchReceipt, NobleRlvrAutotuneReceipt, NobleVerifyExecReceipt,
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

fn run_endpoint_cycle(
    endpoint: &str,
    npkg_bytes: Option<&[u8]>,
    run_batch: bool,
) -> Result<Value, String> {
    let hp = parse_host_port(endpoint)?;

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
        "model_type": receipt.model_type,
        "hidden_size": receipt.hidden_size,
        "kv_quant_q4": receipt.kv_quant_q4,
        "nfat_v3_shaders": shader_count,
        "rlvr_candidates_evaluated": receipt.candidates.len(),
        "promoted_schedule": promoted_name,
        "promoted_reward_tok_s": promoted_reward,
        "batch_parity": batch_summary,
        "verify_and_exec": tool_exec_summary,
    }))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut endpoints: Vec<String> = Vec::new();
    let mut npkg_path: Option<PathBuf> = None;
    let mut run_batch = true;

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
            other => {
                return Err(format!(
                    "unknown arg `{other}` (usage: rsi-noble-m2-rlvr --endpoint http://127.0.0.1:13306 [--npkg-path path.npkg] [--skip-batch])"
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
        nodes.push(run_endpoint_cycle(ep, npkg_bytes.as_deref(), run_batch)?);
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
