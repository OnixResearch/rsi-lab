//! The two LM clients, as OpenAI-compatible chat endpoints on a loopback port inside this process.
//!
//! DSRs' `LMClient` is a closed enum of rig providers; its local OpenAI-compatible client
//! (`LM::builder().base_url(..)`) is the documented way to plug in another model. So:
//!
//! - `POST /djev/v1/chat/completions`: reads the DSRs chat prompt of `Predict<Coordinate>` (instruction,
//!   demos, situation), turns it into one djev `choice` read with exactly the request `djev.py` builds
//!   (`djev::decision_request`), and answers `[[ ## action ## ]]\n<letter>`. Every read is recorded
//!   (probabilities, template revision, prompt tokens) for the report.
//! - `POST /omp/v1/chat/completions`: forwards system + prompt to the Python subscription guard
//!   (`python -m rwkv_clm_adapter.teach.omp_bridge`), the only implementation of that guard. A refusal
//!   (`subscription`) answers 403 and a limit (`usage_limit`) 429; both also set `stop`. From then on
//!   every call to either endpoint fails, so the optimizer run aborts at its next rollout (GEPA itself
//!   would only degrade a failed reflection call to a local mutation). A failed teacher call or a
//!   bridge that does not answer stops the run the same way.

use std::{
    collections::HashMap,
    process::Stdio,
    sync::Arc,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::post,
};
use parking_lot::Mutex;
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;

use crate::djev::{self, Demo, Samples, Template};

/// How to reach the Python guard.
#[derive(Clone, Debug)]
pub struct BridgeConfig {
    /// argv of the bridge process (it reads one JSON request on stdin).
    pub command: Vec<String>,
    pub cwd: Option<String>,
    /// The fully qualified teacher model the bridge calls (whatever model name DSRs sends).
    pub model: String,
    pub thinking: String,
    /// Quota gate, window id -> max used fraction.
    pub quota: Option<Value>,
    pub calls_log: Option<String>,
}

/// One recorded djev read.
#[derive(Clone, Debug)]
pub struct ReadRecord {
    pub probs: Vec<f64>,
    pub choice: usize,
    pub template_revision: String,
    pub input_tokens: Option<u64>,
    pub wall_ms: f64,
}

pub struct ShimState {
    pub djev_url: String,
    pub djev_model: String,
    pub samples: Samples,
    pub seed: i64,
    pub http: reqwest::Client,
    pub bridge: Option<BridgeConfig>,
    /// (template_revision, situation) -> the read of it (disambiguated across template mutations, #134).
    pub reads: Mutex<HashMap<(String, String), ReadRecord>>,
    /// Template revisions the djev endpoint saw, with the template.
    pub templates: Mutex<HashMap<String, Template>>,
    pub djev_errors: Mutex<Vec<String>>,
    /// Set by a subscription refusal or a usage limit: the reason.
    pub stop: Mutex<Option<String>>,
    pub bridge_calls: Mutex<Vec<Value>>,
}

impl ShimState {
    pub fn new(djev_url: &str, djev_model: &str, samples: Samples, seed: i64, bridge: Option<BridgeConfig>) -> Self {
        Self {
            djev_url: djev_url.trim_end_matches('/').to_string(),
            djev_model: djev_model.to_string(),
            samples,
            seed,
            http: reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(15))
                .timeout(std::time::Duration::from_secs(180))
                .build()
                .expect("reqwest client"),
            bridge,
            reads: Mutex::default(),
            templates: Mutex::default(),
            djev_errors: Mutex::default(),
            stop: Mutex::default(),
            bridge_calls: Mutex::default(),
        }
    }
}

/// Starts the endpoints on `127.0.0.1:0`; returns the base URL (`http://127.0.0.1:<port>`).
pub async fn serve(state: Arc<ShimState>) -> Result<String> {
    let app = Router::new()
        .route("/djev/v1/chat/completions", post(djev_chat))
        .route("/omp/v1/chat/completions", post(omp_chat))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(format!("http://{addr}"))
}

// ---------------------------------------------------------------------------- DSRs prompt
fn content_text(m: &Value) -> String {
    match &m["content"] {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

const OBJECTIVE: &str = "In adhering to this structure, your objective is: ";
const RESPOND: &str = "\n\nRespond with the corresponding output fields";

/// The instruction of a DSRs ChatAdapter system message (its last part, each line indented 8 spaces).
pub fn instruction_of(system: &str) -> Result<String> {
    let at = system.rfind(OBJECTIVE).ok_or_else(|| anyhow!("system message has no objective"))?;
    let lines: Vec<&str> = system[at + OBJECTIVE.len()..].split('\n').collect();
    ensure!(lines.first() == Some(&""), "unexpected objective layout");
    Ok(lines[1..].iter().map(|l| l.strip_prefix("        ").unwrap_or(l)).collect::<Vec<_>>().join("\n"))
}

/// The `situation` field of a DSRs user message.
pub fn situation_of(user: &str) -> Result<String> {
    let head = "[[ ## situation ## ]]\n";
    let start = user.find(head).ok_or_else(|| anyhow!("user message has no situation field"))? + head.len();
    let end = user.rfind(RESPOND).ok_or_else(|| anyhow!("user message has no response instructions"))?;
    ensure!(end >= start, "malformed user message");
    Ok(user[start..end].to_string())
}

/// The `action` letter of a DSRs demo answer.
pub fn action_of(assistant: &str) -> Result<u32> {
    let head = "[[ ## action ## ]]\n";
    let start = assistant.find(head).ok_or_else(|| anyhow!("demo answer has no action field"))? + head.len();
    let value = assistant[start..].lines().next().unwrap_or("").trim().trim_matches('"');
    letter_index(value)
}

pub fn letter_index(s: &str) -> Result<u32> {
    let b = s.as_bytes();
    ensure!(b.len() == 1 && b[0].is_ascii_uppercase(), "not a candidate letter: {s:?}");
    Ok(u32::from(b[0] - b'A'))
}

pub fn try_index_letter(i: usize) -> Result<char> {
    ensure!(i < 26, "candidate index {i} out of range (max 25)");
    Ok(char::from(b'A' + i as u8))
}

pub fn index_letter(i: usize) -> char {
    try_index_letter(i).unwrap_or('?')
}

/// (template, situation) of one `Predict<Coordinate>` chat request.
pub fn read_prompt(messages: &[Value]) -> Result<(Template, String)> {
    ensure!(messages.len() >= 2 && messages.len() % 2 == 0, "expected system, demo pairs, user");
    ensure!(messages[0]["role"] == "system", "first message must be the system message");
    let instructions = instruction_of(&content_text(&messages[0]))?;
    let mut demos = Vec::new();
    for pair in messages[1..messages.len() - 1].chunks(2) {
        ensure!(pair[0]["role"] == "user" && pair[1]["role"] == "assistant", "demo turns out of order");
        demos.push(Demo { situation: situation_of(&content_text(&pair[0]))?, answer: action_of(&content_text(&pair[1]))? });
    }
    let last = &messages[messages.len() - 1];
    ensure!(last["role"] == "user", "last message must be the user turn");
    Ok((Template { instructions, context: None, demos, question_id: "action".into() }, situation_of(&content_text(last))?))
}

fn completion(model: &str, content: &str, prompt_tokens: u64) -> Value {
    json!({"id": "coord-opt", "object": "chat.completion", "created": 0, "model": model,
           "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
           "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1, "total_tokens": prompt_tokens + 1}})
}

fn error(status: StatusCode, kind: &str, message: &str) -> Response {
    (status, Json(json!({"error": {"message": message, "type": kind}}))).into_response()
}

// ---------------------------------------------------------------------------- djev
async fn djev_chat(State(st): State<Arc<ShimState>>, Json(req): Json<Value>) -> Response {
    // DSRs' GEPA degrades a failed reflection call to a local mutation instead of aborting; failing
    // every student read after a stop turns a refusal or a limit into an aborted run.
    if let Some(reason) = st.stop.lock().clone() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "stopped", &reason);
    }
    match djev_read(&st, &req).await {
        Ok((letter, tokens)) => {
            Json(completion(&st.djev_model, &format!("[[ ## action ## ]]\n{letter}\n\n[[ ## completed ## ]]"), tokens))
                .into_response()
        }
        Err(e) => {
            st.djev_errors.lock().push(format!("{e:#}"));
            error(StatusCode::BAD_GATEWAY, "djev_error", &format!("{e:#}"))
        }
    }
}

async fn djev_read(st: &ShimState, req: &Value) -> Result<(char, u64)> {
    let messages = req["messages"].as_array().ok_or_else(|| anyhow!("no messages"))?;
    let (template, situation) = read_prompt(messages)?;
    let n = djev::view_candidates(&situation)?.len();
    let rev = template.revision();
    if n == 1 {
        // as `djev.read_decision`: a single candidate is chosen without a read
        st.reads.lock().insert(
            (rev.clone(), situation),
            ReadRecord {
                probs: vec![1.0],
                choice: 0,
                template_revision: rev,
                input_tokens: None,
                wall_ms: 0.0,
            },
        );
        return Ok(('A', 0));
    }
    let body = djev::decision_request(&st.djev_model, &situation, &template, st.samples, st.seed)?;
    let t0 = std::time::Instant::now();
    let resp = st
        .http
        .post(format!("{}/v1/systemone", st.djev_url))
        .header("content-type", "application/json")
        .body(djev::encode(&body))
        .send()
        .await
        .context("djev unreachable")?;
    let status = resp.status();
    let v: Value = resp.json().await.context("djev answered no JSON")?;
    if !status.is_success() {
        bail!("djev HTTP {status}: {}", v["error"]["message"].as_str().unwrap_or("?"));
    }
    let read = djev::parse_choice(&v, &template.question_id, n)?;
    let letter = try_index_letter(read.choice)?;
    st.templates.lock().entry(rev.clone()).or_insert_with(|| template.clone());
    st.reads.lock().insert(
        (rev.clone(), situation),
        ReadRecord {
            probs: read.probs.clone(),
            choice: read.choice,
            template_revision: rev,
            input_tokens: read.input_tokens,
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
        },
    );
    Ok((letter, read.input_tokens.unwrap_or(0)))
}

// ---------------------------------------------------------------------------- omp bridge
/// system + one prompt from a chat request: the system message, and the other turns in order
/// (a lone user turn as is, several with `role:` headers).
pub fn system_and_prompt(messages: &[Value]) -> (String, String) {
    let system = messages.iter().filter(|m| m["role"] == "system").map(content_text).collect::<Vec<_>>().join("\n\n");
    let rest: Vec<&Value> = messages.iter().filter(|m| m["role"] != "system").collect();
    let prompt = if rest.len() == 1 {
        content_text(rest[0])
    } else {
        rest.iter()
            .map(|m| format!("{}:\n{}", m["role"].as_str().unwrap_or("user"), content_text(m)))
            .collect::<Vec<_>>()
            .join("\n\n")
    };
    (system, prompt)
}

/// Runs the bridge once. `Err` is a transport failure of the bridge process itself.
pub async fn call_bridge(cfg: &BridgeConfig, system: &str, prompt: &str) -> Result<Value> {
    let (prog, args) = cfg.command.split_first().ok_or_else(|| anyhow!("empty bridge command"))?;
    let mut cmd = tokio::process::Command::new(prog);
    cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(cwd) = &cfg.cwd {
        cmd.current_dir(cwd);
    }
    let mut child = cmd.spawn().with_context(|| format!("starting the omp bridge {:?}", cfg.command))?;
    let req = json!({"model": cfg.model, "system": system, "prompt": prompt, "thinking": cfg.thinking,
                     "quota": cfg.quota, "calls_log": cfg.calls_log});
    let payload = serde_json::to_vec(&req)?;
    let mut stdin = child.stdin.take().expect("piped");
    // Write stdin concurrently with draining stdout/stderr so large payloads cannot deadlock the pipe (#134).
    let write_task = tokio::spawn(async move {
        let res = stdin.write_all(&payload).await;
        drop(stdin);
        res
    });
    let out = tokio::time::timeout(
        std::time::Duration::from_secs(300),
        child.wait_with_output(),
    )
    .await
    .map_err(|_| anyhow!("omp bridge timed out after 300s"))??;
    let _ = write_task.await;
    let line = String::from_utf8_lossy(&out.stdout);
    let last = line.lines().rev().find(|l| l.trim_start().starts_with('{')).unwrap_or("");
    serde_json::from_str(last).with_context(|| {
        format!("omp bridge exit {:?}: {}", out.status.code(), String::from_utf8_lossy(&out.stderr).chars().take(400).collect::<String>())
    })
}

async fn omp_chat(State(st): State<Arc<ShimState>>, Json(req): Json<Value>) -> Response {
    let Some(cfg) = st.bridge.clone() else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "no_bridge", "no omp bridge configured");
    };
    if let Some(reason) = st.stop.lock().clone() {
        return error(StatusCode::TOO_MANY_REQUESTS, "stopped", &reason);
    }
    let messages = req["messages"].as_array().cloned().unwrap_or_default();
    let (system, prompt) = system_and_prompt(&messages);
    let out = match call_bridge(&cfg, &system, &prompt).await {
        Ok(v) => v,
        Err(e) => {
            // a broken bridge would let GEPA degrade silently to local mutations: stop instead
            let msg = format!("{e:#}");
            st.bridge_calls.lock().push(json!({"error": {"kind": "bridge", "message": msg}}));
            *st.stop.lock() = Some(format!("omp bridge failed: {msg}"));
            return error(StatusCode::BAD_GATEWAY, "bridge_error", &msg);
        }
    };
    st.bridge_calls.lock().push(json!({"usage": out["usage"], "wall_ms": out["wall_ms"],
                                                 "credential": out["credential"], "error": out["error"]}));
    if out["ok"] == true {
        let tokens = out["usage"]["input"].as_u64().unwrap_or(0);
        return Json(completion(&cfg.model, out["text"].as_str().unwrap_or(""), tokens)).into_response();
    }
    let kind = out["error"]["kind"].as_str().unwrap_or("call");
    let message = out["error"]["message"].as_str().unwrap_or("omp bridge error").to_string();
    match kind {
        "subscription" => {
            *st.stop.lock() = Some(format!("subscription guard: {message}"));
            error(StatusCode::FORBIDDEN, "subscription_refused", &message)
        }
        "usage_limit" => {
            *st.stop.lock() = Some(format!("usage limit: {message}"));
            error(StatusCode::TOO_MANY_REQUESTS, "usage_limit", &message)
        }
        _ => {
            // a failed teacher call also stops: the run would otherwise continue without reflection
            *st.stop.lock() = Some(format!("teacher call failed: {message}"));
            error(StatusCode::BAD_GATEWAY, "teacher_call_failed", &message)
        }
    }
}
