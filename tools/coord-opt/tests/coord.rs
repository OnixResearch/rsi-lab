//! coord-opt against fakes: golden request bytes shared with the Python builder, the enum -> choice
//! mapping through DSRs, the omp bridge refusals, save / load / export.

use std::sync::Arc;

use axum::{Json, Router, extract::State, routing::post};
use coord_opt::{
    data::{CoordMetric, Row},
    djev::{self, Samples, Template},
    program::{CoordProgram, CoordinateInput, Letter, template_of_state},
    shim::{self, BridgeConfig, ShimState},
};
use dspy_rs::{GEPA, LM, Module, ModuleState, configure};
use parking_lot::Mutex;
use serde_json::{Value, json};

const GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/tests/fixtures/djev_golden");

fn cases() -> Vec<Value> {
    serde_json::from_str(&std::fs::read_to_string(format!("{GOLDEN}/cases.json")).unwrap()).unwrap()
}

fn case(name: &str) -> Value {
    cases().into_iter().find(|c| c["name"] == name).unwrap()
}

fn body(name: &str) -> Vec<u8> {
    std::fs::read(format!("{GOLDEN}/{name}.body.json")).unwrap()
}

/// Byte equality with the first difference shown as text.
fn same_bytes(got: &[u8], want: &[u8], what: &str) {
    if got != want {
        let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
        let ctx = |b: &[u8]| String::from_utf8_lossy(&b[i.saturating_sub(80)..(i + 80).min(b.len())]).into_owned();
        panic!("{what}: bytes differ at {i} (len {} vs {}):\n got: {}\nwant: {}", got.len(), want.len(), ctx(got), ctx(want));
    }
}

fn samples(v: &Value) -> Samples {
    v.as_u64().map_or(Samples::Auto, |n| Samples::Fixed(n as u32))
}

fn template(c: &Value) -> Template {
    Template::from_export(&c["template"]).unwrap()
}

#[test]
fn golden_request_bytes_match_python() {
    for c in cases() {
        let t = template(&c);
        let b = djev::decision_request(c["model"].as_str().unwrap(), c["view_text"].as_str().unwrap(), &t,
                                       samples(&c["samples"]), c["seed"].as_i64().unwrap()).unwrap();
        same_bytes(&djev::encode(&b), &body(c["name"].as_str().unwrap()), c["name"].as_str().unwrap());
        assert_eq!(t.sha256(), c["template_sha256"].as_str().unwrap());
        let texts = djev::view_candidates(c["view_text"].as_str().unwrap()).unwrap();
        assert_eq!(texts.len(), c["candidates"].as_array().unwrap().len());
    }
    assert_eq!(template(&case("runtime_default")), Template::default());
    assert_eq!(Template::default().revision(), "djev-choice-v1");
}

/// A fake djev: records every request body and favours candidate `pick`.
#[derive(Clone)]
struct FakeDjev {
    bodies: Arc<Mutex<Vec<Vec<u8>>>>,
    pick: usize,
}

async fn fake_systemone(State(f): State<FakeDjev>, raw: axum::body::Bytes) -> Json<Value> {
    f.bodies.lock().push(raw.to_vec());
    let req: Value = serde_json::from_slice(&raw).unwrap();
    let (qid, q) = req["questions"].as_object().unwrap().iter().next().unwrap();
    let n = q["criteria"].as_object().unwrap().len();
    let probs: serde_json::Map<String, Value> =
        (0..n).map(|i| (i.to_string(), json!(if i == f.pick { 0.6 } else { 0.4 / (n - 1) as f64 }))).collect();
    Json(json!({"model": "dgemma", "answers": {qid: {"type": "choice", "probabilities": probs}},
                "usage": {"input_tokens": 777, "output_tokens": 8}}))
}

async fn fake_djev(pick: usize) -> (FakeDjev, String) {
    let f = FakeDjev { bodies: Arc::default(), pick };
    let app = Router::new().route("/v1/systemone", post(fake_systemone)).with_state(f.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    (f, url)
}

fn refusing_bridge(kind: &str) -> BridgeConfig {
    let reply = json!({"ok": false, "error": {"kind": kind, "message": "refused by the fake guard"}}).to_string();
    BridgeConfig {
        command: vec!["sh".into(), "-c".into(), format!("cat >/dev/null; echo '{reply}'")],
        cwd: None,
        model: "openai-codex/gpt-6-sol".into(),
        thinking: "off".into(),
        quota: None,
        calls_log: None,
    }
}

fn row(c: &Value, gold: usize) -> Row {
    let n = c["candidates"].as_array().unwrap().len();
    Row {
        id: c["name"].as_str().unwrap().into(), split: "train".into(), group: "g".into(), source: "sim".into(),
        kind: "comm".into(), situation: c["view_text"].as_str().unwrap().into(), n,
        kinds: c["candidates"].as_array().unwrap().iter().map(|x| x["kind"].as_str().unwrap().to_string()).collect(),
        gold, valid: Some(vec![true; n]), returns: Some((0..n).map(|i| if i == gold { 1.0 } else { 0.0 }).collect()),
        label_source: "oracle".into(), teachers: Default::default(), runtime_chosen: None,
    }
}

/// One test: DSRs' LM is process-global (`configure`), so these steps run in order.
#[tokio::test(flavor = "multi_thread")]
async fn through_dsrs_with_fakes() {
    let (fake, djev_url) = fake_djev(2).await;
    let st = Arc::new(ShimState::new(&djev_url, "dgemma", Samples::Auto, 42, Some(refusing_bridge("subscription"))));
    let base = shim::serve(st.clone()).await.unwrap();
    configure(LM::builder().base_url(format!("{base}/djev/v1")).model("dgemma".to_string()).max_retries(0)
        .build().await.unwrap());

    // zero-shot: exactly the Python default request; the argmax index comes back as its letter
    let rt = case("runtime_default");
    let p = CoordProgram::default()
        .call(CoordinateInput { situation: rt["view_text"].as_str().unwrap().into() }).await.unwrap();
    assert_eq!(p.action, Letter::C);
    same_bytes(fake.bodies.lock().last().unwrap(), &body("runtime_default"), "zero-shot");

    // a template's instruction and demos travel through the DSRs prompt into the same bytes
    let dc = case("demos_no_context");
    let t = template(&dc);
    let prog = CoordProgram::from_template(&t).unwrap();
    prog.call(CoordinateInput { situation: dc["view_text"].as_str().unwrap().into() }).await.unwrap();
    same_bytes(fake.bodies.lock().last().unwrap(), &body("demos_no_context"), "template");
    assert!(st.templates.lock().contains_key(&t.revision()));

    // save / load: the state reproduces the template; the export round-trips and is sha-checked
    let dir = std::env::temp_dir().join(format!("coord-opt-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("state.json");
    ModuleState::from_module(&prog).unwrap().save(&path).unwrap();
    let mut fresh = CoordProgram::default();
    ModuleState::load(&path).unwrap().apply(&mut fresh).unwrap();
    assert_eq!(template_of_state(&ModuleState::from_module(&fresh).unwrap()).unwrap(), t);
    let exported = t.export(json!({"optimizer": "test"}));
    assert_eq!(Template::from_export(&exported).unwrap(), t);
    let mut tampered = exported.clone();
    tampered["instructions"] = json!("tampered");
    assert!(Template::from_export(&tampered).is_err());

    // a bridge refusal reaches the optimizer as a failed LM call and stops the run
    let rows = vec![row(&rt, 2), row(&case("sim_default"), 0)];
    let proposal = LM::builder().base_url(format!("{base}/omp/v1")).model("openai-codex/gpt-6-sol".to_string())
        .max_retries(0).build().await.unwrap();
    let gepa = GEPA::builder().num_iterations(2).minibatch_size(2).prompt_model(proposal).seed(1).build();
    let mut module = CoordProgram::default();
    let err = gepa.compile_module(&mut module, &rows, &CoordMetric).await;
    assert!(err.is_err(), "GEPA must abort when the guard refuses its reflection call");
    assert!(st.stop.lock().as_deref().unwrap_or("").starts_with("subscription guard"));
    std::fs::remove_dir_all(dir).ok();
}

#[tokio::test]
async fn usage_limit_answers_429_and_stops() {
    let st = Arc::new(ShimState::new("http://127.0.0.1:9", "dgemma", Samples::Auto, 42, Some(refusing_bridge("usage_limit"))));
    let base = shim::serve(st.clone()).await.unwrap();
    let r = reqwest::Client::new().post(format!("{base}/omp/v1/chat/completions"))
        .json(&json!({"model": "x", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "p"}]}))
        .send().await.unwrap();
    assert_eq!(r.status(), 429);
    assert!(st.stop.lock().as_deref().unwrap().starts_with("usage limit"));
    let again = reqwest::Client::new().post(format!("{base}/omp/v1/chat/completions"))
        .json(&json!({"messages": [{"role": "user", "content": "p"}]})).send().await.unwrap();
    assert_eq!(again.status(), 429, "no further teacher calls after a stop");
}
