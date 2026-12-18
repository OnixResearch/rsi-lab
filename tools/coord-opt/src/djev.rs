//! djev `/v1/systemone` decision requests, byte-identical to `python/src/rwkv_clm_adapter/djev.py`
//! (`decision_request` + `encode_body`; golden fixtures in `python/tests/fixtures/djev_golden`).
//!
//! A decision is one `choice` question: option names are candidate indices (`"0"`, `"1"`, ...), the
//! criteria are the candidates' full text, the question text is the template's `instructions`, and the
//! template's context and demos go into djev's top-level `instructions` extension.

use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// `djev.DECISION_INSTRUCTIONS`: the question text of the default template `djev-choice-v1`.
pub const DECISION_INSTRUCTIONS: &str = "Which one of these candidate actions should the agent take next, given its task, status facts, evidence, peers, pending requests and recent events?";
pub const DEFAULT_REVISION: &str = "djev-choice-v1";
pub const TEMPLATE_FORMAT: &str = "rwkv-clm-djev-template";
/// djev's `parse_schema`: at most 26 alternatives per choice question.
pub const MAX_OPTIONS: usize = 26;

/// `samples` of a read: `"auto"` or a fixed count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Samples {
    Auto,
    Fixed(u32),
}

impl Samples {
    pub fn parse(s: &str) -> Result<Self> {
        if s == "auto" {
            return Ok(Self::Auto);
        }
        let n: u32 = s.parse().map_err(|_| anyhow!("samples must be \"auto\" or a count, got {s:?}"))?;
        ensure!(n >= 1, "samples must be at least 1");
        Ok(Self::Fixed(n))
    }

    fn to_value(self) -> Value {
        match self {
            Self::Auto => json!("auto"),
            Self::Fixed(n) => json!(n),
        }
    }
}

/// One worked example: a rendered situation and its answer as a candidate index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Demo {
    pub situation: String,
    pub answer: u32,
}

/// `djev.Template`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    pub instructions: String,
    pub context: Option<String>,
    pub demos: Vec<Demo>,
    pub question_id: String,
}

impl Default for Template {
    fn default() -> Self {
        Self {
            instructions: DECISION_INSTRUCTIONS.to_string(),
            context: None,
            demos: Vec::new(),
            question_id: "action".to_string(),
        }
    }
}

impl Template {
    /// The canonical JSON object (keys sorted, as `Template.canonical()` in Python).
    pub fn canonical(&self) -> Value {
        let demos: Vec<Value> = self
            .demos
            .iter()
            .map(|d| {
                let mut m = Map::new();
                m.insert("answer".into(), json!(d.answer));
                m.insert("situation".into(), json!(d.situation));
                Value::Object(m)
            })
            .collect();
        let mut m = Map::new();
        m.insert("context".into(), self.context.as_ref().map_or(Value::Null, |c| json!(c)));
        m.insert("demos".into(), Value::Array(demos));
        m.insert("format".into(), json!(TEMPLATE_FORMAT));
        m.insert("instructions".into(), json!(self.instructions));
        m.insert("question_id".into(), json!(self.question_id));
        m.insert("version".into(), json!(1));
        Value::Object(m)
    }

    pub fn sha256(&self) -> String {
        hex::encode(Sha256::digest(encode(&self.canonical())))
    }

    /// `djev-choice-v1` for the default template, else `djev-tpl-<sha256[..16]>`.
    pub fn revision(&self) -> String {
        if *self == Self::default() {
            DEFAULT_REVISION.to_string()
        } else {
            format!("djev-tpl-{}", &self.sha256()[..16])
        }
    }

    /// djev's top-level `instructions` extension: context, then `Example i:` blocks.
    pub fn system_extension(&self) -> Option<String> {
        let mut parts: Vec<String> = self.context.iter().cloned().collect();
        for (i, d) in self.demos.iter().enumerate() {
            parts.push(format!("Example {}:\n{}\nAnswer: {}", i + 1, d.situation, d.answer));
        }
        (!parts.is_empty()).then(|| parts.join("\n\n"))
    }

    /// The export file: the canonical fields plus `sha256` and free-form `source` provenance.
    pub fn export(&self, source: Value) -> Value {
        let mut v = self.canonical();
        let m = v.as_object_mut().expect("canonical is an object");
        m.insert("sha256".into(), json!(self.sha256()));
        m.insert("source".into(), source);
        v
    }

    /// Reads an export file; refuses another format or a sha that does not match the content.
    pub fn from_export(v: &Value) -> Result<Self> {
        ensure!(v["format"] == TEMPLATE_FORMAT && v["version"] == 1, "not a {TEMPLATE_FORMAT} v1 template");
        let demos = v["demos"]
            .as_array()
            .ok_or_else(|| anyhow!("template demos missing"))?
            .iter()
            .map(|d| {
                Ok(Demo {
                    situation: d["situation"].as_str().ok_or_else(|| anyhow!("demo situation"))?.to_string(),
                    answer: u32::try_from(d["answer"].as_u64().ok_or_else(|| anyhow!("demo answer"))?)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let t = Self {
            instructions: v["instructions"].as_str().ok_or_else(|| anyhow!("instructions"))?.to_string(),
            context: v["context"].as_str().map(str::to_string),
            demos,
            question_id: v["question_id"].as_str().unwrap_or("action").to_string(),
        };
        if let Some(sha) = v.get("sha256").and_then(Value::as_str) {
            ensure!(sha == t.sha256(), "template sha256 {sha} does not match its content ({})", t.sha256());
        }
        Ok(t)
    }
}

/// `encode_body`: compact JSON in insertion order, non-ASCII as itself.
pub fn encode(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).expect("a JSON value always serializes")
}

/// The candidates' criteria texts, read from a rendered view (`teach.render.render_view`): the lines
/// `  [i] <kind>: <description> args <json>` after `Candidates:`; the text after `[i] ` is exactly
/// `djev.candidate_text(candidate)`.
pub fn view_candidates(view: &str) -> Result<Vec<String>> {
    let mut lines = view.lines().skip_while(|l| *l != "Candidates:");
    ensure!(lines.next().is_some(), "view has no `Candidates:` section");
    let mut out = Vec::new();
    for line in lines {
        let Some(rest) = line.strip_prefix("  [") else { break };
        let Some((idx, text)) = rest.split_once("] ") else { break };
        let Ok(i) = idx.parse::<usize>() else { break };
        ensure!(i == out.len(), "candidate index {i} out of order (expected {})", out.len());
        out.push(text.to_string());
    }
    ensure!(!out.is_empty(), "view lists no candidates");
    Ok(out)
}

/// `djev.decision_request`: the body of one unchunked decision read, keys in the Python order
/// (model, state, questions, samples, seed, [instructions]).
pub fn decision_request(model: &str, view: &str, template: &Template, samples: Samples, seed: i64) -> Result<Value> {
    let cands = view_candidates(view)?;
    if !(2..=MAX_OPTIONS).contains(&cands.len()) {
        bail!("a choice question needs 2..{MAX_OPTIONS} options, got {}", cands.len());
    }
    let mut criteria = Map::new();
    for (i, c) in cands.into_iter().enumerate() {
        criteria.insert(i.to_string(), Value::String(c));
    }
    let mut q = Map::new();
    q.insert("type".into(), json!("choice"));
    q.insert("instructions".into(), json!(template.instructions));
    q.insert("criteria".into(), Value::Object(criteria));
    let mut questions = Map::new();
    questions.insert(template.question_id.clone(), Value::Object(q));
    let mut body = Map::new();
    body.insert("model".into(), json!(model));
    body.insert("state".into(), json!(view));
    body.insert("questions".into(), Value::Object(questions));
    body.insert("samples".into(), samples.to_value());
    body.insert("seed".into(), json!(seed));
    if let Some(ext) = template.system_extension() {
        body.insert("instructions".into(), json!(ext));
    }
    Ok(Value::Object(body))
}

/// A parsed choice answer: probabilities in candidate order (normalised) and the argmax.
#[derive(Clone, Debug, PartialEq)]
pub struct ChoiceRead {
    pub probs: Vec<f64>,
    pub choice: usize,
    pub input_tokens: Option<u64>,
}

/// Reads `answers[question_id].probabilities` of a `/v1/systemone` response for `n` candidates.
pub fn parse_choice(response: &Value, question_id: &str, n: usize) -> Result<ChoiceRead> {
    let p = response["answers"][question_id]["probabilities"]
        .as_object()
        .ok_or_else(|| anyhow!("no choice probabilities in the djev answer"))?;
    ensure!(p.len() == n, "djev answered {} options for {n} candidates", p.len());
    let raw: Vec<f64> = (0..n)
        .map(|i| p.get(&i.to_string()).and_then(Value::as_f64).ok_or_else(|| anyhow!("option {i} missing")))
        .collect::<Result<_>>()?;
    let sum: f64 = raw.iter().sum();
    ensure!(sum > 0.0 && raw.iter().all(|x| x.is_finite() && *x >= 0.0), "bad probabilities {raw:?}");
    let probs: Vec<f64> = raw.iter().map(|x| x / sum).collect();
    let choice = (0..n).fold(0, |b, i| if probs[i] > probs[b] { i } else { b });
    Ok(ChoiceRead { probs, choice, input_tokens: response["usage"]["input_tokens"].as_u64() })
}
