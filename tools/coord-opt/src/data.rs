//! Rows of `teach-coord-data` (python/src/rwkv_clm_adapter/teach/coord_data.py), the metric, and the
//! evaluation report (acc / opt / invalid / regret against the simulator oracle, agreement with the
//! teachers and the runtime).

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use dspy_rs::{Eval, Predicted, ToInput, Trace, TypedMetric};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::program::{CoordProgram, CoordinateInput, CoordinateOutput};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Row {
    pub id: String,
    pub split: String,
    pub group: String,
    pub source: String,
    pub kind: String,
    pub situation: String,
    pub n: usize,
    pub kinds: Vec<String>,
    pub gold: usize,
    pub valid: Option<Vec<bool>>,
    pub returns: Option<Vec<f64>>,
    pub label_source: String,
    #[serde(default)]
    pub teachers: BTreeMap<String, Value>,
    pub runtime_chosen: Option<usize>,
}

impl ToInput<CoordinateInput> for Row {
    fn to_input(&self) -> Result<CoordinateInput> {
        Ok(CoordinateInput { situation: self.situation.clone() })
    }
}

pub fn load(path: &str) -> Result<Vec<Row>> {
    std::fs::read_to_string(path)
        .with_context(|| format!("reading {path}"))?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).context("dataset row"))
        .collect()
}

/// Outcome of choosing candidate `choice` at `row`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Outcome {
    pub acc: f64,
    /// The chosen candidate's return equals the best valid return (sim); = acc for teacher labels.
    pub opt: f64,
    pub invalid: f64,
    /// best valid return - chosen return (sim only).
    pub regret: Option<f64>,
}

pub fn outcome(row: &Row, choice: usize) -> Outcome {
    let acc = f64::from(u8::from(choice == row.gold));
    match (&row.valid, &row.returns) {
        (Some(valid), Some(ret)) if choice < ret.len() && choice < valid.len() => {
            let best = ret
                .iter()
                .zip(valid)
                .filter(|(_, v)| **v)
                .map(|(r, _)| *r)
                .fold(f64::NEG_INFINITY, f64::max);
            let is_valid = valid[choice];
            let opt = is_valid && (ret[choice] - best).abs() < 1e-9;
            Outcome {
                acc,
                opt: f64::from(u8::from(opt)),
                invalid: f64::from(u8::from(!is_valid)),
                regret: Some(best - ret[choice]),
            }
        }
        (Some(_), Some(_)) => Outcome { acc: 0.0, opt: 0.0, invalid: 1.0, regret: None },
        _ => Outcome { acc, opt: acc, invalid: f64::from(u8::from(choice >= row.n)), regret: None },
    }
}

fn describe(row: &Row, i: usize) -> String {
    let kind = row.kinds.get(i).map_or("out of range", String::as_str);
    let letter = crate::shim::try_index_letter(i).unwrap_or('?');
    match &row.returns {
        Some(r) if i < r.len() => format!(
            "[{letter}] {kind} (return {:.3}{})",
            r[i],
            if row.valid.as_ref().and_then(|v| v.get(i)).is_some_and(|v| !*v) {
                ", invalid"
            } else {
                ""
            }
        ),
        _ => format!("[{letter}] {kind}"),
    }
}

/// GEPA feedback for one rollout: what was chosen, what the label is, and the teacher's reason.
pub fn feedback(row: &Row, choice: usize) -> String {
    let o = outcome(row, choice);
    let mut s = if o.opt > 0.0 {
        format!("Good: chose {}.", describe(row, choice))
    } else {
        format!("Wrong: chose {}; the best was {} ({}).", describe(row, choice), describe(row, row.gold), row.label_source)
    };
    if let Some(reason) = row.teachers.get("sol").and_then(|t| t["reason"].as_str()) {
        let t = row.teachers["sol"]["choice"].as_u64().unwrap_or(0) as usize;
        s.push_str(&format!(" A teacher chose {} because: {reason}", describe(row, t)));
    }
    s
}

pub struct CoordMetric;

impl TypedMetric<Row, CoordProgram> for CoordMetric {
    async fn evaluate(&self, example: &Row, prediction: &Predicted<CoordinateOutput>, _trace: Option<&Trace>) -> Result<Eval> {
        let choice = prediction.action.index();
        Ok(Eval::with_feedback(outcome(example, choice).opt, feedback(example, choice)))
    }
}

#[derive(Default)]
struct Acc {
    n: usize,
    acc: f64,
    opt: f64,
    invalid: f64,
    regret: f64,
    regret_n: usize,
}

impl Acc {
    fn add(&mut self, o: Outcome) {
        self.n += 1;
        self.acc += o.acc;
        self.opt += o.opt;
        self.invalid += o.invalid;
        if let Some(r) = o.regret {
            self.regret += r;
            self.regret_n += 1;
        }
    }

    fn json(&self) -> Value {
        let d = self.n.max(1) as f64;
        let (acc, opt) = (self.acc / d, self.opt / d);
        json!({"n": self.n, "acc": acc, "opt": opt, "invalid": self.invalid / d,
               "se_acc": (acc * (1.0 - acc) / d).sqrt(), "se_opt": (opt * (1.0 - opt) / d).sqrt(),
               "regret": (self.regret_n > 0).then(|| self.regret / self.regret_n as f64)})
    }
}

/// Report over `rows` for the predicted choices (`None` = the call failed).
pub fn report(rows: &[Row], choices: &[Option<usize>]) -> Value {
    let mut all = Acc::default();
    let mut by: BTreeMap<String, Acc> = BTreeMap::new();
    let mut agree: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut failed = 0;
    for (row, c) in rows.iter().zip(choices) {
        let Some(c) = *c else {
            failed += 1;
            continue;
        };
        let o = outcome(row, c);
        all.add(o);
        by.entry(format!("{}/{}", row.source, row.kind)).or_default().add(o);
        for (name, t) in &row.teachers {
            if let Some(tc) = t["choice"].as_u64() {
                let e = agree.entry(name.clone()).or_default();
                e.0 += 1;
                e.1 += usize::from(tc as usize == c);
            }
        }
        if let Some(rc) = row.runtime_chosen {
            let e = agree.entry("runtime".into()).or_default();
            e.0 += 1;
            e.1 += usize::from(rc == c);
        }
    }
    json!({"n": rows.len(), "failed": failed, "all": all.json(),
           "by_kind": by.iter().map(|(k, a)| (k.clone(), a.json())).collect::<serde_json::Map<_, _>>(),
           "agreement": agree.iter().map(|(k, (n, a))| (k.clone(), json!({"n": n, "rate": *a as f64 / (*n).max(1) as f64})))
               .collect::<serde_json::Map<_, _>>()})
}
