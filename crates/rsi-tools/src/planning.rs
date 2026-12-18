//! Strict typed planning contract, hyphenated task ID parsing (`#135`), and Plan IR validation
//! ported from `python/src/rwkv_clm_adapter/planning/{contract.py, swipl.py}` and `sim/plan.py`.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Split a swipl/planner task-fact identifier on the **last** delimiter or exact separator
/// so hyphenated task IDs like `task-alpha-1` are never mangled (`#135`).
pub fn split_task_and_fact(raw: &str) -> Result<(String, String)> {
    if let Some((task, fact)) = raw.split_once("::") {
        if task.is_empty() || fact.is_empty() {
            bail!("empty task or fact in {raw:?}");
        }
        return Ok((task.to_string(), fact.to_string()));
    }
    if let Some((task, fact)) = raw.rsplit_once('-') {
        if task.is_empty() || fact.is_empty() {
            bail!("empty task or fact in {raw:?}");
        }
        return Ok((task.to_string(), fact.to_string()));
    }
    bail!("cannot split task/fact identifier {raw:?}")
}

/// Strictly typed planning contract limits: JSON booleans (`true`/`false`) are automatically
/// rejected by Rust `serde` for `u64`/`usize` fields (`#135`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanningContract {
    pub max_steps: usize,
    pub max_depth: usize,
    pub timeout_ms: u64,
    #[serde(default)]
    pub allow_remote: bool,
}

impl PlanningContract {
    pub fn parse_json(raw: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(raw)?;
        if cfg.max_steps == 0 || cfg.timeout_ms == 0 {
            bail!("max_steps and timeout_ms must be > 0");
        }
        Ok(cfg)
    }
}

/// Observable decision-packet view for Plan IR validation (`sim/plan.py`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlanView {
    pub facts: BTreeSet<String>,
    pub tasks: BTreeMap<String, String>,
    pub artifacts: BTreeSet<String>,
    pub steps_done: BTreeSet<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlanStep {
    pub kind: String,
    #[serde(default)]
    pub args: BTreeMap<String, String>,
    #[serde(default)]
    pub deps: Vec<usize>,
    #[serde(default)]
    pub pre: Vec<String>,
    #[serde(default)]
    pub post: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Plan {
    pub steps: Vec<PlanStep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepStatus {
    Legal,
    MissingDep,
    PreconditionUnsatisfied,
    OutOfBounds,
}

pub fn step_status(plan: &Plan, index: usize, view: &PlanView) -> StepStatus {
    let Some(step) = plan.steps.get(index) else {
        return StepStatus::OutOfBounds;
    };
    if step.deps.iter().any(|d| !view.steps_done.contains(d)) {
        return StepStatus::MissingDep;
    }
    if step.pre.iter().any(|p| !view.facts.contains(p)) {
        return StepStatus::PreconditionUnsatisfied;
    }
    StepStatus::Legal
}

pub fn first_legal(plan: &Plan, view: &PlanView) -> bool {
    !plan.steps.is_empty() && step_status(plan, 0, view) == StepStatus::Legal
}

/// Returns `(valid, masked_suffix_indices)` when checking step `index`'s declared postconditions.
pub fn invalidate_on_observation(plan: &Plan, index: usize, view: &PlanView) -> (bool, Vec<usize>) {
    let Some(step) = plan.steps.get(index) else {
        return (false, Vec::new());
    };
    let ok = step.post.iter().all(|p| view.facts.contains(p));
    if ok {
        (true, Vec::new())
    } else {
        (false, ((index + 1)..plan.steps.len()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyphenated_task_id_splits_correctly() {
        let (t, f) = split_task_and_fact("task-alpha-1-orbit").unwrap();
        assert_eq!(t, "task-alpha-1");
        assert_eq!(f, "orbit");
        let (t2, f2) = split_task_and_fact("task-alpha-1::fuel-mass").unwrap();
        assert_eq!(t2, "task-alpha-1");
        assert_eq!(f2, "fuel-mass");
    }

    #[test]
    fn contract_rejects_bool_as_int() {
        assert!(
            PlanningContract::parse_json(r#"{"max_steps":true,"max_depth":2,"timeout_ms":1000}"#)
                .is_err()
        );
        let ok = PlanningContract::parse_json(r#"{"max_steps":8,"max_depth":2,"timeout_ms":5000}"#)
            .unwrap();
        assert_eq!(ok.max_steps, 8);
    }

    #[test]
    fn plan_ir_checks_pre_and_post() {
        let plan = Plan {
            steps: vec![
                PlanStep {
                    kind: "search_local".into(),
                    args: BTreeMap::new(),
                    deps: vec![],
                    pre: vec![],
                    post: vec!["orbit".into()],
                },
                PlanStep {
                    kind: "complete".into(),
                    args: BTreeMap::new(),
                    deps: vec![0],
                    pre: vec!["orbit".into()],
                    post: vec![],
                },
            ],
        };
        let mut view = PlanView::default();
        assert!(first_legal(&plan, &view));
        let (valid, masked) = invalidate_on_observation(&plan, 0, &view);
        assert!(!valid);
        assert_eq!(masked, vec![1]);
        view.facts.insert("orbit".into());
        view.steps_done.insert(0);
        assert_eq!(step_status(&plan, 1, &view), StepStatus::Legal);
    }
}
