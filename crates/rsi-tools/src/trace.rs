//! Pure-Rust Trace Ordering, Causal Invariant, and Divergence Audit (`#100`, `#116`, docs/TRACE_FORMAT.md).
//!
//! Validates event-log / runtime trace causality:
//! - Monotonic timestamps per agent
//! - Unique event IDs (no duplicates)
//! - Causal ordering: `parent.ts <= child.ts`
//! - No orphan `parent_id` references
//! - Paired baseline-vs-candidate action/outcome divergence diffing

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A single recorded runtime trace event.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TraceEvent {
    #[serde(alias = "event_id")]
    pub id: String,
    #[serde(alias = "agent_id")]
    pub agent: String,
    #[serde(alias = "t_ms", alias = "timestamp")]
    pub ts: u64,
    #[serde(default, alias = "parent")]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub event: Option<String>,
    #[serde(default, alias = "kind")]
    pub action: Option<String>,
    #[serde(default)]
    pub outcome: Option<String>,
    #[serde(default)]
    pub payload: Option<serde_json::Value>,
}

impl TraceEvent {
    /// Construct a basic trace event with mandatory identifier, agent, and timestamp.
    pub fn new(id: impl Into<String>, agent: impl Into<String>, ts: u64) -> Self {
        Self {
            id: id.into(),
            agent: agent.into(),
            ts,
            parent_id: None,
            event: None,
            action: None,
            outcome: None,
            payload: None,
        }
    }

    pub fn with_parent(mut self, parent_id: impl Into<String>) -> Self {
        self.parent_id = Some(parent_id.into());
        self
    }

    pub fn with_event_type(mut self, event: impl Into<String>) -> Self {
        self.event = Some(event.into());
        self
    }

    pub fn with_action(mut self, action: impl Into<String>) -> Self {
        self.action = Some(action.into());
        self
    }

    pub fn with_outcome(mut self, outcome: impl Into<String>) -> Self {
        self.outcome = Some(outcome.into());
        self
    }

    pub fn with_payload(mut self, payload: serde_json::Value) -> Self {
        self.payload = Some(payload);
        self
    }
}

/// Recorded monotonicity violation for an agent.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MonotonicityViolation {
    pub agent: String,
    pub event_id: String,
    pub prev_ts: u64,
    pub current_ts: u64,
}

/// Recorded causal ordering violation (`parent.ts > child.ts`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CausalViolation {
    pub child_id: String,
    pub parent_id: String,
    pub child_ts: u64,
    pub parent_ts: u64,
}

/// Structured report from auditing a sequence of trace events.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TraceAuditReport {
    pub total_events: usize,
    pub valid: bool,
    pub duplicate_event_ids: Vec<String>,
    pub non_monotonic_events: Vec<MonotonicityViolation>,
    pub orphan_parent_ids: Vec<String>,
    pub causal_violations: Vec<CausalViolation>,
    pub errors: Vec<String>,
}

/// Action and outcome divergence between baseline and candidate trace events.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActionOutcomeDivergence {
    pub step: usize,
    pub baseline_id: String,
    pub candidate_id: String,
    pub baseline_action: Option<String>,
    pub candidate_action: Option<String>,
    pub baseline_outcome: Option<String>,
    pub candidate_outcome: Option<String>,
    pub action_diverged: bool,
    pub outcome_diverged: bool,
}

/// Summary report comparing a baseline trace against a candidate trace.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TraceDiffReport {
    pub baseline_count: usize,
    pub candidate_count: usize,
    pub paired_count: usize,
    pub matching_actions: usize,
    pub divergent_actions: usize,
    pub matching_outcomes: usize,
    pub divergent_outcomes: usize,
    pub first_divergence_step: Option<usize>,
    pub divergences: Vec<ActionOutcomeDivergence>,
    pub identical: bool,
}

/// Audit trace events for monotonicity, causal ordering, orphan parents, and duplicate IDs.
pub fn audit_trace_events(events: &[TraceEvent]) -> TraceAuditReport {
    let total_events = events.len();
    let mut duplicate_event_ids = Vec::new();
    let mut non_monotonic_events = Vec::new();
    let mut orphan_parent_ids = Vec::new();
    let mut causal_violations = Vec::new();
    let mut errors = Vec::new();

    let mut id_map = BTreeMap::new();
    let mut seen_ids = BTreeSet::new();

    // 1. Duplicate ID check & map construction
    for ev in events {
        if !seen_ids.insert(ev.id.as_str()) {
            duplicate_event_ids.push(ev.id.clone());
            errors.push(format!("Duplicate event ID: '{}'", ev.id));
        } else {
            id_map.insert(ev.id.as_str(), ev);
        }
    }

    // 2. Monotonic timestamps per agent
    let mut last_ts_per_agent: BTreeMap<&str, (u64, &str)> = BTreeMap::new();
    for ev in events {
        if let Some(&(last_ts, last_id)) = last_ts_per_agent.get(ev.agent.as_str()) {
            if ev.ts < last_ts {
                non_monotonic_events.push(MonotonicityViolation {
                    agent: ev.agent.clone(),
                    event_id: ev.id.clone(),
                    prev_ts: last_ts,
                    current_ts: ev.ts,
                });
                errors.push(format!(
                    "Non-monotonic timestamp for agent '{}': event '{}' (ts {}) < prev event '{}' (ts {})",
                    ev.agent, ev.id, ev.ts, last_id, last_ts
                ));
            } else {
                last_ts_per_agent.insert(ev.agent.as_str(), (ev.ts, ev.id.as_str()));
            }
        } else {
            last_ts_per_agent.insert(ev.agent.as_str(), (ev.ts, ev.id.as_str()));
        }
    }

    // 3. Orphan parent references & causal ordering (parent.ts <= child.ts)
    for ev in events {
        if let Some(ref pid) = ev.parent_id {
            match id_map.get(pid.as_str()) {
                None => {
                    orphan_parent_ids.push(pid.clone());
                    errors.push(format!(
                        "Orphan parent_id '{}' referenced by event '{}'",
                        pid, ev.id
                    ));
                }
                Some(parent_ev) => {
                    if parent_ev.ts > ev.ts {
                        causal_violations.push(CausalViolation {
                            child_id: ev.id.clone(),
                            parent_id: pid.clone(),
                            child_ts: ev.ts,
                            parent_ts: parent_ev.ts,
                        });
                        errors.push(format!(
                            "Causal violation: child '{}' (ts {}) predates parent '{}' (ts {})",
                            ev.id, ev.ts, pid, parent_ev.ts
                        ));
                    }
                }
            }
        }
    }

    let valid = duplicate_event_ids.is_empty()
        && non_monotonic_events.is_empty()
        && orphan_parent_ids.is_empty()
        && causal_violations.is_empty();

    TraceAuditReport {
        total_events,
        valid,
        duplicate_event_ids,
        non_monotonic_events,
        orphan_parent_ids,
        causal_violations,
        errors,
    }
}

/// Diff a baseline trace against a candidate trace step-by-step to report action/outcome divergences.
pub fn diff_traces(baseline: &[TraceEvent], candidate: &[TraceEvent]) -> TraceDiffReport {
    let baseline_count = baseline.len();
    let candidate_count = candidate.len();
    let paired_count = baseline_count.min(candidate_count);

    let mut matching_actions = 0usize;
    let mut divergent_actions = 0usize;
    let mut matching_outcomes = 0usize;
    let mut divergent_outcomes = 0usize;
    let mut first_divergence_step = None;
    let mut divergences = Vec::new();

    for i in 0..paired_count {
        let b = &baseline[i];
        let c = &candidate[i];

        let action_diverged = b.action != c.action;
        let outcome_diverged = b.outcome != c.outcome;

        if action_diverged {
            divergent_actions += 1;
        } else {
            matching_actions += 1;
        }

        if outcome_diverged {
            divergent_outcomes += 1;
        } else {
            matching_outcomes += 1;
        }

        if action_diverged || outcome_diverged {
            if first_divergence_step.is_none() {
                first_divergence_step = Some(i);
            }
            divergences.push(ActionOutcomeDivergence {
                step: i,
                baseline_id: b.id.clone(),
                candidate_id: c.id.clone(),
                baseline_action: b.action.clone(),
                candidate_action: c.action.clone(),
                baseline_outcome: b.outcome.clone(),
                candidate_outcome: c.outcome.clone(),
                action_diverged,
                outcome_diverged,
            });
        }
    }

    let identical =
        baseline_count == candidate_count && divergent_actions == 0 && divergent_outcomes == 0;

    TraceDiffReport {
        baseline_count,
        candidate_count,
        paired_count,
        matching_actions,
        divergent_actions,
        matching_outcomes,
        divergent_outcomes,
        first_divergence_step,
        divergences,
        identical,
    }
}

/// Parse newline-delimited JSON (JSONL) into a list of TraceEvents.
pub fn parse_trace_events_jsonl(jsonl: &str) -> Result<Vec<TraceEvent>> {
    let mut events = Vec::new();
    for line in jsonl.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: TraceEvent = serde_json::from_str(trimmed)?;
        events.push(ev);
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audit_valid_trace() {
        let events = vec![
            TraceEvent::new("e1", "agent-0", 10).with_action("wait"),
            TraceEvent::new("e2", "agent-0", 20)
                .with_parent("e1")
                .with_action("search_local"),
            TraceEvent::new("e3", "agent-1", 15).with_action("share_finding"),
            TraceEvent::new("e4", "agent-1", 25)
                .with_parent("e2")
                .with_action("complete"),
        ];

        let report = audit_trace_events(&events);
        assert!(report.valid);
        assert_eq!(report.total_events, 4);
        assert!(report.duplicate_event_ids.is_empty());
        assert!(report.non_monotonic_events.is_empty());
        assert!(report.orphan_parent_ids.is_empty());
        assert!(report.causal_violations.is_empty());
        assert!(report.errors.is_empty());
    }

    #[test]
    fn test_audit_detects_duplicate_event_id() {
        let events = vec![
            TraceEvent::new("e1", "agent-0", 10),
            TraceEvent::new("e1", "agent-0", 20),
        ];

        let report = audit_trace_events(&events);
        assert!(!report.valid);
        assert_eq!(report.duplicate_event_ids, vec!["e1"]);
    }

    #[test]
    fn test_audit_detects_non_monotonic_timestamps() {
        let events = vec![
            TraceEvent::new("e1", "agent-0", 100),
            TraceEvent::new("e2", "agent-0", 90), // backward in time for agent-0
            TraceEvent::new("e3", "agent-1", 50),
            TraceEvent::new("e4", "agent-1", 60), // ok for agent-1
        ];

        let report = audit_trace_events(&events);
        assert!(!report.valid);
        assert_eq!(report.non_monotonic_events.len(), 1);
        assert_eq!(report.non_monotonic_events[0].agent, "agent-0");
        assert_eq!(report.non_monotonic_events[0].event_id, "e2");
        assert_eq!(report.non_monotonic_events[0].prev_ts, 100);
        assert_eq!(report.non_monotonic_events[0].current_ts, 90);
    }

    #[test]
    fn test_audit_detects_orphan_parent_id() {
        let events = vec![TraceEvent::new("e1", "agent-0", 10).with_parent("ghost-event")];

        let report = audit_trace_events(&events);
        assert!(!report.valid);
        assert_eq!(report.orphan_parent_ids, vec!["ghost-event"]);
    }

    #[test]
    fn test_audit_detects_causal_ordering_violation() {
        // Parent occurs at ts 200, child occurs at ts 150 -> violation
        let events = vec![
            TraceEvent::new("e1", "agent-0", 200),
            TraceEvent::new("e2", "agent-1", 150).with_parent("e1"),
        ];

        let report = audit_trace_events(&events);
        assert!(!report.valid);
        assert_eq!(report.causal_violations.len(), 1);
        assert_eq!(report.causal_violations[0].child_id, "e2");
        assert_eq!(report.causal_violations[0].parent_id, "e1");
        assert_eq!(report.causal_violations[0].child_ts, 150);
        assert_eq!(report.causal_violations[0].parent_ts, 200);
    }

    #[test]
    fn test_diff_traces_identical() {
        let trace1 = vec![
            TraceEvent::new("e1", "a0", 10)
                .with_action("wait")
                .with_outcome("committed"),
            TraceEvent::new("e2", "a0", 20)
                .with_action("search_local")
                .with_outcome("committed"),
        ];
        let trace2 = trace1.clone();

        let diff = diff_traces(&trace1, &trace2);
        assert!(diff.identical);
        assert_eq!(diff.paired_count, 2);
        assert_eq!(diff.divergent_actions, 0);
        assert_eq!(diff.divergent_outcomes, 0);
        assert_eq!(diff.matching_actions, 2);
        assert_eq!(diff.matching_outcomes, 2);
        assert!(diff.first_divergence_step.is_none());
        assert!(diff.divergences.is_empty());
    }

    #[test]
    fn test_diff_traces_with_action_and_outcome_divergences() {
        let baseline = vec![
            TraceEvent::new("b1", "a0", 10)
                .with_action("wait")
                .with_outcome("committed"),
            TraceEvent::new("b2", "a0", 20)
                .with_action("search_local")
                .with_outcome("committed"),
            TraceEvent::new("b3", "a0", 30)
                .with_action("complete")
                .with_outcome("committed"),
        ];
        let candidate = vec![
            TraceEvent::new("c1", "a0", 10)
                .with_action("wait")
                .with_outcome("committed"),
            TraceEvent::new("c2", "a0", 22)
                .with_action("delegate") // diverged action
                .with_outcome("committed"),
            TraceEvent::new("c3", "a0", 35)
                .with_action("complete")
                .with_outcome("stale"), // diverged outcome
        ];

        let diff = diff_traces(&baseline, &candidate);
        assert!(!diff.identical);
        assert_eq!(diff.paired_count, 3);
        assert_eq!(diff.matching_actions, 2);
        assert_eq!(diff.divergent_actions, 1);
        assert_eq!(diff.matching_outcomes, 2);
        assert_eq!(diff.divergent_outcomes, 1);
        assert_eq!(diff.first_divergence_step, Some(1));
        assert_eq!(diff.divergences.len(), 2);

        // Step 1: action diverged
        assert_eq!(diff.divergences[0].step, 1);
        assert!(diff.divergences[0].action_diverged);
        assert!(!diff.divergences[0].outcome_diverged);

        // Step 2: outcome diverged
        assert_eq!(diff.divergences[1].step, 2);
        assert!(!diff.divergences[1].action_diverged);
        assert!(diff.divergences[1].outcome_diverged);
    }

    #[test]
    fn test_parse_trace_events_jsonl() {
        let jsonl = r#"
{"id":"e1","agent":"a0","t_ms":10,"action":"search","outcome":"committed"}
{"id":"e2","agent":"a0","t_ms":20,"parent":"e1","action":"fetch","outcome":"committed"}
"#;
        let events = parse_trace_events_jsonl(jsonl).expect("parse jsonl");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].id, "e1");
        assert_eq!(events[1].parent_id.as_deref(), Some("e1"));
    }
}
