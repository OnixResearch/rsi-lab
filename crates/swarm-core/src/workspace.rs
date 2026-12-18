//! Default-off Global-Workspace narrow broadcast bottleneck (`#181`).
//!
//! Forces peer broadcast candidates to compete for a capacity-bounded `top_k` shared workspace
//! slot via deterministic salience scoring (`novelty`, `urgency`, `uncertainty`).
//!
//! Strictly **default-off** (`GlobalWorkspaceConfig::default().enabled == false`): when disabled,
//! admission is an exact order-preserving identity passthrough with zero behavioral impact on
//! `Inbox`, `Node`, or `Agent`. Evaluated strictly on objective coordination accuracy, message
//! compression, and latency metrics.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::protocol::{AgentId, Body, BodyKind, Envelope, TaskId};

/// Configuration for the opt-in Global-Workspace narrow broadcast bottleneck (`#181`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlobalWorkspaceConfig {
    /// Disabled by default (`false`). When `false`, all messages pass through unchanged.
    pub enabled: bool,
    /// Maximum number of messages admitted per competition round (`>= 1` when enabled).
    pub top_k: usize,
    /// Minimum finite salience required to win a broadcast slot.
    pub min_salience: f64,
    /// Weight on novelty (unseen `(task, topic_key)` or non-redundant fact).
    pub novelty_weight: f64,
    /// Weight on urgency (required coordination messages vs supersedable progress/observations).
    pub urgency_weight: f64,
    /// Weight on uncertainty (unresolved/missing-fact requests or corrections).
    pub uncertainty_weight: f64,
}

impl Default for GlobalWorkspaceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            top_k: 2,
            min_salience: 0.0,
            novelty_weight: 0.5,
            urgency_weight: 0.3,
            uncertainty_weight: 0.2,
        }
    }
}

impl GlobalWorkspaceConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.enabled && self.top_k == 0 {
            return Err("global_workspace: top_k must be >= 1 when enabled".into());
        }
        for (name, v) in [
            ("min_salience", self.min_salience),
            ("novelty_weight", self.novelty_weight),
            ("urgency_weight", self.urgency_weight),
            ("uncertainty_weight", self.uncertainty_weight),
        ] {
            if !v.is_finite() {
                return Err(format!("global_workspace: {name} must be finite, got {v}"));
            }
        }
        if self.novelty_weight < 0.0 || self.urgency_weight < 0.0 || self.uncertainty_weight < 0.0 {
            return Err("global_workspace: salience weights must be non-negative".into());
        }
        Ok(())
    }
}

/// A generic broadcast candidate competing for a workspace slot.
#[derive(Clone, Debug, PartialEq)]
pub struct BroadcastCandidate<T> {
    pub sender: AgentId,
    pub task: TaskId,
    pub topic_key: String,
    pub is_required: bool,
    pub novelty_score: f64,
    pub urgency_score: f64,
    pub uncertainty_score: f64,
    pub seq: u64,
    pub payload: T,
}

/// Result of one salience-competition round.
#[derive(Clone, Debug, PartialEq)]
pub struct CompetitionOutcome<T> {
    pub admitted: Vec<T>,
    pub suppressed: Vec<T>,
    pub winning_salience: Vec<f64>,
}

/// Cumulative objective statistics for workspace broadcast competition.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceStats {
    pub rounds: u64,
    pub total_offered: u64,
    pub total_admitted: u64,
    pub total_suppressed: u64,
}

impl WorkspaceStats {
    pub fn admission_rate(&self) -> Option<f64> {
        if self.total_offered == 0 {
            None
        } else {
            Some(self.total_admitted as f64 / self.total_offered as f64)
        }
    }

    pub fn compression_ratio(&self) -> Option<f64> {
        if self.total_admitted == 0 {
            None
        } else {
            Some(self.total_offered as f64 / self.total_admitted as f64)
        }
    }
}

/// Stateful Global-Workspace broadcast bottleneck tracking seen `(task, topic_key)` novelty.
#[derive(Clone, Debug)]
pub struct GlobalWorkspaceGate {
    config: GlobalWorkspaceConfig,
    seen_topics: BTreeSet<(TaskId, String)>,
    seen_counts: BTreeMap<(TaskId, String), u64>,
    stats: WorkspaceStats,
}

impl GlobalWorkspaceGate {
    pub fn new(config: GlobalWorkspaceConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            seen_topics: BTreeSet::new(),
            seen_counts: BTreeMap::new(),
            stats: WorkspaceStats::default(),
        })
    }

    pub fn config(&self) -> &GlobalWorkspaceConfig {
        &self.config
    }

    pub fn stats(&self) -> &WorkspaceStats {
        &self.stats
    }

    pub fn reset(&mut self) {
        self.seen_topics.clear();
        self.seen_counts.clear();
        self.stats = WorkspaceStats::default();
    }

    /// Compute deterministic finite salience for a candidate.
    pub fn score_candidate<T>(&self, cand: &BroadcastCandidate<T>) -> Result<f64, String> {
        for (name, v) in [
            ("novelty_score", cand.novelty_score),
            ("urgency_score", cand.urgency_score),
            ("uncertainty_score", cand.uncertainty_score),
        ] {
            if !v.is_finite() {
                return Err(format!("global_workspace: non-finite {name}: {v}"));
            }
        }
        let s = self.config.novelty_weight * cand.novelty_score
            + self.config.urgency_weight * cand.urgency_score
            + self.config.uncertainty_weight * cand.uncertainty_score;
        if !s.is_finite() {
            return Err(format!("global_workspace: non-finite salience {s}"));
        }
        Ok(s)
    }

    /// Run top-`k` salience competition on arbitrary typed broadcast candidates.
    ///
    /// When `config.enabled == false`, returns all candidates in exact input order with zero
    /// suppressions and zero state mutation.
    pub fn compete<T>(
        &mut self,
        candidates: Vec<BroadcastCandidate<T>>,
    ) -> Result<CompetitionOutcome<T>, String> {
        let offered = candidates.len() as u64;
        if !self.config.enabled {
            self.stats.rounds += 1;
            self.stats.total_offered += offered;
            self.stats.total_admitted += offered;
            let n = candidates.len();
            return Ok(CompetitionOutcome {
                admitted: candidates.into_iter().map(|c| c.payload).collect(),
                suppressed: Vec::new(),
                winning_salience: vec![1.0; n],
            });
        }

        let mut scored: Vec<(usize, f64, BroadcastCandidate<T>)> =
            Vec::with_capacity(candidates.len());
        for (idx, c) in candidates.into_iter().enumerate() {
            let s = self.score_candidate(&c)?;
            scored.push((idx, s, c));
        }

        // Deterministic descending salience; ties broken by (is_required desc, seq asc,
        // sender asc, topic_key asc, original_index asc).
        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.is_required.cmp(&a.2.is_required))
                .then_with(|| a.2.seq.cmp(&b.2.seq))
                .then_with(|| a.2.sender.as_str().cmp(b.2.sender.as_str()))
                .then_with(|| a.2.topic_key.cmp(&b.2.topic_key))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut admitted = Vec::new();
        let mut suppressed = Vec::new();
        let mut winning_salience = Vec::new();

        for (_idx, sal, cand) in scored {
            let eligible = sal >= self.config.min_salience && admitted.len() < self.config.top_k;
            if eligible {
                let key = (cand.task.clone(), cand.topic_key.clone());
                self.seen_topics.insert(key.clone());
                *self.seen_counts.entry(key).or_insert(0) += 1;
                admitted.push(cand.payload);
                winning_salience.push(sal);
            } else {
                suppressed.push(cand.payload);
            }
        }

        self.stats.rounds += 1;
        self.stats.total_offered += offered;
        self.stats.total_admitted += admitted.len() as u64;
        self.stats.total_suppressed += suppressed.len() as u64;

        Ok(CompetitionOutcome {
            admitted,
            suppressed,
            winning_salience,
        })
    }

    /// Derive `(topic_key, is_required, urgency, uncertainty)` objectively from a real
    /// `swarm_core::protocol::Envelope`.
    fn envelope_features(&self, env: &Envelope) -> (String, bool, f64, f64) {
        let is_required = env.body.coalesce_key().is_none();
        let topic_key = match &env.body {
            Body::Observation(o) => format!("obs:{}", o.key),
            Body::Progress(p) => format!("prog:{}", p.key),
            Body::Finding(f) => format!("finding:{}", f.fact),
            Body::EvidenceRequest(r) => format!("req:{}", r.fact.key),
            Body::EvidenceResponse(r) => format!("resp:{}", r.fact),
            Body::Delegate(d) => {
                let first = d.facts.first().map_or("task", |f| f.key.as_str());
                format!("del:{first}")
            }
            Body::Result(r) => format!("res:{:?}", r.status),
            Body::Correction(c) => format!("corr:{}", c.fact),
            Body::Cancel(_) => "cancel".to_string(),
            Body::Ack(_) => "ack".to_string(),
        };
        let urgency = match env.body.kind() {
            BodyKind::Correction | BodyKind::Cancel => 1.0,
            BodyKind::EvidenceRequest | BodyKind::Delegate => 0.9,
            BodyKind::Finding | BodyKind::EvidenceResponse | BodyKind::Result => 0.85,
            BodyKind::Observation => 0.4,
            BodyKind::Progress => 0.2,
            BodyKind::Ack => 0.1,
        };
        let uncertainty = match &env.body {
            Body::EvidenceRequest(r) => {
                if r.fact.needs.is_empty() {
                    0.85
                } else {
                    1.0
                }
            }
            Body::Correction(_) => 1.0,
            Body::EvidenceResponse(r) => {
                if !r.unresolved.is_empty() {
                    0.9
                } else if r.refs.is_empty() {
                    0.6
                } else {
                    0.75
                }
            }
            Body::Delegate(d) => {
                if d.facts.is_empty() {
                    0.5
                } else {
                    0.8
                }
            }
            Body::Finding(_) => 0.7,
            Body::Result(r) => {
                if !r.unresolved.is_empty() {
                    0.85
                } else {
                    0.5
                }
            }
            Body::Observation(_) | Body::Progress(_) => 0.25,
            Body::Cancel(_) => 0.6,
            Body::Ack(_) => 0.05,
        };
        (topic_key, is_required, urgency, uncertainty)
    }

    /// Run Global-Workspace top-`k` competition on a batch of real `swarm-core` `Envelope`s.
    ///
    /// When `config.enabled == false`, returns `(envelopes, vec![])` bit-for-bit unchanged.
    pub fn compete_envelopes(
        &mut self,
        envelopes: Vec<Arc<Envelope>>,
    ) -> Result<CompetitionOutcome<Arc<Envelope>>, String> {
        if !self.config.enabled {
            let n = envelopes.len();
            self.stats.rounds += 1;
            self.stats.total_offered += n as u64;
            self.stats.total_admitted += n as u64;
            return Ok(CompetitionOutcome {
                admitted: envelopes,
                suppressed: Vec::new(),
                winning_salience: vec![1.0; n],
            });
        }

        let mut cands = Vec::with_capacity(envelopes.len());
        for env in envelopes {
            let (topic_key, is_required, urgency, uncertainty) = self.envelope_features(&env);
            let key = (env.task.clone(), topic_key.clone());
            let prior_count = self.seen_counts.get(&key).copied().unwrap_or(0);
            let novelty = 1.0 / (1.0 + prior_count as f64);
            cands.push(BroadcastCandidate {
                sender: env.sender.agent.clone(),
                task: env.task.clone(),
                topic_key,
                is_required,
                novelty_score: novelty,
                urgency_score: urgency,
                uncertainty_score: uncertainty,
                seq: env.order.seq,
                payload: env,
            });
        }
        self.compete(cands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        AgentAddr, EvidenceRequest, FactRequest, MessageId, NodeId, Ordering, PROTOCOL_VERSION,
        Progress, StateStamp,
    };

    fn make_env(sender: &str, task: &str, seq: u64, body: Body) -> Arc<Envelope> {
        let ag = AgentId::new(sender);
        Arc::new(Envelope {
            protocol_version: PROTOCOL_VERSION,
            id: MessageId::derive(&ag, 0, seq),
            correlation: None,
            task: TaskId::new(task),
            sender: AgentAddr {
                node: NodeId::local_named("n0"),
                agent: ag,
            },
            recipient: AgentId::new("root"),
            origin_state: StateStamp {
                epoch: 0,
                offset: seq,
            },
            order: Ordering { seq, lamport: seq },
            sent_at_ms: seq * 10,
            expires_at_ms: None,
            deadline_ms: None,
            body,
            latent: None,
        })
    }

    #[test]
    fn default_off_is_exact_identity_passthrough() {
        let cfg = GlobalWorkspaceConfig::default();
        assert!(!cfg.enabled);
        let mut gate = GlobalWorkspaceGate::new(cfg).unwrap();
        let envs = vec![
            make_env(
                "a1",
                "t1",
                1,
                Body::Progress(Progress {
                    key: "p".into(),
                    permille: 100,
                    note: "working".into(),
                }),
            ),
            make_env(
                "a2",
                "t1",
                2,
                Body::Progress(Progress {
                    key: "p2".into(),
                    permille: 200,
                    note: "still working".into(),
                }),
            ),
            make_env(
                "a3",
                "t1",
                3,
                Body::Progress(Progress {
                    key: "p3".into(),
                    permille: 300,
                    note: "more".into(),
                }),
            ),
        ];
        let out = gate.compete_envelopes(envs.clone()).unwrap();
        assert_eq!(out.admitted.len(), 3);
        assert!(out.suppressed.is_empty());
        for (a, b) in out.admitted.iter().zip(envs.iter()) {
            assert_eq!(a.id, b.id);
        }
        assert_eq!(gate.stats().total_suppressed, 0);
    }

    #[test]
    fn top_k_salience_prioritizes_high_urgency_novel_requests_over_progress() {
        let cfg = GlobalWorkspaceConfig {
            enabled: true,
            top_k: 2,
            min_salience: 0.1,
            ..GlobalWorkspaceConfig::default()
        };
        let mut gate = GlobalWorkspaceGate::new(cfg).unwrap();
        let prog1 = make_env(
            "a1",
            "t1",
            1,
            Body::Progress(Progress {
                key: "p1".into(),
                permille: 100,
                note: "heartbeat".into(),
            }),
        );
        let req1 = make_env(
            "a2",
            "t1",
            2,
            Body::EvidenceRequest(EvidenceRequest {
                fact: FactRequest {
                    key: "fuel_type".into(),
                    topic: "fuel".into(),
                    query: "fuel query".into(),
                    needs: vec![],
                },
                max_refs: 2,
                payload: vec![],
            }),
        );
        let req2 = make_env(
            "a3",
            "t1",
            3,
            Body::EvidenceRequest(EvidenceRequest {
                fact: FactRequest {
                    key: "sponsor".into(),
                    topic: "mission".into(),
                    query: "sponsor query".into(),
                    needs: vec![],
                },
                max_refs: 2,
                payload: vec![],
            }),
        );
        let prog2 = make_env(
            "a4",
            "t1",
            4,
            Body::Progress(Progress {
                key: "p2".into(),
                permille: 200,
                note: "heartbeat2".into(),
            }),
        );

        let out = gate
            .compete_envelopes(vec![
                prog1.clone(),
                req1.clone(),
                req2.clone(),
                prog2.clone(),
            ])
            .unwrap();
        assert_eq!(out.admitted.len(), 2);
        assert_eq!(out.suppressed.len(), 2);
        assert_eq!(out.admitted[0].id, req1.id);
        assert_eq!(out.admitted[1].id, req2.id);
        assert_eq!(gate.stats().compression_ratio(), Some(2.0));

        // Round 2: repeated `fuel_type` request has decayed novelty vs brand-new `launch_site`
        let req_new = make_env(
            "a5",
            "t1",
            5,
            Body::EvidenceRequest(EvidenceRequest {
                fact: FactRequest {
                    key: "launch_site".into(),
                    topic: "site".into(),
                    query: "site query".into(),
                    needs: vec![],
                },
                max_refs: 2,
                payload: vec![],
            }),
        );
        let out2 = gate
            .compete_envelopes(vec![req1.clone(), req_new.clone()])
            .unwrap();
        assert_eq!(out2.admitted[0].id, req_new.id);
        assert!(out2.winning_salience[0] > out2.winning_salience[1]);
    }

    #[test]
    fn rejects_invalid_config_and_non_finite_scores() {
        let bad_k = GlobalWorkspaceConfig {
            enabled: true,
            top_k: 0,
            ..GlobalWorkspaceConfig::default()
        };
        assert!(GlobalWorkspaceGate::new(bad_k).is_err());

        let bad_nan = GlobalWorkspaceConfig {
            enabled: true,
            top_k: 1,
            novelty_weight: f64::NAN,
            ..GlobalWorkspaceConfig::default()
        };
        assert!(GlobalWorkspaceGate::new(bad_nan).is_err());

        let mut gate = GlobalWorkspaceGate::new(GlobalWorkspaceConfig {
            enabled: true,
            top_k: 1,
            ..GlobalWorkspaceConfig::default()
        })
        .unwrap();
        let res = gate.compete(vec![BroadcastCandidate {
            sender: AgentId::new("a1"),
            task: TaskId::new("t1"),
            topic_key: "k".into(),
            is_required: true,
            novelty_score: f64::INFINITY,
            urgency_score: 1.0,
            uncertainty_score: 0.5,
            seq: 1,
            payload: 42u32,
        }]);
        assert!(res.is_err());
    }
}
