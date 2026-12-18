//! Versioned JSON scenario format (see docs/SCENARIO_FORMAT.md) and the seedable built-in
//! cooperative workload generator.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Context;
use serde::{Deserialize, Serialize};

use crate::protocol::{Actor, AgentId, FactRequest, Need, TaskId, ValueRule};
use crate::task::{FactSpec, TaskSpec};

pub const SCENARIO_FORMAT: &str = "rwkv-clm-swarm-scenario";
pub const SCENARIO_VERSION: u32 = 1;

fn default_media_type() -> String {
    "text/plain".into()
}
fn default_one() -> u8 {
    1
}
fn default_true() -> bool {
    true
}
fn default_timeout() -> u64 {
    20_000
}
fn is_worker(a: &Actor) -> bool {
    *a == Actor::Worker
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub format: String,
    pub version: u32,
    pub name: String,
    pub seed: u64,
    pub agents: Vec<ScenarioAgent>,
    pub shards: Vec<ScenarioShard>,
    pub tasks: Vec<ScenarioTask>,
    #[serde(default)]
    pub events: Vec<ScenarioEvent>,
    #[serde(default = "default_timeout")]
    pub timeout_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioAgent {
    pub id: String,
    /// Free text (never interpreted by the runtime).
    pub role: String,
    /// `worker` (default) or `coordinator` (docs/SCENARIO_FORMAT.md, "Roles and
    /// hierarchy"). Omitted when `worker`, so older scenarios serialize unchanged.
    #[serde(default, skip_serializing_if = "is_worker")]
    pub actor: Actor,
    /// Coordinator this agent reports to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supervisor: Option<String>,
    /// Topics this agent accepts delegated work for.
    #[serde(default)]
    pub responsibilities: Vec<String>,
    /// Document shard owned by this agent (its topics become the agent's holdings).
    #[serde(default)]
    pub shard: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioShard {
    pub id: String,
    pub owner: String,
    pub topics: Vec<String>,
    /// Simulated latency of `search_shard` on this shard.
    #[serde(default)]
    pub latency_ms: u64,
    pub documents: Vec<ScenarioDocument>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioDocument {
    pub id: String,
    #[serde(default = "default_media_type")]
    pub media_type: String,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioFact {
    pub key: String,
    pub topic: String,
    /// Conjunctive search terms (case-insensitive) that match the evidence sentence; may
    /// contain `{fact}` placeholders, exactly one per entry of `needs`.
    pub query: String,
    /// How many sources may be asked in parallel (hedging).
    #[serde(default = "default_one")]
    pub max_sources: u8,
    /// Facts of the same task whose values fill this query's placeholders. Whoever
    /// searches must hold their exact evidence (own shard or attached payload items).
    #[serde(default)]
    pub needs: Vec<String>,
    /// How this fact's value is extracted from its exact evidence text; required when
    /// another fact needs this one.
    #[serde(default)]
    pub value: Option<ValueRule>,
}

/// Placeholder names (`{name}`) in a query.
fn placeholders(query: &str) -> BTreeSet<&str> {
    let mut out = BTreeSet::new();
    let mut rest = query;
    while let Some(i) = rest.find('{') {
        let tail = &rest[i + 1..];
        let Some(j) = tail.find('}') else { break };
        out.insert(&tail[..j]);
        rest = &tail[j + 1..];
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioTask {
    pub id: String,
    pub assignee: String,
    pub question: String,
    pub facts: Vec<ScenarioFact>,
    /// `{fact_key}` placeholders are replaced with exact evidence sentences.
    pub answer_template: String,
    /// fact key -> substring the final answer must contain (after all corrections).
    #[serde(default)]
    pub expected: BTreeMap<String, String>,
    /// False for tasks the assignee can answer alone (communication adds no value).
    #[serde(default = "default_true")]
    pub communication_useful: bool,
    #[serde(default = "default_true")]
    pub assign_at_start: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioEvent {
    pub trigger: Trigger,
    pub action: Action,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Trigger {
    Start,
    FactKnown { agent: String, fact: String },
    EvidenceFetched { agent: String, fact: String },
    ToolStarted { agent: String, tool: String },
    TaskCompleted { agent: String, task: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    /// Replace a document's text (its owner then corrects evidence it shared).
    UpdateDocument {
        shard: String,
        doc: String,
        text: String,
    },
    /// External cancellation of a task at its assignee.
    CancelTask { agent: String, task: String },
    /// Assign a task that has `assign_at_start: false`.
    AssignTask { task: String },
    /// "Changed question" mid-episode: the assignee adopts the new question; facts that are
    /// no longer needed are dropped (their outstanding requests/searches cancelled), new
    /// facts are pursued, facts kept retain their evidence. Omitted fields stay unchanged.
    /// Correctness is judged against the updated `expected`.
    UpdateTask {
        task: String,
        question: String,
        #[serde(default)]
        facts: Option<Vec<ScenarioFact>>,
        #[serde(default)]
        answer_template: Option<String>,
        #[serde(default)]
        expected: Option<BTreeMap<String, String>>,
    },
}

impl ScenarioTask {
    /// The task after an `update_task` action.
    pub fn updated(
        &self,
        question: &str,
        facts: Option<&Vec<ScenarioFact>>,
        answer_template: Option<&String>,
        expected: Option<&BTreeMap<String, String>>,
    ) -> ScenarioTask {
        let mut t = self.clone();
        t.question = question.to_owned();
        if let Some(f) = facts {
            t.facts = f.clone();
        }
        if let Some(a) = answer_template {
            t.answer_template = a.clone();
        }
        if let Some(e) = expected {
            t.expected = e.clone();
        }
        t
    }

    fn check(&self, check_id: &dyn Fn(&str, &str) -> anyhow::Result<()>) -> anyhow::Result<()> {
        use anyhow::{bail, ensure};
        ensure!(!self.facts.is_empty(), "task {} has no facts", self.id);
        let mut keys = BTreeSet::new();
        for f in &self.facts {
            check_id("fact", &f.key)?;
            ensure!(
                keys.insert(f.key.as_str()),
                "duplicate fact {} in {}",
                f.key,
                self.id
            );
            ensure!(
                f.max_sources >= 1,
                "fact {} max_sources must be >= 1",
                f.key
            );
            ensure!(
                self.answer_template.contains(&format!("{{{}}}", f.key)),
                "task {} template lacks {{{}}}",
                self.id,
                f.key
            );
        }
        for k in self.expected.keys() {
            ensure!(
                keys.contains(k.as_str()),
                "task {} expects unknown fact {k}",
                self.id
            );
        }
        let by_key: BTreeMap<&str, &ScenarioFact> =
            self.facts.iter().map(|f| (f.key.as_str(), f)).collect();
        for f in &self.facts {
            if let Some(v) = &f.value {
                ensure!(
                    !v.after.is_empty() && !v.before.is_empty(),
                    "fact {} value rule needs non-empty `after` and `before`",
                    f.key
                );
            }
            let needs: BTreeSet<&str> = f.needs.iter().map(String::as_str).collect();
            ensure!(
                needs.len() == f.needs.len(),
                "fact {} lists a need twice",
                f.key
            );
            ensure!(
                placeholders(&f.query) == needs,
                "fact {} query placeholders must be exactly its needs",
                f.key
            );
            for n in &f.needs {
                let Some(dep) = by_key.get(n.as_str()) else {
                    bail!("fact {} needs unknown fact {n} in {}", f.key, self.id)
                };
                ensure!(
                    dep.value.is_some(),
                    "fact {n} is needed by {} but has no value rule",
                    f.key
                );
            }
        }
        // Needs must form a DAG (a fact cannot transitively need itself).
        fn visit<'a>(
            k: &'a str,
            by_key: &BTreeMap<&'a str, &'a ScenarioFact>,
            path: &mut Vec<&'a str>,
        ) -> anyhow::Result<()> {
            anyhow::ensure!(!path.contains(&k), "cyclic fact needs through {k}");
            path.push(k);
            for n in &by_key[k].needs {
                visit(n, by_key, path)?;
            }
            path.pop();
            Ok(())
        }
        for f in &self.facts {
            visit(&f.key, &by_key, &mut Vec::new())?;
        }
        Ok(())
    }

    pub fn spec(&self) -> TaskSpec {
        let rule = |key: &str| {
            self.facts
                .iter()
                .find(|f| f.key == key)
                .and_then(|f| f.value.clone())
        };
        TaskSpec {
            id: TaskId::new(&self.id),
            question: self.question.clone(),
            facts: self
                .facts
                .iter()
                .map(|f| FactSpec {
                    request: FactRequest {
                        key: f.key.clone(),
                        topic: f.topic.clone(),
                        query: f.query.clone(),
                        needs: f
                            .needs
                            .iter()
                            .filter_map(|n| {
                                rule(n).map(|value| Need {
                                    fact: n.clone(),
                                    value,
                                })
                            })
                            .collect(),
                    },
                    max_sources: f.max_sources,
                })
                .collect(),
            answer_template: self.answer_template.clone(),
        }
    }

    pub fn assignee(&self) -> AgentId {
        AgentId::new(&self.assignee)
    }

    /// True if `answer` contains every expected substring.
    pub fn is_correct(&self, answer: &str) -> bool {
        self.expected.values().all(|v| answer.contains(v.as_str()))
    }
}

const MAX_ID: usize = 48;

impl Scenario {
    pub fn from_json(text: &str) -> anyhow::Result<Self> {
        let s: Scenario = serde_json::from_str(text)?;
        s.validate()?;
        Ok(s)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("scenario serializes")
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        use anyhow::{bail, ensure};
        ensure!(
            self.format == SCENARIO_FORMAT,
            "format must be {SCENARIO_FORMAT:?}"
        );
        ensure!(
            self.version == SCENARIO_VERSION,
            "unsupported scenario version {} (expected {SCENARIO_VERSION})",
            self.version
        );
        let check_id = |kind: &str, id: &str| -> anyhow::Result<()> {
            let valid_chars = id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
            ensure!(
                !id.is_empty()
                    && id.len() <= MAX_ID
                    && id != "."
                    && id != ".."
                    && !id.starts_with('.')
                    && valid_chars,
                "{kind} id {id:?} must be 1..={MAX_ID} ASCII [A-Za-z0-9._-] bytes without '/', '.', or '..'"
            );
            Ok(())
        };
        let mut agents = BTreeSet::new();
        for a in &self.agents {
            check_id("agent", &a.id)?;
            ensure!(agents.insert(a.id.as_str()), "duplicate agent {}", a.id);
        }
        ensure!(!agents.is_empty(), "scenario has no agents");
        let by_id: BTreeMap<&str, &ScenarioAgent> =
            self.agents.iter().map(|a| (a.id.as_str(), a)).collect();
        for a in &self.agents {
            let mut seen = BTreeSet::from([a.id.as_str()]);
            let mut cur = a;
            while let Some(sup) = &cur.supervisor {
                let Some(s) = by_id.get(sup.as_str()) else {
                    bail!("agent {} supervisor {sup} unknown", cur.id)
                };
                ensure!(
                    s.actor == Actor::Coordinator,
                    "agent {} reports to {sup}, which is not a coordinator",
                    cur.id
                );
                ensure!(seen.insert(sup.as_str()), "supervisor cycle through {sup}");
                cur = s;
            }
        }
        let mut shards = BTreeMap::new();
        for s in &self.shards {
            check_id("shard", &s.id)?;
            ensure!(
                agents.contains(s.owner.as_str()),
                "shard {} owner {} unknown",
                s.id,
                s.owner
            );
            let mut docs = BTreeSet::new();
            for d in &s.documents {
                check_id("document", &d.id)?;
                ensure!(
                    docs.insert(d.id.as_str()),
                    "duplicate document {} in {}",
                    d.id,
                    s.id
                );
            }
            ensure!(
                shards.insert(s.id.as_str(), s).is_none(),
                "duplicate shard {}",
                s.id
            );
        }
        for a in &self.agents {
            if let Some(sh) = &a.shard {
                let Some(s) = shards.get(sh.as_str()) else {
                    bail!("agent {} shard {sh} unknown", a.id)
                };
                ensure!(
                    s.owner == a.id,
                    "agent {} claims shard {sh} owned by {}",
                    a.id,
                    s.owner
                );
            }
        }
        let mut tasks = BTreeSet::new();
        for t in &self.tasks {
            check_id("task", &t.id)?;
            ensure!(tasks.insert(t.id.as_str()), "duplicate task {}", t.id);
            ensure!(
                agents.contains(t.assignee.as_str()),
                "task {} assignee unknown",
                t.id
            );
            t.check(&check_id)?;
        }
        for e in &self.events {
            match &e.trigger {
                Trigger::Start => {}
                Trigger::FactKnown { agent, .. }
                | Trigger::EvidenceFetched { agent, .. }
                | Trigger::ToolStarted { agent, .. }
                | Trigger::TaskCompleted { agent, .. } => {
                    ensure!(
                        agents.contains(agent.as_str()),
                        "trigger agent {agent} unknown"
                    )
                }
            }
            match &e.action {
                Action::UpdateDocument { shard, doc, .. } => {
                    let Some(s) = shards.get(shard.as_str()) else {
                        bail!("event shard {shard} unknown")
                    };
                    ensure!(
                        s.documents.iter().any(|d| &d.id == doc),
                        "event doc {doc} unknown in {shard}"
                    );
                }
                Action::CancelTask { agent, task } => {
                    ensure!(
                        agents.contains(agent.as_str()),
                        "event agent {agent} unknown"
                    );
                    ensure!(tasks.contains(task.as_str()), "event task {task} unknown");
                }
                Action::AssignTask { task } => {
                    ensure!(tasks.contains(task.as_str()), "event task {task} unknown")
                }
                Action::UpdateTask {
                    task,
                    question,
                    facts,
                    answer_template,
                    expected,
                } => {
                    let Some(t) = self.tasks.iter().find(|t| &t.id == task) else {
                        bail!("event task {task} unknown")
                    };
                    ensure!(
                        !question.is_empty(),
                        "update of {task} has an empty question"
                    );
                    t.updated(
                        question,
                        facts.as_ref(),
                        answer_template.as_ref(),
                        expected.as_ref(),
                    )
                    .check(&check_id)
                    .with_context(|| format!("update_task {task}"))?;
                }
            }
        }
        Ok(())
    }
}

/// splitmix64: tiny deterministic generator for seeded workloads.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[(self.next() % items.len() as u64) as usize]
    }
}

/// Built-in cooperative workload for `n` agents (2..=4).
///
/// - `t1` (coordinator a0): needs the mission codename (own shard), the orbit altitude
///   (held by a1, which is responsible for orbit -> delegation) and the fuel type (held by
///   the propulsion holder; a decoy holder with a slow shard is asked in parallel, so one
///   request becomes redundant and is cancelled). When a0 has fetched the orbit evidence,
///   a1's orbit document is revised -> a1 sends a Correction.
/// - `t2` (a1): answerable from a1's own shard; communication adds no value.
pub fn cooperative(n: usize, seed: u64) -> Scenario {
    cooperative_with(n, seed, false)
}

/// Value rule of the mission codename fact in dependent episodes.
pub fn codename_rule() -> ValueRule {
    ValueRule {
        after: "Mission ".into(),
        before: " is".into(),
    }
}

/// [`cooperative`], optionally as a **dependency chain**: `t1` names the spacecraft
/// instead of the mission, so the coordinator must first find the mission codename (own
/// shard); the orbit and fuel queries are `... {mission_codename} ...` and need it. Their
/// holders do not have the brief, so a request resolves only if it carries the codename
/// evidence as a payload item.
pub fn cooperative_with(n: usize, seed: u64, dependent: bool) -> Scenario {
    assert!(
        (2..=4).contains(&n),
        "cooperative scenario supports 2..=4 agents"
    );
    let mut rng = Rng(seed);
    let mission = rng.pick(&["Kestrel", "Heron", "Osprey", "Plover", "Merlin"]);
    let other = if mission == "Heron" {
        "Kestrel"
    } else {
        "Heron"
    };
    let codename = rng.pick(&["relay satellite", "weather probe", "survey drone"]);
    let altitude = 380 + rng.next() % 120;
    let corrected = altitude + 10 + rng.next() % 30;
    let fuel = rng.pick(&["xenon", "krypton", "hydrazine"]);
    let day = 1 + rng.next() % 27;
    let month = rng.pick(&["March", "April", "May", "June"]);

    let fuel_holder = if n >= 3 { "a2" } else { "a1" };
    let decoy = if n == 4 { "a3" } else { "a0" };

    let mut agents = vec![
        ScenarioAgent {
            id: "a0".into(),
            role: "coordinator".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec!["planning".into()],
            shard: Some("s0".into()),
        },
        ScenarioAgent {
            id: "a1".into(),
            role: "orbital analyst".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec!["orbit".into()],
            shard: Some("s1".into()),
        },
    ];
    let mut s0_topics = vec!["mission".to_string()];
    let mut s0_docs = vec![ScenarioDocument {
        id: "brief".into(),
        media_type: default_media_type(),
        text: format!(
            "Mission {mission} is the codename for the {codename}.\nThe ground segment is staffed around the clock."
        ),
    }];
    let mut s0_latency = 5;
    if decoy == "a0" {
        s0_topics.push("fuel".into());
        s0_docs.push(ScenarioDocument {
            id: "fuel-archive".into(),
            media_type: default_media_type(),
            text: format!(
                "Fuel audits for {other} are complete.\nPropellant logistics are reviewed yearly."
            ),
        });
        s0_latency = 300;
    }
    let mut s1_topics = vec!["orbit".to_string(), "schedule".to_string()];
    let mut s1_docs = vec![
        ScenarioDocument {
            id: "orbit".into(),
            media_type: default_media_type(),
            text: format!(
                "Tracking summary.\nThe orbit altitude of {mission} is {altitude} km.\nInclination is nominal."
            ),
        },
        ScenarioDocument {
            id: "schedule".into(),
            media_type: default_media_type(),
            text: format!("The launch window for {mission} opens on {day} {month}."),
        },
    ];
    let fuel_doc = ScenarioDocument {
        id: "propulsion".into(),
        media_type: default_media_type(),
        text: format!("Propulsion notes.\n{mission} uses {fuel} fuel for its ion thrusters."),
    };
    let mut shards = Vec::new();
    if fuel_holder == "a1" {
        s1_topics.push("fuel".into());
        s1_docs.push(fuel_doc.clone());
    }
    shards.push(ScenarioShard {
        id: "s0".into(),
        owner: "a0".into(),
        topics: s0_topics,
        latency_ms: s0_latency,
        documents: s0_docs,
    });
    shards.push(ScenarioShard {
        id: "s1".into(),
        owner: "a1".into(),
        topics: s1_topics,
        latency_ms: 20,
        documents: s1_docs,
    });
    if n >= 3 {
        agents.push(ScenarioAgent {
            id: "a2".into(),
            role: "propulsion engineer".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: Some("s2".into()),
        });
        shards.push(ScenarioShard {
            id: "s2".into(),
            owner: "a2".into(),
            topics: vec!["fuel".into()],
            latency_ms: 20,
            documents: vec![fuel_doc],
        });
    }
    if n == 4 {
        agents.push(ScenarioAgent {
            id: "a3".into(),
            role: "propulsion archivist".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: Some("s3".into()),
        });
        shards.push(ScenarioShard {
            id: "s3".into(),
            owner: "a3".into(),
            topics: vec!["fuel".into()],
            latency_ms: 400,
            documents: vec![ScenarioDocument {
                id: "archive".into(),
                media_type: default_media_type(),
                text: format!("Fuel audits for {other} are complete.\nPropellant logistics are reviewed yearly."),
            }],
        });
    }
    let fact = |key: &str, topic: &str, query: String, max_sources: u8| ScenarioFact {
        key: key.into(),
        topic: topic.into(),
        query,
        max_sources,
        needs: vec![],
        value: None,
    };
    let needs_codename = |mut f: ScenarioFact| {
        f.needs = vec!["mission_codename".into()];
        f
    };
    let t1 = if dependent {
        ScenarioTask {
            id: "t1".into(),
            assignee: "a0".into(),
            question: format!(
                "Prepare the launch brief for the {codename}: mission codename, orbit altitude and fuel."
            ),
            facts: vec![
                ScenarioFact {
                    value: Some(codename_rule()),
                    ..fact(
                        "mission_codename",
                        "mission",
                        format!("codename {codename}"),
                        1,
                    )
                },
                needs_codename(fact(
                    "orbit_altitude",
                    "orbit",
                    "orbit altitude {mission_codename}".into(),
                    1,
                )),
                needs_codename(fact(
                    "fuel_type",
                    "fuel",
                    "{mission_codename} fuel".into(),
                    2,
                )),
            ],
            answer_template: "Brief: {mission_codename} | {orbit_altitude} | {fuel_type}".into(),
            expected: BTreeMap::from([
                ("mission_codename".into(), mission.to_string()),
                ("orbit_altitude".into(), format!("{corrected} km")),
                ("fuel_type".into(), fuel.to_string()),
            ]),
            communication_useful: true,
            assign_at_start: true,
        }
    } else {
        ScenarioTask {
            id: "t1".into(),
            assignee: "a0".into(),
            question: format!(
                "Prepare the launch brief for mission {mission}: codename, orbit altitude and fuel."
            ),
            facts: vec![
                fact(
                    "mission_codename",
                    "mission",
                    format!("{mission} codename"),
                    1,
                ),
                fact(
                    "orbit_altitude",
                    "orbit",
                    format!("orbit altitude {mission}"),
                    1,
                ),
                fact("fuel_type", "fuel", format!("{mission} fuel"), 2),
            ],
            answer_template: "Brief: {mission_codename} | {orbit_altitude} | {fuel_type}".into(),
            expected: BTreeMap::from([
                ("mission_codename".into(), codename.to_string()),
                ("orbit_altitude".into(), format!("{corrected} km")),
                ("fuel_type".into(), fuel.to_string()),
            ]),
            communication_useful: true,
            assign_at_start: true,
        }
    };
    let tasks = vec![
        t1,
        ScenarioTask {
            id: "t2".into(),
            assignee: "a1".into(),
            question: format!("When does the launch window for {mission} open?"),
            facts: vec![fact(
                "launch_window",
                "schedule",
                format!("launch window {mission}"),
                1,
            )],
            answer_template: "{launch_window}".into(),
            expected: BTreeMap::from([("launch_window".into(), format!("{day} {month}"))]),
            communication_useful: false,
            assign_at_start: true,
        },
    ];
    let events = vec![ScenarioEvent {
        trigger: Trigger::EvidenceFetched {
            agent: "a0".into(),
            fact: "orbit_altitude".into(),
        },
        action: Action::UpdateDocument {
            shard: "s1".into(),
            doc: "orbit".into(),
            text: format!(
                "Tracking summary (revised).\nThe orbit altitude of {mission} is now {corrected} km after the trim burn.\nInclination is nominal."
            ),
        },
    }];
    Scenario {
        format: SCENARIO_FORMAT.into(),
        version: SCENARIO_VERSION,
        name: if dependent {
            format!("cooperative-{n}-dependent")
        } else {
            format!("cooperative-{n}")
        },
        seed,
        agents,
        shards,
        tasks,
        events,
        timeout_ms: default_timeout(),
    }
}

/// The "changed question" action for a cooperative-style `t1`: once the coordinator knows
/// the codename, the fuel fact is dropped and the launch window is asked for instead.
pub fn changed_question_event(s: &Scenario) -> Option<ScenarioEvent> {
    let t1 = s.tasks.iter().find(|t| t.id == "t1")?;
    let t2 = s.tasks.iter().find(|t| t.id == "t2")?;
    // In dependency-chain episodes the new fact needs the codename as well.
    let dependent = t1
        .facts
        .iter()
        .any(|f| f.key == "mission_codename" && f.value.is_some());
    let keep: Vec<ScenarioFact> = t1
        .facts
        .iter()
        .filter(|f| f.key != "fuel_type")
        .cloned()
        .chain(t2.facts.iter().map(|f| {
            let mut f = f.clone();
            if dependent {
                f.query = "launch window {mission_codename}".into();
                f.needs = vec!["mission_codename".into()];
            }
            f
        }))
        .collect();
    let mut expected = t1.expected.clone();
    expected.remove("fuel_type");
    expected.extend(t2.expected.clone());
    Some(ScenarioEvent {
        trigger: Trigger::FactKnown {
            agent: t1.assignee.clone(),
            fact: "mission_codename".into(),
        },
        action: Action::UpdateTask {
            task: "t1".into(),
            question: "Changed: give the codename, orbit altitude and launch window instead."
                .into(),
            answer_template: Some(
                "Brief: {mission_codename} | {orbit_altitude} | {launch_window}".into(),
            ),
            facts: Some(keep),
            expected: Some(expected),
        },
    })
}

/// Randomized cooperative episode for evaluation: team size 2..=4, random placement of the
/// orbit / fuel / schedule documents over the non-coordinator agents, random decoy holder,
/// random search latencies, (1 in 3) a changed question mid-episode, and (1 in 2) a
/// dependency chain (see [`cooperative_with`]: payload items are necessary).
pub fn random_episode(seed: u64) -> Scenario {
    let mut rng = Rng(seed ^ 0x5EED_E915_0DE5);
    let n = 2 + (rng.next() % 3) as usize;
    let dependent = rng.next().is_multiple_of(2);
    let mut s = cooperative_with(n, seed, dependent);
    let others: Vec<usize> = (1..n).collect();
    let pick = |rng: &mut Rng, v: &[usize]| v[(rng.next() % v.len() as u64) as usize];
    let orbit_owner = pick(&mut rng, &others);
    let fuel_owner = pick(&mut rng, &others);
    let schedule_owner = pick(&mut rng, &others);
    let decoy_choices: Vec<usize> = (0..n).filter(|i| *i != fuel_owner).collect();
    let decoy = pick(&mut rng, &decoy_choices);

    // Collect the named documents from the fixed layout, then re-place them.
    let take = |s: &mut Scenario, doc: &str| -> ScenarioDocument {
        s.shards
            .iter_mut()
            .find_map(|sh| {
                let i = sh.documents.iter().position(|d| d.id == doc)?;
                Some(sh.documents.remove(i))
            })
            .expect("generator document")
    };
    let orbit = take(&mut s, "orbit");
    let schedule = take(&mut s, "schedule");
    let fuel = take(&mut s, "propulsion");
    // Rebuild agents and shards: a0 keeps the mission brief.
    let brief = take(&mut s, "brief");
    // The decoy talks about a different mission than the brief's.
    let decoy_text = format!(
        "Fuel audits for {} are complete.\nPropellant logistics are reviewed yearly.",
        if codename_rule().extract(&brief.text) == Some("Heron") {
            "Kestrel"
        } else {
            "Heron"
        }
    );
    s.shards.clear();
    s.agents.clear();
    for i in 0..n {
        let (id, shard) = (format!("a{i}"), format!("s{i}"));
        let mut docs = Vec::new();
        let mut topics = Vec::new();
        let mut latency = 10 + rng.next() % 50;
        if i == 0 {
            docs.push(brief.clone());
            topics.push("mission".to_string());
            latency = 5 + rng.next() % 25;
        }
        if i == orbit_owner {
            docs.push(orbit.clone());
            topics.push("orbit".into());
        }
        if i == schedule_owner {
            docs.push(schedule.clone());
            topics.push("schedule".into());
        }
        if i == fuel_owner {
            docs.push(fuel.clone());
            topics.push("fuel".into());
        }
        if i == decoy {
            docs.push(ScenarioDocument {
                id: "fuel-archive".into(),
                media_type: default_media_type(),
                text: decoy_text.clone(),
            });
            if !topics.iter().any(|t| t == "fuel") {
                topics.push("fuel".into());
            }
            latency = 200 + rng.next() % 400;
        }
        if docs.is_empty() {
            docs.push(ScenarioDocument {
                id: "notes".into(),
                media_type: default_media_type(),
                text: "Nothing relevant here.".into(),
            });
        }
        s.agents.push(ScenarioAgent {
            id: id.clone(),
            role: if i == 0 {
                "coordinator".into()
            } else {
                format!("specialist {i}")
            },
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: if i == 0 {
                vec!["planning".into()]
            } else if i == orbit_owner {
                vec!["orbit".into()]
            } else {
                vec![]
            },
            shard: Some(shard.clone()),
        });
        s.shards.push(ScenarioShard {
            id: shard,
            owner: id,
            topics,
            latency_ms: latency,
            documents: docs,
        });
    }
    s.tasks[1].assignee = format!("a{schedule_owner}");
    for e in &mut s.events {
        if let Action::UpdateDocument { shard, .. } = &mut e.action {
            *shard = format!("s{orbit_owner}");
        }
    }
    if rng.next().is_multiple_of(3) {
        let ev = changed_question_event(&s).expect("cooperative tasks");
        s.events.push(ev);
    }
    s.name = if dependent {
        format!("random-{seed}-n{n}-dependent")
    } else {
        format!("random-{seed}-n{n}")
    };
    s.seed = seed;
    s
}

/// True if some task (or task update) has a fact whose query needs another fact.
pub fn has_dependencies(s: &Scenario) -> bool {
    let dep = |facts: &[ScenarioFact]| facts.iter().any(|f| !f.needs.is_empty());
    s.tasks.iter().any(|t| dep(&t.facts))
        || s.events
            .iter()
            .any(|e| matches!(&e.action, Action::UpdateTask { facts: Some(f), .. } if dep(f)))
}

/// Shape of a hierarchical workload (see [`hierarchical`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HierParams {
    /// Worker actors (2..=64).
    pub workers: usize,
    /// Coordinator layers (1..=3): 1 = one coordinator over every worker.
    pub depth: usize,
    /// Sub-coordinators per coordinator (>= 1; leaves = fanout^(depth-1)).
    pub fanout: usize,
    /// Workers per holding group (clones with identical shards, >= 1).
    pub replicas: usize,
    /// Queries need the mission codename only the root holds (payload through the tree).
    pub dependent: bool,
}

impl Default for HierParams {
    fn default() -> Self {
        Self {
            workers: 8,
            depth: 2,
            fanout: 2,
            replicas: 2,
            dependent: false,
        }
    }
}

impl HierParams {
    /// Coordinators of the tree (1 + fanout + ... + fanout^(depth-1)).
    pub fn coordinators(&self) -> usize {
        (0..self.depth).map(|l| self.fanout.pow(l as u32)).sum()
    }

    fn groups(&self) -> usize {
        (self.workers / self.replicas.max(1)).max(1)
    }

    pub fn check(&self) -> anyhow::Result<()> {
        anyhow::ensure!((2..=64).contains(&self.workers), "workers must be 2..=64");
        anyhow::ensure!((1..=3).contains(&self.depth), "depth must be 1..=3");
        anyhow::ensure!(self.fanout >= 1, "fanout must be >= 1");
        anyhow::ensure!(
            self.replicas >= 1 && self.replicas <= self.workers,
            "replicas must be 1..=workers"
        );
        let leaves = self.fanout.pow(self.depth as u32 - 1);
        anyhow::ensure!(
            leaves <= self.groups(),
            "{leaves} leaf coordinators but only {} holding groups (workers / replicas)",
            self.groups()
        );
        Ok(())
    }
}

const HIER_TOPICS: &[&str] = &[
    "orbit",
    "fuel",
    "power",
    "thermal",
    "comms",
    "attitude",
    "payload",
    "ground",
    "radiation",
    "docking",
    "navigation",
    "propulsion",
    "structure",
    "software",
    "crew",
    "weather",
];
const HIER_NAMES: &[&str] = &[
    "Ana Ruiz",
    "Ben Okafor",
    "Chen Wei",
    "Dara Singh",
    "Eli Novak",
    "Fay Moreau",
    "Gus Tanaka",
    "Hana Berg",
];
/// Group facts per root task (plus the codename and at most 3 lead/sign-off pairs <= 16
/// facts, the per-request fact limit).
const HIER_GROUPS_PER_TASK: usize = 8;

/// Hierarchical workload: a root coordinator `c0` (holding the mission brief) over a
/// coordinator tree of `depth` layers with `fanout` children each; leaf coordinators
/// manage workers `w0..`. Workers form holding groups of `replicas` clones with identical
/// shards (one topic per group, one clone of about half the groups slow). Root tasks
/// (assigned to `c0`, at most 8 groups each) need the mission codename (own shard), one
/// reading per group, and lead -> sign-off chains: the sign-off query of group B needs
/// the lead named in group A's document (`needs` + value rule), so whoever asks for it
/// must first have A's evidence and attach it — across teams that is the root's job.
/// With `dependent`, every other query also needs the codename only `c0` holds.
pub fn hierarchical(p: &HierParams, seed: u64) -> anyhow::Result<Scenario> {
    p.check()?;
    let mut rng = Rng(seed ^ 0x41E2_C0DE);
    let mission = rng.pick(&["Kestrel", "Heron", "Osprey", "Plover", "Merlin"]);
    let codename = rng.pick(&["relay satellite", "weather probe", "survey drone"]);
    let groups = p.groups();
    let topic = |g: usize| {
        let base = HIER_TOPICS[g % HIER_TOPICS.len()];
        if g < HIER_TOPICS.len() {
            base.to_string()
        } else {
            format!("{base}{}", g / HIER_TOPICS.len() + 1)
        }
    };
    // Coordinator tree, breadth first: level l has fanout^l coordinators.
    let mut agents = Vec::new();
    let mut levels: Vec<Vec<String>> = vec![vec!["c0".into()]];
    let mut parent: BTreeMap<String, String> = BTreeMap::new();
    let mut next = 1;
    for l in 1..p.depth {
        let mut level = Vec::new();
        for up in &levels[l - 1] {
            for _ in 0..p.fanout {
                let id = format!("c{next}");
                next += 1;
                parent.insert(id.clone(), up.clone());
                level.push(id);
            }
        }
        levels.push(level);
    }
    let leaves = levels.last().expect("root level").clone();
    let leaf_of = |g: usize| leaves[g % leaves.len()].clone();
    // Topics each coordinator's subtree covers.
    let mut covers: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for g in 0..groups {
        let mut c = Some(leaf_of(g));
        while let Some(id) = c {
            covers.entry(id.clone()).or_default().push(topic(g));
            c = parent.get(&id).cloned();
        }
    }
    // Group contents.
    let values: Vec<u64> = (0..groups).map(|_| 1000 + rng.next() % 9000).collect();
    let leads: Vec<&str> = (0..groups).map(|_| rng.pick(HIER_NAMES)).collect();
    let chunks: Vec<Vec<usize>> = (0..groups)
        .collect::<Vec<_>>()
        .chunks(HIER_GROUPS_PER_TASK)
        .map(|c| c.to_vec())
        .collect();
    // Lead -> sign-off pairs within each task: (A, B, time).
    let mut pairs: Vec<(usize, usize, u64)> = Vec::new();
    for chunk in &chunks {
        let mut order = chunk.clone();
        for i in (1..order.len()).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        for pair in order.chunks(2).take(3) {
            if let [a, b] = pair {
                pairs.push((*a, *b, 600 + rng.next() % 1200));
            }
        }
    }
    let mut group_docs: Vec<Vec<ScenarioDocument>> = (0..groups)
        .map(|g| {
            vec![ScenarioDocument {
                id: format!("{}-log", topic(g)),
                media_type: default_media_type(),
                text: format!(
                    "Status log for {t}.\nThe {t} reading of {mission} is {v} units.\nThe {t} lead of {mission} is {n} on duty.",
                    t = topic(g),
                    v = values[g],
                    n = leads[g]
                ),
            }]
        })
        .collect();
    for (a, b, time) in &pairs {
        let decoy = HIER_NAMES
            .iter()
            .find(|n| **n != leads[*a])
            .expect("several names");
        group_docs[*b].push(ScenarioDocument {
            id: format!("{}-signoff", topic(*b)),
            media_type: default_media_type(),
            text: format!(
                "{} gives the {t} signoff at {time} hours.\n{decoy} gives the {t} signoff at {} hours.",
                leads[*a],
                time + 7,
                t = topic(*b)
            ),
        });
    }
    // Agents: coordinators, then workers (clones of a group are w_g, w_{g+groups}, ...).
    for (l, level) in levels.iter().enumerate() {
        for id in level {
            agents.push(ScenarioAgent {
                id: id.clone(),
                role: if l == 0 {
                    "root coordinator".into()
                } else {
                    "team coordinator".into()
                },
                actor: Actor::Coordinator,
                supervisor: parent.get(id).cloned(),
                responsibilities: if l == 0 {
                    vec!["planning".into()]
                } else {
                    covers.get(id).cloned().unwrap_or_default()
                },
                shard: (l == 0).then(|| "s-c0".into()),
            });
        }
    }
    let mut shards = vec![ScenarioShard {
        id: "s-c0".into(),
        owner: "c0".into(),
        topics: vec!["mission".into()],
        latency_ms: 5 + rng.next() % 20,
        documents: vec![ScenarioDocument {
            id: "brief".into(),
            media_type: default_media_type(),
            text: format!(
                "Mission {mission} is the codename for the {codename}.\nThe ground segment is staffed around the clock."
            ),
        }],
    }];
    let slow: Vec<bool> = (0..groups)
        .map(|_| p.replicas > 1 && rng.next().is_multiple_of(2))
        .collect();
    for w in 0..p.workers {
        let g = w % groups;
        let clone = w / groups;
        let id = format!("w{w}");
        let shard = format!("s-{id}");
        agents.push(ScenarioAgent {
            id: id.clone(),
            role: format!("{} worker (clone {clone})", topic(g)),
            actor: Actor::Worker,
            supervisor: Some(leaf_of(g)),
            responsibilities: vec![],
            shard: Some(shard.clone()),
        });
        shards.push(ScenarioShard {
            id: shard,
            owner: id,
            topics: vec![topic(g)],
            latency_ms: if slow[g] && clone == 1 {
                400 + rng.next() % 500
            } else {
                10 + rng.next() % 50
            },
            documents: group_docs[g].clone(),
        });
    }
    // Tasks.
    let codename_fact = if p.dependent {
        ScenarioFact {
            key: "mission_codename".into(),
            topic: "mission".into(),
            query: format!("codename {codename}"),
            max_sources: 1,
            needs: vec![],
            value: Some(codename_rule()),
        }
    } else {
        ScenarioFact {
            key: "mission_codename".into(),
            topic: "mission".into(),
            query: format!("{mission} codename"),
            max_sources: 1,
            needs: vec![],
            value: None,
        }
    };
    let with_mission = |terms: String| -> (String, Vec<String>) {
        if p.dependent {
            (
                format!("{{mission_codename}} {terms}"),
                vec!["mission_codename".into()],
            )
        } else {
            (format!("{mission} {terms}"), vec![])
        }
    };
    let mut tasks = Vec::new();
    for (n, chunk) in chunks.iter().enumerate() {
        let mut facts = vec![codename_fact.clone()];
        let mut expected = BTreeMap::from([(
            "mission_codename".to_string(),
            if p.dependent {
                mission.to_string()
            } else {
                codename.to_string()
            },
        )]);
        for &g in chunk {
            let t = topic(g);
            let (query, needs) = with_mission(format!("{t} reading"));
            facts.push(ScenarioFact {
                key: format!("{t}_reading"),
                topic: t.clone(),
                query,
                max_sources: 1,
                needs,
                value: None,
            });
            expected.insert(format!("{t}_reading"), format!("{} units", values[g]));
        }
        for (a, b, time) in pairs.iter().filter(|(a, _, _)| chunk.contains(a)) {
            let (ta, tb) = (topic(*a), topic(*b));
            let lead = format!("{ta}_lead");
            let (query, needs) = with_mission(format!("{ta} lead"));
            facts.push(ScenarioFact {
                key: lead.clone(),
                topic: ta.clone(),
                query,
                max_sources: 1,
                needs,
                value: Some(ValueRule {
                    after: format!("lead of {mission} is "),
                    before: " on duty".into(),
                }),
            });
            expected.insert(lead.clone(), leads[*a].to_string());
            facts.push(ScenarioFact {
                key: format!("{tb}_signoff"),
                topic: tb.clone(),
                query: format!("{{{lead}}} {tb} signoff"),
                max_sources: 1,
                needs: vec![lead.clone()],
                value: None,
            });
            expected.insert(format!("{tb}_signoff"), format!("at {time} hours"));
        }
        let template = format!(
            "Report: {}",
            facts
                .iter()
                .map(|f| format!("{{{}}}", f.key))
                .collect::<Vec<_>>()
                .join(" | ")
        );
        tasks.push(ScenarioTask {
            id: format!("t{}", n + 1),
            assignee: "c0".into(),
            question: if p.dependent {
                format!(
                    "Compile the status report for the {codename}: codename, readings, leads and sign-offs."
                )
            } else {
                format!(
                    "Compile the status report for mission {mission}: codename, readings, leads and sign-offs."
                )
            },
            facts,
            answer_template: template,
            expected,
            communication_useful: true,
            assign_at_start: true,
        });
    }
    let s = Scenario {
        format: SCENARIO_FORMAT.into(),
        version: SCENARIO_VERSION,
        name: format!(
            "hier-{seed}-w{}-d{}-f{}-r{}{}",
            p.workers,
            p.depth,
            p.fanout,
            p.replicas,
            if p.dependent { "-dependent" } else { "" }
        ),
        seed,
        agents,
        shards,
        tasks,
        events: vec![],
        timeout_ms: 30_000,
    };
    s.validate()?;
    Ok(s)
}

/// [`hierarchical`] with the dependency chain on for about half the seeds.
pub fn random_hierarchical(p: &HierParams, seed: u64) -> anyhow::Result<Scenario> {
    let mut rng = Rng(seed ^ 0x0D15_EA5E);
    let p = HierParams {
        dependent: rng.next().is_multiple_of(2),
        ..*p
    };
    hierarchical(&p, seed)
}

/// A deliberately too-small team: the one-layer [`hierarchical`] workload over
/// `team + pool` single-copy holding groups, where only the first `team` workers report to
/// the coordinator `c0`; the `pool` workers hold the other topics but belong to no team.
/// With a static topology `c0` cannot reach the pool's facts; a child it spawns (whose own
/// team, with no reports, is every worker) can. About half the seeds use the codename
/// dependency.
pub fn small_team(team: usize, pool: usize, seed: u64) -> anyhow::Result<Scenario> {
    let mut rng = Rng(seed ^ 0x5A11_7EA3);
    small_team_with_dependency(team, pool, rng.next().is_multiple_of(2), seed)
}

/// [`small_team`] with the codename dependency set by `dependent` instead of drawn from the
/// seed (as [`hierarchical`] is to [`random_hierarchical`]).
pub fn small_team_with_dependency(
    team: usize,
    pool: usize,
    dependent: bool,
    seed: u64,
) -> anyhow::Result<Scenario> {
    anyhow::ensure!(team >= 1 && pool >= 1, "team and pool must be >= 1");
    let mut s = hierarchical(
        &HierParams {
            workers: team + pool,
            depth: 1,
            fanout: 1,
            replicas: 1,
            dependent,
        },
        seed,
    )?;
    for a in s.agents.iter_mut() {
        if let Some(i) = a.id.strip_prefix('w').and_then(|n| n.parse::<usize>().ok())
            && i >= team
        {
            a.supervisor = None;
            a.role = a.role.replace("worker", "pool worker");
        }
    }
    s.name = format!(
        "smallteam-{seed}-t{team}-p{pool}{}",
        if s.name.ends_with("-dependent") {
            "-dependent"
        } else {
            ""
        }
    );
    s.validate()?;
    Ok(s)
}

/// Coordinators at the top of their tree (no supervisor).
fn root_of<'a>(s: &'a Scenario, id: &'a str) -> &'a str {
    let mut cur = id;
    while let Some(sup) = s
        .agents
        .iter()
        .find(|a| a.id == cur)
        .and_then(|a| a.supervisor.as_deref())
    {
        cur = sup;
    }
    cur
}

/// Flat variant: every agent reports directly to the root of its tree, and
/// sub-coordinators that own nothing (no shard, no task, no event) are removed. Identity
/// for scenarios without supervisors.
pub fn flat(s: &Scenario) -> Scenario {
    let referenced = |id: &str| {
        s.shards.iter().any(|x| x.owner == id)
            || s.tasks.iter().any(|t| t.assignee == id)
            || s.events.iter().any(|e| {
                let t = match &e.trigger {
                    Trigger::Start => None,
                    Trigger::FactKnown { agent, .. }
                    | Trigger::EvidenceFetched { agent, .. }
                    | Trigger::ToolStarted { agent, .. }
                    | Trigger::TaskCompleted { agent, .. } => Some(agent),
                };
                let a = match &e.action {
                    Action::CancelTask { agent, .. } => Some(agent),
                    _ => None,
                };
                t.is_some_and(|x| x == id) || a.is_some_and(|x| x == id)
            })
    };
    if !s.agents.iter().any(|a| a.supervisor.is_some()) {
        return s.clone();
    }
    let mut out = s.clone();
    out.name = format!("{}+flat", s.name);
    out.agents = s
        .agents
        .iter()
        .filter(|a| {
            !(a.actor == Actor::Coordinator && a.supervisor.is_some() && !referenced(&a.id))
        })
        .map(|a| {
            let mut a = a.clone();
            if a.supervisor.is_some() {
                a.supervisor = Some(root_of(s, &a.id).to_owned());
            }
            a
        })
        .collect();
    out
}

/// Baseline without coordination actions: [`flat`], then every agent is a worker (root
/// tasks use the communication policy's `request_information`, as before coordinators).
pub fn no_coordinator(s: &Scenario) -> Scenario {
    let mut out = flat(s);
    if out.agents.iter().all(|a| a.actor == Actor::Worker) {
        return out;
    }
    out.name = format!("{}+no-coordinator", s.name);
    for a in &mut out.agents {
        a.actor = Actor::Worker;
        a.supervisor = None;
    }
    out
}

/// (coordinators, workers, coordinator layers) of a scenario.
pub fn shape(s: &Scenario) -> (usize, usize, usize) {
    let coordinators = s
        .agents
        .iter()
        .filter(|a| a.actor == Actor::Coordinator)
        .count();
    let depth = s
        .agents
        .iter()
        .filter(|a| a.actor == Actor::Coordinator)
        .map(|a| {
            let mut d = 1;
            let mut cur = a;
            while let Some(sup) = cur
                .supervisor
                .as_deref()
                .and_then(|id| s.agents.iter().find(|x| x.id == id))
            {
                d += 1;
                cur = sup;
            }
            d
        })
        .max()
        .unwrap_or(0);
    (coordinators, s.agents.len() - coordinators, depth)
}

/// Single-agent baseline: one agent `a0` owns every document (one merged shard whose search
/// latency is the mean of the original shards') and every task; triggers are retargeted
/// (`evidence_fetched` becomes `fact_known`, since the agent finds facts locally).
pub fn single_agent(s: &Scenario) -> Scenario {
    let solo = "a0".to_string();
    let doc_id = |shard: &str, doc: &str| format!("{shard}-{doc}");
    let latency = if s.shards.is_empty() {
        0
    } else {
        s.shards.iter().map(|x| x.latency_ms).sum::<u64>() / s.shards.len() as u64
    };
    let mut topics: Vec<String> = s.shards.iter().flat_map(|x| x.topics.clone()).collect();
    topics.sort();
    topics.dedup();
    let mut responsibilities: Vec<String> = s
        .agents
        .iter()
        .flat_map(|a| a.responsibilities.clone())
        .collect();
    responsibilities.sort();
    responsibilities.dedup();
    let mut out = s.clone();
    out.name = format!("{}+single-agent", s.name);
    out.agents = vec![ScenarioAgent {
        id: solo.clone(),
        role: "solo".into(),
        actor: Actor::Worker,
        supervisor: None,
        responsibilities,
        shard: Some("solo".into()),
    }];
    out.shards = vec![ScenarioShard {
        id: "solo".into(),
        owner: solo.clone(),
        topics,
        latency_ms: latency,
        documents: s
            .shards
            .iter()
            .flat_map(|x| {
                x.documents.iter().map(|d| ScenarioDocument {
                    id: doc_id(&x.id, &d.id),
                    media_type: d.media_type.clone(),
                    text: d.text.clone(),
                })
            })
            .collect(),
    }];
    for t in &mut out.tasks {
        t.assignee = solo.clone();
    }
    for e in &mut out.events {
        e.trigger = match &e.trigger {
            Trigger::Start => Trigger::Start,
            Trigger::FactKnown { fact, .. } | Trigger::EvidenceFetched { fact, .. } => {
                Trigger::FactKnown {
                    agent: solo.clone(),
                    fact: fact.clone(),
                }
            }
            Trigger::ToolStarted { tool, .. } => Trigger::ToolStarted {
                agent: solo.clone(),
                tool: tool.clone(),
            },
            Trigger::TaskCompleted { task, .. } => Trigger::TaskCompleted {
                agent: solo.clone(),
                task: task.clone(),
            },
        };
        match &mut e.action {
            Action::UpdateDocument { shard, doc, .. } => {
                *doc = doc_id(shard, doc);
                *shard = "solo".into();
            }
            Action::CancelTask { agent, .. } => *agent = solo.clone(),
            Action::AssignTask { .. } | Action::UpdateTask { .. } => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_scenarios_validate_and_roundtrip() {
        for n in 2..=4 {
            let s = cooperative(n, 42);
            s.validate().unwrap();
            assert_eq!(Scenario::from_json(&s.to_json()).unwrap(), s);
            assert_eq!(s.agents.len(), n);
        }
        assert_ne!(cooperative(3, 1), cooperative(3, 2), "seed changes content");
    }

    #[test]
    fn random_episodes_vary_and_transforms_stay_valid() {
        let mut sizes = BTreeSet::new();
        let mut updates = 0;
        let mut layouts = BTreeSet::new();
        for seed in 0..60 {
            let s = random_episode(seed);
            s.validate()
                .unwrap_or_else(|e| panic!("seed {seed}: {e:#}"));
            assert_eq!(random_episode(seed), s, "deterministic in the seed");
            sizes.insert(s.agents.len());
            updates += s
                .events
                .iter()
                .filter(|e| matches!(e.action, Action::UpdateTask { .. }))
                .count();
            let owner = |doc: &str| {
                s.shards
                    .iter()
                    .find(|x| x.documents.iter().any(|d| d.id == doc))
                    .map(|x| x.owner.clone())
            };
            layouts.insert((owner("orbit"), owner("propulsion"), owner("schedule")));
            let solo = single_agent(&s);
            solo.validate()
                .unwrap_or_else(|e| panic!("single-agent seed {seed}: {e:#}"));
            assert_eq!(solo.agents.len(), 1);
            let docs: usize = s.shards.iter().map(|x| x.documents.len()).sum();
            assert_eq!(solo.shards[0].documents.len(), docs, "no document lost");
        }
        assert_eq!(sizes, [2, 3, 4].into_iter().collect());
        assert!(updates > 5, "some episodes change the question");
        assert!(layouts.len() > 5, "placement varies");
    }

    #[test]
    fn update_task_is_validated_against_the_resulting_task() {
        let mut s = cooperative(3, 1);
        s.events.push(changed_question_event(&s).unwrap());
        s.validate().unwrap();
        let Action::UpdateTask {
            answer_template, ..
        } = &mut s.events.last_mut().unwrap().action
        else {
            unreachable!()
        };
        *answer_template = Some("{mission_codename}".into());
        assert!(s.validate().is_err(), "template must cover the new facts");
    }

    #[test]
    fn needs_must_match_placeholders_have_value_rules_and_be_acyclic() {
        let ok = cooperative_with(3, 1, true);
        ok.validate().unwrap();
        assert_eq!(Scenario::from_json(&ok.to_json()).unwrap(), ok);
        let spec = ok.tasks[0].spec();
        assert_eq!(spec.facts[1].request.needs[0].value, codename_rule());
        fn fact(s: &mut Scenario, i: usize) -> &mut ScenarioFact {
            &mut s.tasks[0].facts[i]
        }

        let mut s = ok.clone();
        fact(&mut s, 1).needs.clear();
        assert!(s.validate().is_err(), "placeholder without a need");
        let mut s = ok.clone();
        fact(&mut s, 1).query = "orbit altitude".into();
        assert!(s.validate().is_err(), "need without a placeholder");
        let mut s = ok.clone();
        fact(&mut s, 0).value = None;
        assert!(s.validate().is_err(), "needed fact without value rule");
        let mut s = ok.clone();
        fact(&mut s, 1).needs = vec!["nope".into()];
        fact(&mut s, 1).query = "orbit altitude {nope}".into();
        assert!(s.validate().is_err(), "unknown needed fact");
        let mut s = ok.clone();
        fact(&mut s, 0).needs = vec!["orbit_altitude".into()];
        fact(&mut s, 0).query = "codename {orbit_altitude}".into();
        fact(&mut s, 1).value = Some(codename_rule());
        assert!(s.validate().is_err(), "cycle codename <-> orbit");
        let json = ok
            .to_json()
            .replace("\"before\"", "\"regex\": \"x\", \"before\"");
        assert!(
            Scenario::from_json(&json).is_err(),
            "unknown value rule field"
        );
    }

    #[test]
    fn random_episodes_mix_dependency_chains_and_independent_facts() {
        let dep: Vec<bool> = (0..40)
            .map(|s| has_dependencies(&random_episode(s)))
            .collect();
        assert!(dep.iter().filter(|d| **d).count() >= 10);
        assert!(dep.iter().filter(|d| !**d).count() >= 10);
        for seed in 0..40 {
            let s = random_episode(seed);
            if !has_dependencies(&s) {
                continue;
            }
            // Only the coordinator holds the brief: payload is necessary for peers.
            for sh in s.shards.iter().filter(|x| x.owner != "a0") {
                assert!(
                    sh.documents
                        .iter()
                        .all(|d| codename_rule().extract(&d.text).is_none()),
                    "seed {seed}"
                );
            }
            if let Some(Action::UpdateTask { facts: Some(f), .. }) = s
                .events
                .iter()
                .map(|e| &e.action)
                .find(|a| matches!(a, Action::UpdateTask { .. }))
            {
                let lw = f.iter().find(|f| f.key == "launch_window").unwrap();
                assert_eq!(lw.needs, ["mission_codename"], "seed {seed}");
            }
        }
    }

    #[test]
    fn validation_rejects_bad_references_and_versions() {
        let mut s = cooperative(3, 1);
        s.version = 2;
        assert!(s.validate().is_err());
        let mut s = cooperative(3, 1);
        s.tasks[0].assignee = "nobody".into();
        assert!(s.validate().is_err());
        let mut s = cooperative(3, 1);
        s.tasks[0].answer_template = "no placeholders".into();
        assert!(s.validate().is_err());
        let json = cooperative(2, 1)
            .to_json()
            .replace("\"seed\"", "\"unknown_field\": 1, \"seed\"");
        assert!(Scenario::from_json(&json).is_err());
    }

    /// Hierarchical scenarios: the tree has the requested shape, clones share identical
    /// documents, every task fits one request (<= 16 facts), and the flat / no-coordinator
    /// variants stay valid and keep every shard and task. Supervisors must be
    /// coordinators and acyclic.
    #[test]
    fn hierarchical_shapes_transforms_and_supervisor_rules() {
        for (workers, depth, fanout) in [(4, 1, 1), (8, 2, 2), (16, 2, 2), (16, 3, 2), (32, 2, 4)] {
            for dependent in [false, true] {
                let p = HierParams {
                    workers,
                    depth,
                    fanout,
                    replicas: 2,
                    dependent,
                };
                let s = hierarchical(&p, 9).unwrap();
                assert_eq!(Scenario::from_json(&s.to_json()).unwrap(), s);
                assert_eq!(shape(&s), (p.coordinators(), workers, depth), "{}", s.name);
                assert!(s.tasks.iter().all(|t| t.facts.len() <= 16));
                assert!(has_dependencies(&s), "lead -> sign-off chains");
                let docs = |id: &str| {
                    let sh = s.agents.iter().find(|a| a.id == id).unwrap().shard.clone();
                    s.shards
                        .iter()
                        .find(|x| Some(&x.id) == sh.as_ref())
                        .unwrap()
                        .documents
                        .clone()
                };
                assert_eq!(docs("w0"), docs(&format!("w{}", workers / 2)), "clones");
                for v in [flat(&s), no_coordinator(&s)] {
                    v.validate().unwrap();
                    assert_eq!(v.shards.len(), s.shards.len());
                    assert_eq!(v.tasks, s.tasks);
                }
                assert_eq!(shape(&flat(&s)), (1, workers, 1));
                assert_eq!(shape(&no_coordinator(&s)).0, 0);
            }
        }
        assert!(
            hierarchical(
                &HierParams {
                    workers: 4,
                    depth: 3,
                    fanout: 2,
                    replicas: 2,
                    dependent: false
                },
                1
            )
            .is_err()
        );
        let mut s = hierarchical(&HierParams::default(), 1).unwrap();
        s.agents[1].supervisor = Some("w0".into());
        assert!(s.validate().is_err(), "supervisor must be a coordinator");
        let mut s = hierarchical(&HierParams::default(), 1).unwrap();
        s.agents[0].supervisor = Some("c1".into());
        assert!(s.validate().is_err(), "supervisor cycle");
        // Older scenarios serialize without the new fields (unchanged resume hashes).
        assert!(!cooperative(3, 1).to_json().contains("actor"));
    }
}
