//! Runtime-driven topology growth: `spawn_child`, `clone_self`, `specialize`,
//! `retire_child` candidates (offered only when there is a reason) and the budget checks
//! the runtime applies when one is chosen (docs/ARCHITECTURE.md, "Dynamic growth").

use serde::{Deserialize, Serialize};
use swarm_model::CandidateAction;
use swarm_model::catalog::*;

use super::coordination;
use crate::protocol::{Actor, AgentDescriptor, AgentId};
use crate::task::{Task, TaskOrigin};

/// Growth switch and hard budgets (node config; the defaults are conservative).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GrowthConfig {
    /// Growth candidates are offered only when enabled (static topology otherwise).
    pub enabled: bool,
    /// Registered agents (configured + dynamic, incl. spawns in progress) per node.
    pub max_agents_per_node: usize,
    /// Live (not retired) children per agent.
    pub max_children_per_agent: usize,
    /// Generation of a dynamic agent = its parent's + 1 (configured agents: 0).
    pub max_generation: u8,
    /// Minimum time between two spawns / clones of the same agent.
    pub spawn_cooldown_ms: u64,
    /// Recurrent-state memory of all agents on the node (backend's per-agent state bytes
    /// × agents).
    pub max_state_bytes: u64,
    /// A holder with at least this many open tasks is overloaded (`clone_self` offered).
    pub overload_open_tasks: u32,
}

impl Default for GrowthConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_agents_per_node: 32,
            max_children_per_agent: 4,
            max_generation: 2,
            spawn_cooldown_ms: 500,
            max_state_bytes: 16 << 30,
            overload_open_tasks: 3,
        }
    }
}

/// Why a spawn / clone was refused at commit (counted per reason).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Disabled,
    AgentBudget,
    MemoryBudget,
    Children,
    Generation,
    Cooldown,
    InferenceBudget,
}

impl Refusal {
    pub fn reason(self) -> &'static str {
        match self {
            Refusal::Disabled => "growth disabled",
            Refusal::AgentBudget => "agent budget of the node reached",
            Refusal::MemoryBudget => "state memory budget of the node reached",
            Refusal::Children => "children budget of the agent reached",
            Refusal::Generation => "generation budget reached",
            Refusal::Cooldown => "spawn cooldown",
            Refusal::InferenceBudget => "inference budget exhausted",
        }
    }
}

/// Live inputs of the spawn budget check.
#[derive(Clone, Copy, Debug)]
pub struct SpawnContext {
    pub node_agents: usize,
    pub state_bytes_per_agent: u64,
    pub live_children: usize,
    pub generation: u8,
    pub last_spawn_ms: Option<u64>,
    pub now_ms: u64,
    pub inference_budget_exhausted: bool,
}

/// Budget check for one more agent spawned or cloned by the caller.
pub fn check_spawn(cfg: &GrowthConfig, s: &SpawnContext) -> Result<(), Refusal> {
    if !cfg.enabled {
        return Err(Refusal::Disabled);
    }
    if s.inference_budget_exhausted {
        return Err(Refusal::InferenceBudget);
    }
    if s.node_agents + 1 > cfg.max_agents_per_node {
        return Err(Refusal::AgentBudget);
    }
    let bytes = (s.node_agents as u64 + 1).saturating_mul(s.state_bytes_per_agent);
    if bytes > cfg.max_state_bytes {
        return Err(Refusal::MemoryBudget);
    }
    if s.live_children + 1 > cfg.max_children_per_agent {
        return Err(Refusal::Children);
    }
    if s.generation.saturating_add(1) > cfg.max_generation {
        return Err(Refusal::Generation);
    }
    if s.last_spawn_ms
        .is_some_and(|t| s.now_ms.saturating_sub(t) < cfg.spawn_cooldown_ms)
    {
        return Err(Refusal::Cooldown);
    }
    Ok(())
}

/// What the deciding agent knows about its own growth state (live copy, like `AgentView`).
#[derive(Clone, Debug)]
pub struct GrowthView {
    pub generation: u8,
    /// Currently advertised responsibilities.
    pub responsibilities: Vec<String>,
    /// Open tasks.
    pub load: u32,
    /// Live children (current descriptors).
    pub children: Vec<AgentDescriptor>,
    /// Id the next spawn / clone gets.
    pub next_child: AgentId,
    /// The budget check would pass now (candidates are offered only then; the runtime
    /// checks again at commit).
    pub spawn_open: bool,
    pub overload_open_tasks: u32,
    /// A child is being started (not registered yet): its parent waits for it instead of
    /// completing a task it may take part of.
    pub starting: bool,
}

fn list(v: &[String]) -> String {
    if v.is_empty() {
        "nothing".into()
    } else {
        v.join(",")
    }
}

/// Facts of a coordinated task nobody works on and no available team member can take
/// (a coverage gap: the team is too small or a member is down).
fn coverage_gap(
    task: &Task,
    me: &AgentId,
    team: &[&AgentDescriptor],
    holdings: &[String],
) -> Vec<usize> {
    (0..task.facts.len())
        .filter(|&i| {
            let f = &task.facts[i];
            let topic = &f.spec.request.topic;
            f.evidence.is_none()
                && !f.fetching
                && !f.pending_sources()
                && !holdings.contains(topic)
                && !team.iter().any(|d| {
                    d.available
                        && &d.agent != me
                        && coordination::route(d, topic, task.depth_budget).is_some()
                })
        })
        .collect()
}

/// Growth candidates for one task decision (empty unless there is a reason).
pub fn candidates(
    task: &Task,
    me: &AgentId,
    actor: Actor,
    holdings: &[String],
    has_shard: bool,
    peers: &[AgentDescriptor],
    g: &GrowthView,
) -> Vec<CandidateAction> {
    let mut out = Vec::new();
    let coordinated = coordination::coordinating(actor, task);
    let team = if coordinated {
        coordination::team(me, peers)
    } else {
        Vec::new()
    };
    let gap = if coordinated {
        coverage_gap(task, me, &team, holdings)
    } else {
        Vec::new()
    };
    // spawn_child: a coverage gap of a coordinated task (a child can reach holders outside
    // the team); several facts -> a coordinator child that takes them as one subtask.
    if !gap.is_empty() && g.spawn_open && task.depth_budget > 0 {
        let keys: Vec<&str> = gap.iter().map(|&i| task.facts[i].key()).collect();
        let mut topics: Vec<String> = Vec::new();
        for &i in &gap {
            let t = &task.facts[i].spec.request.topic;
            if !topics.contains(t) {
                topics.push(t.clone());
            }
        }
        let child_actor = if gap.len() >= 2 {
            Actor::Coordinator
        } else {
            Actor::Worker
        };
        let team_note: Vec<String> = team
            .iter()
            .map(|d| {
                format!(
                    "{} holds {}{}",
                    d.agent,
                    list(&d.holdings),
                    if d.available { "" } else { " (unavailable)" }
                )
            })
            .collect();
        let quoted: Vec<String> = keys.iter().map(|k| format!("'{k}'")).collect();
        out.push(
            CandidateAction::new(
                SPAWN_CHILD,
                format!(
                    "Spawn a new {} {} under {me}, responsible for {}, to take facts {} of task {} that no team member can take (team: {}). It starts with a fresh memory (generation {}).",
                    child_actor.name(),
                    g.next_child,
                    topics.join(","),
                    quoted.join(", "),
                    task.id,
                    if team_note.is_empty() { "empty".into() } else { team_note.join("; ") },
                    g.generation + 1
                ),
            )
            .arg(ARG_ACTOR, child_actor.name())
            .arg(ARG_RESPONSIBILITIES, topics.join(","))
            .arg(ARG_FACTS, keys.join(","))
            .arg(ARG_CHILD, g.next_child.as_str()),
        );
    }
    // clone_self: an overloaded holder forks itself; the clone shares its holdings and
    // joins the same team.
    if !coordinated
        && actor == Actor::Worker
        && has_shard
        && g.spawn_open
        && g.load >= g.overload_open_tasks
        && task.is_open()
    {
        out.push(
            CandidateAction::new(
                CLONE_SELF,
                format!(
                    "Clone myself ({me}, holding {}; {} open tasks, overloaded at {}) as {}: the clone starts from a copy of my memory, shares my documents and joins my team (generation {}).",
                    list(holdings),
                    g.load,
                    g.overload_open_tasks,
                    g.next_child,
                    g.generation + 1
                ),
            )
            .arg(ARG_CHILD, g.next_child.as_str())
            .arg(ARG_HOLDINGS, holdings.join(","))
            .arg(ARG_LOAD, g.load.to_string()),
        );
    }
    // retire_child: idle children (no open tasks, nothing of this task pending on them,
    // no fact of this task left in their responsibilities) while this task has no
    // coverage gap and the caller is not overloaded (the reason to clone is gone).
    if gap.is_empty() && g.load < g.overload_open_tasks {
        for c in &g.children {
            let busy_here = task.facts.iter().any(|f| {
                f.sources
                    .iter()
                    .any(|s| s.to == c.agent && s.state.pending())
                    || (f.evidence.is_none() && c.responsibilities.contains(&f.spec.request.topic))
            });
            if c.load == 0 && !busy_here {
                out.push(
                    CandidateAction::new(
                        RETIRE_CHILD,
                        format!(
                            "Retire my idle child {} ({}, responsible for {}; no open tasks): its memory is dropped and it stops taking work.",
                            c.agent,
                            c.actor.name(),
                            list(&c.responsibilities)
                        ),
                    )
                    .arg(ARG_CHILD, c.agent.as_str()),
                );
            }
        }
    }
    // specialize: a dynamic coordinator serving a delegated subtask narrows its advertised
    // responsibilities to the topics it actually serves.
    if g.generation > 0 && matches!(task.origin, TaskOrigin::Delegated { .. }) {
        let used: Vec<String> = g
            .responsibilities
            .iter()
            .filter(|t| task.facts.iter().any(|f| &f.spec.request.topic == *t))
            .cloned()
            .collect();
        if !used.is_empty() && used.len() < g.responsibilities.len() {
            out.push(
                CandidateAction::new(
                    SPECIALIZE,
                    format!(
                        "Narrow my advertised responsibilities from {} to {} (the topics of task {}).",
                        list(&g.responsibilities),
                        used.join(","),
                        task.id
                    ),
                )
                .arg(ARG_RESPONSIBILITIES, used.join(",")),
            );
        }
    }
    out
}

/// Packet facts of a growth-enabled decision.
pub fn packet_facts(g: &GrowthView) -> Vec<(String, String)> {
    vec![
        (PACKET_AGENT_GENERATION.into(), g.generation.to_string()),
        (PACKET_AGENT_LOAD.into(), g.load.to_string()),
        (
            PACKET_AGENT_CHILDREN.into(),
            g.children
                .iter()
                .map(|c| format!("{}:{}:load{}", c.agent, c.actor.name(), c.load))
                .collect::<Vec<_>>()
                .join(","),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> SpawnContext {
        SpawnContext {
            node_agents: 3,
            state_bytes_per_agent: 1000,
            live_children: 0,
            generation: 0,
            last_spawn_ms: None,
            now_ms: 10_000,
            inference_budget_exhausted: false,
        }
    }

    /// Each budget refuses exactly at its limit (off-by-one prone), and the cooldown is
    /// measured from the last spawn.
    #[test]
    fn spawn_budgets_refuse_at_their_limits() {
        let cfg = GrowthConfig {
            enabled: true,
            max_agents_per_node: 4,
            max_children_per_agent: 2,
            max_generation: 2,
            spawn_cooldown_ms: 500,
            max_state_bytes: 4000,
            overload_open_tasks: 3,
        };
        assert_eq!(check_spawn(&cfg, &ctx()), Ok(()));
        let with = |f: &dyn Fn(&mut SpawnContext)| {
            let mut c = ctx();
            f(&mut c);
            check_spawn(&cfg, &c)
        };
        assert_eq!(with(&|c| c.node_agents = 4), Err(Refusal::AgentBudget));
        assert_eq!(
            check_spawn(
                &GrowthConfig {
                    max_state_bytes: 3999,
                    ..cfg.clone()
                },
                &ctx()
            ),
            Err(Refusal::MemoryBudget)
        );
        assert_eq!(with(&|c| c.live_children = 1), Ok(()));
        assert_eq!(with(&|c| c.live_children = 2), Err(Refusal::Children));
        assert_eq!(with(&|c| c.generation = 1), Ok(()));
        assert_eq!(with(&|c| c.generation = 2), Err(Refusal::Generation));
        assert_eq!(
            with(&|c| c.last_spawn_ms = Some(9_600)),
            Err(Refusal::Cooldown)
        );
        assert_eq!(with(&|c| c.last_spawn_ms = Some(9_500)), Ok(()));
        assert_eq!(
            with(&|c| c.inference_budget_exhausted = true),
            Err(Refusal::InferenceBudget)
        );
        assert_eq!(
            check_spawn(
                &GrowthConfig {
                    enabled: false,
                    ..cfg
                },
                &ctx()
            ),
            Err(Refusal::Disabled)
        );
    }
}
