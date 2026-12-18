//! Shared vocabulary between the runtime's decision policy and scorers: action kinds and
//! decision-packet keys. Model-backed scorers see the same strings (rendered as text).

/// Do nothing until a new event arrives for the task.
pub const WAIT: &str = "wait";
/// Re-evaluate the task after a short delay.
pub const DEFER: &str = "defer";
/// Run the idempotent `search_shard` tool on the agent's own document shard.
pub const SEARCH_LOCAL: &str = "search_local";
/// Ask peers (communication policy picks type/recipients/payload).
pub const REQUEST_INFORMATION: &str = "request_information";
/// Fetch exact evidence bytes for a known reference via the artifact RPC.
pub const FETCH_EVIDENCE: &str = "fetch_evidence";
/// Send a Finding for a fact to whoever asked for it.
pub const SHARE_FINDING: &str = "share_finding";
/// Cancel other outstanding sources for an already-resolved fact.
pub const CANCEL_REDUNDANT: &str = "cancel_redundant";
/// Finish the task (report / reply / publish).
pub const COMPLETE: &str = "complete";
/// Run one shell command in the task environment and read its output (the only
/// non-idempotent tool; offered only when the node runs with an environment). The
/// candidate's description is the command line, proposed by the environment process,
/// never invented by the runtime (docs/ARCHITECTURE.md, "Task environments").
pub const RUN_COMMAND: &str = "run_command";

// Coordination kinds: offered only to coordinator actors, whose tasks never get
// `request_information` (docs/ARCHITECTURE.md, "Roles and hierarchy").

/// Assign one fact to one named direct report (args `fact`, `topic`, `worker`, `via`,
/// `load`, optional `needs`).
pub const ASSIGN_FACT: &str = "assign_fact";
/// Assign a fact whose earlier sources failed, timed out, found nothing or could not
/// resolve placeholders to another direct report (assign args + `previous`).
pub const REASSIGN_FACT: &str = "reassign_fact";
/// Delegate several facts as one subtask to a sub-coordinator (args `facts`, `topic`,
/// `worker`, `via`, `load`, optional `needs`).
pub const ASSIGN_SUBTASK: &str = "assign_subtask";
/// Ask the worker of a pending request for its status (args `fact`, `topic`, `worker`,
/// `waited_ms`).
pub const ASK_STATUS: &str = "ask_status";
/// Aggregate the verified facts into the answer and complete the task (arg `facts`).
pub const AGGREGATE: &str = "aggregate";

// Growth kinds: offered only when growth is enabled on the node (docs/ARCHITECTURE.md,
// "Dynamic growth").

/// Create a new agent under the caller with a fresh recurrent state (args `actor`,
/// `responsibilities`, `facts`, `child`).
pub const SPAWN_CHILD: &str = "spawn_child";
/// Create a new agent whose recurrent state is a fork of the caller's (args `child`,
/// `holdings`, `load`).
pub const CLONE_SELF: &str = "clone_self";
/// Change the caller's advertised responsibilities (arg `responsibilities`).
pub const SPECIALIZE: &str = "specialize";
/// Stop an idle child: its state is dropped and later messages to it are rejected
/// (arg `child`).
pub const RETIRE_CHILD: &str = "retire_child";

pub const ALL_ACTIONS: &[&str] = &[
    WAIT,
    DEFER,
    SEARCH_LOCAL,
    REQUEST_INFORMATION,
    FETCH_EVIDENCE,
    SHARE_FINDING,
    CANCEL_REDUNDANT,
    COMPLETE,
    RUN_COMMAND,
    ASSIGN_FACT,
    REASSIGN_FACT,
    ASSIGN_SUBTASK,
    ASK_STATUS,
    AGGREGATE,
    SPAWN_CHILD,
    CLONE_SELF,
    SPECIALIZE,
    RETIRE_CHILD,
];

/// The worker kinds (a subset of [`ALL_ACTIONS`]).
pub const WORKER_ACTIONS: &[&str] = &[
    WAIT,
    DEFER,
    SEARCH_LOCAL,
    REQUEST_INFORMATION,
    FETCH_EVIDENCE,
    SHARE_FINDING,
    CANCEL_REDUNDANT,
    COMPLETE,
    RUN_COMMAND,
];

/// The growth kinds (a subset of [`ALL_ACTIONS`]).
pub const GROWTH_ACTIONS: &[&str] = &[SPAWN_CHILD, CLONE_SELF, SPECIALIZE, RETIRE_CHILD];

/// The coordination kinds (a subset of [`ALL_ACTIONS`]).
pub const COORDINATION_ACTIONS: &[&str] = &[
    ASSIGN_FACT,
    REASSIGN_FACT,
    ASSIGN_SUBTASK,
    ASK_STATUS,
    AGGREGATE,
];

/// Packet key: `"true"` when every required fact has exact evidence.
pub const PACKET_TASK_READY: &str = "task.ready";
/// Packet key: task origin (`root`, `delegated`, `lookup`, `correction`).
pub const PACKET_TASK_ORIGIN: &str = "task.origin";
/// Packet key: comma-separated topics covered by the agent's own shard.
pub const PACKET_AGENT_HOLDINGS: &str = "agent.holdings";
/// Packet key prefix: `fact.<key>` = fact status (see `FactStatus` in swarm-core).
pub const PACKET_FACT_PREFIX: &str = "fact.";
/// Packet key prefix: `note.<agent>/<task>.<key>` = one row the run's shared database gave
/// the node (journaled `SqlRan` results; shared database runs only, docs/ARCHITECTURE.md).
pub const PACKET_NOTE_PREFIX: &str = "note.";
/// Packet key: question-conditioned read summary of the recurrent state.
pub const PACKET_MEMORY: &str = "memory";
/// Packet key (coordinator tasks only): `coordinator`.
pub const PACKET_AGENT_ACTOR: &str = "agent.actor";
/// Packet key (coordinator tasks only): direct reports, comma list
/// `<agent>:<available|unavailable>:load<N>`.
pub const PACKET_TEAM: &str = "team";
/// Packet key prefix (coordinator tasks only): `assign.<fact>` = the fact's sources,
/// comma list `<agent> <state>[ <age>ms][ status: <note>]`.
pub const PACKET_ASSIGN_PREFIX: &str = "assign.";
/// Packet keys (growth enabled): the agent's generation (0 = configured), its load (open
/// tasks) and its live children (comma list `<id>:<actor>:load<N>`).
pub const PACKET_AGENT_GENERATION: &str = "agent.generation";
pub const PACKET_AGENT_LOAD: &str = "agent.load";
pub const PACKET_AGENT_CHILDREN: &str = "agent.children";

/// Candidate argument (on `search_local` / `request_information`): comma list of fact keys
/// whose evidence the fact's query placeholders need.
pub const ARG_NEEDS: &str = "needs";
/// Coordination candidate arguments.
pub const ARG_FACT: &str = "fact";
pub const ARG_FACTS: &str = "facts";
pub const ARG_TOPIC: &str = "topic";
pub const ARG_WORKER: &str = "worker";
/// `evidence_request` (the worker holds the topic) or `delegate`.
pub const ARG_VIA: &str = "via";
pub const ARG_LOAD: &str = "load";
/// Arguments of a `run_command` candidate: the environment proposal it comes from and the
/// exact command line that proposal offered (both validated against the task's live
/// proposals before anything runs).
pub const ARG_PROPOSAL: &str = "proposal";
pub const ARG_COMMAND: &str = "command";
pub const ARG_PREVIOUS: &str = "previous";
pub const ARG_WAITED_MS: &str = "waited_ms";
/// Growth candidate arguments.
pub const ARG_ACTOR: &str = "actor";
pub const ARG_RESPONSIBILITIES: &str = "responsibilities";
pub const ARG_CHILD: &str = "child";
pub const ARG_HOLDINGS: &str = "holdings";

/// Message types offered to communication scoring (`CommRequest::message_types`).
pub const MSG_DELEGATE: &str = "delegate";
pub const MSG_EVIDENCE_REQUEST: &str = "evidence_request";
