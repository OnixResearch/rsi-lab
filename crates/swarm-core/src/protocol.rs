//! Versioned swarm protocol: envelopes, typed bodies, evidence references, optional latent
//! payloads, and the irpc service definition.
//!
//! Remote peers exchange these types with irpc's postcard encoding; in-process calls go
//! through irpc's local channel path without serialization.

use std::fmt;
use std::sync::Arc;

use irpc::channel::{mpsc, oneshot};
use irpc::rpc_requests;
use serde::{Deserialize, Serialize};

pub use swarm_model::{AgentId, BackendKind, Revisions};

/// Single source of the wire version (a literal, so the ALPN can be built at compile time).
macro_rules! wire_version {
    () => {
        4
    };
}

/// Wire protocol version. Bump on ANY change to a type that crosses the wire (everything
/// reachable from [`SwarmProtocol`]); the ALPN changes with it, so peers built from
/// different versions never exchange postcard they cannot decode.
/// v2: payload items on `Delegate`/`EvidenceRequest`, placeholder needs on `FactRequest`,
/// `unresolved` on `EvidenceResponse`/`TaskResult`; sequenced, resumable control-event
/// subscriptions (`Subscribe::resume`, `ControlEvent::Subscribed`, `NodeStatus` counters
/// and `peer_errors`).
/// v3: typed `actor` (worker / coordinator) and `supervisor` on `AgentDescriptor`.
/// v4: `RejectReason::Retired` (deliveries to an agent retired by its parent); dynamic
/// agents (`<parent>/<n>`) are bound by prefix to their root agent's node.
pub const PROTOCOL_VERSION: u16 = wire_version!();

/// ALPN for the swarm protocol over Iroh: `rwkv-clm/swarm/<PROTOCOL_VERSION>`.
pub const ALPN: &[u8] = concat!("rwkv-clm/swarm/", wire_version!()).as_bytes();

/// ALPN a node of wire version `version` speaks.
pub fn alpn_for(version: u16) -> Vec<u8> {
    format!("rwkv-clm/swarm/{version}").into_bytes()
}

/// Other wire versions a node still accepts connections for, only to close them at once
/// with [`VERSION_MISMATCH_CLOSE`] and a readable reason (older ones and a margin of
/// future ones), so a mismatched peer fails with a clear error instead of a decode error.
pub fn gated_versions() -> impl Iterator<Item = u16> {
    (1..=PROTOCOL_VERSION + 32).filter(|v| *v != PROTOCOL_VERSION)
}

/// QUIC application close code for "wrong wire version" (reason text names both).
pub const VERSION_MISMATCH_CLOSE: u32 = 0x5657;

/// Close reason sent to a peer speaking wire version `theirs`.
pub fn version_mismatch_reason(theirs: u16) -> String {
    format!(
        "rwkv-clm protocol version mismatch: this node speaks {PROTOCOL_VERSION}, the peer {theirs}"
    )
}

fn write_hex(f: &mut fmt::Formatter<'_>, bytes: &[u8]) -> fmt::Result {
    for b in bytes {
        write!(f, "{b:02x}")?;
    }
    Ok(())
}

pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Hosting node identity: the 32-byte public key of the node's Iroh endpoint.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NodeId(pub [u8; 32]);

impl NodeId {
    /// Deterministic id for in-process nodes that have no Iroh key (local demo, tests).
    pub fn local_named(name: &str) -> Self {
        Self(*blake3::hash(format!("swarm-local-node:{name}").as_bytes()).as_bytes())
    }

    pub fn short(&self) -> String {
        hex(&self.0[..5])
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex(f, &self.0)
    }
}

impl fmt::Debug for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NodeId({})", self.short())
    }
}

/// Message id. Derived deterministically from (sender, epoch, seq) so that re-sending after a
/// crash/replay reproduces the same id and the receiver deduplicates it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MessageId(pub [u8; 16]);

impl MessageId {
    pub fn derive(sender: &AgentId, epoch: u64, seq: u64) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"swarm-msg-id\0");
        h.update(sender.as_str().as_bytes());
        h.update(&[0]);
        h.update(&epoch.to_le_bytes());
        h.update(&seq.to_le_bytes());
        let mut id = [0u8; 16];
        id.copy_from_slice(&h.finalize().as_bytes()[..16]);
        Self(id)
    }

    pub fn short(&self) -> String {
        hex(&self.0[..4])
    }
}

impl fmt::Display for MessageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex(f, &self.0)
    }
}

impl fmt::Debug for MessageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Msg({})", self.short())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TaskId(pub String);

impl TaskId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Root task of a (sub)task id: subtasks are named `<parent>/<suffix>`.
    pub fn root(&self) -> &str {
        self.0.split('/').next().unwrap_or(&self.0)
    }
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// blake3 content address of an artifact.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ContentHash(pub [u8; 32]);

impl ContentHash {
    pub fn of(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }

    pub fn short(&self) -> String {
        hex(&self.0[..6])
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex(f, &self.0)
    }
}

impl fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Hash({})", self.short())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AgentAddr {
    pub agent: AgentId,
    pub node: NodeId,
}

/// Originating state version of the sender (agent is `Envelope::sender.agent`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateStamp {
    pub epoch: u64,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Ordering {
    /// Per-sender monotonic sequence number.
    pub seq: u64,
    /// Lamport clock of the sender at send time.
    pub lamport: u64,
}

/// Byte span inside an artifact (half-open).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Span {
    pub start: u64,
    pub end: u64,
}

/// Where evidence came from; `holder` is the node that serves the bytes.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SourceRef {
    pub holder: NodeId,
    pub agent: AgentId,
    pub shard: String,
    pub doc: String,
}

/// Content-addressed evidence reference. Bytes are fetched separately via `FetchArtifact`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EvidenceRef {
    pub hash: ContentHash,
    pub size: u64,
    pub media_type: String,
    pub source: SourceRef,
    pub span: Option<Span>,
}

impl EvidenceRef {
    /// Short provenance string, e.g. `3fa2..@s1/d0[10..52]`.
    pub fn label(&self) -> String {
        match self.span {
            Some(s) => format!(
                "{}@{}/{}[{}..{}]",
                self.hash.short(),
                self.source.shard,
                self.source.doc,
                s.start,
                s.end
            ),
            None => format!(
                "{}@{}/{}",
                self.hash.short(),
                self.source.shard,
                self.source.doc
            ),
        }
    }
}

/// One latent element type for the wire and the backend (same variant order as before the
/// backends shared it, so postcard encodes it identically).
pub use swarm_model::LatentDtype;

/// Optional latent attachment (issue #16): `dims = [k, dim]` vectors in the backend model's
/// input-embedding space, composed from the sender's decision snapshot, that the receiver
/// ingests as input embeddings right after this message's text. Raw RWKV states are never
/// sent or merged through this. Off by default: a node accepts a latent only when started
/// with `latent_k > 0`, which sets the accepted `protocol_revision` to its own backend's
/// latent revision, so a latent never crosses models or constructions. Only a body that
/// hands something over or asks for it ([`Body::latent_text`]: Finding, Delegate,
/// EvidenceRequest, EvidenceResponse, Result) with non-empty text may carry one, and it
/// never counts as evidence or resolves a placeholder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentPayload {
    pub protocol_revision: String,
    pub dims: Vec<u32>,
    pub dtype: LatentDtype,
    pub data: Arc<[u8]>,
}

/// Explicit substring extractor: a fact's *value* is the text between the first occurrence
/// of `after` in its exact evidence text and the next occurrence of `before`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueRule {
    pub after: String,
    pub before: String,
}

impl ValueRule {
    pub fn extract<'a>(&self, text: &'a str) -> Option<&'a str> {
        let start = text.find(&self.after)? + self.after.len();
        let len = text[start..].find(&self.before)?;
        let value = text[start..start + len].trim();
        (!value.is_empty()).then_some(value)
    }
}

/// A `{fact}` placeholder in a query and how its value is derived from that fact's exact
/// evidence text.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Need {
    pub fact: String,
    pub value: ValueRule,
}

/// A fact the requester needs, as named in its task. `query` may contain `{fact}`
/// placeholders, one per entry of `needs`; whoever searches must resolve them from exact
/// evidence it holds (attached payload items or its own shard), else the search is
/// unresolved.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FactRequest {
    pub key: String,
    pub topic: String,
    pub query: String,
    #[serde(default)]
    pub needs: Vec<Need>,
}

impl FactRequest {
    /// The query with every placeholder replaced by its value, or the keys of the needs
    /// that have no value.
    pub fn resolve_query(
        &self,
        value_of: impl Fn(&Need) -> Option<String>,
    ) -> Result<String, Vec<String>> {
        let mut query = self.query.clone();
        let mut missing = Vec::new();
        for n in &self.needs {
            match value_of(n) {
                Some(v) => query = query.replace(&format!("{{{}}}", n.fact), &v),
                None => missing.push(n.fact.clone()),
            }
        }
        if missing.is_empty() {
            Ok(query)
        } else {
            Err(missing)
        }
    }
}

/// Payload item: exact evidence the sender holds for one of its facts (never a paraphrase),
/// attached to a request so the recipient can resolve the request's placeholders.
/// `text` must be exactly the bytes of `reference.span`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PayloadItem {
    pub fact: String,
    pub reference: EvidenceRef,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observation {
    /// Coalescing key: a newer observation with the same (sender, task, key) supersedes.
    pub key: String,
    pub text: String,
    pub refs: Vec<EvidenceRef>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Finding {
    pub fact: String,
    /// Template text with exact extracted evidence.
    pub summary: String,
    pub refs: Vec<EvidenceRef>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRequest {
    pub fact: FactRequest,
    pub max_refs: u16,
    pub payload: Vec<PayloadItem>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceResponse {
    pub fact: String,
    pub refs: Vec<EvidenceRef>,
    /// Placeholders the responder could not resolve (empty refs because of missing context).
    pub unresolved: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Delegate {
    pub question: String,
    pub facts: Vec<FactRequest>,
    /// Remaining delegation depth the delegatee may use for sub-delegation.
    pub depth_budget: u8,
    pub payload: Vec<PayloadItem>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResultStatus {
    Completed,
    Partial,
    NotFound,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskResult {
    pub status: ResultStatus,
    pub summary: String,
    /// Fact keys the delegatee resolved (their evidence was sent as Findings).
    pub resolved: Vec<String>,
    /// Placeholders the delegatee could not resolve for its unresolved facts.
    pub unresolved: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Correction {
    pub fact: String,
    pub supersedes: ContentHash,
    pub replacement: Vec<EvidenceRef>,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cancel {
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ack {
    pub of: MessageId,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Progress {
    /// Coalescing key.
    pub key: String,
    pub permille: u16,
    pub note: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Body {
    Observation(Observation),
    Finding(Finding),
    EvidenceRequest(EvidenceRequest),
    EvidenceResponse(EvidenceResponse),
    Delegate(Delegate),
    Result(TaskResult),
    Correction(Correction),
    Cancel(Cancel),
    Ack(Ack),
    Progress(Progress),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyKind {
    Observation,
    Finding,
    EvidenceRequest,
    EvidenceResponse,
    Delegate,
    Result,
    Correction,
    Cancel,
    Ack,
    Progress,
}

impl BodyKind {
    pub const ALL: [BodyKind; 10] = [
        BodyKind::Observation,
        BodyKind::Finding,
        BodyKind::EvidenceRequest,
        BodyKind::EvidenceResponse,
        BodyKind::Delegate,
        BodyKind::Result,
        BodyKind::Correction,
        BodyKind::Cancel,
        BodyKind::Ack,
        BodyKind::Progress,
    ];

    pub fn name(self) -> &'static str {
        match self {
            BodyKind::Observation => "observation",
            BodyKind::Finding => "finding",
            BodyKind::EvidenceRequest => "evidence_request",
            BodyKind::EvidenceResponse => "evidence_response",
            BodyKind::Delegate => "delegate",
            BodyKind::Result => "result",
            BodyKind::Correction => "correction",
            BodyKind::Cancel => "cancel",
            BodyKind::Ack => "ack",
            BodyKind::Progress => "progress",
        }
    }
}

impl Body {
    /// The text a latent attached to this body rides beside, for the bodies that may carry one:
    /// what a teammate hands over or asks for (a finding, a delegation, a request, its answer, a
    /// subtask's result). `None` for every other body. Sender and receiver both use this rule.
    pub fn latent_text(&self) -> Option<&str> {
        match self {
            Body::Finding(f) => Some(&f.summary),
            Body::Delegate(d) => Some(&d.question),
            Body::EvidenceRequest(r) => Some(&r.fact.key),
            Body::EvidenceResponse(r) => Some(&r.fact),
            Body::Result(r) => Some(&r.summary),
            _ => None,
        }
    }

    pub fn kind(&self) -> BodyKind {
        match self {
            Body::Observation(_) => BodyKind::Observation,
            Body::Finding(_) => BodyKind::Finding,
            Body::EvidenceRequest(_) => BodyKind::EvidenceRequest,
            Body::EvidenceResponse(_) => BodyKind::EvidenceResponse,
            Body::Delegate(_) => BodyKind::Delegate,
            Body::Result(_) => BodyKind::Result,
            Body::Correction(_) => BodyKind::Correction,
            Body::Cancel(_) => BodyKind::Cancel,
            Body::Ack(_) => BodyKind::Ack,
            Body::Progress(_) => BodyKind::Progress,
        }
    }

    /// Supersedable bodies may be coalesced per (sender, task, key); every other body is
    /// required and is never dropped by the runtime.
    pub fn coalesce_key(&self) -> Option<&str> {
        match self {
            Body::Observation(o) => Some(&o.key),
            Body::Progress(p) => Some(&p.key),
            _ => None,
        }
    }

    pub fn refs(&self) -> &[EvidenceRef] {
        match self {
            Body::Observation(o) => &o.refs,
            Body::Finding(f) => &f.refs,
            Body::EvidenceResponse(r) => &r.refs,
            Body::Correction(c) => &c.replacement,
            _ => &[],
        }
    }

    /// Payload items attached to a request (`Delegate` / `EvidenceRequest`).
    pub fn payload(&self) -> &[PayloadItem] {
        match self {
            Body::Delegate(d) => &d.payload,
            Body::EvidenceRequest(r) => &r.payload,
            _ => &[],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Envelope {
    pub protocol_version: u16,
    pub id: MessageId,
    pub correlation: Option<MessageId>,
    pub task: TaskId,
    pub sender: AgentAddr,
    pub recipient: AgentId,
    pub origin_state: StateStamp,
    pub order: Ordering,
    pub sent_at_ms: u64,
    /// Drop instead of delivering after this wall-clock time (unix ms).
    pub expires_at_ms: Option<u64>,
    /// Task deadline the sender wants honoured (unix ms); informational for the receiver.
    pub deadline_ms: Option<u64>,
    pub body: Body,
    pub latent: Option<LatentPayload>,
}

/// Why a message or handshake was rejected. Returned to the sender; also counted in metrics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum RejectReason {
    #[error("protocol version mismatch: ours {ours}, theirs {theirs}")]
    ProtocolVersion { ours: u16, theirs: u16 },
    #[error("{what} too large: {actual} > {limit}")]
    TooLarge {
        what: String,
        limit: u64,
        actual: u64,
    },
    #[error("unknown recipient")]
    UnknownRecipient,
    /// The recipient was a dynamic agent its parent retired; ask someone else.
    #[error("recipient retired")]
    Retired,
    #[error("sender agent is not bound to the authenticated node")]
    UnboundSender,
    #[error("node not admitted")]
    NotAdmitted,
    #[error("message expired")]
    Expired,
    #[error("latent payloads are disabled on this node")]
    LatentDisabled,
    #[error("latent protocol revision mismatch: expected {expected}, got {got}")]
    LatentRevisionMismatch { expected: String, got: String },
    #[error("model revision mismatch")]
    ModelRevisionMismatch,
    #[error("invalid message: {0}")]
    Invalid(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeliveryStatus {
    Accepted,
    /// Already seen this message id; nothing was applied again.
    Duplicate,
    Rejected(RejectReason),
    /// Recipient inbox is full for this class of message; retry after the hint.
    Overloaded {
        retry_after_ms: u32,
    },
}

/// Advertised per-agent info used for routing and by the communication policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentDescriptor {
    pub agent: AgentId,
    pub node: NodeId,
    /// Free-text role (what the agent is, e.g. "orbital analyst"); never interpreted.
    pub role: String,
    /// What the runtime does with the agent's tasks (see [`Actor`]).
    pub actor: Actor,
    /// Coordinator this agent reports to (a coordinator assigns work to its direct
    /// reports); `None` for top-level agents.
    pub supervisor: Option<AgentId>,
    /// Topics the agent accepts delegated work for.
    pub responsibilities: Vec<String>,
    /// Topics its document shard covers (answerable by evidence lookup).
    pub holdings: Vec<String>,
    pub available: bool,
    /// Open tasks + inbox depth.
    pub load: u32,
}

/// Runtime actor kind of an agent. Workers search, look up, delegate by the communication
/// policy and report; coordinators own root tasks (or subtasks from their supervisor) and
/// assign facts / subtasks to their direct reports with explicit, scored coordination
/// candidates (docs/ARCHITECTURE.md, "Roles and hierarchy").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Actor {
    #[default]
    Worker,
    Coordinator,
}

impl Actor {
    pub fn name(self) -> &'static str {
        match self {
            Actor::Worker => "worker",
            Actor::Coordinator => "coordinator",
        }
    }
}

/// Requests an actor may initiate toward each recipient kind. Replies are constrained by
/// the request that was actually sent, not just by the two actors' kinds.
pub struct ActorProtocol {
    pub actor: Actor,
    pub to_worker: &'static [BodyKind],
    pub to_coordinator: &'static [BodyKind],
}

pub const ACTOR_PROTOCOLS: [ActorProtocol; 2] = [
    ActorProtocol {
        actor: Actor::Worker,
        to_worker: &[BodyKind::Delegate, BodyKind::EvidenceRequest],
        to_coordinator: &[],
    },
    ActorProtocol {
        actor: Actor::Coordinator,
        to_worker: &[BodyKind::Delegate, BodyKind::EvidenceRequest],
        to_coordinator: &[BodyKind::Delegate, BodyKind::EvidenceRequest],
    },
];

/// Legal responses to a particular request (a correction may arrive after completion).
pub fn reply_to(request: BodyKind, response: BodyKind) -> bool {
    match request {
        BodyKind::Delegate => matches!(
            response,
            BodyKind::Ack
                | BodyKind::Finding
                | BodyKind::Result
                | BodyKind::Correction
                | BodyKind::Progress
        ),
        BodyKind::EvidenceRequest => matches!(
            response,
            BodyKind::Ack | BodyKind::EvidenceResponse | BodyKind::Correction | BodyKind::Progress
        ),
        _ => false,
    }
}

/// Shape and actor-kind check before an envelope is sent or admitted. Stateful receipt
/// checks (the exact request, peer, subtask and fact) belong to the receiving agent.
pub fn check_actor_protocol(
    sender: Actor,
    recipient: Actor,
    envelope: &Envelope,
) -> Result<(), &'static str> {
    let kind = envelope.body.kind();
    if matches!(kind, BodyKind::Delegate | BodyKind::EvidenceRequest) {
        if envelope.correlation.is_some() {
            return Err("request has a correlation");
        }
        // Each hop spends one unit of the root's delegation depth, so a delegated subtask never
        // holds the root budget. A Delegate that claims it did not come from a runtime that
        // spends depth, and its receiver would otherwise trust it (issue #13).
        if let Body::Delegate(d) = &envelope.body
            && d.depth_budget >= crate::agent::ROOT_DEPTH_BUDGET
        {
            return Err("delegate claims the root delegation depth");
        }
        let rules = &ACTOR_PROTOCOLS[match sender {
            Actor::Worker => 0,
            Actor::Coordinator => 1,
        }];
        let allowed = match recipient {
            Actor::Worker => rules.to_worker,
            Actor::Coordinator => rules.to_coordinator,
        };
        return allowed
            .contains(&kind)
            .then_some(())
            .ok_or("actor cannot initiate request");
    }
    if kind == BodyKind::Observation {
        return envelope
            .correlation
            .is_none()
            .then_some(())
            .ok_or("observation has a correlation");
    }
    let Some(request) = envelope.correlation else {
        return Err("receipt, reply or control has no correlation");
    };
    if let Body::Ack(ack) = &envelope.body
        && ack.of != request
    {
        return Err("ack receipt does not match correlation");
    }
    Ok(())
}

/// `Progress::key` of a status request for a pending request (correlated to that request):
/// a coordinator's `ask_status`, or a worker runtime's probe of a silent request. Only the
/// request's owner gets an answer, a `Progress` whose key is [`PROGRESS_STATUS`].
pub const PROGRESS_STATUS_REQUEST: &str = "status_request";
/// `Progress::key` of status updates (progress notes and status replies).
pub const PROGRESS_STATUS: &str = "status";
/// `Progress::permille` of a status reply whose task is done: its reply (Findings and
/// `Result`, or `EvidenceResponse`) already went out before the status reply.
pub const PROGRESS_DONE_PERMILLE: u16 = 1000;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendSummary {
    pub kind: BackendKind,
    pub revisions: Revisions,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hello {
    pub protocol_version: u16,
    pub node: NodeId,
    pub backend: BackendSummary,
    pub agents: Vec<AgentDescriptor>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HelloReply {
    Welcome(Hello),
    Rejected(RejectReason),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Deliver {
    pub envelope: Arc<Envelope>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchArtifact {
    pub requester: AgentId,
    pub hash: ContentHash,
    /// Upper bound the requester will accept.
    pub max_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum FetchError {
    #[error("artifact not found")]
    NotFound,
    #[error("artifact too large: {size} > {limit}")]
    TooLarge { size: u64, limit: u64 },
    #[error("requester not admitted")]
    NotAdmitted,
}

/// Streamed response of `FetchArtifact`: `Start`, then `Data` chunks (each at most the
/// server's chunk limit) in order, then `End`; or a single `Error`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactChunk {
    Start { size: u64, media_type: String },
    Data(Vec<u8>),
    End,
    Error(FetchError),
}

#[rpc_requests(message = SwarmMessage)]
#[derive(Serialize, Deserialize, Debug)]
pub enum SwarmProtocol {
    /// Admission handshake: node id, protocol version, model revisions, agent descriptors.
    #[rpc(tx = oneshot::Sender<HelloReply>)]
    Hello(Hello),
    /// Targeted delivery of one envelope to one agent.
    #[rpc(tx = oneshot::Sender<DeliveryStatus>)]
    Deliver(Deliver),
    /// Bounded, chunked fetch of content-addressed artifact bytes.
    #[rpc(tx = mpsc::Sender<ArtifactChunk>)]
    FetchArtifact(FetchArtifact),
    /// Workload/operator control (assign tasks, inject document updates, cancel, status).
    /// Only accepted from the local process or configured controller endpoints.
    #[rpc(tx = oneshot::Sender<ControlReply>)]
    Control(ControlRequest),
    /// Stream of trigger-relevant runtime events (controllers only).
    #[rpc(tx = mpsc::Sender<ControlEvent>)]
    Subscribe(Subscribe),
}

pub type SwarmClient = irpc::Client<SwarmProtocol>;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlRequest {
    Assign {
        agent: AgentId,
        task: crate::task::TaskSpec,
    },
    /// Replace an assigned root task's question/facts/template ("changed question").
    UpdateTask {
        agent: AgentId,
        task: crate::task::TaskSpec,
    },
    UpdateDocument {
        shard: String,
        doc: String,
        text: String,
    },
    CancelTask {
        agent: AgentId,
        task: TaskId,
        reason: String,
    },
    Status,
    /// Checkpoint all agents and stop the node process.
    Shutdown,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ControlReply {
    Ok,
    Status(Box<NodeStatus>),
    Error(String),
    Rejected(RejectReason),
}

/// Durable view of a root task (rebuilt from the event log after a restart).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RootOutcome {
    pub agent: AgentId,
    pub task: TaskId,
    pub done: bool,
    pub cancelled: bool,
    pub answer: Option<String>,
    pub completions: u32,
}

/// What an agent recovered from disk at start.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryInfo {
    pub agent: AgentId,
    /// Offset of the checkpoint that was restored, if any.
    pub checkpoint_offset: Option<u64>,
    /// Why an existing checkpoint was refused (e.g. model revision mismatch).
    pub checkpoint_refused: Option<String>,
    pub replayed_events: u64,
    pub resent_messages: usize,
    pub reissued_tools: usize,
    pub reissued_fetches: usize,
    pub requeued_inbox: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeStatus {
    pub node: NodeId,
    pub name: String,
    pub agents: Vec<AgentId>,
    pub shards: Vec<String>,
    /// Every configured peer has answered Hello at least once.
    pub peers_ready: bool,
    /// Last Hello failure per peer not (yet) welcomed, e.g. a protocol version mismatch.
    pub peer_errors: Vec<String>,
    pub quiescent: bool,
    pub outcomes: Vec<RootOutcome>,
    pub reports: usize,
    pub duplicate_reports: usize,
    /// The node hit its configured inference budget and stopped deciding.
    pub budget_exhausted: bool,
    /// Communication policy the node's agents run.
    pub comm_policy: crate::policy::CommMode,
    /// Identifies this node process (changes on restart); control-event sequence numbers
    /// are per incarnation.
    pub incarnation: u64,
    /// Number of control events this incarnation has emitted (= next sequence number). A
    /// controller has seen everything once it processed events up to here.
    pub control_events: u64,
    pub recovery: Vec<RecoveryInfo>,
    pub metrics: crate::metrics::MetricsReport,
}

/// Subscription to control events. Without `resume` the stream starts at the node's
/// current sequence number; with it, events from `next` on are replayed first when the
/// incarnation matches (else from the first event of the current incarnation), so a
/// re-subscribing controller loses nothing the node still holds.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Subscribe {
    pub resume: Option<SubscribeResume>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubscribeResume {
    pub incarnation: u64,
    pub next: u64,
}

/// Compact, postcard-friendly subset of runtime events used for scenario triggers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlEvent {
    /// First item of every subscription: the events that follow have sequence numbers
    /// `next`, `next + 1`, ... within `incarnation`.
    Subscribed {
        incarnation: u64,
        next: u64,
    },
    FactKnown {
        agent: AgentId,
        fact: String,
    },
    EvidenceFetched {
        agent: AgentId,
        fact: String,
    },
    ToolStarted {
        agent: AgentId,
        task: TaskId,
        tool: String,
    },
    ToolAborted {
        agent: AgentId,
    },
    TaskCompleted {
        agent: AgentId,
        task: TaskId,
        root: bool,
    },
    TaskCancelled {
        agent: AgentId,
        task: TaskId,
    },
    CorrectionApplied {
        agent: AgentId,
    },
}
