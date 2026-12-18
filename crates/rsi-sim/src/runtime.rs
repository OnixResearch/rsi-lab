//! Exact Rust mirrors of `sim/runtime.py` and `swarm-core` types, IDs (`blake3`),
//! evidence labels, task/fact state types, ingest rendering, and postcard envelope sizing.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};

// ---------------------------------------------------------------------------- constants
pub const ROOT_DEPTH_BUDGET: u32 = 2;
pub const PROGRESS_TTL_MS: u64 = 10_000;
pub const DEFER_MS: u64 = 50;
pub const UNAVAILABLE_RETRY_MS: u64 = 200;
pub const MAX_EVENT_BYTES: usize = 16 * 1024;
pub const MAX_TEXT_BYTES: usize = 4 * 1024;
pub const MAX_ID_BYTES: usize = 160;
pub const MAX_ENVELOPE_BYTES: usize = 64 * 1024;
pub const MAX_FACTS: usize = 16;
pub const MAX_PAYLOAD_ITEMS: usize = 4;
pub const MAX_PAYLOAD_ITEM_BYTES: usize = 1024;
pub const MAX_ATTEMPTS_PER_PEER: usize = 2;
pub const MAX_TOTAL_ATTEMPTS_PER_PEER: usize = 12;
pub const REQUEST_TIMEOUT_MS: u64 = 5_000;
pub const MIN_ACK_TIMEOUT_MS: u64 = 100;
pub const ACK_TIMER_GRANULARITY_MS: u64 = 10;
pub const MIN_PROBE_DELAY_MS: u64 = 200;
pub const PROGRESS_STATUS_REQUEST: &str = "status_request";
pub const PROGRESS_STATUS: &str = "status";
pub const PROGRESS_DONE_PERMILLE: u64 = 1000;
pub const MAX_PACKET_EVIDENCE_BYTES: usize = 2048;
pub const MAX_MEMORY_BYTES: usize = 256;
pub const HEDGE_MARGIN: f32 = 0.25;
pub const MAX_REFS: u32 = 4;
pub const MAX_HITS: usize = 4;
pub const PROTOCOL_VERSION: u32 = 2;
pub const UNIX_BASE_MS: u64 = 1_790_000_000_000;

// ---------------------------------------------------------------------------- catalog
pub const WAIT: &str = "wait";
pub const DEFER: &str = "defer";
pub const SEARCH_LOCAL: &str = "search_local";
pub const REQUEST_INFORMATION: &str = "request_information";
pub const FETCH_EVIDENCE: &str = "fetch_evidence";
pub const SHARE_FINDING: &str = "share_finding";
pub const CANCEL_REDUNDANT: &str = "cancel_redundant";
pub const COMPLETE: &str = "complete";

pub const ALL_ACTIONS: &[&str] = &[
    WAIT,
    DEFER,
    SEARCH_LOCAL,
    REQUEST_INFORMATION,
    FETCH_EVIDENCE,
    SHARE_FINDING,
    CANCEL_REDUNDANT,
    COMPLETE,
];

pub const PACKET_TASK_ORIGIN: &str = "task.origin";
pub const PACKET_TASK_READY: &str = "task.ready";
pub const PACKET_AGENT_HOLDINGS: &str = "agent.holdings";
pub const PACKET_MEMORY: &str = "memory";
pub const PACKET_FACT_PREFIX: &str = "fact.";
pub const ARG_NEEDS: &str = "needs";

// Task / fact status constants (matching task.rs rendered names)
pub const OPEN: &str = "Open";
pub const PUBLISHING: &str = "Publishing";
pub const DONE: &str = "Done";
pub const CANCELLED: &str = "Cancelled";

pub const NOT_TRIED: &str = "NotTried";
pub const RUNNING: &str = "Running";
pub const FOUND: &str = "Found";
pub const NOT_FOUND: &str = "NotFound";
pub const ABORTED: &str = "Aborted";
pub const UNRESOLVED: &str = "Unresolved";

pub const SENT: &str = "Sent";
pub const ACKED: &str = "Acked";
pub const ANSWERED: &str = "Answered";
pub const SRC_NOT_FOUND: &str = "NotFound";
pub const SRC_UNRESOLVED: &str = "Unresolved";
pub const SRC_CANCELLED: &str = "Cancelled";
pub const FAILED: &str = "Failed";
pub const SRC_LOST: &str = "Lost";
pub const SRC_UNACKED: &str = "Unacked";
pub const SRC_STALLED: &str = "Stalled";

pub const COMPLETED: &str = "Completed";
pub const PARTIAL: &str = "Partial";
pub const RESULT_NOT_FOUND: &str = "NotFound";

pub const ROOT: &str = "root";
pub const DELEGATED: &str = "delegated";
pub const LOOKUP: &str = "lookup";
pub const CORRECTION: &str = "correction";

pub const FS_KNOWN: &str = "known";
pub const FS_FETCHING: &str = "fetching";
pub const FS_KNOWN_UNFETCHED: &str = "known_unfetched";
pub const FS_SEARCHING: &str = "searching_local";
pub const FS_WAITING: &str = "waiting_remote";
pub const FS_NOT_FOUND_LOCAL: &str = "not_found_local";
pub const FS_UNAVAILABLE: &str = "unavailable";
pub const FS_MISSING: &str = "missing";

// ---------------------------------------------------------------------------- canonical JSON / hashes
pub fn sort_json_keys(v: Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, val) in map {
                sorted.insert(k, sort_json_keys(val));
            }
            let mut out = Map::new();
            for (k, val) in sorted {
                out.insert(k, val);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(sort_json_keys).collect()),
        other => other,
    }
}

pub fn canonical_bytes(v: &Value) -> Vec<u8> {
    let sorted = sort_json_keys(v.clone());
    serde_json::to_vec(&sorted).expect("Value serializes to canonical JSON")
}

pub fn sha256_hex(data: &[u8]) -> String {
    let d = Sha256::digest(data);
    hex_encode(&d)
}

pub fn digest_json(v: &Value) -> String {
    sha256_hex(&canonical_bytes(v))
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

// ---------------------------------------------------------------------------- text helpers
pub fn truncate(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

pub fn escape_quoted(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

pub fn rust_debug_str(s: &str) -> String {
    format!("{s:?}")
}

pub fn debug_args(args: &BTreeMap<String, String>) -> String {
    if args.is_empty() {
        return "{}".to_string();
    }
    let inner: Vec<String> = args.iter().map(|(k, v)| format!("{k:?}: {v:?}")).collect();
    format!("{{{}}}", inner.join(", "))
}

// ---------------------------------------------------------------------------- ids and hashes
pub fn message_id(sender: &str, epoch: u64, seq: u64) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"swarm-msg-id\0");
    hasher.update(sender.as_bytes());
    hasher.update(b"\0");
    hasher.update(&epoch.to_le_bytes());
    hasher.update(&seq.to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest.as_bytes()[..16]);
    out
}

pub fn msg_short(mid: &[u8; 16]) -> String {
    hex_encode(&mid[..4])
}

pub fn content_hash(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

pub fn hash_short(h: &[u8; 32]) -> String {
    hex_encode(&h[..6])
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EvidenceRef {
    pub hash: [u8; 32],
    pub size: usize,
    pub media_type: String,
    pub agent: String,
    pub shard: String,
    pub doc: String,
    pub span: Option<(usize, usize)>,
}

impl EvidenceRef {
    pub fn label(&self) -> String {
        if let Some((s, e)) = self.span {
            format!(
                "{}@{}/{}[{}..{}]",
                hash_short(&self.hash),
                self.shard,
                self.doc,
                s,
                e
            )
        } else {
            format!("{}@{}/{}", hash_short(&self.hash), self.shard, self.doc)
        }
    }
}

// ---------------------------------------------------------------------------- shard search (artifacts.rs)
pub fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(cur.to_ascii_lowercase());
            cur.clear();
        }
    }
    if !cur.is_empty() {
        out.push(cur.to_ascii_lowercase());
    }
    out
}

/// `artifacts.rs` `sentences()`: byte spans split after `.` `!` `?` `\n`, whitespace-trimmed.
pub fn sentences(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let mut raw = Vec::new();
    let mut start = 0usize;
    for (i, &x) in b.iter().enumerate() {
        if matches!(x, b'.' | b'!' | b'?' | b'\n') {
            raw.push((start, i + 1));
            start = i + 1;
        }
    }
    if start < b.len() {
        raw.push((start, b.len()));
    }
    let mut out = Vec::new();
    for (s, e) in raw {
        let seg = &text[s..e];
        let trimmed_start = seg.trim_start();
        let lead_b = seg.len() - trimmed_start.len();
        let trimmed_end = seg.trim_end();
        let trail_b = seg.len() - trimmed_end.len();
        if e.saturating_sub(trail_b) > s + lead_b {
            out.push((s + lead_b, e - trail_b));
        }
    }
    out
}

pub fn extract_value(after: &str, before: &str, text: &str) -> Option<String> {
    let i = text.find(after)?;
    let start = i + after.len();
    let j = text[start..].find(before)?;
    let val = text[start..start + j].trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

pub type ShardDoc = ([u8; 32], String, String);

pub fn find_value(docs: &BTreeMap<String, ShardDoc>, after: &str, before: &str) -> Option<String> {
    for (_, _, text) in docs.values() {
        for (s, e) in sentences(text) {
            if let Some(v) = extract_value(after, before, &text[s..e]) {
                return Some(v);
            }
        }
    }
    None
}

pub fn resolve_query<F>(fact: &FactSpec, mut value_of: F) -> (Option<String>, Vec<String>)
where
    F: FnMut(&(String, String, String)) -> Option<String>,
{
    let mut query = fact.query.clone();
    let mut missing = Vec::new();
    for need in &fact.needs {
        match value_of(need) {
            None => missing.push(need.0.clone()),
            Some(v) => {
                query = query.replace(&format!("{{{}}}", need.0), &v);
            }
        }
    }
    if missing.is_empty() {
        (Some(query), Vec::new())
    } else {
        (None, missing)
    }
}

pub fn search_documents(
    owner: &str,
    shard: &str,
    docs: &BTreeMap<String, ShardDoc>,
    query: &str,
    max_hits: usize,
) -> Vec<(EvidenceRef, String)> {
    let terms = words(query);
    if terms.is_empty() {
        return Vec::new();
    }
    let mut hits = Vec::new();
    for (doc_id, (h, media, text)) in docs {
        let byte_len = text.len();
        for (s, e) in sentences(text) {
            let sent = &text[s..e];
            let sent_words = words(sent);
            if terms.iter().all(|t| sent_words.contains(t)) {
                hits.push((
                    EvidenceRef {
                        hash: *h,
                        size: byte_len,
                        media_type: media.clone(),
                        agent: owner.to_string(),
                        shard: shard.to_string(),
                        doc: doc_id.clone(),
                        span: Some((s, e)),
                    },
                    sent.to_string(),
                ));
                if hits.len() >= max_hits {
                    return hits;
                }
            }
        }
    }
    hits
}

pub fn extract_span(r: &EvidenceRef, data: &[u8]) -> (bool, String) {
    if data.len() != r.size {
        return (
            false,
            format!("size mismatch: {} != {}", data.len(), r.size),
        );
    }
    if content_hash(data) != r.hash {
        return (false, "content hash mismatch".to_string());
    }
    let (s, e) = r.span.unwrap_or((0, data.len()));
    if !(s <= e && e <= data.len()) {
        return (false, "span out of bounds".to_string());
    }
    match std::str::from_utf8(&data[s..e]) {
        Ok(text) => (true, text.to_string()),
        Err(_) => (false, "span is not valid utf-8".to_string()),
    }
}

// ---------------------------------------------------------------------------- task model (task.rs)
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FactSpec {
    pub key: String,
    pub topic: String,
    pub query: String,
    pub max_sources: u8,
    pub needs: Vec<(String, String, String)>,
}

impl FactSpec {
    pub fn request(&self) -> Self {
        Self {
            key: self.key.clone(),
            topic: self.topic.clone(),
            query: self.query.clone(),
            max_sources: 1,
            needs: self.needs.clone(),
        }
    }

    pub fn ident(&self) -> (&str, &str, &str, &[(String, String, String)]) {
        (&self.key, &self.topic, &self.query, &self.needs)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PayloadItem {
    pub fact: String,
    pub reference: EvidenceRef,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub request: [u8; 16],
    pub to: String,
    pub kind: String,
    pub subtask: String,
    pub state: String,
}

impl Source {
    pub fn pending(&self) -> bool {
        matches!(self.state.as_str(), SENT | ACKED | SRC_STALLED)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Evidence {
    pub reference: EvidenceRef,
    pub text: Option<String>,
    pub sender: String,
}

#[derive(Debug, Clone)]
pub struct FactState {
    pub spec: FactSpec,
    pub evidence: Option<Evidence>,
    pub local: String,
    pub sources: Vec<Source>,
    pub remote_exhausted: bool,
    pub shared: bool,
    pub fetching: bool,
    pub unresolved: Vec<String>,
    pub search_updates: u64,
}

impl FactState {
    pub fn new(spec: FactSpec) -> Self {
        Self {
            spec,
            evidence: None,
            local: NOT_TRIED.to_string(),
            sources: Vec::new(),
            remote_exhausted: false,
            shared: false,
            fetching: false,
            unresolved: Vec::new(),
            search_updates: 0,
        }
    }

    pub fn key(&self) -> &str {
        &self.spec.key
    }

    pub fn pending_sources(&self) -> bool {
        self.sources.iter().any(Source::pending)
    }

    pub fn asked_peers(&self) -> Vec<String> {
        self.sources
            .iter()
            .filter(|s| {
                !matches!(
                    s.state.as_str(),
                    FAILED | SRC_UNRESOLVED | SRC_LOST | SRC_UNACKED
                ) || self.sources.iter().filter(|o| o.to == s.to).count()
                    >= MAX_TOTAL_ATTEMPTS_PER_PEER
                    || self
                        .sources
                        .iter()
                        .filter(|o| {
                            o.to == s.to && matches!(o.state.as_str(), FAILED | SRC_UNRESOLVED)
                        })
                        .count()
                        >= MAX_ATTEMPTS_PER_PEER
            })
            .map(|s| s.to.clone())
            .collect()
    }

    pub fn has_pending_work(&self) -> bool {
        self.local == RUNNING || self.pending_sources() || self.fetching
    }

    pub fn status(&self) -> &'static str {
        if let Some(ev) = &self.evidence {
            if ev.text.is_some() {
                return FS_KNOWN;
            }
            return if self.fetching {
                FS_FETCHING
            } else {
                FS_KNOWN_UNFETCHED
            };
        }
        if self.local == RUNNING {
            return FS_SEARCHING;
        }
        if self.pending_sources() {
            return FS_WAITING;
        }
        if self.remote_exhausted {
            return FS_UNAVAILABLE;
        }
        if matches!(self.local.as_str(), NOT_FOUND | UNRESOLVED | ABORTED)
            && self.sources.is_empty()
        {
            return FS_NOT_FOUND_LOCAL;
        }
        FS_MISSING
    }
}

#[derive(Debug, Clone)]
pub struct Origin {
    pub kind: String,
    pub peer: Option<String>,
    pub request: Option<[u8; 16]>,
    pub their_task: Option<String>,
    pub supersedes: Option<[u8; 32]>,
}

impl Origin {
    pub fn root() -> Self {
        Self {
            kind: ROOT.to_string(),
            peer: None,
            request: None,
            their_task: None,
            supersedes: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Task {
    pub id: String,
    pub origin: Origin,
    pub question: String,
    pub answer_template: String,
    pub facts: Vec<FactState>,
    pub context: Vec<PayloadItem>,
    pub status: String,
    pub result: Option<String>,
    pub material: u64,
    pub depth_budget: u32,
    pub completions: u64,
}

impl Task {
    pub fn new(
        id: String,
        origin: Origin,
        question: String,
        answer_template: String,
        facts: Vec<FactSpec>,
        depth_budget: u32,
    ) -> Self {
        Self {
            id,
            origin,
            question,
            answer_template,
            facts: facts.into_iter().map(FactState::new).collect(),
            context: Vec::new(),
            status: OPEN.to_string(),
            result: None,
            material: 0,
            depth_budget,
            completions: 0,
        }
    }

    pub fn fact_index(&self, key: &str) -> Option<usize> {
        self.facts.iter().position(|f| f.spec.key == key)
    }

    pub fn is_open(&self) -> bool {
        self.status == OPEN
    }

    pub fn local_search_allowed(&self, i: usize) -> bool {
        let f = &self.facts[i];
        if f.local == NOT_TRIED {
            return true;
        }
        if f.local == UNRESOLVED {
            let held: HashSet<String> = self.held_items().into_iter().map(|h| h.fact).collect();
            return f.unresolved.iter().all(|k| held.contains(k));
        }
        false
    }

    pub fn held_items(&self) -> Vec<PayloadItem> {
        let mut out: Vec<PayloadItem> = self
            .facts
            .iter()
            .filter_map(|f| {
                let ev = f.evidence.as_ref()?;
                let text = ev.text.as_ref()?;
                Some(PayloadItem {
                    fact: f.spec.key.clone(),
                    reference: ev.reference.clone(),
                    text: text.clone(),
                })
            })
            .collect();
        for c in &self.context {
            if out.iter().all(|o| o.fact != c.fact) {
                out.push(c.clone());
            }
        }
        out
    }

    pub fn unresolved(&self) -> Vec<String> {
        let mut out = Vec::new();
        for f in &self.facts {
            if f.evidence.is_none() {
                for k in &f.unresolved {
                    if !out.contains(k) {
                        out.push(k.clone());
                    }
                }
            }
        }
        out
    }

    pub fn ready(&self) -> bool {
        self.facts.iter().all(|f| f.status() == FS_KNOWN)
    }

    pub fn has_pending_work(&self) -> bool {
        self.facts.iter().any(FactState::has_pending_work)
    }

    pub fn result_status(&self) -> &'static str {
        let known = self.facts.iter().filter(|f| f.status() == FS_KNOWN).count();
        if known == self.facts.len() {
            COMPLETED
        } else if known == 0 {
            RESULT_NOT_FOUND
        } else {
            PARTIAL
        }
    }

    pub fn render_answer(&self) -> String {
        let mut out = self.answer_template.clone();
        for f in &self.facts {
            let value = match &f.evidence {
                Some(ev) if ev.text.is_some() => ev.text.as_deref().unwrap().to_string(),
                _ => format!("[missing: {}]", f.spec.key),
            };
            out = out.replace(&format!("{{{}}}", f.spec.key), &value);
        }
        out
    }
}

pub fn task_root(task_id: &str) -> &str {
    task_id.split('/').next().unwrap_or(task_id)
}

// ---------------------------------------------------------------------------- message bodies
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Body {
    Observation {
        key: String,
        text: String,
        refs: Vec<EvidenceRef>,
    },
    Finding {
        fact: String,
        summary: String,
        refs: Vec<EvidenceRef>,
    },
    EvidenceRequest {
        fact: FactSpec,
        max_refs: u32,
        payload: Vec<PayloadItem>,
    },
    EvidenceResponse {
        fact: String,
        refs: Vec<EvidenceRef>,
        unresolved: Vec<String>,
    },
    Delegate {
        question: String,
        facts: Vec<FactSpec>,
        depth_budget: u32,
        payload: Vec<PayloadItem>,
    },
    Result {
        status: String,
        summary: String,
        resolved: Vec<String>,
        unresolved: Vec<String>,
    },
    Correction {
        fact: String,
        supersedes: [u8; 32],
        replacement: Vec<EvidenceRef>,
        reason: String,
    },
    Cancel {
        reason: String,
    },
    Ack {
        of: [u8; 16],
    },
    Progress {
        key: String,
        permille: u64,
        note: String,
    },
}

impl Body {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Observation { .. } => "observation",
            Self::Finding { .. } => "finding",
            Self::EvidenceRequest { .. } => "evidence_request",
            Self::EvidenceResponse { .. } => "evidence_response",
            Self::Delegate { .. } => "delegate",
            Self::Result { .. } => "result",
            Self::Correction { .. } => "correction",
            Self::Cancel { .. } => "cancel",
            Self::Ack { .. } => "ack",
            Self::Progress { .. } => "progress",
        }
    }

    pub fn kind_index(&self) -> u64 {
        match self {
            Self::Observation { .. } => 0,
            Self::Finding { .. } => 1,
            Self::EvidenceRequest { .. } => 2,
            Self::EvidenceResponse { .. } => 3,
            Self::Delegate { .. } => 4,
            Self::Result { .. } => 5,
            Self::Correction { .. } => 6,
            Self::Cancel { .. } => 7,
            Self::Ack { .. } => 8,
            Self::Progress { .. } => 9,
        }
    }

    pub fn payload(&self) -> &[PayloadItem] {
        match self {
            Self::Delegate { payload, .. } | Self::EvidenceRequest { payload, .. } => payload,
            _ => &[],
        }
    }

    pub fn refs(&self) -> &[EvidenceRef] {
        match self {
            Self::Observation { refs, .. }
            | Self::Finding { refs, .. }
            | Self::EvidenceResponse { refs, .. } => refs,
            Self::Correction { replacement, .. } => replacement,
            _ => &[],
        }
    }

    pub fn detail(&self) -> String {
        match self {
            Self::Observation { text, .. } => text.clone(),
            Self::Finding { summary, .. } => summary.clone(),
            Self::EvidenceRequest { fact, payload, .. } => {
                format!(
                    "needs {} ({}){}",
                    fact.key,
                    fact.query,
                    render_payload(payload)
                )
            }
            Self::EvidenceResponse {
                fact,
                refs,
                unresolved,
            } => format!(
                "{} refs for {}{}",
                refs.len(),
                fact,
                render_unresolved(unresolved)
            ),
            Self::Delegate {
                question, payload, ..
            } => format!("{question}{}", render_payload(payload)),
            Self::Result {
                status,
                summary,
                unresolved,
                ..
            } => format!("{status}: {summary}{}", render_unresolved(unresolved)),
            Self::Correction { fact, reason, .. } => format!("{fact} corrected: {reason}"),
            Self::Cancel { reason } => reason.clone(),
            Self::Ack { of } => format!("ack {}", msg_short(of)),
            Self::Progress { note, .. } => note.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Envelope {
    pub id: [u8; 16],
    pub correlation: Option<[u8; 16]>,
    pub task: String,
    pub sender: String,
    pub recipient: String,
    pub origin_epoch: u64,
    pub origin_offset: u64,
    pub seq: u64,
    pub lamport: u64,
    pub sent_at_ms: u64,
    pub expires_at_ms: Option<u64>,
    pub body: Body,
}

// ---------------------------------------------------------------------------- postcard sizes
fn vsz(n: u64) -> usize {
    if n < 0x80 {
        1
    } else {
        ((u64::BITS - n.leading_zeros()) as usize).div_ceil(7)
    }
}

fn ssz(s: &str) -> usize {
    let n = s.len();
    vsz(n as u64) + n
}

fn ref_size(r: &EvidenceRef) -> usize {
    let span = match r.span {
        Some((s, e)) => 1 + vsz(s as u64) + vsz(e as u64),
        None => 1,
    };
    32 + vsz(r.size as u64)
        + ssz(&r.media_type)
        + 32
        + ssz(&r.agent)
        + ssz(&r.shard)
        + ssz(&r.doc)
        + span
}

fn refs_size(refs: &[EvidenceRef]) -> usize {
    vsz(refs.len() as u64) + refs.iter().map(ref_size).sum::<usize>()
}

fn fact_req_size(f: &FactSpec) -> usize {
    ssz(&f.key)
        + ssz(&f.topic)
        + ssz(&f.query)
        + vsz(f.needs.len() as u64)
        + f.needs
            .iter()
            .map(|(n, a, b)| ssz(n) + ssz(a) + ssz(b))
            .sum::<usize>()
}

fn payload_size(items: &[PayloadItem]) -> usize {
    vsz(items.len() as u64)
        + items
            .iter()
            .map(|p| ssz(&p.fact) + ref_size(&p.reference) + ssz(&p.text))
            .sum::<usize>()
}

fn keys_size(keys: &[String]) -> usize {
    vsz(keys.len() as u64) + keys.iter().map(|k| ssz(k)).sum::<usize>()
}

fn result_status_index(status: &str) -> u64 {
    match status {
        COMPLETED => 0,
        PARTIAL => 1,
        RESULT_NOT_FOUND => 2,
        _ => 2,
    }
}

pub fn body_size(b: &Body) -> usize {
    let n = vsz(b.kind_index());
    match b {
        Body::Observation { key, text, refs } => n + ssz(key) + ssz(text) + refs_size(refs),
        Body::Finding {
            fact,
            summary,
            refs,
        } => n + ssz(fact) + ssz(summary) + refs_size(refs),
        Body::EvidenceRequest {
            fact,
            max_refs,
            payload,
        } => n + fact_req_size(fact) + vsz(u64::from(*max_refs)) + payload_size(payload),
        Body::EvidenceResponse {
            fact,
            refs,
            unresolved,
        } => n + ssz(fact) + refs_size(refs) + keys_size(unresolved),
        Body::Delegate {
            question,
            facts,
            payload,
            ..
        } => {
            n + ssz(question)
                + vsz(facts.len() as u64)
                + facts.iter().map(fact_req_size).sum::<usize>()
                + 1
                + payload_size(payload)
        }
        Body::Result {
            status,
            summary,
            resolved,
            unresolved,
        } => {
            n + vsz(result_status_index(status))
                + ssz(summary)
                + keys_size(resolved)
                + keys_size(unresolved)
        }
        Body::Correction {
            fact,
            replacement,
            reason,
            ..
        } => n + ssz(fact) + 32 + refs_size(replacement) + ssz(reason),
        Body::Cancel { reason } => n + ssz(reason),
        Body::Ack { .. } => n + 16,
        Body::Progress {
            key,
            permille,
            note,
        } => n + ssz(key) + vsz(*permille) + ssz(note),
    }
}

pub fn envelope_size(e: &Envelope) -> usize {
    1 + 16
        + if e.correlation.is_some() { 17 } else { 1 }
        + ssz(&e.task)
        + ssz(&e.sender)
        + 32
        + ssz(&e.recipient)
        + vsz(e.origin_epoch)
        + vsz(e.origin_offset)
        + vsz(e.seq)
        + vsz(e.lamport)
        + vsz(e.sent_at_ms)
        + match e.expires_at_ms {
            Some(exp) => 1 + vsz(exp),
            None => 1,
        }
        + 1
        + body_size(&e.body)
        + 1
}

pub fn envelope_problem(e: &Envelope) -> Option<&'static str> {
    let mut ids: Vec<&str> = vec![&e.task, &e.sender, &e.recipient];
    let mut texts: Vec<&str> = Vec::new();
    fn push_fact<'a>(x: &'a FactSpec, ids: &mut Vec<&'a str>, texts: &mut Vec<&'a str>) {
        ids.push(&x.key);
        ids.push(&x.topic);
        for (n, a, b) in &x.needs {
            ids.push(n);
            ids.push(a);
            ids.push(b);
        }
        texts.push(&x.query);
    }

    match &e.body {
        Body::Finding { fact, summary, .. } => {
            ids.push(fact);
            texts.push(summary);
        }
        Body::EvidenceRequest { fact, .. } => {
            push_fact(fact, &mut ids, &mut texts);
            if fact.needs.len() > MAX_FACTS {
                return Some("too many needs");
            }
        }
        Body::EvidenceResponse {
            fact, unresolved, ..
        } => {
            ids.push(fact);
            for u in unresolved {
                ids.push(u);
            }
            if unresolved.len() > MAX_FACTS {
                return Some("too many keys");
            }
        }
        Body::Delegate {
            question, facts, ..
        } => {
            texts.push(question);
            if facts.len() > MAX_FACTS {
                return Some("too many facts");
            }
            for x in facts {
                push_fact(x, &mut ids, &mut texts);
            }
        }
        Body::Result {
            summary,
            resolved,
            unresolved,
            ..
        } => {
            texts.push(summary);
            for k in resolved {
                ids.push(k);
            }
            for k in unresolved {
                ids.push(k);
            }
            if resolved.len() > MAX_FACTS || unresolved.len() > MAX_FACTS {
                return Some("too many keys");
            }
        }
        Body::Correction { fact, reason, .. } => {
            ids.push(fact);
            texts.push(reason);
        }
        Body::Cancel { reason } => {
            texts.push(reason);
        }
        Body::Progress { key, note, .. } => {
            ids.push(key);
            texts.push(note);
        }
        Body::Observation { .. } | Body::Ack { .. } => {}
    }

    for s in ids {
        if s.len() > MAX_ID_BYTES {
            return Some("id too large");
        }
    }
    for s in texts {
        if s.len() > MAX_TEXT_BYTES {
            return Some("text too large");
        }
    }
    let items = e.body.payload();
    if items.len() > MAX_PAYLOAD_ITEMS {
        return Some("too many payload items");
    }
    for p in items {
        let tb = p.text.len();
        if p.fact.len() > MAX_ID_BYTES || tb > MAX_PAYLOAD_ITEM_BYTES {
            return Some("payload item too large");
        }
        match p.reference.span {
            Some((s, en)) if en.saturating_sub(s) == tb => {}
            _ => return Some("payload item text is not the exact referenced span"),
        }
    }
    for r in e
        .body
        .refs()
        .iter()
        .chain(items.iter().map(|p| &p.reference))
    {
        for s in [&r.media_type, &r.shard, &r.doc, &r.agent] {
            if s.len() > MAX_ID_BYTES {
                return Some("id too large");
            }
        }
    }
    if envelope_size(e) > MAX_ENVELOPE_BYTES {
        return Some("envelope too large");
    }
    None
}

// ---------------------------------------------------------------------------- tool output & ingest rendering
#[derive(Debug, Clone)]
pub enum ToolOutput {
    Hits(Vec<(EvidenceRef, String)>),
    Unresolved(Vec<String>),
    StaleRevision,
    Published(bool),
    Failed(String),
}

pub fn render_assigned(task_id: &str, question: &str, keys: &[String]) -> (String, String) {
    (
        "task.assigned".to_string(),
        format!(
            "task {task_id} assigned: {question} needs {}",
            keys.join(", ")
        ),
    )
}

pub fn render_task_updated(task_id: &str, question: &str, keys: &[String]) -> (String, String) {
    (
        "task.updated".to_string(),
        format!(
            "task {task_id} changed: {question} needs {}",
            keys.join(", ")
        ),
    )
}

pub fn render_received(env: &Envelope) -> (String, String) {
    (
        format!("msg.{}", env.body.kind()),
        format!(
            "from {} task {}: {}",
            env.sender,
            env.task,
            env.body.detail()
        ),
    )
}

pub fn render_committed(
    task_id: &str,
    kind: &str,
    args: &BTreeMap<String, String>,
) -> (String, String) {
    (
        "decision".to_string(),
        format!("task {task_id}: chose {kind} {}", debug_args(args)),
    )
}

pub fn render_delivery(msg: &[u8; 16], to: &str, status: &str) -> (String, String) {
    (
        "delivery".to_string(),
        format!("{} to {to}: {status}", msg_short(msg)),
    )
}

pub fn render_payload(items: &[PayloadItem]) -> String {
    let mut out = String::new();
    for p in items {
        out.push_str(&format!(
            " [payload {}: \"{}\" {}]",
            escape_quoted(&p.fact),
            escape_quoted(&p.text),
            escape_quoted(&p.reference.label())
        ));
    }
    out
}

pub fn render_unresolved(keys: &[String]) -> String {
    if keys.is_empty() {
        String::new()
    } else {
        format!(" (unresolved placeholders: {})", keys.join(", "))
    }
}

pub fn render_tool_done(
    task_id: &str,
    fact: Option<&str>,
    output: &ToolOutput,
) -> (String, String) {
    let f = fact.unwrap_or("-");
    match output {
        ToolOutput::Hits(hits) => {
            let first = hits.first().map(|h| h.1.as_str()).unwrap_or("");
            (
                "tool.done".to_string(),
                format!("task {task_id} fact {f}: {} hits {first}", hits.len()),
            )
        }
        ToolOutput::Unresolved(missing) => (
            "tool.done".to_string(),
            format!(
                "task {task_id} fact {f}: unresolved placeholders {}",
                missing.join(", ")
            ),
        ),
        ToolOutput::StaleRevision => (
            "tool.done".to_string(),
            format!("task {task_id}: StaleRevision"),
        ),
        ToolOutput::Published(first_time) => (
            "tool.done".to_string(),
            format!(
                "task {task_id}: Published {{ first_time: {} }}",
                if *first_time { "true" } else { "false" }
            ),
        ),
        ToolOutput::Failed(msg) => (
            "tool.done".to_string(),
            format!("task {task_id}: Failed({})", rust_debug_str(msg)),
        ),
    }
}

pub fn render_tool_aborted(task_id: &str, fact: Option<&str>) -> (String, String) {
    (
        "tool.aborted".to_string(),
        format!("task {task_id} fact {}", fact.unwrap_or("-")),
    )
}

pub fn render_fetched(task_id: &str, fact: &str, ok: bool, text: &str) -> (String, String) {
    let body = if ok {
        format!("task {task_id} fact {fact}: {text}")
    } else {
        format!("task {task_id} fact {fact}: fetch failed {text}")
    };
    ("evidence".to_string(), body)
}

pub fn render_doc_updated(shard: &str, doc: &str) -> (String, String) {
    ("doc.updated".to_string(), format!("{shard}/{doc} updated"))
}

pub fn render_cancel(task_id: &str, reason: &str) -> (String, String) {
    (
        "task.cancel".to_string(),
        format!("task {task_id}: {reason}"),
    )
}

pub fn render_request_timeout(task_id: &str, fact: &str, request: &[u8; 16]) -> (String, String) {
    (
        "request.timeout".to_string(),
        format!(
            "task {task_id} fact {fact}: no reply to {}",
            msg_short(request)
        ),
    )
}

// ---------------------------------------------------------------------------- TaskSpec
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioValueRule {
    pub after: String,
    pub before: String,
}

#[derive(Debug, Clone)]
pub struct TaskSpec {
    pub id: String,
    pub question: String,
    pub facts: Vec<FactSpec>,
    pub answer_template: String,
}

impl TaskSpec {
    pub fn from_scenario_task(t: &Value) -> Self {
        let facts_arr = t["facts"].as_array().cloned().unwrap_or_default();
        let mut rules: BTreeMap<String, (String, String)> = BTreeMap::new();
        for f in &facts_arr {
            if let Some(val) = f.get("value").and_then(|v| v.as_object())
                && let (Some(k), Some(a), Some(b)) = (
                    f.get("key").and_then(|v| v.as_str()),
                    val.get("after").and_then(|v| v.as_str()),
                    val.get("before").and_then(|v| v.as_str()),
                )
            {
                rules.insert(k.to_string(), (a.to_string(), b.to_string()));
            }
        }
        let specs = facts_arr
            .iter()
            .map(|f| {
                let needs = f
                    .get("needs")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|n| n.as_str())
                            .filter_map(|n| {
                                rules
                                    .get(n)
                                    .map(|(a, b)| (n.to_string(), a.clone(), b.clone()))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                FactSpec {
                    key: f["key"].as_str().unwrap_or("").to_string(),
                    topic: f["topic"].as_str().unwrap_or("").to_string(),
                    query: f["query"].as_str().unwrap_or("").to_string(),
                    max_sources: f.get("max_sources").and_then(|v| v.as_u64()).unwrap_or(1) as u8,
                    needs,
                }
            })
            .collect();
        Self {
            id: t["id"].as_str().unwrap_or("").to_string(),
            question: t["question"].as_str().unwrap_or("").to_string(),
            facts: specs,
            answer_template: t["answer_template"].as_str().unwrap_or("").to_string(),
        }
    }
}
