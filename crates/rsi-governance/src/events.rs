//! Append-only, tamper-evident hash-chained Campaign event recorder aligned with
//! `OnixResearch/campaign` (`campaign-core`) and `python/src/rwkv_clm_adapter/editgate/campaign_events.py`.
//!
//! Guarantees bit-for-bit SHA-256 hash-chain parity with Python's `derive_event_hash` and
//! `derive_state_hash`, including enforced `STOP` (`StopAccepted`) and terminal `CLOSED`
//! (`CampaignClosed`) preflight guards.

use crate::stats::{CampaignLedger, ErrorController};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use thiserror::Error;

pub const SCHEMA_VERSION: &str = "rwkv-clm-campaign-events/1";
pub const HASH_ALGORITHM: &str = "sha256";
const EVENT_DOMAIN: &[u8] = b"onix.campaign.event.v1\x00";
const STATE_DOMAIN: &[u8] = b"onix.campaign.state.v1\x00";

/// Event kinds aligned with `campaign-core::model::events::ControlEventKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ControlEventKind {
    CampaignAdmitted,
    CandidatesAdmitted,
    GuidanceAdmitted,
    SelectionPublished,
    ResultObserved,
    UnobservedClosed,
    CandidateRetired,
    CandidatesPruned,
    StopAccepted,
    StopOverridden,
    CampaignClosed,
}

impl ControlEventKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CampaignAdmitted => "CampaignAdmitted",
            Self::CandidatesAdmitted => "CandidatesAdmitted",
            Self::GuidanceAdmitted => "GuidanceAdmitted",
            Self::SelectionPublished => "SelectionPublished",
            Self::ResultObserved => "ResultObserved",
            Self::UnobservedClosed => "UnobservedClosed",
            Self::CandidateRetired => "CandidateRetired",
            Self::CandidatesPruned => "CandidatesPruned",
            Self::StopAccepted => "StopAccepted",
            Self::StopOverridden => "StopOverridden",
            Self::CampaignClosed => "CampaignClosed",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "CampaignAdmitted" => Some(Self::CampaignAdmitted),
            "CandidatesAdmitted" => Some(Self::CandidatesAdmitted),
            "GuidanceAdmitted" => Some(Self::GuidanceAdmitted),
            "SelectionPublished" => Some(Self::SelectionPublished),
            "ResultObserved" => Some(Self::ResultObserved),
            "UnobservedClosed" => Some(Self::UnobservedClosed),
            "CandidateRetired" => Some(Self::CandidateRetired),
            "CandidatesPruned" => Some(Self::CandidatesPruned),
            "StopAccepted" => Some(Self::StopAccepted),
            "StopOverridden" => Some(Self::StopOverridden),
            "CampaignClosed" => Some(Self::CampaignClosed),
            _ => None,
        }
    }
}

/// Stop reasons aligned with `campaign-core::model::stopping::StopReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StopReason {
    FrontierExhausted,
    BudgetExhausted,
    ConsumerRequested,
    PolicyRequested,
    SelectionLimitReached,
    ControlEventLimitReached,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FrontierExhausted => "FrontierExhausted",
            Self::BudgetExhausted => "BudgetExhausted",
            Self::ConsumerRequested => "ConsumerRequested",
            Self::PolicyRequested => "PolicyRequested",
            Self::SelectionLimitReached => "SelectionLimitReached",
            Self::ControlEventLimitReached => "ControlEventLimitReached",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "FrontierExhausted" => Some(Self::FrontierExhausted),
            "BudgetExhausted" => Some(Self::BudgetExhausted),
            "ConsumerRequested" => Some(Self::ConsumerRequested),
            "PolicyRequested" => Some(Self::PolicyRequested),
            "SelectionLimitReached" => Some(Self::SelectionLimitReached),
            "ControlEventLimitReached" => Some(Self::ControlEventLimitReached),
            _ => None,
        }
    }
}

/// Error raised when a campaign has an active unoverridden `STOP` or terminal `CLOSED` event.
#[derive(Debug, Clone, Error)]
#[error("{message}")]
pub struct EnforcedStop {
    pub message: String,
    pub campaign_id: String,
    pub event_id: String,
    pub event_kind: String,
    pub stop_reason: Option<String>,
    pub reason_id: Option<String>,
}

/// Round to 12 decimal places matching Python `round(float(x), 12)`.
fn round12(x: f64) -> f64 {
    let r = (x * 1e12).round_ties_even() / 1e12;
    if r == 0.0 { 0.0 } else { r }
}

/// Format an `f64` matching CPython's `json.dumps` / `repr(float)` representation.
fn format_python_f64(val: f64) -> String {
    if val == 0.0 {
        return if val.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let abs = val.abs();
    // CPython uses scientific notation with 2-digit signed exponent for |x| < 1e-4 or |x| >= 1e16.
    if !(1e-4..1e16).contains(&abs) {
        let s = format!("{val:e}");
        if let Some((mant, exp_str)) = s.split_once('e') {
            let exp: i32 = exp_str.parse().unwrap_or(0);
            if exp < 0 {
                return format!("{mant}e-{:02}", -exp);
            } else {
                return format!("{mant}e+{:02}", exp);
            }
        }
        return s;
    }
    // For 1e-4 <= |x| < 1e16, CPython uses shortest fixed decimal (Dragon4) with `.0` for integers.
    let s = format!("{val}");
    if !s.contains('.') {
        format!("{s}.0")
    } else {
        s
    }
}

fn write_json_string_ascii(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if c.is_ascii() => out.push(c),
            c => {
                let code = c as u32;
                if code <= 0xFFFF {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    let mut buf = [0u16; 2];
                    for unit in c.encode_utf16(&mut buf) {
                        out.push_str(&format!("\\u{unit:04x}"));
                    }
                }
            }
        }
    }
    out.push('"');
}

fn write_canonical_json(val: &serde_json::Value, out: &mut String) {
    match val {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&format_python_f64(f));
            }
        }
        serde_json::Value::String(s) => write_json_string_ascii(s, out),
        serde_json::Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_string_ascii(k, out);
                out.push(':');
                write_canonical_json(&map[k], out);
            }
            out.push('}');
        }
    }
}

/// Bit-for-bit equivalent of Python `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")`.
pub fn canonical_json_bytes(val: &serde_json::Value) -> Vec<u8> {
    let mut out = String::new();
    write_canonical_json(val, &mut out);
    out.into_bytes()
}

fn sha256_domain(domain: &[u8], body: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(domain);
    h.update(body);
    crate::custody::hex_lower(&h.finalize())
}

/// Deterministic domain-separated SHA-256 event hash matching Python `derive_event_hash`.
pub fn derive_event_hash(
    schema: &str,
    seq: usize,
    campaign_id: &str,
    event_kind: &str,
    state_before_id: Option<&str>,
    payload: &serde_json::Value,
) -> String {
    let body = serde_json::json!({
        "schema": schema,
        "seq": seq,
        "campaign_id": campaign_id,
        "event_kind": event_kind,
        "state_before_id": state_before_id,
        "payload": payload,
    });
    sha256_domain(EVENT_DOMAIN, &canonical_json_bytes(&body))
}

/// Deterministic domain-separated SHA-256 post-event state hash matching Python `derive_state_hash`.
pub fn derive_state_hash(
    state_before_id: Option<&str>,
    event_id: &str,
    frontier_head_sha256: &str,
    status: &str,
    cumulative_alpha_spent: f64,
    remaining_alpha: f64,
    no_advance_streak: usize,
) -> String {
    let body = serde_json::json!({
        "state_before_id": state_before_id,
        "event_id": event_id,
        "frontier_head_sha256": frontier_head_sha256,
        "status": status,
        "cumulative_alpha_spent": round12(cumulative_alpha_spent),
        "remaining_alpha": round12(remaining_alpha),
        "no_advance_streak": no_advance_streak,
    });
    sha256_domain(STATE_DOMAIN, &canonical_json_bytes(&body))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CampaignStateSummary {
    pub frontier_head_sha256: String,
    pub status: String,
    pub cumulative_alpha_spent: f64,
    pub remaining_alpha: f64,
    pub no_advance_streak: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CampaignEvent {
    pub schema: String,
    #[serde(default = "default_hash_alg")]
    pub hash_algorithm: String,
    pub seq: usize,
    pub campaign_id: String,
    pub event_kind: String,
    pub event_id: String,
    pub state_before_id: Option<String>,
    pub state_after_id: String,
    pub state_after: CampaignStateSummary,
    pub payload: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp_utc: Option<String>,
}

fn default_hash_alg() -> String {
    HASH_ALGORITHM.to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedChainInfo {
    pub valid: bool,
    pub campaign_id: String,
    pub event_count: usize,
    pub head_event_id: String,
    pub head_state_id: String,
    pub state: CampaignStateSummary,
    pub active_stops: Vec<CampaignEvent>,
    pub closed_event: Option<CampaignEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CampaignOpenReceipt {
    pub open: bool,
    pub campaign_id: String,
    pub event_count: usize,
    pub head_event_id: String,
    pub head_state_id: String,
    pub frontier_head_sha256: String,
    pub status: String,
    pub cumulative_alpha_spent: f64,
    pub remaining_alpha: f64,
    pub no_advance_streak: usize,
}

pub fn load_events_jsonl(path: &Path) -> Result<Vec<CampaignEvent>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("read campaign events {}", path.display()))?;
    let mut events = Vec::new();
    for (line_no, line) in raw.lines().enumerate() {
        let stripped = line.trim();
        if stripped.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(stripped)
            .with_context(|| format!("{}:{}: parse JSON event", path.display(), line_no + 1))?;
        if !val.is_object() {
            bail!(
                "{}:{}: campaign event line must be a JSON object",
                path.display(),
                line_no + 1
            );
        }
        let ev: CampaignEvent = serde_json::from_value(val)
            .with_context(|| format!("{}:{}: decode CampaignEvent", path.display(), line_no + 1))?;
        events.push(ev);
    }
    Ok(events)
}

pub fn save_events_jsonl(path: &Path, events: &[CampaignEvent]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = Path::new(&format!("{}.tmp", path.display())).to_path_buf();
    let mut buf = Vec::new();
    for ev in events {
        let val = serde_json::to_value(ev)?;
        buf.extend_from_slice(&canonical_json_bytes(&val));
        buf.push(b'\n');
    }
    fs::write(&tmp, &buf)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Verify hash-chain integrity, monotonic sequence numbers, and event-kind invariants.
pub fn verify_event_chain(
    events: &[CampaignEvent],
    expected_campaign_id: Option<&str>,
) -> Result<VerifiedChainInfo> {
    if events.is_empty() {
        bail!("campaign event log must not be empty");
    }

    let mut prev_state: Option<String> = None;
    let mut campaign_id: Option<String> = expected_campaign_id.map(str::to_string);
    let mut active_stops: BTreeMap<String, (usize, CampaignEvent)> = BTreeMap::new();
    let mut closed_event: Option<CampaignEvent> = None;
    let mut seen_event_ids: BTreeSet<String> = BTreeSet::new();

    for (idx, ev) in events.iter().enumerate() {
        if ev.schema != SCHEMA_VERSION {
            bail!("event[{idx}]: unsupported schema {:?}", ev.schema);
        }
        if ev.hash_algorithm != HASH_ALGORITHM {
            bail!(
                "event[{idx}]: unsupported hash_algorithm {:?}",
                ev.hash_algorithm
            );
        }
        if ev.seq != idx {
            bail!("event[{idx}]: expected seq={idx}, got {}", ev.seq);
        }
        if ev.campaign_id.is_empty() {
            bail!("event[{idx}]: missing campaign_id");
        }
        match &campaign_id {
            None => campaign_id = Some(ev.campaign_id.clone()),
            Some(cid) if cid != &ev.campaign_id => {
                bail!(
                    "event[{idx}]: crossed campaign_id {:?} != {cid:?}",
                    ev.campaign_id
                );
            }
            _ => {}
        }

        let Some(kind) = ControlEventKind::parse(&ev.event_kind) else {
            bail!("event[{idx}]: invalid event_kind {:?}", ev.event_kind);
        };
        if let Some(ref closed) = closed_event {
            bail!(
                "event[{idx}]: refusing event {:?} after terminal CampaignClosed event {:?}",
                ev.event_kind,
                closed.event_id
            );
        }
        if idx == 0 && kind != ControlEventKind::CampaignAdmitted {
            bail!(
                "event[0]: first event must be 'CampaignAdmitted', got {:?}",
                ev.event_kind
            );
        }
        if idx > 0 && kind == ControlEventKind::CampaignAdmitted {
            bail!("event[{idx}]: duplicate CampaignAdmitted event");
        }
        if ev.state_before_id != prev_state {
            bail!(
                "event[{idx}]: broken hash chain state_before_id={:?} != previous state_after_id={:?}",
                ev.state_before_id,
                prev_state
            );
        }
        if !ev.payload.is_object() {
            bail!("event[{idx}]: payload must be a JSON object");
        }

        let want_ev_id = derive_event_hash(
            SCHEMA_VERSION,
            idx,
            &ev.campaign_id,
            &ev.event_kind,
            prev_state.as_deref(),
            &ev.payload,
        );
        if ev.event_id != want_ev_id {
            bail!(
                "event[{idx}]: event_id tamper/mismatch ({:?} != {want_ev_id:?})",
                ev.event_id
            );
        }
        if !seen_event_ids.insert(ev.event_id.clone()) {
            bail!("event[{idx}]: duplicate event_id {:?}", ev.event_id);
        }

        let want_state_id = derive_state_hash(
            prev_state.as_deref(),
            &ev.event_id,
            &ev.state_after.frontier_head_sha256,
            &ev.state_after.status,
            ev.state_after.cumulative_alpha_spent,
            ev.state_after.remaining_alpha,
            ev.state_after.no_advance_streak,
        );
        if ev.state_after_id != want_state_id {
            bail!(
                "event[{idx}]: state_after_id tamper/mismatch ({:?} != {want_state_id:?})",
                ev.state_after_id
            );
        }

        match kind {
            ControlEventKind::StopAccepted => {
                let reason = ev
                    .payload
                    .get("stop_reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if StopReason::parse(reason).is_none() {
                    bail!("event[{idx}]: invalid stop_reason {reason:?}");
                }
                let enforced = ev
                    .payload
                    .get("enforced")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                if enforced {
                    active_stops.insert(ev.event_id.clone(), (idx, ev.clone()));
                }
            }
            ControlEventKind::StopOverridden => {
                let target_id = ev
                    .payload
                    .get("stop_event_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if active_stops.remove(target_id).is_none() {
                    bail!(
                        "event[{idx}]: StopOverridden references unknown or already-overridden stop_event_id {target_id:?}"
                    );
                }
            }
            ControlEventKind::CampaignClosed => {
                let reason = ev
                    .payload
                    .get("stop_reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if StopReason::parse(reason).is_none() {
                    bail!("event[{idx}]: invalid close stop_reason {reason:?}");
                }
                closed_event = Some(ev.clone());
            }
            _ => {}
        }

        prev_state = Some(ev.state_after_id.clone());
    }

    let mut stops_vec: Vec<(usize, CampaignEvent)> = active_stops.into_values().collect();
    stops_vec.sort_by_key(|(seq, _)| *seq);
    let active_stops: Vec<CampaignEvent> = stops_vec.into_iter().map(|(_, ev)| ev).collect();

    let last = events.last().unwrap();
    Ok(VerifiedChainInfo {
        valid: true,
        campaign_id: campaign_id.unwrap(),
        event_count: events.len(),
        head_event_id: last.event_id.clone(),
        head_state_id: last.state_after_id.clone(),
        state: last.state_after.clone(),
        active_stops,
        closed_event,
    })
}

/// Enforced preflight stop guard: refuses any new round once an unoverridden `STOP`
/// (`StopAccepted`) or terminal `CLOSED` (`CampaignClosed`) event has been recorded.
pub fn assert_campaign_open(
    events: &[CampaignEvent],
    expected_campaign_id: Option<&str>,
) -> Result<CampaignOpenReceipt> {
    let info = verify_event_chain(events, expected_campaign_id)?;
    let cid = info.campaign_id.clone();

    if let Some(ref closed) = info.closed_event {
        let stop_reason = closed
            .payload
            .get("stop_reason")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let reason_id = closed
            .payload
            .get("reason_id")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        return Err(EnforcedStop {
            message: format!(
                "campaign {cid:?} is terminally CLOSED (event_id={}, stop_reason={stop_reason:?}, reason_id={reason_id:?}); start a freshly preregistered campaign",
                closed.event_id
            ),
            campaign_id: cid,
            event_id: closed.event_id.clone(),
            event_kind: ControlEventKind::CampaignClosed.as_str().to_string(),
            stop_reason,
            reason_id,
        }
        .into());
    }

    if let Some(stop_ev) = info.active_stops.last() {
        let stop_reason = stop_ev
            .payload
            .get("stop_reason")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let reason_id = stop_ev
            .payload
            .get("reason_id")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        return Err(EnforcedStop {
            message: format!(
                "campaign {cid:?} has an active enforced STOP (event_id={}, stop_reason={stop_reason:?}, reason_id={reason_id:?}); refusing new round without an explicit StopOverridden event",
                stop_ev.event_id
            ),
            campaign_id: cid,
            event_id: stop_ev.event_id.clone(),
            event_kind: ControlEventKind::StopAccepted.as_str().to_string(),
            stop_reason,
            reason_id,
        }
        .into());
    }

    Ok(CampaignOpenReceipt {
        open: true,
        campaign_id: cid,
        event_count: info.event_count,
        head_event_id: info.head_event_id,
        head_state_id: info.head_state_id,
        frontier_head_sha256: info.state.frontier_head_sha256,
        status: info.state.status,
        cumulative_alpha_spent: info.state.cumulative_alpha_spent,
        remaining_alpha: info.state.remaining_alpha,
        no_advance_streak: info.state.no_advance_streak,
    })
}

/// Append-only, hash-chained Campaign event recorder aligned with `campaign-core`.
#[derive(Debug, Clone, Default)]
pub struct CampaignEventRecorder {
    events: Vec<CampaignEvent>,
}

impl CampaignEventRecorder {
    pub fn new() -> Self {
        Self { events: Vec::new() }
    }

    pub fn from_events(events: Vec<CampaignEvent>) -> Result<Self> {
        if !events.is_empty() {
            verify_event_chain(&events, None)?;
        }
        Ok(Self { events })
    }

    pub fn load(path: &Path) -> Result<Self> {
        Self::from_events(load_events_jsonl(path)?)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        verify_event_chain(&self.events, None)?;
        save_events_jsonl(path, &self.events)
    }

    pub fn events(&self) -> &[CampaignEvent] {
        &self.events
    }

    pub fn campaign_id(&self) -> Result<&str> {
        self.events
            .first()
            .map(|e| e.campaign_id.as_str())
            .ok_or_else(|| anyhow::anyhow!("campaign event recorder is empty"))
    }

    pub fn head_state(&self) -> Result<&CampaignStateSummary> {
        self.events
            .last()
            .map(|e| &e.state_after)
            .ok_or_else(|| anyhow::anyhow!("campaign event recorder is empty"))
    }

    pub fn head_state_id(&self) -> Option<&str> {
        self.events.last().map(|e| e.state_after_id.as_str())
    }

    fn append(
        &mut self,
        campaign_id: &str,
        event_kind: ControlEventKind,
        payload: serde_json::Value,
        state_after: CampaignStateSummary,
        timestamp_utc: Option<String>,
    ) -> Result<CampaignEvent> {
        for prev in &self.events {
            if prev.event_kind == ControlEventKind::CampaignClosed.as_str() {
                let stop_reason = prev
                    .payload
                    .get("stop_reason")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                let reason_id = prev
                    .payload
                    .get("reason_id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                return Err(EnforcedStop {
                    message: format!(
                        "refusing to append {:?} after terminal CampaignClosed event {:?} on campaign {campaign_id:?}",
                        event_kind.as_str(),
                        prev.event_id
                    ),
                    campaign_id: campaign_id.to_string(),
                    event_id: prev.event_id.clone(),
                    event_kind: ControlEventKind::CampaignClosed.as_str().to_string(),
                    stop_reason,
                    reason_id,
                }
                .into());
            }
        }
        let seq = self.events.len();
        let state_before_id = self.head_state_id().map(str::to_string);
        let ev_id = derive_event_hash(
            SCHEMA_VERSION,
            seq,
            campaign_id,
            event_kind.as_str(),
            state_before_id.as_deref(),
            &payload,
        );
        let state_clean = CampaignStateSummary {
            frontier_head_sha256: state_after.frontier_head_sha256,
            status: state_after.status,
            cumulative_alpha_spent: round12(state_after.cumulative_alpha_spent),
            remaining_alpha: round12(state_after.remaining_alpha),
            no_advance_streak: state_after.no_advance_streak,
        };
        let state_after_id = derive_state_hash(
            state_before_id.as_deref(),
            &ev_id,
            &state_clean.frontier_head_sha256,
            &state_clean.status,
            state_clean.cumulative_alpha_spent,
            state_clean.remaining_alpha,
            state_clean.no_advance_streak,
        );
        let record = CampaignEvent {
            schema: SCHEMA_VERSION.to_string(),
            hash_algorithm: HASH_ALGORITHM.to_string(),
            seq,
            campaign_id: campaign_id.to_string(),
            event_kind: event_kind.as_str().to_string(),
            event_id: ev_id,
            state_before_id,
            state_after_id,
            state_after: state_clean,
            payload,
            timestamp_utc,
        };
        self.events.push(record.clone());
        Ok(record)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn admit_campaign(
        &mut self,
        campaign_id: &str,
        root_checkpoint_sha256: &str,
        alpha: f64,
        max_rounds: usize,
        error_control_mode: &str,
        spending_fn: &str,
        stop_after_no_advance_rounds: usize,
        metadata: Option<serde_json::Value>,
        timestamp_utc: Option<String>,
    ) -> Result<CampaignEvent> {
        if !self.events.is_empty() {
            bail!("campaign already admitted in this recorder");
        }
        let mut payload = serde_json::json!({
            "root_checkpoint_sha256": root_checkpoint_sha256,
            "alpha": alpha,
            "max_rounds": max_rounds,
            "error_control_mode": error_control_mode,
            "spending_fn": spending_fn,
            "stop_after_no_advance_rounds": stop_after_no_advance_rounds,
        });
        if let Some(meta) = metadata
            && let Some(obj) = payload.as_object_mut()
            && meta.as_object().is_some_and(|m| !m.is_empty())
        {
            obj.insert("metadata".to_string(), meta);
        }
        self.append(
            campaign_id,
            ControlEventKind::CampaignAdmitted,
            payload,
            CampaignStateSummary {
                frontier_head_sha256: root_checkpoint_sha256.to_string(),
                status: "active".to_string(),
                cumulative_alpha_spent: 0.0,
                remaining_alpha: alpha,
                no_advance_streak: 0,
            },
            timestamp_utc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_round_result(
        &mut self,
        round_id: &str,
        round_number: usize,
        parent_sha256: &str,
        child_sha256: Option<&str>,
        p_value: f64,
        alpha_threshold: f64,
        passed_error_budget: bool,
        promoted: bool,
        cumulative_alpha_spent: f64,
        remaining_alpha: f64,
        no_advance_streak_after: usize,
        train_net: Option<f64>,
        val_net: Option<f64>,
        notes: &str,
        enforce_open: bool,
        timestamp_utc: Option<String>,
    ) -> Result<CampaignEvent> {
        if enforce_open {
            self.assert_open()?;
        }
        let cid = self.campaign_id()?.to_string();
        let st = self.head_state()?.clone();
        let new_frontier = if promoted {
            child_sha256
                .map(str::to_string)
                .unwrap_or_else(|| st.frontier_head_sha256.clone())
        } else {
            st.frontier_head_sha256.clone()
        };
        let payload = serde_json::json!({
            "round_id": round_id,
            "round_number": round_number,
            "parent_sha256": parent_sha256,
            "child_sha256": child_sha256,
            "p_value": p_value,
            "alpha_threshold": alpha_threshold,
            "passed_error_budget": passed_error_budget,
            "promoted": promoted,
            "decision": if promoted { "ADVANCE" } else { "NOT_ESTABLISHED" },
            "frontier_promoted": promoted,
            "frontier_head_after": new_frontier,
            "budget_spend": {
                "alpha_k": alpha_threshold,
                "cumulative_alpha_spent": round12(cumulative_alpha_spent),
                "remaining_alpha": round12(remaining_alpha),
            },
            "train_net": train_net,
            "val_net": val_net,
            "no_advance_streak_after": no_advance_streak_after,
            "notes": notes,
        });
        self.append(
            &cid,
            ControlEventKind::ResultObserved,
            payload,
            CampaignStateSummary {
                frontier_head_sha256: new_frontier,
                status: st.status,
                cumulative_alpha_spent,
                remaining_alpha,
                no_advance_streak: no_advance_streak_after,
            },
            timestamp_utc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_stop(
        &mut self,
        stop_reason: StopReason,
        reason_id: &str,
        detail: &str,
        enforced: bool,
        incomplete_search_acknowledged: bool,
        budget_dimensions: Option<&[String]>,
        timestamp_utc: Option<String>,
    ) -> Result<CampaignEvent> {
        let cid = self.campaign_id()?.to_string();
        let mut st = self.head_state()?.clone();
        let mut payload = serde_json::json!({
            "stop_reason": stop_reason.as_str(),
            "reason_id": reason_id,
            "detail": detail,
            "enforced": enforced,
            "incomplete_search_acknowledged": incomplete_search_acknowledged,
        });
        if let Some(dims) = budget_dimensions
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert("budget_dimensions".to_string(), serde_json::json!(dims));
        }
        if enforced {
            st.status = "stopped".to_string();
        }
        self.append(
            &cid,
            ControlEventKind::StopAccepted,
            payload,
            st,
            timestamp_utc,
        )
    }

    pub fn record_stop_override(
        &mut self,
        stop_event_id: &str,
        override_reason: &str,
        authorized_by: &str,
        timestamp_utc: Option<String>,
    ) -> Result<CampaignEvent> {
        let cid = self.campaign_id()?.to_string();
        let info = verify_event_chain(&self.events, None)?;
        if let Some(closed) = info.closed_event {
            return Err(EnforcedStop {
                message: format!("cannot override STOP on terminally closed campaign {cid:?}"),
                campaign_id: cid,
                event_id: closed.event_id,
                event_kind: ControlEventKind::CampaignClosed.as_str().to_string(),
                stop_reason: None,
                reason_id: None,
            }
            .into());
        }
        let active_ids: BTreeSet<&str> = info
            .active_stops
            .iter()
            .map(|e| e.event_id.as_str())
            .collect();
        if !active_ids.contains(stop_event_id) {
            bail!("stop_event_id {stop_event_id:?} is not an active unoverridden STOP");
        }
        let remaining_active = active_ids.len() > 1;
        let mut st = self.head_state()?.clone();
        st.status = if remaining_active {
            "stopped".to_string()
        } else {
            "active".to_string()
        };
        let payload = serde_json::json!({
            "stop_event_id": stop_event_id,
            "override_reason": override_reason,
            "authorized_by": authorized_by,
        });
        self.append(
            &cid,
            ControlEventKind::StopOverridden,
            payload,
            st,
            timestamp_utc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_unobserved_closed(
        &mut self,
        round_id: &str,
        round_number: usize,
        parent_sha256: &str,
        status: &str,
        model_worker_seconds_total: f64,
        budget_seconds_total: f64,
        notes: &str,
        timestamp_utc: Option<String>,
    ) -> Result<CampaignEvent> {
        let cid = self.campaign_id()?.to_string();
        let st = self.head_state()?.clone();
        let payload = serde_json::json!({
            "alpha_spent": 0.0,
            "budget_seconds_total": budget_seconds_total,
            "model_worker_seconds_total": model_worker_seconds_total,
            "notes": notes,
            "parent_sha256": parent_sha256,
            "round_id": round_id,
            "round_number": round_number,
            "status": status,
            "val_materialized": false,
        });
        self.append(
            &cid,
            ControlEventKind::UnobservedClosed,
            payload,
            st,
            timestamp_utc,
        )
    }

    pub fn close_campaign(
        &mut self,
        status: &str,
        stop_reason: StopReason,
        reason_id: &str,
        detail: &str,
        timestamp_utc: Option<String>,
    ) -> Result<CampaignEvent> {
        if !matches!(status, "closed" | "closed_negative" | "completed") {
            bail!("invalid close status {status:?}");
        }
        let cid = self.campaign_id()?.to_string();
        let mut st = self.head_state()?.clone();
        st.status = status.to_string();
        let payload = serde_json::json!({
            "final_status": status,
            "stop_reason": stop_reason.as_str(),
            "reason_id": reason_id,
            "detail": detail,
        });
        self.append(
            &cid,
            ControlEventKind::CampaignClosed,
            payload,
            st,
            timestamp_utc,
        )
    }

    pub fn verify(&self) -> Result<VerifiedChainInfo> {
        verify_event_chain(&self.events, None)
    }

    pub fn assert_open(&self) -> Result<CampaignOpenReceipt> {
        assert_campaign_open(&self.events, None)
    }
}

/// Deterministically backfill an append-only `CampaignEventRecorder` from a `CampaignLedger`.
pub fn backfill_from_ledger(
    ledger: &CampaignLedger,
    ledger_rel_path: Option<&str>,
    close_reason_id: Option<&str>,
    close_stop_reason: StopReason,
) -> Result<CampaignEventRecorder> {
    let mut rec = CampaignEventRecorder::new();
    let mut meta = serde_json::Map::new();
    meta.insert(
        "backfilled_from_ledger".to_string(),
        serde_json::Value::Bool(true),
    );
    if let Some(p) = ledger_rel_path {
        meta.insert(
            "ledger_path".to_string(),
            serde_json::Value::String(p.to_string()),
        );
    }
    rec.admit_campaign(
        &ledger.campaign_id,
        &ledger.root_checkpoint_sha256,
        ledger.alpha,
        ledger.max_rounds,
        &ledger.error_control_mode,
        ledger.controller.spending_fn_name(),
        ledger.stop_after_no_advance_rounds,
        Some(serde_json::Value::Object(meta)),
        None,
    )?;

    let mut hist_by_round: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    if let ErrorController::AlphaSpending(ref a) = ledger.controller {
        for h in &a.history {
            hist_by_round.insert(&h.round_id, (h.cumulative_spent, h.remaining_alpha));
        }
    }

    let mut cum_spent = 0.0_f64;
    for r in &ledger.rounds {
        let (cs, rem) = if let Some(&(c, rem)) = hist_by_round.get(r.round_id.as_str()) {
            cum_spent = c;
            (c, rem)
        } else {
            cum_spent += r.alpha_threshold;
            (cum_spent, (ledger.alpha - cum_spent).max(0.0))
        };
        rec.record_round_result(
            &r.round_id,
            r.round_number,
            &r.parent_sha256,
            r.child_sha256.as_deref(),
            r.p_value,
            r.alpha_threshold,
            r.passed_error_budget,
            r.promoted,
            cs,
            rem,
            r.no_advance_streak_after,
            r.train_net,
            r.val_net,
            &r.notes,
            false,
            None,
        )?;
    }

    if ledger.status != "active" {
        let fallback_reason = format!("ledger-{}", ledger.status);
        rec.close_campaign(
            &ledger.status,
            close_stop_reason,
            close_reason_id.unwrap_or(&fallback_reason),
            ledger.status_reason.as_deref().unwrap_or(""),
            None,
        )?;
    }

    Ok(rec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn verifies_real_committed_campaign_event_logs_bit_for_bit() {
        let root = repo_root();
        let beyond = root.join("configs/beyond_rules_campaign_events.jsonl");
        assert!(beyond.is_file(), "expected {}", beyond.display());
        {
            let events = load_events_jsonl(&beyond).unwrap();
            let info = verify_event_chain(&events, Some("beyond-rules-20261122")).unwrap();
            assert!(info.valid);
            assert!(info.event_count >= 2);
            // beyond-rules campaign is open (no active STOP / CLOSED)
            let open = assert_campaign_open(&events, Some("beyond-rules-20261122")).unwrap();
            assert!(open.open);
        }

        let served = root.join("configs/served_parent_campaign_events.jsonl");
        assert!(served.is_file(), "expected {}", served.display());
        {
            let events = load_events_jsonl(&served).unwrap();
            let info = verify_event_chain(&events, Some("served-parent-20261121")).unwrap();
            assert!(info.valid);
            assert!(info.closed_event.is_some());
            // Terminally CLOSED campaign must be refused by assert_campaign_open!
            let err = assert_campaign_open(&events, Some("served-parent-20261121")).unwrap_err();
            let stop = err.downcast_ref::<EnforcedStop>().unwrap();
            assert_eq!(stop.event_kind, "CampaignClosed");
        }
    }

    #[test]
    fn enforced_stop_override_and_tamper_detection() {
        let mut rec = CampaignEventRecorder::new();
        rec.admit_campaign(
            "camp-1",
            "root-sha",
            0.05,
            5,
            "alpha_spending",
            "linear",
            3,
            None,
            None,
        )
        .unwrap();
        assert!(rec.assert_open().is_ok());

        let stop = rec
            .record_stop(
                StopReason::PolicyRequested,
                "diag-stop",
                "diagnose drift",
                true,
                true,
                None,
                None,
            )
            .unwrap();
        // Enforced STOP blocks new rounds
        assert!(rec.assert_open().is_err());
        assert!(
            rec.record_round_result(
                "r1", 1, "root-sha", None, 0.5, 0.01, false, false, 0.01, 0.04, 1, None, None, "",
                true, None,
            )
            .is_err()
        );

        // Explicit StopOverridden re-opens the campaign
        rec.record_stop_override(&stop.event_id, "bug fixed", "arch", None)
            .unwrap();
        assert!(rec.assert_open().is_ok());

        // Tampering with payload breaks event_id verification
        let mut tampered = rec.events().to_vec();
        tampered[0].payload["max_rounds"] = serde_json::json!(999);
        assert!(verify_event_chain(&tampered, None).is_err());

        // Terminal close permanently blocks new appends
        rec.close_campaign(
            "closed",
            StopReason::PolicyRequested,
            "done",
            "all done",
            None,
        )
        .unwrap();
        assert!(rec.assert_open().is_err());
        assert!(
            rec.record_stop(StopReason::PolicyRequested, "x", "", true, true, None, None)
                .is_err()
        );
    }
}
