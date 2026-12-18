//! Size limits and envelope validation, applied identically on send and on receive.

use serde::{Deserialize, Serialize};

use crate::protocol::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Limits {
    /// Task archival and retention (issue #41). Disabled by default: nothing is archived.
    pub retention: crate::retention::RetentionConfig,
    /// Max postcard-encoded size of one envelope.
    pub max_envelope_bytes: u64,
    /// Max bytes of any single text field (question, summary, note, ...).
    pub max_text_bytes: usize,
    /// Max bytes of ids and short labels (task id, agent id, fact key, topic, media type).
    pub max_id_bytes: usize,
    pub max_refs: usize,
    pub max_facts: usize,
    /// Max payload items attached to one `Delegate` / `EvidenceRequest`.
    pub max_payload_items: usize,
    /// Max bytes of one payload item's exact evidence text.
    pub max_payload_item_bytes: usize,
    /// Max bytes of one artifact served or accepted by `FetchArtifact`.
    pub max_artifact_bytes: u64,
    /// Max bytes of one `ArtifactChunk::Data`.
    pub max_chunk_bytes: usize,
    pub max_latent_bytes: usize,
    /// Max bytes of one shell command line the runtime hands to a task environment.
    pub max_command_bytes: usize,
    /// Max proposals one environment reply may carry (and the runtime keeps per step).
    pub max_proposals: usize,
    /// Max bytes of stdout and of stderr kept from one executed command.
    pub max_command_output_bytes: usize,
    /// Max executed commands one task remembers (older observations are dropped first).
    pub max_observations: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            retention: crate::retention::RetentionConfig::default(),
            max_envelope_bytes: 64 * 1024,
            max_text_bytes: 4 * 1024,
            max_id_bytes: 160,
            max_refs: 16,
            max_facts: 16,
            max_payload_items: 4,
            max_payload_item_bytes: 1024,
            max_artifact_bytes: 1024 * 1024,
            max_chunk_bytes: 16 * 1024,
            max_latent_bytes: 256 * 1024,
            max_command_bytes: 2 * 1024,
            max_proposals: 8,
            max_command_output_bytes: 4 * 1024,
            max_observations: 8,
        }
    }
}

/// Framing/metadata allowance on top of payload limits (enum tags, ids, media type).
const FRAME_SLACK: u64 = 4 * 1024;

/// Latent payloads are rejected unless a trained protocol revision is configured.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentPolicy {
    pub accepted_revision: Option<String>,
}

fn too_large(what: &str, limit: u64, actual: u64) -> RejectReason {
    RejectReason::TooLarge {
        what: what.to_owned(),
        limit,
        actual,
    }
}

impl Limits {
    /// Largest request frame accepted from a remote endpoint (checked before any payload
    /// byte is read). Peers send at most one envelope (+ Hello descriptors); controllers
    /// may also replace a whole document (`UpdateDocument`).
    pub fn max_request_frame(&self, controller: bool, latent: &LatentPolicy) -> u64 {
        let base = self.max_envelope_bytes + FRAME_SLACK;
        let latent_bytes = if latent.accepted_revision.is_some() {
            self.max_latent_bytes as u64
        } else {
            0
        };
        let payload = if controller {
            base + self.max_artifact_bytes
        } else {
            base
        };
        payload + latent_bytes
    }

    /// Largest streamed `FetchArtifact` item (one data chunk + framing).
    pub fn max_chunk_frame(&self) -> u64 {
        self.max_chunk_bytes as u64 + FRAME_SLACK
    }

    /// Largest streamed control event (`Subscribe`).
    pub fn max_event_frame(&self) -> u64 {
        self.max_envelope_bytes
    }

    fn text(&self, what: &str, s: &str) -> Result<(), RejectReason> {
        if s.len() > self.max_text_bytes {
            return Err(too_large(what, self.max_text_bytes as u64, s.len() as u64));
        }
        Ok(())
    }

    fn id(&self, what: &str, s: &str) -> Result<(), RejectReason> {
        if s.len() > self.max_id_bytes {
            return Err(too_large(what, self.max_id_bytes as u64, s.len() as u64));
        }
        Ok(())
    }

    /// Validates a `FetchArtifact` request's requester identifier (issue #123).
    pub fn check_fetch(&self, req: &FetchArtifact) -> Result<(), RejectReason> {
        let s = req.requester.as_str();
        self.id("requester", s)?;
        if s.is_empty()
            || s == "."
            || s == ".."
            || s.contains('\\')
            || s.contains('\0')
            || s.bytes().any(|b| b.is_ascii_control())
            || s.split('/')
                .any(|seg| seg.is_empty() || seg == "." || seg == "..")
        {
            return Err(RejectReason::Invalid(
                "invalid FetchArtifact requester id".into(),
            ));
        }
        Ok(())
    }

    fn refs(&self, refs: &[EvidenceRef]) -> Result<(), RejectReason> {
        if refs.len() > self.max_refs {
            return Err(too_large("refs", self.max_refs as u64, refs.len() as u64));
        }
        for r in refs {
            self.id("media_type", &r.media_type)?;
            self.id("shard", &r.source.shard)?;
            self.id("doc", &r.source.doc)?;
            self.id("agent", r.source.agent.as_str())?;
            if r.size > self.max_artifact_bytes {
                return Err(too_large(
                    "referenced artifact",
                    self.max_artifact_bytes,
                    r.size,
                ));
            }
            if let Some(span) = r.span
                && (span.start > span.end || span.end > r.size)
            {
                return Err(RejectReason::Invalid("evidence span out of bounds".into()));
            }
        }
        Ok(())
    }

    fn fact(&self, f: &FactRequest) -> Result<(), RejectReason> {
        self.id("fact key", &f.key)?;
        self.id("topic", &f.topic)?;
        self.text("query", &f.query)?;
        self.keys("needs", f.needs.iter().map(|n| n.fact.as_str()))?;
        for n in &f.needs {
            self.id("value rule", &n.value.after)?;
            self.id("value rule", &n.value.before)?;
        }
        Ok(())
    }

    /// A bounded list of fact keys.
    fn keys<'a>(
        &self,
        what: &str,
        keys: impl ExactSizeIterator<Item = &'a str>,
    ) -> Result<(), RejectReason> {
        if keys.len() > self.max_facts {
            return Err(too_large(what, self.max_facts as u64, keys.len() as u64));
        }
        for k in keys {
            self.id("fact", k)?;
        }
        Ok(())
    }

    /// Payload items: bounded count and size, each an exact span of its reference.
    fn payload(&self, items: &[PayloadItem]) -> Result<(), RejectReason> {
        if items.len() > self.max_payload_items {
            return Err(too_large(
                "payload items",
                self.max_payload_items as u64,
                items.len() as u64,
            ));
        }
        for p in items {
            self.id("payload fact", &p.fact)?;
            if p.text.len() > self.max_payload_item_bytes {
                return Err(too_large(
                    "payload item",
                    self.max_payload_item_bytes as u64,
                    p.text.len() as u64,
                ));
            }
            self.refs(std::slice::from_ref(&p.reference))?;
            let exact = p
                .reference
                .span
                .is_some_and(|s| s.end - s.start == p.text.len() as u64);
            if !exact {
                return Err(RejectReason::Invalid(
                    "payload item text is not the exact referenced span".into(),
                ));
            }
        }
        Ok(())
    }

    /// Validates an envelope and returns its encoded size in bytes.
    pub fn check_envelope(
        &self,
        env: &Envelope,
        latent: &LatentPolicy,
    ) -> Result<u64, RejectReason> {
        if env.protocol_version != PROTOCOL_VERSION {
            return Err(RejectReason::ProtocolVersion {
                ours: PROTOCOL_VERSION,
                theirs: env.protocol_version,
            });
        }
        if let Some(l) = &env.latent {
            let Some(expected) = &latent.accepted_revision else {
                return Err(RejectReason::LatentDisabled);
            };
            if &l.protocol_revision != expected {
                return Err(RejectReason::LatentRevisionMismatch {
                    expected: expected.clone(),
                    got: l.protocol_revision.clone(),
                });
            }
            let elems = l
                .dims
                .iter()
                .try_fold(1usize, |acc, d| acc.checked_mul(*d as usize))
                .ok_or_else(|| RejectReason::Invalid("latent dims overflow".into()))?;
            let expected_len = elems
                .checked_mul(l.dtype.size())
                .ok_or_else(|| RejectReason::Invalid("latent dims overflow".into()))?;
            if l.data.len() != expected_len {
                return Err(RejectReason::Invalid(
                    "latent data length does not match dims".into(),
                ));
            }
            if l.dims.len() != 2 || l.dims[0] == 0 || l.dims[1] == 0 {
                return Err(RejectReason::Invalid(
                    "latent dims must be [rows, dim]".into(),
                ));
            }
            if l.data.len() > self.max_latent_bytes {
                return Err(too_large(
                    "latent",
                    self.max_latent_bytes as u64,
                    l.data.len() as u64,
                ));
            }
            match env.body.latent_text() {
                None => {
                    return Err(RejectReason::Invalid(
                        "latent is not allowed on this body".into(),
                    ));
                }
                Some("") => {
                    return Err(RejectReason::Invalid(
                        "latent requires non-empty message text".into(),
                    ));
                }
                Some(_) => {}
            }
        }
        self.id("task id", env.task.as_str())?;
        self.id("sender", env.sender.agent.as_str())?;
        self.id("recipient", env.recipient.as_str())?;
        match &env.body {
            Body::Observation(o) => {
                self.id("key", &o.key)?;
                self.text("text", &o.text)?;
            }
            Body::Finding(f) => {
                self.id("fact", &f.fact)?;
                self.text("summary", &f.summary)?;
            }
            Body::EvidenceRequest(r) => self.fact(&r.fact)?,
            Body::EvidenceResponse(r) => {
                self.id("fact", &r.fact)?;
                self.keys("unresolved", r.unresolved.iter().map(String::as_str))?;
            }
            Body::Delegate(d) => {
                self.text("question", &d.question)?;
                if d.facts.len() > self.max_facts {
                    return Err(too_large(
                        "facts",
                        self.max_facts as u64,
                        d.facts.len() as u64,
                    ));
                }
                for f in &d.facts {
                    self.fact(f)?;
                }
            }
            Body::Result(r) => {
                self.text("summary", &r.summary)?;
                self.keys("resolved", r.resolved.iter().map(String::as_str))?;
                self.keys("unresolved", r.unresolved.iter().map(String::as_str))?;
            }
            Body::Correction(c) => {
                self.id("fact", &c.fact)?;
                self.text("reason", &c.reason)?;
            }
            Body::Cancel(c) => self.text("reason", &c.reason)?,
            Body::Ack(_) => {}
            Body::Progress(p) => {
                self.id("key", &p.key)?;
                self.text("note", &p.note)?;
            }
        }
        self.refs(env.body.refs())?;
        self.payload(env.body.payload())?;
        let size = postcard::experimental::serialized_size(env)
            .map_err(|e| RejectReason::Invalid(e.to_string()))? as u64;
        let size_without_latent_data = size.saturating_sub(
            env.latent
                .as_ref()
                .map_or(0, |latent| latent.data.len() as u64),
        );
        if size_without_latent_data > self.max_envelope_bytes {
            return Err(too_large(
                "envelope",
                self.max_envelope_bytes,
                size_without_latent_data,
            ));
        }
        Ok(size)
    }
}
