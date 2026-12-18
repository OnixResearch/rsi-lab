//! Transport-layer interventions (`sim/intervene.py` / `crates/swarm-core/src/intervene.rs`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// `protocol.rs` `BodyKind::ALL` (order matters for the `all` label).
pub const BODY_KINDS: &[&str] = &[
    "observation",
    "finding",
    "evidence_request",
    "evidence_response",
    "delegate",
    "result",
    "correction",
    "cancel",
    "ack",
    "progress",
];

pub const SHUFFLE_WINDOW_MS: u64 = 50;
pub const RETRY_BACKOFF_MS: u64 = 10;
pub const MAX_RETRY_BACKOFF_MS: u64 = 1_000;

#[derive(Debug, Error)]
#[error("{0}")]
pub struct InterventionError(pub String);

fn parse_kinds(s: &str) -> Result<Vec<String>, InterventionError> {
    if s == "all" {
        return Ok(BODY_KINDS.iter().map(|k| (*k).to_string()).collect());
    }
    let mut out = Vec::new();
    for k in s.split(',') {
        if !BODY_KINDS.contains(&k) {
            return Err(InterventionError(format!("unknown message kind '{k}'")));
        }
        out.push(k.to_string());
    }
    Ok(out)
}

fn kinds_label(kinds: &[String]) -> String {
    if kinds.len() == BODY_KINDS.len() {
        "all".to_string()
    } else {
        kinds.join(",")
    }
}

fn parse_u64(s: &str, what: &str) -> Result<u64, InterventionError> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(InterventionError(format!("{what}: '{s}' is not a u64")));
    }
    s.parse::<u64>()
        .map_err(|_| InterventionError(format!("{what}: '{s}' is not a u64")))
}

/// Rust `Display` for `f64` matches `_rust_f64` in `sim/intervene.py` directly.
fn rust_f64(x: f64) -> String {
    format!("{x}")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Intervention {
    Drop {
        kinds: Vec<String>,
        p: f64,
    },
    Delay {
        kinds: Vec<String>,
        ms: u64,
    },
    Shuffle {
        kinds: Vec<String>,
        window_ms: u64,
    },
    PeerDown {
        agent: String,
        from_ms: u64,
        to_ms: u64,
    },
}

impl Intervention {
    pub fn parse(s: &str) -> Result<Self, InterventionError> {
        let parts: Vec<&str> = s.split(':').collect();
        match parts.as_slice() {
            ["drop", kinds, p_str] => {
                let p: f64 = p_str
                    .parse()
                    .map_err(|_| InterventionError(format!("drop probability: '{p_str}'")))?;
                if !(0.0..=1.0).contains(&p) {
                    return Err(InterventionError(
                        "drop probability must be in [0, 1]".to_string(),
                    ));
                }
                Ok(Self::Drop {
                    kinds: parse_kinds(kinds)?,
                    p,
                })
            }
            ["delay", kinds, ms_str] => Ok(Self::Delay {
                kinds: parse_kinds(kinds)?,
                ms: parse_u64(ms_str, "delay ms")?,
            }),
            ["shuffle", kinds] => Ok(Self::Shuffle {
                kinds: parse_kinds(kinds)?,
                window_ms: SHUFFLE_WINDOW_MS,
            }),
            ["shuffle", kinds, ms_str] => Ok(Self::Shuffle {
                kinds: parse_kinds(kinds)?,
                window_ms: parse_u64(ms_str, "shuffle window ms")?,
            }),
            ["peer-down", agent, range_str] => {
                let Some((a, b)) = range_str.split_once("..") else {
                    return Err(InterventionError("expected <from_ms>..<to_ms>".to_string()));
                };
                let lo = parse_u64(a, "peer-down from")?;
                let hi = parse_u64(b, "peer-down to")?;
                if lo >= hi {
                    return Err(InterventionError("empty peer-down window".to_string()));
                }
                Ok(Self::PeerDown {
                    agent: (*agent).to_string(),
                    from_ms: lo,
                    to_ms: hi,
                })
            }
            _ => Err(InterventionError(format!(
                "unknown intervention '{s}' (drop:K:p | delay:K:ms | shuffle:K[:ms] | peer-down:A:from..to)"
            ))),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Drop { kinds, p } => format!("drop:{}:{}", kinds_label(kinds), rust_f64(*p)),
            Self::Delay { kinds, ms } => format!("delay:{}:{ms}", kinds_label(kinds)),
            Self::Shuffle { kinds, window_ms } => {
                format!("shuffle:{}:{window_ms}", kinds_label(kinds))
            }
            Self::PeerDown {
                agent,
                from_ms,
                to_ms,
            } => format!("peer-down:{agent}:{from_ms}..{to_ms}"),
        }
    }
}

pub fn parse_condition(s: &str) -> Result<Vec<Intervention>, InterventionError> {
    s.split('+').map(Intervention::parse).collect()
}

/// `intervene.rs` `roll`: uniform in `[0, 1)` from `blake3(seed LE u64 || msg_id || salt)`.
pub fn roll(seed: u64, msg_id: &[u8; 16], salt: &str) -> f64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&seed.to_le_bytes());
    hasher.update(msg_id);
    hasher.update(salt.as_bytes());
    let digest = hasher.finalize();
    let v = u64::from_le_bytes(digest.as_bytes()[..8].try_into().unwrap());
    ((v >> 11) as f64) / ((1u64 << 53) as f64)
}

#[derive(Debug, Clone, Default)]
pub struct Interventions {
    pub list: Vec<Intervention>,
    pub seed: u64,
}

impl Interventions {
    pub fn new(list: Vec<Intervention>, seed: u64) -> Self {
        Self { list, seed }
    }

    pub fn of(specs: &[String], seed: u64) -> Result<Self, InterventionError> {
        let mut out = Vec::new();
        for s in specs {
            out.extend(parse_condition(s)?);
        }
        Ok(Self { list: out, seed })
    }

    pub fn labels(&self) -> Vec<String> {
        self.list.iter().map(Intervention::label).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub fn should_drop(&self, kind: &str, msg_id: &[u8; 16]) -> bool {
        self.list.iter().enumerate().any(|(i, x)| match x {
            Intervention::Drop { kinds, p } => {
                kinds.iter().any(|k| k == kind) && roll(self.seed, msg_id, &format!("drop{i}")) < *p
            }
            _ => false,
        })
    }

    pub fn delay(&self, kind: &str) -> u64 {
        self.list
            .iter()
            .filter_map(|x| match x {
                Intervention::Delay { kinds, ms } if kinds.iter().any(|k| k == kind) => Some(*ms),
                _ => None,
            })
            .sum()
    }

    pub fn shuffle_window(&self, kind: &str) -> Option<(u64, Vec<String>)> {
        for x in &self.list {
            if let Intervention::Shuffle { kinds, window_ms } = x
                && kinds.iter().any(|k| k == kind)
            {
                return Some((*window_ms, kinds.clone()));
            }
        }
        None
    }

    pub fn peer_down(&self, sender: &str, recipient: &str, elapsed_ms: u64) -> Option<String> {
        for x in &self.list {
            if let Intervention::PeerDown {
                agent,
                from_ms,
                to_ms,
            } = x
                && *from_ms <= elapsed_ms
                && elapsed_ms < *to_ms
                && (agent == sender || agent == recipient)
            {
                return Some(agent.clone());
            }
        }
        None
    }

    /// Seeded Fisher-Yates permutation of the matching positions of `batch`.
    /// Returns `(new_order, number_of_matching_messages_that_moved)`.
    pub fn shuffle<T: Clone>(
        &self,
        batch: &[T],
        matching: &[bool],
        first: &[u8; 16],
    ) -> (Vec<T>, usize) {
        let idx: Vec<usize> = matching
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| if m { Some(i) } else { None })
            .collect();
        let mut order = idx.clone();
        if order.len() > 1 {
            for i in (1..order.len()).rev() {
                let raw =
                    (roll(self.seed, first, &format!("shuffle{i}")) * ((i + 1) as f64)) as usize;
                let j = raw.min(i);
                order.swap(i, j);
            }
        }
        let moved = idx.iter().zip(order.iter()).filter(|(a, b)| a != b).count();
        let mut out = batch.to_vec();
        for (k, &pos) in idx.iter().enumerate() {
            out[pos] = batch[order[k]].clone();
        }
        (out, moved)
    }
}
