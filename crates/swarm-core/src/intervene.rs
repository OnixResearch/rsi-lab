//! Transport-layer interventions for ablations (evaluation only). Applied by the sending
//! node's outbound worker, so the same code affects local and network paths. Every
//! application is counted (`intervention_*` counters) and traced (`intervention` events).
//! Random choices are a pure function of (seed, message id), so runs are reproducible.

use std::fmt;
use std::str::FromStr;
use std::time::Duration;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};

use crate::protocol::{AgentId, BodyKind, Envelope, MessageId};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum Intervention {
    /// Silently lose matching messages with probability `p` (the sender sees `Accepted`).
    Drop { kinds: Vec<BodyKind>, p: f64 },
    /// Hold matching messages for `ms` before delivery (delays the recipient's link, FIFO).
    Delay { kinds: Vec<BodyKind>, ms: u64 },
    /// Collect messages to a recipient for `window_ms` after a matching one and deliver the
    /// matching ones in a seeded random order (others keep their positions).
    Shuffle {
        kinds: Vec<BodyKind>,
        window_ms: u64,
    },
    /// Partition `agent` from everyone during [from_ms, to_ms) after node start: its sends
    /// and sends to it fail like transport errors (retried later) and it is advertised as
    /// unavailable.
    PeerDown {
        agent: AgentId,
        from_ms: u64,
        to_ms: u64,
    },
}

fn parse_kinds(s: &str) -> anyhow::Result<Vec<BodyKind>> {
    if s == "all" {
        return Ok(BodyKind::ALL.to_vec());
    }
    s.split(',')
        .map(|k| {
            BodyKind::ALL
                .iter()
                .copied()
                .find(|b| b.name() == k)
                .with_context(|| format!("unknown message kind {k:?}"))
        })
        .collect()
}

fn kinds_label(kinds: &[BodyKind]) -> String {
    if kinds.len() == BodyKind::ALL.len() {
        return "all".into();
    }
    kinds.iter().map(|k| k.name()).collect::<Vec<_>>().join(",")
}

impl FromStr for Intervention {
    type Err = anyhow::Error;

    /// `drop:<kinds>:<p>`, `delay:<kinds>:<ms>`, `shuffle:<kinds>[:<window_ms>]`,
    /// `peer-down:<agent>:<from_ms>..<to_ms>`; `<kinds>` = comma list of body kinds or `all`.
    fn from_str(s: &str) -> anyhow::Result<Self> {
        let parts: Vec<&str> = s.split(':').collect();
        Ok(match parts.as_slice() {
            ["drop", k, p] => {
                let p: f64 = p.parse().context("drop probability")?;
                anyhow::ensure!(
                    (0.0..=1.0).contains(&p),
                    "drop probability must be in [0, 1]"
                );
                Intervention::Drop {
                    kinds: parse_kinds(k)?,
                    p,
                }
            }
            ["delay", k, ms] => Intervention::Delay {
                kinds: parse_kinds(k)?,
                ms: ms.parse().context("delay ms")?,
            },
            ["shuffle", k] => Intervention::Shuffle {
                kinds: parse_kinds(k)?,
                window_ms: 50,
            },
            ["shuffle", k, w] => Intervention::Shuffle {
                kinds: parse_kinds(k)?,
                window_ms: w.parse().context("shuffle window ms")?,
            },
            ["peer-down", a, range] => {
                let (from, to) = range
                    .split_once("..")
                    .context("expected <from_ms>..<to_ms>")?;
                let (from_ms, to_ms): (u64, u64) = (from.parse()?, to.parse()?);
                anyhow::ensure!(from_ms < to_ms, "empty peer-down window");
                Intervention::PeerDown {
                    agent: AgentId::new(*a),
                    from_ms,
                    to_ms,
                }
            }
            _ => bail!(
                "unknown intervention {s:?} (drop:K:p | delay:K:ms | shuffle:K[:ms] | peer-down:A:from..to)"
            ),
        })
    }
}

impl fmt::Display for Intervention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Intervention::Drop { kinds, p } => write!(f, "drop:{}:{p}", kinds_label(kinds)),
            Intervention::Delay { kinds, ms } => write!(f, "delay:{}:{ms}", kinds_label(kinds)),
            Intervention::Shuffle { kinds, window_ms } => {
                write!(f, "shuffle:{}:{window_ms}", kinds_label(kinds))
            }
            Intervention::PeerDown {
                agent,
                from_ms,
                to_ms,
            } => {
                write!(f, "peer-down:{agent}:{from_ms}..{to_ms}")
            }
        }
    }
}

/// The interventions active on a node plus their seed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Interventions {
    pub list: Vec<Intervention>,
    pub seed: u64,
}

/// Uniform in [0, 1) derived from (seed, message id, salt).
pub fn roll(seed: u64, id: &MessageId, salt: &str) -> f64 {
    let mut h = blake3::Hasher::new();
    h.update(&seed.to_le_bytes());
    h.update(&id.0);
    h.update(salt.as_bytes());
    let b = h.finalize();
    let v = u64::from_le_bytes(b.as_bytes()[..8].try_into().expect("8 bytes"));
    (v >> 11) as f64 / (1u64 << 53) as f64
}

impl Interventions {
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub fn should_drop(&self, env: &Envelope) -> bool {
        self.list.iter().enumerate().any(|(i, x)| match x {
            Intervention::Drop { kinds, p } => {
                kinds.contains(&env.body.kind())
                    && roll(self.seed, &env.id, &format!("drop{i}")) < *p
            }
            _ => false,
        })
    }

    pub fn delay(&self, env: &Envelope) -> Option<Duration> {
        let ms: u64 = self
            .list
            .iter()
            .filter_map(|x| match x {
                Intervention::Delay { kinds, ms } if kinds.contains(&env.body.kind()) => Some(*ms),
                _ => None,
            })
            .sum();
        (ms > 0).then(|| Duration::from_millis(ms))
    }

    /// Window to collect before shuffling, if `env` starts one.
    pub fn shuffle_window(&self, env: &Envelope) -> Option<(Duration, &[BodyKind])> {
        self.list.iter().find_map(|x| match x {
            Intervention::Shuffle { kinds, window_ms } if kinds.contains(&env.body.kind()) => {
                Some((Duration::from_millis(*window_ms), kinds.as_slice()))
            }
            _ => None,
        })
    }

    /// The partitioned agent if `env` touches an agent that is down at `elapsed_ms`.
    pub fn peer_down(&self, env: &Envelope, elapsed_ms: u64) -> Option<&AgentId> {
        self.list.iter().find_map(|x| match x {
            Intervention::PeerDown {
                agent,
                from_ms,
                to_ms,
            } if (*from_ms..*to_ms).contains(&elapsed_ms)
                && (env.sender.agent == *agent || env.recipient == *agent) =>
            {
                Some(agent)
            }
            _ => None,
        })
    }

    /// Seeded permutation of the matching positions of `batch` (others keep their place);
    /// returns the new order and how many matching messages changed position.
    pub fn shuffle<T>(
        &self,
        batch: Vec<T>,
        matching: &[bool],
        first: &MessageId,
    ) -> (Vec<T>, usize) {
        let idx: Vec<usize> = (0..batch.len()).filter(|i| matching[*i]).collect();
        let mut order = idx.clone();
        // Fisher-Yates with seeded rolls.
        for i in (1..order.len()).rev() {
            let j = (roll(self.seed, first, &format!("shuffle{i}")) * (i + 1) as f64) as usize;
            order.swap(i, j.min(i));
        }
        let moved = idx.iter().zip(&order).filter(|(a, b)| a != b).count();
        let mut slots: Vec<Option<T>> = batch.into_iter().map(Some).collect();
        let mut out: Vec<Option<T>> = (0..slots.len()).map(|_| None).collect();
        for (i, m) in matching.iter().enumerate() {
            if !m {
                out[i] = slots[i].take();
            }
        }
        for (k, &pos) in idx.iter().enumerate() {
            out[pos] = slots[order[k]].take();
        }
        (
            out.into_iter()
                .map(|x| x.expect("every slot filled once"))
                .collect(),
            moved,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_label_round_trip() {
        for s in [
            "drop:finding,evidence_response:0.5",
            "delay:all:200",
            "shuffle:progress:50",
            "peer-down:a1:200..1500",
        ] {
            let i: Intervention = s.parse().unwrap();
            assert_eq!(i.to_string(), s);
        }
        assert!("drop:finding:1.5".parse::<Intervention>().is_err());
        assert!("drop:nonsense:0.5".parse::<Intervention>().is_err());
        assert!("peer-down:a1:5..5".parse::<Intervention>().is_err());
    }

    #[test]
    fn drop_rate_follows_p_and_is_reproducible() {
        let iv = Interventions {
            list: vec!["drop:cancel:0.3".parse().unwrap()],
            seed: 9,
        };
        let env = |seq| {
            crate::bench::sample_envelope(
                crate::protocol::NodeId::local_named("n"),
                "a",
                "b",
                seq,
                crate::protocol::Body::Cancel(crate::protocol::Cancel {
                    reason: String::new(),
                }),
            )
        };
        let dropped = (0..10_000).filter(|s| iv.should_drop(&env(*s))).count();
        assert!((2_700..3_300).contains(&dropped), "{dropped}");
        let again = (0..10_000).filter(|s| iv.should_drop(&env(*s))).count();
        assert_eq!(dropped, again);
        // Other kinds are never touched.
        let mut ack = env(1);
        ack.body = crate::protocol::Body::Ack(crate::protocol::Ack { of: ack.id });
        assert!((0..100).all(|_| !iv.should_drop(&ack)));
    }

    #[test]
    fn shuffle_permutes_only_matching_positions() {
        let iv = Interventions {
            list: vec![],
            seed: 3,
        };
        let mut moved_any = false;
        for s in 0..20u64 {
            let batch: Vec<u32> = (0..6).collect();
            let matching = [true, false, true, true, false, true];
            let id = MessageId::derive(&AgentId::new("x"), 0, s);
            let (batch, moved) = iv.shuffle(batch, &matching, &id);
            moved_any |= moved > 0;
            assert_eq!((batch[1], batch[4]), (1, 4), "non-matching stay put");
            let mut m: Vec<u32> = [0, 2, 3, 5].iter().map(|i| batch[*i]).collect();
            m.sort();
            assert_eq!(m, vec![0, 2, 3, 5], "a permutation of the matching ones");
            let changed = [0usize, 2, 3, 5]
                .iter()
                .filter(|i| batch[**i] != **i as u32)
                .count();
            assert_eq!(changed, moved);
        }
        assert!(moved_any);
    }
}
