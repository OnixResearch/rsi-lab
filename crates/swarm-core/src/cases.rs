//! Case-based memory (docs/ARCHITECTURE.md, "Case memory"): problem–solution–outcome cases
//! built offline by the archivist from traces + `outcome.json` (+ teacher labels), and a
//! runtime retrieval (opt-in) that puts at most [`MAX_K`] cases into the decision packet
//! as bounded evidence with provenance.
//!
//! Store = a directory: `manifest.json`, `cases.jsonl`, `usage.jsonl`. Both JSONL files are
//! append-only (lines are never rewritten); housekeeping writes a new, derived store.
//! Retrieval only ever reads **train**-split stores and train-split cases.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, bail};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use swarm_model::catalog::{DEFER, WAIT};
use swarm_model::{CandidateAction, DecisionPacket, EvidenceSnippet};

use crate::sensorium::{jaccard, keywords};

pub const CASE_FORMAT: &str = "rwkv-clm-case/1";
pub const STORE_FORMAT: &str = "rwkv-clm-case-store/1";
pub const CASES_FILE: &str = "cases.jsonl";
pub const USAGE_FILE: &str = "usage.jsonl";
pub const MANIFEST_FILE: &str = "manifest.json";
/// The only split retrieval reads.
pub const TRAIN: &str = "train";
/// Springdrift's K ≤ 4.
pub const MAX_K: usize = 4;
/// Bound of one rendered case (evidence text bytes).
pub const MAX_CASE_TEXT: usize = 240;
/// Evidence reference prefix of a retrieved case.
pub const REFERENCE_PREFIX: &str = "case:";
/// Groups (consecutive same-situation decisions) kept per agent task.
const MAX_GROUPS_PER_TASK: usize = 8;

/// Springdrift fusion weights (index, semantic, fields, recency, domain, utility).
pub const W_INDEX: f64 = 0.25;
pub const W_SEMANTIC: f64 = 0.40;
pub const W_FIELDS: f64 = 0.10;
pub const W_RECENCY: f64 = 0.05;
pub const W_DOMAIN: f64 = 0.10;
pub const W_UTILITY: f64 = 0.10;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Problem {
    /// `worker` / `coordinator`.
    pub actor: String,
    pub question: String,
    /// `fact.<key>` -> state, as in the packet.
    pub facts: BTreeMap<String, String>,
    /// Team summary (`team` packet fact of coordinators, else empty).
    #[serde(default)]
    pub team: String,
    /// Offered candidate kinds (sorted, unique).
    pub offered: Vec<String>,
    /// Topics named by the offered candidates (sorted, unique).
    #[serde(default)]
    pub topics: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Solution {
    pub kind: String,
    #[serde(default)]
    pub args: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    /// The deciding agent's task completed (`None`: not observed, e.g. teacher labels).
    pub task_success: Option<bool>,
    pub episode_success: Option<bool>,
    /// Committed decisions of this agent on the task (cost).
    pub decisions: u64,
    /// ... of which no-ops (`defer` / `wait`).
    pub noops: u64,
    /// Request timeouts on the task.
    pub timeouts: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episode_elapsed_ms: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub run: String,
    #[serde(default)]
    pub episode: String,
    #[serde(default)]
    pub condition: String,
    pub agent: String,
    pub task: String,
    /// Policy / bundle identity of the run (e.g. head tree sha256).
    #[serde(default)]
    pub policy_sha: String,
    pub split: String,
    /// `runtime` (the policy's own choice) or the teacher label source.
    pub label_class: String,
    /// Trace file (relative to the run dir) and index of the group's first decision record.
    #[serde(default)]
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Case {
    pub format: String,
    pub id: String,
    pub problem: Problem,
    pub solution: Solution,
    pub outcome: Outcome,
    pub provenance: Provenance,
    /// Deterministic reflection (Archivist).
    pub reflection: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub split: String,
    /// Registry privacy class (`synthetic` / `teacher-labelled:<models>`).
    pub privacy: String,
    /// Digest of the store this one was derived from (housekeeping).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_from: Option<String>,
    #[serde(default)]
    pub note: String,
}

/// One `usage.jsonl` row. Utility counts only rows whose `split` is the store's split.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Usage {
    Retrieval {
        case: String,
        run: String,
        split: String,
        agent: String,
        task: String,
        /// Log offset of the `Committed` record.
        offset: u64,
        digest: String,
    },
    Outcome {
        case: String,
        run: String,
        split: String,
        agent: String,
        task: String,
        success: bool,
    },
}

/// What a decision looks like to retrieval (built from the packet + candidates).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Query {
    pub actor: String,
    pub question: String,
    pub facts: BTreeMap<String, String>,
    pub offered: Vec<String>,
    pub topics: Vec<String>,
}

impl Query {
    pub fn new(actor: &str, packet: &DecisionPacket, candidates: &[CandidateAction]) -> Self {
        let (offered, topics) = offered_and_topics(
            candidates
                .iter()
                .map(|c| (c.kind.as_str(), c.args.get("topic").map(String::as_str))),
        );
        Query {
            actor: actor.to_owned(),
            question: packet.question.clone(),
            facts: packet
                .facts
                .iter()
                .filter(|f| f.key.starts_with(swarm_model::catalog::PACKET_FACT_PREFIX))
                .map(|f| (f.key.clone(), f.value.clone()))
                .collect(),
            offered,
            topics,
        }
    }
}

fn offered_and_topics<'a>(
    it: impl Iterator<Item = (&'a str, Option<&'a str>)>,
) -> (Vec<String>, Vec<String>) {
    let mut kinds = BTreeSet::new();
    let mut topics = BTreeSet::new();
    for (k, t) in it {
        kinds.insert(k.to_owned());
        if let Some(t) = t {
            topics.insert(t.to_owned());
        }
    }
    (kinds.into_iter().collect(), topics.into_iter().collect())
}

/// Per-signal values of one scored case (0..1 each).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Signals {
    pub index: f64,
    pub fields: f64,
    pub recency: f64,
    pub domain: f64,
    pub utility: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hit {
    pub id: String,
    pub score: f64,
}

/// Traced (`decision.cases`) and logged (`Committed`) result of one retrieval.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Retrieved {
    pub digest: String,
    pub hits: Vec<Hit>,
}

/// Utility = (successes + 1) / (retrievals + 2) (Springdrift).
pub fn utility(successes: u64, retrievals: u64) -> f64 {
    (successes as f64 + 1.0) / (retrievals as f64 + 2.0)
}

fn problem_tokens(p: &Problem) -> Vec<String> {
    let mut text = p.question.clone();
    for k in p.facts.keys() {
        text.push(' ');
        text.push_str(k.trim_start_matches(swarm_model::catalog::PACKET_FACT_PREFIX));
    }
    for t in &p.topics {
        text.push(' ');
        text.push_str(t);
    }
    keywords(&text)
}

fn query_tokens(q: &Query) -> Vec<String> {
    problem_tokens(&Problem {
        actor: q.actor.clone(),
        question: q.question.clone(),
        facts: q.facts.clone(),
        team: String::new(),
        offered: vec![],
        topics: q.topics.clone(),
    })
}

/// `key=state` pairs and the state multiset (`state:1`, `state:2`, ...).
fn field_sets(facts: &BTreeMap<String, String>) -> (Vec<String>, Vec<String>) {
    let mut pairs: Vec<String> = facts.iter().map(|(k, v)| format!("{k}={v}")).collect();
    pairs.sort();
    let mut counts: BTreeMap<&str, u32> = BTreeMap::new();
    for v in facts.values() {
        *counts.entry(v.as_str()).or_default() += 1;
    }
    let mut multi: Vec<String> = counts
        .iter()
        .flat_map(|(s, n)| (1..=*n).map(move |i| format!("{s}:{i}")))
        .collect();
    multi.sort();
    (pairs, multi)
}

struct Indexed {
    case: Case,
    tokens: Vec<String>,
    pairs: Vec<String>,
    multi: Vec<String>,
    successes: u64,
    retrievals: u64,
}

/// A loaded, read-only train-split store (snapshot at open: the digest covers both files).
pub struct CaseStore {
    pub dir: PathBuf,
    pub manifest: Manifest,
    pub digest: String,
    cases: Vec<Indexed>,
    df: HashMap<String, u32>,
    avg_len: f64,
    /// Cases present in the file but not retrievable (not train split).
    pub excluded: usize,
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &Path) -> anyhow::Result<(Vec<T>, Vec<u8>)> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut out = Vec::new();
    for (i, line) in bytes.split(|b| *b == b'\n').enumerate() {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        out.push(
            serde_json::from_slice(line)
                .with_context(|| format!("{} line {}", path.display(), i + 1))?,
        );
    }
    Ok((out, bytes))
}

pub fn read_manifest(dir: &Path) -> anyhow::Result<Option<Manifest>> {
    let p = dir.join(MANIFEST_FILE);
    match std::fs::read(&p) {
        Ok(b) => Ok(Some(
            serde_json::from_slice(&b).with_context(|| format!("parsing {}", p.display()))?,
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", p.display())),
    }
}

/// blake3 over `cases.jsonl` and the usage rows of the store's split (hex, 32 chars): what
/// retrieval depends on. Rows other splits append (test-run retrievals) do not change it.
fn store_digest(cases: &[u8], usage: &[Usage], split: &str) -> String {
    let mut h = blake3::Hasher::new();
    h.update(cases);
    h.update(b"\n--usage--\n");
    for u in usage {
        let s = match u {
            Usage::Retrieval { split, .. } | Usage::Outcome { split, .. } => split,
        };
        if s == split {
            h.update(&serde_json::to_vec(u).expect("usage row"));
            h.update(b"\n");
        }
    }
    h.finalize().to_hex()[..32].to_owned()
}

impl CaseStore {
    /// Opens a store for retrieval. Refuses any store whose manifest split is not `train`
    /// (split isolation) and skips cases whose provenance split is not `train`.
    pub fn open(dir: &Path) -> anyhow::Result<Self> {
        let manifest = read_manifest(dir)?
            .with_context(|| format!("{} has no {MANIFEST_FILE}", dir.display()))?;
        if manifest.split != TRAIN {
            bail!(
                "case store {} is split {:?}: retrieval reads train-split stores only",
                dir.display(),
                manifest.split
            );
        }
        let (all, cbytes): (Vec<Case>, _) = read_jsonl(&dir.join(CASES_FILE))?;
        let (usage, _): (Vec<Usage>, _) = read_jsonl(&dir.join(USAGE_FILE))?;
        let digest = store_digest(&cbytes, &usage, TRAIN);
        let mut succ: HashMap<&str, u64> = HashMap::new();
        let mut retr: HashMap<&str, u64> = HashMap::new();
        for u in &usage {
            match u {
                Usage::Retrieval { case, split, .. } if split == TRAIN => {
                    *retr.entry(case.as_str()).or_default() += 1
                }
                Usage::Outcome {
                    case,
                    split,
                    success: true,
                    ..
                } if split == TRAIN => *succ.entry(case.as_str()).or_default() += 1,
                _ => {}
            }
        }
        let mut seen = BTreeSet::new();
        let mut cases = Vec::new();
        let mut excluded = 0;
        for c in all {
            if c.provenance.split != TRAIN || !seen.insert(c.id.clone()) {
                excluded += 1;
                continue;
            }
            let (pairs, multi) = field_sets(&c.problem.facts);
            cases.push(Indexed {
                tokens: problem_tokens(&c.problem),
                pairs,
                multi,
                successes: succ.get(c.id.as_str()).copied().unwrap_or(0),
                retrievals: retr.get(c.id.as_str()).copied().unwrap_or(0),
                case: c,
            });
        }
        let mut df: HashMap<String, u32> = HashMap::new();
        let mut total = 0usize;
        for c in &cases {
            total += c.tokens.len();
            for t in &c.tokens {
                *df.entry(t.clone()).or_default() += 1;
            }
        }
        let avg_len = if cases.is_empty() {
            1.0
        } else {
            (total as f64 / cases.len() as f64).max(1.0)
        };
        Ok(CaseStore {
            dir: dir.to_path_buf(),
            manifest,
            digest,
            cases,
            df,
            avg_len,
            excluded,
        })
    }

    pub fn len(&self) -> usize {
        self.cases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cases.is_empty()
    }

    pub fn get(&self, id: &str) -> Option<&Case> {
        self.cases.iter().map(|c| &c.case).find(|c| c.id == id)
    }

    /// Utility of a case at open time: (successes, retrievals, utility).
    pub fn utility_of(&self, id: &str) -> Option<(u64, u64, f64)> {
        self.cases.iter().find(|c| c.case.id == id).map(|c| {
            (
                c.successes,
                c.retrievals,
                utility(c.successes, c.retrievals),
            )
        })
    }

    fn bm25(&self, q: &[String], doc: &[String]) -> f64 {
        const K1: f64 = 1.2;
        const B: f64 = 0.75;
        let n = self.cases.len() as f64;
        let dl = doc.len() as f64;
        q.iter()
            .filter(|t| doc.binary_search(t).is_ok())
            .map(|t| {
                let df = f64::from(self.df.get(t).copied().unwrap_or(0));
                let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                // keywords are unique per document: tf = 1
                idf * (K1 + 1.0) / (1.0 + K1 * (1.0 - B + B * dl / self.avg_len))
            })
            .sum()
    }

    /// Per-signal values for every case whose solution kind is offered (in store order).
    pub fn signals(&self, q: &Query) -> Vec<(usize, Signals)> {
        let qt = query_tokens(q);
        let (qpairs, qmulti) = field_sets(&q.facts);
        let n = self.cases.len();
        let raw: Vec<(usize, f64)> = self
            .cases
            .iter()
            .enumerate()
            .filter(|(_, c)| q.offered.binary_search(&c.case.solution.kind).is_ok())
            .map(|(i, c)| (i, self.bm25(&qt, &c.tokens)))
            .collect();
        let max = raw.iter().map(|(_, s)| *s).fold(0.0f64, f64::max);
        raw.into_iter()
            .map(|(i, bm)| {
                let c = &self.cases[i];
                let topic = !q.topics.is_empty()
                    && c.case
                        .problem
                        .topics
                        .iter()
                        .any(|t| q.topics.binary_search(t).is_ok());
                let domain = (f64::from(u8::from(c.case.problem.actor == q.actor))
                    + jaccard(&q.offered, &c.case.problem.offered)
                    + f64::from(u8::from(topic)))
                    / 3.0;
                (
                    i,
                    Signals {
                        index: if max > 0.0 { bm / max } else { 0.0 },
                        fields: 0.5 * jaccard(&qpairs, &c.pairs) + 0.5 * jaccard(&qmulti, &c.multi),
                        recency: (i + 1) as f64 / n as f64,
                        domain,
                        utility: utility(c.successes, c.retrievals),
                    },
                )
            })
            .collect()
    }

    /// Top `k` (≤ [`MAX_K`]) cases by the fused score. The semantic signal is absent, so the
    /// remaining weights are renormalised to sum to 1. A case needs some textual or field
    /// relevance (index or fields > 0). Ties break by id.
    pub fn retrieve(&self, q: &Query, k: usize) -> Vec<Hit> {
        let wsum = W_INDEX + W_FIELDS + W_RECENCY + W_DOMAIN + W_UTILITY;
        let mut hits: Vec<Hit> = self
            .signals(q)
            .into_iter()
            .filter(|(_, s)| s.index > 0.0 || s.fields > 0.0)
            .map(|(i, s)| Hit {
                id: self.cases[i].case.id.clone(),
                score: (W_INDEX * s.index
                    + W_FIELDS * s.fields
                    + W_RECENCY * s.recency
                    + W_DOMAIN * s.domain
                    + W_UTILITY * s.utility)
                    / wsum,
            })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        hits.truncate(k.min(MAX_K));
        hits
    }

    /// Bounded packet evidence of one retrieved case, with provenance.
    pub fn render(&self, id: &str) -> Option<EvidenceSnippet> {
        let c = self.cases.iter().find(|c| c.case.id == id)?;
        let s = &c.case.solution;
        let args: Vec<String> = s
            .args
            .iter()
            .filter(|(k, _)| matches!(k.as_str(), "fact" | "worker" | "topic" | "to"))
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        let solution = if args.is_empty() {
            s.kind.clone()
        } else {
            format!("{}({})", s.kind, args.join(","))
        };
        let o = &c.case.outcome;
        let fate = |v: Option<bool>, what: &str| match v {
            Some(true) => format!("{what} solved"),
            Some(false) => format!("{what} not solved"),
            None => format!("{what} unknown"),
        };
        let text = format!(
            "case {}: in a similar situation, {solution} -> {}, {} ({}) (utility {:.2} over {})",
            c.case.id,
            fate(o.task_success, "task"),
            fate(o.episode_success, "episode"),
            c.case.reflection,
            utility(c.successes, c.retrievals),
            c.retrievals
        );
        Some(EvidenceSnippet {
            reference: format!("{REFERENCE_PREFIX}{}", c.case.id),
            text: crate::policy::communication::truncate(&text, MAX_CASE_TEXT).to_owned(),
        })
    }
}

/// Runtime handle: the store snapshot plus where and how retrievals are recorded.
pub struct CaseMemory {
    pub store: CaseStore,
    /// Run label written into usage rows.
    pub run: String,
    /// Split of the run doing the retrieving; only `train` rows count for utility.
    pub run_split: String,
    usage: Mutex<File>,
}

/// Opt-in case memory of a node (`--case-memory PATH`).
impl std::fmt::Debug for CaseMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CaseMemory")
            .field("dir", &self.store.dir)
            .field("digest", &self.store.digest)
            .field("cases", &self.store.len())
            .field("run", &self.run)
            .field("run_split", &self.run_split)
            .finish()
    }
}

/// Opt-in case memory of a node (`--case-memory PATH`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaseMemoryConfig {
    pub path: PathBuf,
    /// Split of the run (`train` / `val` / `test`); default `test` (its usage never
    /// changes utility).
    #[serde(default = "default_run_split")]
    pub run_split: String,
    #[serde(default)]
    pub run: String,
}

fn default_run_split() -> String {
    "test".into()
}

impl CaseMemory {
    pub fn open(cfg: &CaseMemoryConfig) -> anyhow::Result<Arc<Self>> {
        let store = CaseStore::open(&cfg.path)?;
        let usage = OpenOptions::new()
            .create(true)
            .append(true)
            .open(cfg.path.join(USAGE_FILE))
            .with_context(|| format!("opening {}", cfg.path.join(USAGE_FILE).display()))?;
        Ok(Arc::new(CaseMemory {
            store,
            run: cfg.run.clone(),
            run_split: cfg.run_split.clone(),
            usage: Mutex::new(usage),
        }))
    }

    /// Appends one retrieval row per retrieved case (one `write` per row, append mode).
    pub fn record(&self, agent: &str, task: &str, offset: u64, r: &Retrieved) {
        let mut f = self.usage.lock();
        for h in &r.hits {
            let row = Usage::Retrieval {
                case: h.id.clone(),
                run: self.run.clone(),
                split: self.run_split.clone(),
                agent: agent.to_owned(),
                task: task.to_owned(),
                offset,
                digest: r.digest.clone(),
            };
            let mut line = serde_json::to_vec(&row).expect("usage row");
            line.push(b'\n');
            if let Err(e) = f.write_all(&line) {
                tracing::warn!(error = %e, "case usage append failed");
            }
        }
    }
}

// ------------------------------------------------------------------------ archivist

fn append_lines<T: Serialize>(path: &Path, rows: &[T]) -> anyhow::Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let mut buf = Vec::new();
    for r in rows {
        serde_json::to_writer(&mut buf, r)?;
        buf.push(b'\n');
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    f.write_all(&buf)?;
    f.sync_data()?;
    Ok(())
}

/// Archivist inputs.
#[derive(Clone, Debug, Default)]
pub struct BuildConfig {
    /// Run directories (with `outcome.json` and/or `traces/`).
    pub runs: Vec<PathBuf>,
    pub store: PathBuf,
    /// Split of these runs (= the store's split).
    pub split: String,
    /// Overrides the run's policy identity.
    pub policy_sha: Option<String>,
    /// Aggregated teacher label rows (`teach` aggregate output); simulator points of this
    /// split only.
    pub teacher_labels: Vec<PathBuf>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BuildReport {
    pub traces: usize,
    pub decisions: usize,
    pub cases_new: usize,
    pub cases_existing: usize,
    pub teacher_cases_new: usize,
    pub teacher_rows_skipped: usize,
    pub outcome_rows_new: usize,
    pub skipped_private: usize,
}

struct EpisodeInfo {
    episode: String,
    condition: String,
    success: Option<bool>,
    elapsed_ms: Option<u64>,
}

fn case_id(parts: &[&str]) -> String {
    let mut h = blake3::Hasher::new();
    for p in parts {
        h.update(p.as_bytes());
        h.update(&[0]);
    }
    format!("c{}", &h.finalize().to_hex()[..15])
}

fn is_private(s: &str) -> bool {
    let s = s.to_ascii_lowercase();
    s.contains("noble") || s.contains("selflearn")
}

fn problem_of(actor: &str, packet: &Value, candidates: &Value) -> Problem {
    let mut facts = BTreeMap::new();
    let mut team = String::new();
    for f in packet["facts"].as_array().into_iter().flatten() {
        let (Some(k), Some(v)) = (f["key"].as_str(), f["value"].as_str()) else {
            continue;
        };
        if k.starts_with(swarm_model::catalog::PACKET_FACT_PREFIX) {
            facts.insert(k.to_owned(), v.to_owned());
        } else if k == swarm_model::catalog::PACKET_TEAM {
            team = crate::policy::communication::truncate(v, 200).to_owned();
        }
    }
    let cands: Vec<(&str, Option<&str>)> = candidates
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| Some((c["kind"].as_str()?, c["args"]["topic"].as_str())))
        .collect();
    let (offered, topics) = offered_and_topics(cands.into_iter());
    Problem {
        actor: actor.to_owned(),
        question: packet["question"].as_str().unwrap_or_default().to_owned(),
        facts,
        team,
        offered,
        topics,
    }
}

fn solution_of(c: &Value) -> Solution {
    Solution {
        kind: c["kind"].as_str().unwrap_or_default().to_owned(),
        args: c["args"]
            .as_object()
            .map(|m| {
                m.iter()
                    .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned())))
                    .collect()
            })
            .unwrap_or_default(),
    }
}

/// One committed decision: (problem, chosen candidate, executed, source ref).
type Step = (Problem, Value, bool, String);

#[derive(Default)]
struct TaskLog {
    actor: String,
    decisions: Vec<Step>,
    completed: Option<bool>,
    timeouts: u64,
    liveness: u64,
    /// Case ids retrieved by committed decisions.
    retrieved: Vec<String>,
}

fn reflect(group: &[Step], chosen: &Solution, t: &TaskLog, retired: u64) -> String {
    let count = |k: &str| {
        group
            .iter()
            .filter(|(_, c, ok, _)| *ok && c["kind"].as_str() == Some(k))
            .count()
    };
    let invalid = group.iter().filter(|(_, _, ok, _)| !ok).count();
    let mut parts = Vec::new();
    let d = count(DEFER);
    if d > 0 {
        parts.push(format!("deferred {d}x"));
    }
    let w = count(WAIT);
    if w > 0 {
        parts.push(format!("waited {w}x"));
    }
    if invalid > 0 {
        parts.push(format!("{invalid} invalid"));
    }
    if chosen.kind != DEFER && chosen.kind != WAIT {
        parts.push(format!("chose {}", chosen.kind));
    }
    if t.timeouts > 0 {
        parts.push(format!("request timed out {}x", t.timeouts));
    }
    if t.liveness > 0 {
        parts.push(format!("{} liveness re-decisions", t.liveness));
    }
    if retired > 0 {
        parts.push(format!("{retired} child retired"));
    }
    parts.push(match t.completed {
        Some(true) => "task completed".into(),
        Some(false) => "task finished incomplete".into(),
        None => "task unfinished".into(),
    });
    parts.join(", ")
}

/// A trace path from `outcome.json`: as written when it exists; else (relative to wherever
/// the eval ran, or the run dir moved) the part from its `traces` component on, under `run`.
fn resolve_trace(run: &Path, t: &str) -> PathBuf {
    let p = PathBuf::from(t);
    if p.exists() {
        return p;
    }
    let comps: Vec<_> = p.components().collect();
    match comps.iter().position(|c| c.as_os_str() == "traces") {
        Some(i) => comps[i..]
            .iter()
            .fold(run.to_path_buf(), |acc, c| acc.join(c)),
        None => run.join(p),
    }
}

/// Trace files (with their episode outcome, if known) and the run's policy identity.
type RunTraces = (Vec<(PathBuf, Option<EpisodeInfo>)>, String);

/// Trace files of a run: from `outcome.json` when present (with episode outcomes), else
/// every `*trace.jsonl` under `<run>/traces`.
fn run_traces(run: &Path) -> anyhow::Result<RunTraces> {
    let outcome = run.join("outcome.json");
    let mut policy = String::new();
    if let Ok(b) = std::fs::read(&outcome) {
        let v: Value =
            serde_json::from_slice(&b).with_context(|| format!("parsing {}", outcome.display()))?;
        if let Some(sha) = v["head"]["tree_sha256"].as_str() {
            policy = sha.to_owned();
        } else if !v["adapter"].is_null() {
            policy = blake3::hash(v["adapter"].to_string().as_bytes()).to_hex()[..16].to_owned();
        }
        let mut out = Vec::new();
        for e in v["episodes"].as_array().into_iter().flatten() {
            for t in e["traces"].as_array().into_iter().flatten() {
                let Some(t) = t.as_str() else { continue };
                out.push((
                    resolve_trace(run, t),
                    Some(EpisodeInfo {
                        episode: e["episode"].as_str().unwrap_or_default().to_owned(),
                        condition: e["condition"].as_str().unwrap_or_default().to_owned(),
                        success: e["success"].as_bool(),
                        elapsed_ms: e["elapsed_ms"].as_u64(),
                    }),
                ));
            }
        }
        return Ok((out, policy));
    }
    let mut out = Vec::new();
    let mut stack = vec![run.join("traces")];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.to_string_lossy().ends_with("trace.jsonl") {
                out.push((p, None));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok((out, policy))
}

/// Archivist: appends the cases of `cfg.runs` (and teacher-labelled simulator points) to
/// the store, plus one usage `outcome` row per case retrieved by a committed decision of a
/// run of the store's split. Idempotent: case ids and outcome rows already present are
/// skipped. Never rewrites a line.
pub fn build(cfg: &BuildConfig) -> anyhow::Result<BuildReport> {
    std::fs::create_dir_all(&cfg.store)?;
    let privacy = if cfg.teacher_labels.is_empty() {
        "synthetic".to_owned()
    } else {
        "teacher-labelled:gpt-6-sol,opus-5.5".to_owned()
    };
    match read_manifest(&cfg.store)? {
        Some(m) if m.split != cfg.split => bail!(
            "store {} is split {:?}, runs are {:?}",
            cfg.store.display(),
            m.split,
            cfg.split
        ),
        Some(m) if m.privacy != privacy && privacy != "synthetic" && m.privacy == "synthetic" => {
            let m = Manifest { privacy, ..m };
            std::fs::write(
                cfg.store.join(MANIFEST_FILE),
                serde_json::to_vec_pretty(&m)?,
            )?;
        }
        Some(_) => {}
        None => {
            let m = Manifest {
                format: STORE_FORMAT.into(),
                split: cfg.split.clone(),
                privacy,
                derived_from: None,
                note: "built by `swarm cases build` (archivist)".into(),
            };
            std::fs::write(
                cfg.store.join(MANIFEST_FILE),
                serde_json::to_vec_pretty(&m)?,
            )?;
        }
    }
    let cases_path = cfg.store.join(CASES_FILE);
    let usage_path = cfg.store.join(USAGE_FILE);
    let (existing, _): (Vec<Case>, _) = read_jsonl(&cases_path)?;
    let (usage, _): (Vec<Usage>, _) = read_jsonl(&usage_path)?;
    let mut have: BTreeSet<String> = existing.into_iter().map(|c| c.id).collect();
    let mut have_outcomes: BTreeSet<(String, String, String, String)> = usage
        .iter()
        .filter_map(|u| match u {
            Usage::Outcome {
                case,
                run,
                agent,
                task,
                ..
            } => Some((case.clone(), run.clone(), agent.clone(), task.clone())),
            _ => None,
        })
        .collect();
    let mut rep = BuildReport::default();
    let mut new_cases = Vec::new();
    let mut new_usage = Vec::new();
    for run in &cfg.runs {
        let (traces, run_policy) = run_traces(run)?;
        let policy = cfg.policy_sha.clone().unwrap_or(run_policy);
        let run_label = run.to_string_lossy().trim_end_matches('/').to_owned();
        for (path, info) in traces {
            let episode = info.as_ref().map(|i| i.episode.clone()).unwrap_or_default();
            if is_private(&episode) || is_private(&path.to_string_lossy()) {
                rep.skipped_private += 1;
                continue;
            }
            rep.traces += 1;
            let f = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            let rel = path
                .strip_prefix(run)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            let mut tasks: BTreeMap<(String, String), TaskLog> = BTreeMap::new();
            let mut retired: BTreeMap<String, u64> = BTreeMap::new();
            let mut n_decision = 0usize;
            for line in BufReader::new(f).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let r: Value = serde_json::from_str(&line)
                    .with_context(|| format!("{}: bad JSON line", path.display()))?;
                let agent = r["agent"].as_str().unwrap_or_default().to_owned();
                match r["event"].as_str().unwrap_or_default() {
                    "decision" => {
                        let idx = n_decision;
                        n_decision += 1;
                        if r["outcome"].as_str() != Some("committed") {
                            continue;
                        }
                        rep.decisions += 1;
                        let task = r["task"].as_str().unwrap_or_default().to_owned();
                        let actor = r["actor"].as_str().unwrap_or("worker").to_owned();
                        let Some(chosen) = r["chosen"]
                            .as_u64()
                            .and_then(|i| r["candidates"].get(i as usize))
                            .cloned()
                        else {
                            continue;
                        };
                        let t = tasks.entry((agent, task)).or_default();
                        t.actor = actor.clone();
                        let executed = r["rejected"].is_null();
                        for h in r["cases"]["hits"].as_array().into_iter().flatten() {
                            if let Some(id) = h["id"].as_str() {
                                t.retrieved.push(id.to_owned());
                            }
                        }
                        t.decisions.push((
                            problem_of(&actor, &r["packet"], &r["candidates"]),
                            chosen,
                            executed,
                            format!("{rel}#{idx}"),
                        ));
                    }
                    "task_completed" => {
                        let task = r["task"].as_str().unwrap_or_default().to_owned();
                        let ok = r["status"].as_str() == Some("Completed");
                        tasks.entry((agent, task)).or_default().completed = Some(ok);
                    }
                    "liveness_redecision" => {
                        let task = r["task"].as_str().unwrap_or_default().to_owned();
                        tasks.entry((agent, task)).or_default().liveness += 1;
                    }
                    "agent_retired" => *retired.entry(agent).or_default() += 1,
                    "ingest"
                        if r["kind"].as_str() == Some("request.timeout")
                            && r["replay"].as_bool() != Some(true) =>
                    {
                        // text: "task <id> fact <key>: no reply to <msg>"
                        if let Some(task) = r["text"]
                            .as_str()
                            .and_then(|t| t.strip_prefix("task "))
                            .and_then(|t| t.split(' ').next())
                        {
                            tasks.entry((agent, task.to_owned())).or_default().timeouts += 1;
                        }
                    }
                    _ => {}
                }
            }
            let (condition, ep_success, elapsed) = info
                .as_ref()
                .map(|i| (i.condition.clone(), i.success, i.elapsed_ms))
                .unwrap_or_default();
            for ((agent, task), t) in &tasks {
                // Utility bookkeeping: one outcome row per retrieval of this run (a run's
                // (case, agent, task) rows are appended once).
                let mut per_case: BTreeMap<&String, usize> = BTreeMap::new();
                for id in &t.retrieved {
                    *per_case.entry(id).or_default() += 1;
                }
                for (id, n) in per_case {
                    let key = (id.clone(), run_label.clone(), agent.clone(), task.clone());
                    if !have_outcomes.insert(key) {
                        continue;
                    }
                    for _ in 0..n {
                        new_usage.push(Usage::Outcome {
                            case: id.clone(),
                            run: run_label.clone(),
                            split: cfg.split.clone(),
                            agent: agent.clone(),
                            task: task.clone(),
                            success: t.completed == Some(true),
                        });
                        rep.outcome_rows_new += 1;
                    }
                }
                // Group consecutive decisions in the same situation (fact states + offered).
                let mut groups: Vec<&[Step]> = Vec::new();
                let mut start = 0;
                for i in 1..=t.decisions.len() {
                    let split_here = i == t.decisions.len()
                        || t.decisions[i].0.facts != t.decisions[start].0.facts
                        || t.decisions[i].0.offered != t.decisions[start].0.offered;
                    if split_here && i > start {
                        groups.push(&t.decisions[start..i]);
                        start = i;
                    }
                }
                let noops = t
                    .decisions
                    .iter()
                    .filter(|(_, c, _, _)| matches!(c["kind"].as_str(), Some(DEFER | WAIT)))
                    .count() as u64;
                for (gi, g) in groups.iter().take(MAX_GROUPS_PER_TASK).enumerate() {
                    let pick = g
                        .iter()
                        .find(|(_, c, ok, _)| {
                            *ok && !matches!(c["kind"].as_str(), Some(DEFER | WAIT))
                        })
                        .unwrap_or(&g[g.len() - 1]);
                    let solution = solution_of(&pick.1);
                    let id = case_id(&[&run_label, &rel, agent, task, &gi.to_string()]);
                    if !have.insert(id.clone()) {
                        rep.cases_existing += 1;
                        continue;
                    }
                    let reflection =
                        reflect(g, &solution, t, retired.get(agent).copied().unwrap_or(0));
                    new_cases.push(Case {
                        format: CASE_FORMAT.into(),
                        id,
                        problem: g[0].0.clone(),
                        solution,
                        outcome: Outcome {
                            task_success: Some(t.completed == Some(true)),
                            episode_success: ep_success,
                            decisions: t.decisions.len() as u64,
                            noops,
                            timeouts: t.timeouts,
                            episode_elapsed_ms: elapsed,
                        },
                        provenance: Provenance {
                            run: run_label.clone(),
                            episode: episode.clone(),
                            condition: condition.clone(),
                            agent: agent.clone(),
                            task: task.clone(),
                            policy_sha: policy.clone(),
                            split: cfg.split.clone(),
                            label_class: "runtime".into(),
                            source: g[0].3.clone(),
                        },
                        reflection,
                    });
                    rep.cases_new += 1;
                }
            }
        }
    }
    for path in &cfg.teacher_labels {
        let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row: Value = serde_json::from_str(&line)?;
            let p = &row["point"];
            let label = &row["label"];
            let split = p["split"].as_str().or(row["split"].as_str());
            let private = is_private(&p.to_string());
            let (Some(choice), Some(source)) =
                (label["choice"].as_u64(), label["label_source"].as_str())
            else {
                rep.teacher_rows_skipped += 1;
                continue;
            };
            // synthetic simulator points of this split only (runtime points get their
            // split at teach-convert time; noble never)
            if p["source"].as_str() != Some("sim") || split != Some(cfg.split.as_str()) || private {
                rep.teacher_rows_skipped += 1;
                continue;
            }
            let Some(chosen) = p["candidates"].get(choice as usize) else {
                rep.teacher_rows_skipped += 1;
                continue;
            };
            let actor = p["actor"].as_str().unwrap_or("worker");
            let point = p["point_id"].as_str().unwrap_or_default();
            let id = case_id(&["teacher", point, source]);
            if !have.insert(id.clone()) {
                rep.cases_existing += 1;
                continue;
            }
            let solution = solution_of(chosen);
            let runtime = p["runtime"]["chosen"]
                .as_u64()
                .and_then(|i| p["candidates"].get(i as usize))
                .and_then(|c| c["kind"].as_str());
            let reflection = match runtime {
                Some(k) if k != solution.kind => {
                    format!(
                        "{source} chose {} where the policy chose {k}",
                        solution.kind
                    )
                }
                _ => format!("{source} chose {}", solution.kind),
            };
            new_cases.push(Case {
                format: CASE_FORMAT.into(),
                id,
                problem: problem_of(actor, &p["packet"], &p["candidates"]),
                solution,
                outcome: Outcome::default(),
                provenance: Provenance {
                    run: p["group"].as_str().unwrap_or_default().to_owned(),
                    episode: p["episode_key"].as_str().unwrap_or_default().to_owned(),
                    condition: String::new(),
                    agent: p["agent"].as_str().unwrap_or_default().to_owned(),
                    task: p["task_id"].as_str().unwrap_or_default().to_owned(),
                    policy_sha: cfg.policy_sha.clone().unwrap_or_default(),
                    split: cfg.split.clone(),
                    label_class: source.to_owned(),
                    source: format!("{}#{point}", path.display()),
                },
                reflection,
            });
            rep.teacher_cases_new += 1;
        }
    }
    append_lines(&cases_path, &new_cases)?;
    append_lines(&usage_path, &new_usage)?;
    Ok(rep)
}

/// Store statistics (`swarm cases stats`).
pub fn stats(dir: &Path) -> anyhow::Result<Value> {
    let manifest = read_manifest(dir)?;
    let (cases, cb): (Vec<Case>, _) = read_jsonl(&dir.join(CASES_FILE))?;
    let (usage, _): (Vec<Usage>, _) = read_jsonl(&dir.join(USAGE_FILE))?;
    let mut by_kind: BTreeMap<&str, u64> = BTreeMap::new();
    let mut by_label: BTreeMap<&str, u64> = BTreeMap::new();
    let mut by_split: BTreeMap<&str, u64> = BTreeMap::new();
    let mut solved = 0u64;
    for c in &cases {
        *by_kind.entry(&c.solution.kind).or_default() += 1;
        *by_label.entry(&c.provenance.label_class).or_default() += 1;
        *by_split.entry(&c.provenance.split).or_default() += 1;
        solved += u64::from(c.outcome.task_success == Some(true));
    }
    let mut retrievals: BTreeMap<&str, u64> = BTreeMap::new();
    let mut outcomes = 0u64;
    for u in &usage {
        match u {
            Usage::Retrieval { split, .. } => *retrievals.entry(split).or_default() += 1,
            Usage::Outcome { .. } => outcomes += 1,
        }
    }
    Ok(serde_json::json!({
        "store": dir,
        "manifest": manifest,
        "digest": store_digest(&cb, &usage, manifest.as_ref().map_or(TRAIN, |m| m.split.as_str())),
        "cases": cases.len(),
        "task_solved": solved,
        "by_solution_kind": by_kind,
        "by_label_class": by_label,
        "by_split": by_split,
        "retrievals_by_split": retrievals,
        "outcome_rows": outcomes,
    }))
}

/// Housekeeping: writes a **new** store at `out` (never touching `src`) with duplicates
/// (same problem and solution) merged to their first case and cases pruned whose train
/// utility fell below `min_utility` after at least `min_retrievals` retrievals. Usage rows
/// of kept cases are copied. Returns (kept, dropped duplicates, pruned).
pub fn housekeep(
    src: &Path,
    out: &Path,
    min_retrievals: u64,
    min_utility: f64,
) -> anyhow::Result<(usize, usize, usize)> {
    if out.join(CASES_FILE).exists() || out.join(MANIFEST_FILE).exists() {
        bail!(
            "{} already holds a store; housekeeping writes a new one",
            out.display()
        );
    }
    let manifest =
        read_manifest(src)?.with_context(|| format!("{} has no {MANIFEST_FILE}", src.display()))?;
    let (cases, cb): (Vec<Case>, _) = read_jsonl(&src.join(CASES_FILE))?;
    let (usage, _): (Vec<Usage>, _) = read_jsonl(&src.join(USAGE_FILE))?;
    let mut succ: HashMap<&str, u64> = HashMap::new();
    let mut retr: HashMap<&str, u64> = HashMap::new();
    for u in &usage {
        match u {
            Usage::Retrieval { case, split, .. } if *split == manifest.split => {
                *retr.entry(case).or_default() += 1
            }
            Usage::Outcome {
                case,
                split,
                success: true,
                ..
            } if *split == manifest.split => *succ.entry(case).or_default() += 1,
            _ => {}
        }
    }
    let mut seen = BTreeSet::new();
    let (mut dup, mut pruned) = (0, 0);
    let mut kept = Vec::new();
    for c in cases {
        let sig = serde_json::to_string(&(&c.problem, &c.solution))?;
        if !seen.insert(sig) {
            dup += 1;
            continue;
        }
        let r = retr.get(c.id.as_str()).copied().unwrap_or(0);
        let s = succ.get(c.id.as_str()).copied().unwrap_or(0);
        if r >= min_retrievals && utility(s, r) < min_utility {
            pruned += 1;
            continue;
        }
        kept.push(c);
    }
    let ids: BTreeSet<&str> = kept.iter().map(|c| c.id.as_str()).collect();
    let rows: Vec<&Usage> = usage
        .iter()
        .filter(|u| match u {
            Usage::Retrieval { case, .. } | Usage::Outcome { case, .. } => {
                ids.contains(case.as_str())
            }
        })
        .collect();
    std::fs::create_dir_all(out)?;
    let m = Manifest {
        derived_from: Some(store_digest(&cb, &usage, &manifest.split)),
        note: format!(
            "housekeeping of {}: {dup} duplicates merged, {pruned} pruned (utility < {min_utility} after >= {min_retrievals} retrievals)",
            src.display()
        ),
        ..manifest
    };
    std::fs::write(out.join(MANIFEST_FILE), serde_json::to_vec_pretty(&m)?)?;
    append_lines(&out.join(CASES_FILE), &kept)?;
    append_lines(&out.join(USAGE_FILE), &rows)?;
    Ok((kept.len(), dup, pruned))
}
