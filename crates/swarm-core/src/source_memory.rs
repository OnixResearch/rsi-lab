//! Opt-in JSON-over-UDS client for creator-authenticated source-episode receipts.
//! Communicates strictly over a bounded Unix domain socket request/response wire
//! protocol. A creator registers each canonical synthetic TRAIN plan *before* its run;
//! only later, disjoint target plans may receive expressly linked source episodes and
//! current read receipts.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use swarm_model::ModelError;

const MAX_FRAME: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Grant {
    principal: String,
    target_uid: String,
    target_task: String,
    source_uid: String,
    source_task: String,
    capability: String,
}

#[derive(Clone, Serialize)]
pub struct SourceTargetLink {
    pub source_task: String,
    pub target_task: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Episode {
    task: String,
    agent: String,
    answer: String,
    correct: bool,
}

/// One disjoint prior source outcome authenticated by a current receipt.
pub struct SourceEpisode {
    pub source_uid: String,
    pub source_task: String,
    pub target_uid: String,
    pub target_task: String,
    pub answer: String,
    pub correct: bool,
    pub receipt: String,
    pub epoch: String,
}

/// Immutable explicit grants for the target run. Debug never reveals secrets.
#[derive(Clone)]
pub struct SourceMemory {
    socket: PathBuf,
    target_uid: String,
    epoch: String,
    grants: BTreeMap<(String, String), Grant>,
}

impl std::fmt::Debug for SourceMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SourceMemory")
            .field("socket", &self.socket)
            .field("target_uid", &self.target_uid)
            .field("epoch", &self.epoch)
            .field("grant_count", &self.grants.len())
            .finish()
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write;
        write!(&mut encoded, "{byte:02x}").expect("hex string");
    }
    encoded
}

fn digest(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn registered_uid(uid: &str) -> bool {
    uid.strip_prefix("train-").is_some_and(digest)
}

fn exchange(socket: &Path, request: &Value) -> anyhow::Result<Value> {
    let bytes = serde_json::to_vec(request)?;
    ensure!(
        bytes.len() <= MAX_FRAME,
        "source-bound memory request exceeds 8 MiB"
    );
    let mut stream = UnixStream::connect(socket)
        .with_context(|| format!("connecting source-bound service {}", socket.display()))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let len = u32::try_from(bytes.len())?.to_be_bytes();
    stream.write_all(&len)?;
    stream.write_all(&bytes)?;
    let mut len = [0u8; 4];
    stream.read_exact(&mut len)?;
    let size = u32::from_be_bytes(len) as usize;
    ensure!(
        size > 0 && size <= MAX_FRAME,
        "invalid source-bound response length"
    );
    let mut reply = vec![0u8; size];
    stream.read_exact(&mut reply)?;
    Ok(serde_json::from_slice(&reply)?)
}

fn confirmed_epoch(response: &Value) -> anyhow::Result<String> {
    ensure!(response["ok"] == true, "source-bound operation rejected");
    let epoch = response["epoch"]
        .as_str()
        .context("missing source-bound epoch")?;
    ensure!(digest(epoch), "invalid source-bound epoch");
    Ok(epoch.to_owned())
}

impl SourceMemory {
    pub fn epoch(&self) -> &str {
        &self.epoch
    }
    pub fn target_uid(&self) -> &str {
        &self.target_uid
    }

    /// Combine separately issued grants for different assigned target tasks
    /// under the newest immutable epoch, where both grants coexist.
    pub fn combine(mut self, newer: Self) -> anyhow::Result<Self> {
        ensure!(
            self.socket == newer.socket && self.target_uid == newer.target_uid,
            "cannot combine unrelated target grants"
        );
        for (key, grant) in newer.grants {
            ensure!(
                self.grants.insert(key, grant).is_none(),
                "duplicate target task grant"
            );
        }
        self.epoch = newer.epoch;
        Ok(self)
    }

    /// Authenticate a one-time creator-owned TRAIN generator manifest with
    /// exact observed Rust source and pinned executable identities. The service
    /// copies the executable into its private root; no subsequent widening.
    pub fn register_generator(
        socket: &Path,
        owner_key: &[u8; 32],
        artifact_path: &Path,
        source_path: &Path,
        seed_first: u64,
        seed_last: u64,
    ) -> anyhow::Result<String> {
        let response = exchange(
            socket,
            &json!({
                "op":"register_generator", "owner_key":hex(owner_key),
                "artifact_path":artifact_path.to_str().context("non-UTF8 generator path")?,
                "source_path":source_path.to_str().context("non-UTF8 source path")?,
                "seed_first":seed_first, "seed_last":seed_last,
            }),
        )?;
        confirmed_epoch(&response)
    }

    /// The authority mints a new TRAIN UID before execution only after
    /// regenerating and comparing exact plan bytes with the installed binary.
    /// No caller supplies split or domain rights.
    pub fn register_plan(
        socket: &Path,
        owner_key: &[u8; 32],
        scenario_json: &str,
        task_prefix: &str,
    ) -> anyhow::Result<String> {
        let response = exchange(
            socket,
            &json!({
                "op":"register_plan", "owner_key":hex(owner_key),
                "scenario_json":scenario_json, "task_prefix":task_prefix,
            }),
        )?;
        confirmed_epoch(&response)?;
        let uid = response["uid"].as_str().context("missing registered UID")?;
        ensure!(registered_uid(uid), "invalid registered TRAIN UID");
        Ok(uid.to_owned())
    }

    /// Complete an already-registered source plan from the observed full root
    /// trace and summary. Outcomes never originate from a store or a caller label.
    pub fn append_run(
        socket: &Path,
        owner_key: &[u8; 32],
        uid: &str,
        trace: &str,
        summary_json: &str,
    ) -> anyhow::Result<String> {
        ensure!(registered_uid(uid), "invalid source TRAIN UID");
        let response = exchange(
            socket,
            &json!({
                "op":"append_run", "owner_key":hex(owner_key), "uid":uid,
                "trace":trace, "summary_json":summary_json,
            }),
        )?;
        confirmed_epoch(&response)
    }

    /// Replace a stale source only by a later observed completed answer to
    /// the same question/agent. Historical receipts remain immutable, but
    /// the predecessor is withdrawn from every future query.
    pub fn supersede(
        socket: &Path,
        owner_key: &[u8; 32],
        prior_uid: &str,
        prior_task: &str,
        replacement_uid: &str,
        replacement_task: &str,
    ) -> anyhow::Result<String> {
        let response = exchange(
            socket,
            &json!({
                "op":"supersede", "owner_key":hex(owner_key),
                "prior":{"uid":prior_uid,"task":prior_task},
                "replacement":{"uid":replacement_uid,"task":replacement_task},
            }),
        )?;
        confirmed_epoch(&response)
    }

    /// Grant specific earlier completed source tasks to different subsequent
    /// target tasks. The authority checks task ownership, plan registration
    /// times, scenario/question disjointness, and actual source completion.
    pub fn authorize_target(
        socket: &Path,
        owner_key: &[u8; 32],
        source_uid: &str,
        target_uid: &str,
        links: &[SourceTargetLink],
    ) -> anyhow::Result<Self> {
        ensure!(
            registered_uid(source_uid)
                && registered_uid(target_uid)
                && source_uid != target_uid
                && !links.is_empty(),
            "source and target must be distinct registered episodes"
        );
        let response = exchange(
            socket,
            &json!({
                "op":"authorize_target", "owner_key":hex(owner_key),
                "source_uid":source_uid, "target_uid":target_uid, "links":links,
            }),
        )?;
        let epoch = confirmed_epoch(&response)?;
        let grants: Vec<Grant> = serde_json::from_value(response["capabilities"].clone())?;
        ensure!(
            grants.len() == links.len(),
            "partial target capability response"
        );
        let mut scoped = BTreeMap::new();
        for grant in grants {
            ensure!(
                digest(&grant.capability)
                    && grant.source_uid == source_uid
                    && grant.target_uid == target_uid
                    && grant.source_task != grant.target_task
                    && links
                        .iter()
                        .any(|link| link.source_task == grant.source_task
                            && link.target_task == grant.target_task),
                "mismatched disjoint target grant"
            );
            ensure!(
                scoped
                    .insert((grant.principal.clone(), grant.target_task.clone()), grant)
                    .is_none(),
                "duplicate target task grant"
            );
        }
        Ok(Self {
            socket: socket.to_owned(),
            target_uid: target_uid.into(),
            epoch,
            grants: scoped,
        })
    }

    /// Query a single assigned target task on a bounded blocking worker. Any
    /// withdrawn, superseded, revoked, expired, or cross-task grant fails closed.
    pub fn query(&self, principal: &str, target_task: &str) -> Result<SourceEpisode, ModelError> {
        self.query_checked(principal, target_task).map_err(|_| {
            ModelError::Backend("source-bound memory unavailable for assigned target task".into())
        })
    }

    fn query_checked(&self, principal: &str, target_task: &str) -> anyhow::Result<SourceEpisode> {
        let grant = self
            .grants
            .get(&(principal.to_owned(), target_task.to_owned()))
            .context("no target-scoped grant")?;
        let response = exchange(
            &self.socket,
            &json!({
                "op":"query", "principal":principal, "target_uid":self.target_uid,
                "target_task":target_task, "source_uid":grant.source_uid,
                "source_task":grant.source_task, "epoch":self.epoch, "capability":grant.capability,
            }),
        )?;
        ensure!(
            response["ok"] == true
                && response["epoch"] == self.epoch
                && response["source_uid"] == grant.source_uid,
            "source-bound query rejected"
        );
        let receipt = response["receipt"]
            .as_str()
            .context("missing query receipt")?;
        ensure!(digest(receipt), "invalid query receipt");
        let episode: Episode = serde_json::from_value(response["episode"].clone())?;
        ensure!(
            episode.task == grant.source_task
                && episode.agent == principal
                && episode.task != target_task
                && !episode.answer.is_empty()
                && episode.answer.len() <= 4096,
            "cross-task or malformed source episode"
        );
        Ok(SourceEpisode {
            source_uid: grant.source_uid.clone(),
            source_task: episode.task,
            target_uid: self.target_uid.clone(),
            target_task: target_task.into(),
            answer: episode.answer,
            correct: episode.correct,
            receipt: receipt.to_owned(),
            epoch: self.epoch.clone(),
        })
    }
}
