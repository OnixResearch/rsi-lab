//! Task environments: the external process that proposes shell commands and runs them.
//!
//! The runtime never invents a command. It asks the environment process for a bounded
//! candidate list at each step, scores those candidates like any other action, and asks the
//! same process to run the chosen one. The environment owns the sandbox (a container, a
//! working directory, a timeout policy); the runtime owns validation, identity, persistence
//! and the trace. Two ops over one Unix domain socket, one JSON object per line:
//!
//! ```text
//! -> {"op":"propose","task":"t1","question":"…","observations":[{"command":"ls","stdout":"…",…}],"max":4}
//! <- {"proposals":[{"id":"p1","command":"ls -la","rationale":"…"}]}
//! -> {"op":"run","task":"t1","step":1,"command":"ls -la"}
//! <- {"stdout":"…","stderr":"","exit_code":0,"timed_out":false,"truncated":false}
//! ```
//!
//! A failed op answers `{"error":"…"}`; a reply that does not match this module's schema is
//! an error, never an empty result. See docs/ARCHITECTURE.md, "Task environments".

use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

/// Bound on one environment reply line (`propose` proposals or a command's output).
pub const DEFAULT_MAX_REPLY_BYTES: usize = 256 * 1024;
/// Hard ceiling on bytes buffered for a single UDS environment line before newline check (issue #128).
pub const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// A command line the environment offers as a candidate action.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proposal {
    /// Environment-scoped identity of this proposal (`[A-Za-z0-9._:-]{1,64}`).
    pub id: String,
    /// The exact command line the runtime would run (empty for an `sql` proposal).
    #[serde(default)]
    pub command: String,
    /// A statement for the run's shared database (`--shared-db`) instead of a shell command.
    /// The runtime executes it itself, against the file every agent shares. At most one of
    /// `command` and `sql` is set.
    #[serde(default)]
    pub sql: Option<String>,
    /// Why the environment offers it (goes to the trace, never to the scorer).
    #[serde(default)]
    pub rationale: String,
}

impl Proposal {
    pub fn shell(id: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            command: command.into(),
            sql: None,
            rationale: String::new(),
        }
    }

    pub fn sql(id: impl Into<String>, statement: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            command: String::new(),
            sql: Some(statement.into()),
            rationale: String::new(),
        }
    }

    pub fn with_rationale(mut self, rationale: impl Into<String>) -> Self {
        self.rationale = rationale.into();
        self
    }

    /// What the candidate says it does: the statement for SQL, the command otherwise.
    pub fn text(&self) -> &str {
        self.sql.as_deref().unwrap_or(&self.command)
    }

    pub fn is_sql(&self) -> bool {
        self.sql.is_some()
    }

    /// Whether `id` has the documented proposal id format, `[A-Za-z0-9._:-]{1,64}`. The runtime
    /// offers no proposal whose id does not.
    pub fn valid_id(id: &str) -> bool {
        (1..=64).contains(&id.len())
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    }
}

/// One executed command, as the task remembers it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observation {
    #[serde(default)]
    pub command: String,
    /// The statement this observation is about, when the runtime executed SQL instead of a
    /// shell command (then `command` is empty).
    #[serde(default)]
    pub sql: Option<String>,
    /// Step number within the task, from 1.
    pub step: u32,
    #[serde(default)]
    pub stdout: String,
    #[serde(default)]
    pub stderr: String,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(default)]
    pub truncated: bool,
}

impl Observation {
    /// Text the runtime ingests and shows the scorer: the command and its output, bounded by
    /// the caller. stderr is included only when non-empty.
    pub fn describe(&self) -> String {
        let mut out = match &self.sql {
            Some(statement) => format!("$ sql: {statement}"),
            None => format!("$ {}", self.command),
        };
        if self.exit_code.is_some_and(|c| c != 0) || self.timed_out {
            let how = if self.timed_out {
                "timed out".to_owned()
            } else {
                format!("exit {}", self.exit_code.unwrap_or(-1))
            };
            out.push_str(&format!(" ({how})"));
        }
        if !self.stdout.trim().is_empty() {
            out.push('\n');
            out.push_str(self.stdout.trim_end());
        }
        if !self.stderr.trim().is_empty() {
            out.push_str("\n[stderr]\n");
            out.push_str(self.stderr.trim_end());
        }
        out
    }
}

/// What one `run` op answered.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandOutput {
    #[serde(default)]
    pub stdout: String,
    #[serde(default)]
    pub stderr: String,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(default)]
    pub truncated: bool,
}

/// What the runtime asks the environment to run. `task` and `step` let the environment keep
/// its own at-most-once record across runtime restarts (the runtime never re-runs a command,
/// but the environment may still be finishing one whose runtime died).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunRequest {
    pub task: String,
    pub step: u32,
    pub command: String,
}

/// What the runtime asks the environment to propose for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProposalRequest {
    pub task: String,
    /// The agent that holds `task`, on whose behalf the runtime would run a proposal. A
    /// proposing environment needs it to write, attribute or ask anything about one agent
    /// (e.g. a note in the shared database).
    #[serde(default)]
    pub agent: String,
    pub question: String,
    pub observations: Vec<Observation>,
    /// Upper bound on the reply's proposal count (the runtime also bounds it).
    pub max: u8,
}

#[derive(Debug, thiserror::Error)]
pub enum EnvironmentError {
    #[error("no task environment configured")]
    Unconfigured,
    #[error("environment I/O failed: {0}")]
    Io(String),
    #[error("environment request exceeded its deadline")]
    Timeout,
    #[error("environment replied with an error: {0}")]
    Refused(String),
    #[error("environment reply is not valid: {0}")]
    Invalid(String),
}

/// The runtime's whole view of the external owner of a task sandbox.
#[async_trait]
pub trait CommandEnvironment: Send + Sync + fmt::Debug {
    /// Bounded candidate commands for the task's next step.
    async fn propose(&self, request: &ProposalRequest) -> Result<Vec<Proposal>, EnvironmentError>;
    /// Runs one command line and reports its bounded output.
    async fn run(&self, request: &RunRequest) -> Result<CommandOutput, EnvironmentError>;
}

#[derive(Serialize)]
struct ProposeRequest<'a> {
    op: &'a str,
    task: &'a str,
    agent: &'a str,
    question: &'a str,
    observations: &'a [Observation],
    max: u8,
}

#[derive(Serialize)]
struct RunLine<'a> {
    op: &'a str,
    task: &'a str,
    step: u32,
    command: &'a str,
}

#[derive(Deserialize)]
struct ProposeReply {
    #[serde(default)]
    proposals: Option<Vec<Proposal>>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
struct RunReply {
    #[serde(default)]
    stdout: Option<String>,
    #[serde(default)]
    stderr: Option<String>,
    #[serde(default)]
    exit_code: Option<i32>,
    #[serde(default)]
    timed_out: Option<bool>,
    #[serde(default)]
    truncated: Option<bool>,
    #[serde(default)]
    error: Option<String>,
}

/// Environment client for one Unix domain socket. Each op opens its own connection: the
/// environment is a daemon, ops are rare (one per decision and per executed command), and a
/// stale connection must never turn a proposal into a hang.
#[derive(Clone, Debug)]
pub struct SocketEnvironment {
    path: PathBuf,
    timeout: Duration,
    /// Bound on one reply line (a proposal list or a command's output).
    max_reply_bytes: usize,
}

impl SocketEnvironment {
    pub fn new(path: PathBuf, timeout: Duration, max_reply_bytes: usize) -> Self {
        Self {
            path,
            timeout,
            max_reply_bytes,
        }
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    async fn call(&self, line: String) -> Result<String, EnvironmentError> {
        let io = |e: std::io::Error| EnvironmentError::Io(e.to_string());
        let exchange = async {
            let mut stream = UnixStream::connect(&self.path).await.map_err(io)?;
            stream.write_all(line.as_bytes()).await.map_err(io)?;
            stream.write_all(b"\n").await.map_err(io)?;
            stream.flush().await.map_err(io)?;
            let limit = self.max_reply_bytes.min(MAX_LINE_BYTES);
            let cap = (limit as u64).saturating_add(1);
            let mut reader = BufReader::new(stream).take(cap);
            let mut raw = Vec::new();
            let n = reader.read_until(b'\n', &mut raw).await.map_err(io)?;
            if n == 0 {
                return Err(EnvironmentError::Io(
                    "connection closed with no reply".into(),
                ));
            }
            if raw.len() > limit {
                return Err(EnvironmentError::Invalid(format!(
                    "reply exceeds limit of {} bytes",
                    limit
                )));
            }
            let reply = String::from_utf8(raw)
                .map_err(|e| EnvironmentError::Invalid(format!("reply is not UTF-8: {e}")))?;
            Ok(reply)
        };
        match tokio::time::timeout(self.timeout, exchange).await {
            Ok(result) => result,
            Err(_) => Err(EnvironmentError::Timeout),
        }
    }
}

#[async_trait]
impl CommandEnvironment for SocketEnvironment {
    async fn propose(&self, request: &ProposalRequest) -> Result<Vec<Proposal>, EnvironmentError> {
        let line = serde_json::to_string(&ProposeRequest {
            op: "propose",
            task: &request.task,
            agent: &request.agent,
            question: &request.question,
            observations: &request.observations,
            max: request.max,
        })
        .map_err(|e| EnvironmentError::Invalid(format!("request encoding: {e}")))?;
        let reply = self.call(line).await?;
        let parsed: ProposeReply = serde_json::from_str(&reply)
            .map_err(|e| EnvironmentError::Invalid(format!("reply is not JSON: {e}")))?;
        if let Some(error) = parsed.error {
            return Err(EnvironmentError::Refused(error));
        }
        parsed
            .proposals
            .ok_or_else(|| EnvironmentError::Invalid("reply has no proposals field".into()))
    }

    async fn run(&self, request: &RunRequest) -> Result<CommandOutput, EnvironmentError> {
        let line = serde_json::to_string(&RunLine {
            op: "run",
            task: &request.task,
            step: request.step,
            command: &request.command,
        })
        .map_err(|e| EnvironmentError::Invalid(format!("request encoding: {e}")))?;
        let reply = self.call(line).await?;
        let parsed: RunReply = serde_json::from_str(&reply)
            .map_err(|e| EnvironmentError::Invalid(format!("reply is not JSON: {e}")))?;
        if let Some(error) = parsed.error {
            return Err(EnvironmentError::Refused(error));
        }
        let Some(stdout) = parsed.stdout else {
            return Err(EnvironmentError::Invalid(
                "reply has no stdout field".into(),
            ));
        };
        Ok(CommandOutput {
            stdout,
            stderr: parsed.stderr.unwrap_or_default(),
            exit_code: parsed.exit_code,
            timed_out: parsed.timed_out.unwrap_or(false),
            truncated: parsed.truncated.unwrap_or(false),
        })
    }
}

/// Offline stand-in for tests and the deterministic rule-table episodes: fixed proposals per
/// task step and a fixed output per command. Like every test stand-in it is labelled
/// `deterministic-test` by the backend that runs beside it, so its output can never be
/// mistaken for an environment's.
#[derive(Debug, Default)]
pub struct ScriptedEnvironment {
    /// Proposals by step index (0 = the first proposal request of a task). The last entry
    /// repeats once used up.
    pub proposals: Vec<Vec<Proposal>>,
    /// Command line -> output. A missing command fails with "not scripted".
    pub outputs: Vec<(String, CommandOutput)>,
    /// One proposal request per call, for assertions.
    pub requests: parking_lot::Mutex<Vec<ProposalRequest>>,
}

impl ScriptedEnvironment {
    pub fn new(proposals: Vec<Vec<Proposal>>, outputs: Vec<(String, CommandOutput)>) -> Self {
        Self {
            proposals,
            outputs,
            requests: parking_lot::Mutex::new(Vec::new()),
        }
    }

    pub fn request_count(&self) -> usize {
        self.requests.lock().len()
    }
}

#[async_trait]
impl CommandEnvironment for ScriptedEnvironment {
    async fn propose(&self, request: &ProposalRequest) -> Result<Vec<Proposal>, EnvironmentError> {
        let mut requests = self.requests.lock();
        let index = requests.len().min(self.proposals.len().saturating_sub(1));
        requests.push(request.clone());
        drop(requests);
        Ok(self.proposals.get(index).cloned().unwrap_or_default())
    }

    async fn run(&self, request: &RunRequest) -> Result<CommandOutput, EnvironmentError> {
        self.outputs
            .iter()
            .find(|(c, _)| c == &request.command)
            .map(|(_, out)| out.clone())
            .ok_or_else(|| {
                EnvironmentError::Refused(format!("command is not scripted: {}", request.command))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tokio::io::AsyncReadExt;
    use tokio::net::UnixListener;

    /// Serves one line per connection with `reply` until `stop` is set; returns what each
    /// connection sent. The listener is bound before the client may connect: the environment
    /// process (not a racing thread) owns the bind in the real thing too.
    fn serve(
        path: PathBuf,
        reply: String,
    ) -> (
        Arc<parking_lot::Mutex<Vec<String>>>,
        Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<()>,
    ) {
        use std::sync::atomic::Ordering;
        let std_listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
        std_listener.set_nonblocking(true).unwrap();
        let seen: Arc<parking_lot::Mutex<Vec<String>>> = Arc::default();
        let stop: Arc<std::sync::atomic::AtomicBool> = Arc::default();
        let (log, halt) = (seen.clone(), stop.clone());
        let handle = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async move {
                let listener = UnixListener::from_std(std_listener).unwrap();
                while !halt.load(Ordering::Relaxed) {
                    let Ok(served) =
                        tokio::time::timeout(Duration::from_millis(20), listener.accept()).await
                    else {
                        continue;
                    };
                    let Ok((mut stream, _)) = served else {
                        return;
                    };
                    let mut line = String::new();
                    if tokio::io::BufReader::new(&mut stream)
                        .read_line(&mut line)
                        .await
                        .unwrap_or(0)
                        == 0
                    {
                        continue;
                    }
                    log.lock().push(line.trim_end().to_owned());
                    let _ = stream.write_all(reply.as_bytes()).await;
                    let _ = stream.write_all(b"\n").await;
                }
            });
        });
        (seen, stop, handle)
    }

    fn stop(stop: Arc<std::sync::atomic::AtomicBool>, handle: std::thread::JoinHandle<()>) {
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        handle.join().unwrap();
    }

    #[tokio::test]
    async fn socket_environment_speaks_the_documented_json_lines() {
        let dir = crate::persist::TestDir::new("env-socket");
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("env.sock");
        let reply = r#"{"proposals":[{"id":"p1","command":"ls -la","rationale":"list"}]}"#;
        let (seen, halt, handle) = serve(path.clone(), reply.into());
        let env = SocketEnvironment::new(
            path.clone(),
            Duration::from_secs(5),
            DEFAULT_MAX_REPLY_BYTES,
        );
        let proposals = env
            .propose(&ProposalRequest {
                task: "t1".into(),
                agent: "a0".into(),
                question: "what is here?".into(),
                observations: Vec::new(),
                max: 4,
            })
            .await
            .unwrap();
        assert_eq!(
            proposals,
            vec![Proposal::shell("p1", "ls -la").with_rationale("list")]
        );
        stop(halt, handle);
        let propose_line: serde_json::Value =
            serde_json::from_str(&seen.lock()[0]).expect("request is JSON");
        assert_eq!(propose_line["op"], serde_json::json!("propose"));
        assert_eq!(propose_line["task"], serde_json::json!("t1"));
        assert_eq!(propose_line["max"], serde_json::json!(4));
        let dir2 = crate::persist::TestDir::new("env-socket-run");
        std::fs::create_dir_all(&dir2.0).unwrap();
        let path2 = dir2.0.join("env.sock");
        let (seen2, halt2, handle2) = serve(
            path2.clone(),
            r#"{"stdout":"hi\n","stderr":"","exit_code":0,"timed_out":false,"truncated":false}"#
                .into(),
        );
        let env2 = SocketEnvironment::new(path2, Duration::from_secs(5), DEFAULT_MAX_REPLY_BYTES);
        let out = env2
            .run(&RunRequest {
                task: "t1".into(),
                step: 3,
                command: "echo hi".into(),
            })
            .await
            .unwrap();
        assert_eq!(out.stdout, "hi\n");
        assert_eq!(out.exit_code, Some(0));
        stop(halt2, handle2);
        let sent = seen2.lock()[0].clone();
        let parsed: serde_json::Value = serde_json::from_str(&sent).unwrap();
        assert_eq!(parsed["op"], serde_json::json!("run"));
        assert_eq!(parsed["task"], serde_json::json!("t1"));
        assert_eq!(parsed["step"], serde_json::json!(3));
        assert_eq!(parsed["command"], serde_json::json!("echo hi"));
    }

    #[tokio::test]
    async fn socket_environment_maps_refusals_oversized_replies_and_silence() {
        let dir = crate::persist::TestDir::new("env-socket-errors");
        std::fs::create_dir_all(&dir.0).unwrap();
        // An error reply is a refusal, never an empty result.
        let path = dir.0.join("refuse.sock");
        let (_, halt, handle) = serve(path.clone(), r#"{"error":"sandbox unavailable"}"#.into());
        let env = SocketEnvironment::new(path, Duration::from_secs(5), DEFAULT_MAX_REPLY_BYTES);
        let err = env
            .run(&RunRequest {
                task: "t1".into(),
                step: 1,
                command: "ls".into(),
            })
            .await
            .unwrap_err();
        assert!(matches!(err, EnvironmentError::Refused(ref m) if m == "sandbox unavailable"));
        stop(halt, handle);
        // A reply over the bound is refused before it is parsed.
        let path = dir.0.join("huge.sock");
        let (_, halt, handle) = serve(path.clone(), "x".repeat(4096));
        let env = SocketEnvironment::new(path, Duration::from_secs(5), 1024);
        let err = env
            .propose(&ProposalRequest {
                task: "t1".into(),
                agent: "a0".into(),
                question: "q".into(),
                observations: Vec::new(),
                max: 1,
            })
            .await
            .unwrap_err();
        assert!(matches!(err, EnvironmentError::Invalid(_)));
        stop(halt, handle);
        // No socket at all is an I/O error, not a hang.
        let env = SocketEnvironment::new(
            dir.0.join("absent.sock"),
            Duration::from_secs(5),
            DEFAULT_MAX_REPLY_BYTES,
        );
        let err = env
            .run(&RunRequest {
                task: "t1".into(),
                step: 1,
                command: "ls".into(),
            })
            .await
            .unwrap_err();
        assert!(matches!(err, EnvironmentError::Io(_)));
    }

    #[tokio::test]
    async fn socket_environment_gives_up_on_a_silent_environment() {
        let dir = crate::persist::TestDir::new("env-socket-silent");
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("env.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let server = tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let mut buf = vec![0u8; 256];
            let _ = stream.read(&mut buf).await;
            // Never answers.
            tokio::time::sleep(Duration::from_secs(30)).await;
        });
        let env = SocketEnvironment::new(path, Duration::from_millis(200), DEFAULT_MAX_REPLY_BYTES);
        let err = env
            .run(&RunRequest {
                task: "t1".into(),
                step: 1,
                command: "ls".into(),
            })
            .await
            .unwrap_err();
        assert!(matches!(err, EnvironmentError::Timeout));
        server.abort();
    }

    #[test]
    fn observation_describes_command_and_output() {
        let o = Observation {
            command: "ls".into(),
            sql: None,
            step: 1,
            stdout: "a\nb\n".into(),
            stderr: String::new(),
            exit_code: Some(0),
            timed_out: false,
            truncated: false,
        };
        assert_eq!(o.describe(), "$ ls\na\nb");
        let failed = Observation {
            exit_code: Some(2),
            stdout: String::new(),
            stderr: "boom".into(),
            ..o.clone()
        };
        assert_eq!(failed.describe(), "$ ls (exit 2)\n[stderr]\nboom");
        let timed = Observation {
            timed_out: true,
            exit_code: None,
            ..o
        };
        assert_eq!(timed.describe(), "$ ls (timed out)\na\nb");
    }
}
