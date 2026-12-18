//! One multiplexed Unix-socket connection to the Python adapter: requests carry a
//! `request_id`; a reader task routes responses (which may arrive out of order) to waiters.
//!
//! Requests are written by a dedicated writer task fed complete frames through a channel,
//! so a caller that is cancelled (dropped) can never leave a partial frame on the stream.
//! The per-call timeout covers enqueueing the frame and waiting for its response.
//!
//! Timeouts never desynchronize the stream: responses are matched by `request_id`, and the
//! waiter of a timed-out call is removed, so its late response is discarded and can never be
//! taken as a later call's reply.  When a state-mutating call ([`mutates_state`]) times out
//! after its frame was handed to the writer, its server-side outcome is unknown: the
//! connection is marked poisoned and closed (so the Python adapter drops any ops still queued
//! on it), and [`super::AdapterBackend`] reconnects and reconciles state on the next call.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use serde::Serialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::sync::{mpsc, oneshot};

use super::frame::{FrameError, HEADER_LEN, Header, InFrame, Limits, OutTensor, encode_request};

/// Complete frames queued for the writer task.
const WRITE_QUEUE: usize = 64;

/// Ops that mutate per-agent state in the adapter registry: if one times out after its
/// request frame was sent, the connection is poisoned so [`super::AdapterBackend`] reconnects
/// and reconciles before any retry.  Read-only ops (and `snapshot` / `release_snapshot`, which
/// never change live agent offsets) leave the multiplexed connection intact and discard any
/// late response by `request_id`.
pub const STATE_MUTATING_OPS: &[&str] = &[
    "init_state",
    "ingest",
    "fork_state",
    "restore_state",
    "drop_state",
];

/// True when a timed-out `op` leaves per-agent state in the adapter uncertain.
pub fn mutates_state(op: &str) -> bool {
    STATE_MUTATING_OPS.contains(&op)
}

#[derive(Debug, thiserror::Error)]
pub enum ConnError {
    #[error("adapter connection closed: {0}")]
    Closed(String),
    #[error("adapter call {op} timed out after {after:?}")]
    Timeout { op: String, after: Duration },
    /// A state-mutating call timed out after it was sent: its outcome is unknown, so the
    /// connection was poisoned and closed; [`super::AdapterBackend`] reconnects on the next call.
    #[error("adapter connection poisoned: {0}")]
    Poisoned(String),
    #[error(transparent)]
    Frame(#[from] FrameError),
}

type Waiter = oneshot::Sender<Result<InFrame, String>>;

#[derive(Default)]
struct Pending {
    waiters: HashMap<u64, Waiter>,
    closed: Option<String>,
}

impl Pending {
    /// Marks the connection dead and fails every waiting call.
    fn close(&mut self, reason: String) {
        if self.closed.is_none() {
            self.closed = Some(reason.clone());
        }
        for (_, w) in self.waiters.drain() {
            let _ = w.send(Err(reason.clone()));
        }
    }
}

pub struct Connection {
    frames: mpsc::Sender<Vec<u8>>,
    pending: Arc<parking_lot::Mutex<Pending>>,
    poisoned: AtomicBool,
    next_id: AtomicU64,
    timeout: Duration,
    reader: tokio::task::JoinHandle<()>,
    writer: tokio::task::JoinHandle<()>,
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.reader.abort();
        self.writer.abort();
    }
}

/// Removes a call's waiter if the call ends without its response (timeout, cancellation).
struct WaiterGuard<'a> {
    pending: &'a parking_lot::Mutex<Pending>,
    id: u64,
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.pending.lock().waiters.remove(&self.id);
    }
}

async fn read_frame(r: &mut OwnedReadHalf, limits: &Limits) -> Result<InFrame, FrameError> {
    let mut head = [0u8; HEADER_LEN];
    r.read_exact(&mut head).await?;
    let h = Header::decode(&head, limits)?; // limits checked before allocating the payload
    let mut meta = vec![0u8; h.meta_len as usize];
    r.read_exact(&mut meta).await?;
    let mut blob = vec![0u8; h.blob_len as usize];
    r.read_exact(&mut blob).await?;
    InFrame::new(h, meta, blob, limits)
}

async fn reader_loop(
    mut r: OwnedReadHalf,
    pending: Arc<parking_lot::Mutex<Pending>>,
    limits: Limits,
) {
    let reason = loop {
        match read_frame(&mut r, &limits).await {
            Ok(frame) => {
                let waiter = pending.lock().waiters.remove(&frame.header.request_id);
                // A missing waiter means the caller timed out or cancelled; the late response
                // is dropped and can never satisfy another request's waiter.
                if let Some(w) = waiter {
                    let _ = w.send(Ok(frame));
                }
            }
            Err(e) => break e.to_string(),
        }
    };
    pending.lock().close(reason);
}

async fn writer_loop(
    mut w: OwnedWriteHalf,
    mut frames: mpsc::Receiver<Vec<u8>>,
    pending: Arc<parking_lot::Mutex<Pending>>,
) {
    while let Some(buf) = frames.recv().await {
        if let Err(e) = w.write_all(&buf).await {
            pending.lock().close(format!("write failed: {e}"));
            return;
        }
    }
}

impl Connection {
    pub async fn connect(path: &Path, limits: Limits, timeout: Duration) -> std::io::Result<Self> {
        let stream = UnixStream::connect(path).await?;
        let (r, w) = stream.into_split();
        let pending = Arc::new(parking_lot::Mutex::new(Pending::default()));
        let (frames, rx) = mpsc::channel(WRITE_QUEUE);
        let reader = tokio::spawn(reader_loop(r, pending.clone(), limits));
        let writer = tokio::spawn(writer_loop(w, rx, pending.clone()));
        Ok(Self {
            frames,
            pending,
            poisoned: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
            timeout,
            reader,
            writer,
        })
    }

    /// True once a timed-out state-mutating call has poisoned this connection.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    fn closed_or_poisoned(&self, reason: String) -> ConnError {
        if self.is_poisoned() {
            ConnError::Poisoned(reason)
        } else {
            ConnError::Closed(reason)
        }
    }

    /// Sends one request and waits for its response frame (response or error kind).
    /// Cancel-safe: dropping the returned future never corrupts the stream.
    pub async fn call<A: Serialize>(
        &self,
        op: &str,
        args: &A,
        tensors: &[OutTensor<'_>],
    ) -> Result<InFrame, ConnError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let buf = encode_request(id, op, args, tensors)?;
        let (tx, rx) = oneshot::channel();
        {
            let mut p = self.pending.lock();
            if let Some(reason) = &p.closed {
                return Err(self.closed_or_poisoned(reason.clone()));
            }
            p.waiters.insert(id, tx);
        }
        let _guard = WaiterGuard {
            pending: &self.pending,
            id,
        };
        // Set once the complete frame is in the writer queue: from then on the adapter may
        // receive and apply it even if the caller times out.
        let sent = AtomicBool::new(false);
        let exchange = async {
            self.frames
                .send(buf)
                .await
                .map_err(|_| self.closed_or_poisoned("writer task ended".into()))?;
            sent.store(true, Ordering::Release);
            match rx.await {
                Ok(Ok(frame)) => Ok(frame),
                Ok(Err(reason)) => Err(self.closed_or_poisoned(reason)),
                Err(_) => Err(self.closed_or_poisoned("reader task ended".into())),
            }
        };
        match tokio::time::timeout(self.timeout, exchange).await {
            Ok(r) => r,
            Err(_) if sent.load(Ordering::Acquire) && mutates_state(op) => {
                let reason = format!(
                    "call {op} timed out after {:?} with its outcome unknown",
                    self.timeout
                );
                self.poison(reason.clone());
                Err(ConnError::Poisoned(reason))
            }
            Err(_) => Err(ConnError::Timeout {
                op: op.to_owned(),
                after: self.timeout,
            }),
        }
    }

    /// Marks the connection poisoned and closes its socket: fails every waiter, refuses every
    /// later call on this instance, and aborts reader/writer so the adapter sees EOF and skips
    /// this connection's queued ops instead of running them for a client that gave up.
    pub fn poison(&self, reason: String) {
        self.poisoned.store(true, Ordering::Release);
        self.pending.lock().close(reason);
        self.reader.abort();
        self.writer.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::super::frame::KIND_RESPONSE;
    use super::*;
    use tokio::net::UnixListener;

    #[derive(Serialize)]
    struct Args {
        n: u64,
    }

    /// Socket path `<temp>/swarm-adapter-conn-<pid>-<name>`, removed when dropped.
    struct Sock(std::path::PathBuf);

    impl std::ops::Deref for Sock {
        type Target = std::path::Path;
        fn deref(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for Sock {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    impl AsRef<std::path::Path> for Sock {
        fn as_ref(&self) -> &std::path::Path {
            &self.0
        }
    }

    fn sock(name: &str) -> Sock {
        let p =
            std::env::temp_dir().join(format!("swarm-adapter-conn-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&p);
        Sock(p)
    }

    /// Reads one request frame (header + meta + blob) from a fake adapter's side.
    async fn read_request(s: &mut UnixStream) -> Option<(u64, Vec<u8>)> {
        let mut head = [0u8; HEADER_LEN];
        s.read_exact(&mut head).await.ok()?;
        let h = Header::decode(&head, &Limits::default()).expect("well-formed header");
        let mut meta = vec![0u8; h.meta_len as usize];
        s.read_exact(&mut meta).await.ok()?;
        let mut blob = vec![0u8; h.blob_len as usize];
        s.read_exact(&mut blob).await.ok()?;
        Some((h.request_id, meta))
    }

    async fn respond(s: &mut UnixStream, request_id: u64, n: u64) {
        #[derive(Serialize)]
        struct R {
            op: &'static str,
            result: Args,
        }
        let meta = rmp_serde::to_vec_named(&R {
            op: "echo",
            result: Args { n },
        })
        .unwrap();
        let h = Header {
            kind: KIND_RESPONSE,
            request_id,
            meta_len: meta.len() as u32,
            blob_len: 0,
        };
        s.write_all(&h.encode()).await.unwrap();
        s.write_all(&meta).await.unwrap();
    }

    fn n_of(frame: &InFrame) -> u64 {
        #[derive(serde::Deserialize)]
        struct R {
            result: RN,
        }
        #[derive(serde::Deserialize)]
        struct RN {
            n: u64,
        }
        frame.meta_as::<R>().unwrap().result.n
    }

    fn request_n(meta: &[u8]) -> u64 {
        #[derive(serde::Deserialize)]
        struct M {
            args: RN,
        }
        #[derive(serde::Deserialize)]
        struct RN {
            n: u64,
        }
        rmp_serde::from_slice::<M>(meta).unwrap().args.n
    }

    #[tokio::test]
    async fn responses_are_routed_by_request_id_even_out_of_order() {
        let path = sock("order.sock");
        let listener = UnixListener::bind(&path).unwrap();
        tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            let a = read_request(&mut s).await.unwrap();
            let b = read_request(&mut s).await.unwrap();
            // Answer in reverse order, echoing each request's argument.
            respond(&mut s, b.0, request_n(&b.1)).await;
            respond(&mut s, a.0, request_n(&a.1)).await;
        });
        let conn = Arc::new(
            Connection::connect(&path, Limits::default(), Duration::from_secs(5))
                .await
                .unwrap(),
        );
        let (c1, c2) = (conn.clone(), conn.clone());
        let t1 =
            tokio::spawn(async move { n_of(&c1.call("echo", &Args { n: 1 }, &[]).await.unwrap()) });
        tokio::time::sleep(Duration::from_millis(20)).await;
        let t2 =
            tokio::spawn(async move { n_of(&c2.call("echo", &Args { n: 2 }, &[]).await.unwrap()) });
        assert_eq!((t1.await.unwrap(), t2.await.unwrap()), (1, 2));
    }

    /// A caller dropped while its (large) frame is still being written must not leave a
    /// partial frame: the fake adapter reads it slowly, then a second call must work.
    #[tokio::test]
    async fn cancelled_call_never_truncates_a_frame() {
        let path = sock("cancel.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let server = tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            // Let the client's socket buffer fill before reading anything.
            tokio::time::sleep(Duration::from_millis(200)).await;
            let mut seen = Vec::new();
            while seen.len() < 2 {
                let (id, meta) = read_request(&mut s).await.expect("well-formed frames only");
                seen.push(request_n(&meta));
                respond(&mut s, id, request_n(&meta)).await;
            }
            seen
        });
        let conn = Connection::connect(&path, Limits::default(), Duration::from_secs(10))
            .await
            .unwrap();
        let big = vec![7u8; 8 << 20];
        let tensor = OutTensor {
            name: "blob",
            dtype: "u8",
            shape: vec![big.len() as u64],
            data: &big,
        };
        // Poll the big call briefly (it is mid-write), then drop it.
        let r = tokio::time::timeout(
            Duration::from_millis(30),
            conn.call("echo", &Args { n: 1 }, std::slice::from_ref(&tensor)),
        )
        .await;
        assert!(
            r.is_err(),
            "the big call was still in flight when cancelled"
        );
        let frame = conn.call("echo", &Args { n: 2 }, &[]).await.unwrap();
        assert_eq!(n_of(&frame), 2);
        assert_eq!(server.await.unwrap(), [1, 2], "both frames arrived intact");
        assert!(conn.pending.lock().waiters.is_empty(), "no leaked waiters");
    }

    /// The timeout covers enqueueing: an adapter that never reads cannot block a call
    /// past its timeout.
    #[tokio::test]
    async fn timeout_covers_a_stalled_write() {
        let path = sock("stall.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let _server = tokio::spawn(async move {
            let (s, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(30)).await;
            drop(s);
        });
        let conn = Connection::connect(&path, Limits::default(), Duration::from_millis(300))
            .await
            .unwrap();
        let big = vec![0u8; 16 << 20];
        let tensor = OutTensor {
            name: "blob",
            dtype: "u8",
            shape: vec![big.len() as u64],
            data: &big,
        };
        let started = std::time::Instant::now();
        for n in 0..3 {
            let r = conn
                .call("echo", &Args { n }, std::slice::from_ref(&tensor))
                .await;
            assert!(matches!(r, Err(ConnError::Timeout { .. })), "{r:?}");
        }
        assert!(started.elapsed() < Duration::from_secs(3));
    }

    #[tokio::test]
    async fn adapter_exit_fails_calls_as_closed() {
        let path = sock("exit.sock");
        let listener = UnixListener::bind(&path).unwrap();
        tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            let _ = read_request(&mut s).await;
            // Adapter dies without answering.
        });
        let conn = Connection::connect(&path, Limits::default(), Duration::from_secs(5))
            .await
            .unwrap();
        let r = conn.call("echo", &Args { n: 1 }, &[]).await;
        assert!(matches!(r, Err(ConnError::Closed(_))), "{r:?}");
        let r = conn.call("echo", &Args { n: 2 }, &[]).await;
        assert!(
            matches!(r, Err(ConnError::Closed(_))),
            "stays closed: {r:?}"
        );
    }

    /// A read-only call that times out leaves the connection usable, and its late response
    /// (arriving before the next call's own reply) is discarded by `request_id`: it can never
    /// be taken as the next call's reply.
    #[tokio::test]
    async fn late_response_of_a_timed_out_read_never_answers_the_next_call() {
        let path = sock("late.sock");
        let listener = UnixListener::bind(&path).unwrap();
        tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            let first = read_request(&mut s).await.unwrap();
            let second = read_request(&mut s).await.unwrap();
            // the stale reply first, carrying a value the second call must never see
            respond(&mut s, first.0, 1_000).await;
            respond(&mut s, second.0, request_n(&second.1)).await;
        });
        let conn = Connection::connect(&path, Limits::default(), Duration::from_millis(200))
            .await
            .unwrap();
        let r = conn.call("score_hybrid", &Args { n: 1 }, &[]).await;
        assert!(matches!(r, Err(ConnError::Timeout { .. })), "{r:?}");
        assert!(!conn.is_poisoned(), "a read-only timeout does not poison");
        let frame = conn
            .call("score_hybrid", &Args { n: 2 }, &[])
            .await
            .unwrap();
        assert_eq!(
            n_of(&frame),
            2,
            "the late reply to call 1 was not delivered to call 2"
        );
        assert!(conn.pending.lock().waiters.is_empty(), "no leaked waiters");
    }

    /// A state-mutating call that times out after being sent has an unknown outcome: the
    /// connection is poisoned, later calls on that connection fail as poisoned, and the socket
    /// is closed so the adapter skips queued work.
    #[tokio::test]
    async fn mutating_timeout_poisons_and_closes_the_connection() {
        for op in STATE_MUTATING_OPS {
            assert!(mutates_state(op), "{op}");
        }
        for op in [
            "info",
            "read",
            "score_hybrid",
            "snapshot",
            "release_snapshot",
        ] {
            assert!(!mutates_state(op), "{op}");
        }
        let path = sock("poison.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let (eof_tx, eof_rx) = oneshot::channel();
        tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            let _ingest = read_request(&mut s).await.unwrap();
            // never answers; the next read sees the client close the socket
            let next = read_request(&mut s).await;
            let _ = eof_tx.send(next.is_none());
        });
        let conn = Connection::connect(&path, Limits::default(), Duration::from_millis(200))
            .await
            .unwrap();
        let r = conn.call("ingest", &Args { n: 1 }, &[]).await;
        assert!(
            matches!(r, Err(ConnError::Poisoned(ref why)) if why.contains("ingest")),
            "{r:?}"
        );
        assert!(conn.is_poisoned());
        let r = conn.call("score_hybrid", &Args { n: 2 }, &[]).await;
        assert!(matches!(r, Err(ConnError::Poisoned(_))), "{r:?}");
        let saw_eof = tokio::time::timeout(Duration::from_secs(5), eof_rx)
            .await
            .expect("the adapter side sees the socket close")
            .unwrap();
        assert!(
            saw_eof,
            "no further request reached the adapter after poisoning"
        );
        assert!(conn.pending.lock().waiters.is_empty(), "no leaked waiters");
    }

    /// Poisoning wakes every concurrent waiter as `Poisoned` (non-fatal) instead of leaving
    /// them to time out or misreporting the client-initiated abort as a server `Closed`.
    #[tokio::test]
    async fn poisoning_wakes_concurrent_waiters_as_poisoned() {
        let path = sock("poison-many.sock");
        let listener = UnixListener::bind(&path).unwrap();
        tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            while read_request(&mut s).await.is_some() {}
        });
        let conn = Arc::new(
            Connection::connect(&path, Limits::default(), Duration::from_millis(300))
                .await
                .unwrap(),
        );
        let c = conn.clone();
        let slow_read = tokio::spawn(async move {
            // starts after the ingest, so it would time out after it; poisoning ends it first
            tokio::time::sleep(Duration::from_millis(100)).await;
            c.call("read", &Args { n: 2 }, &[]).await
        });
        let r = conn.call("ingest", &Args { n: 1 }, &[]).await;
        assert!(matches!(r, Err(ConnError::Poisoned(_))), "{r:?}");
        let r = slow_read.await.unwrap();
        assert!(matches!(r, Err(ConnError::Poisoned(_))), "{r:?}");
    }
}
