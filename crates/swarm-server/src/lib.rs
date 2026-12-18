//! Standalone pure-Rust UDS model server daemon speaking the binary RWCL adapter protocol.

pub mod engine;

use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::path::Path;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixListener;
use tokio::sync::mpsc;
use tracing::debug;

pub use engine::{
    DEFAULT_MAX_AGENTS, DEFAULT_MAX_CANDIDATES, EngineState, MemoryKind, PROTOCOL_VERSION,
    SwarmServerConfig, SwarmServerEngine,
};
use swarm_model::adapter::frame::{HEADER_LEN, Header, InFrame, Limits, encode_error};

/// Binds a Unix domain socket listener cleanly.
///
/// Refuses regular files and symlinks; unlinks a stale socket only if `S_ISSOCK`.
/// Sets 0600 permissions on Linux.
pub fn bind_uds_listener(socket_path: &Path) -> std::io::Result<UnixListener> {
    if let Ok(meta) = std::fs::symlink_metadata(socket_path) {
        if !meta.file_type().is_socket() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!(
                    "refusing to unlink non-socket file at {}",
                    socket_path.display()
                ),
            ));
        }
        std::fs::remove_file(socket_path)?;
    }
    if let Some(parent) = socket_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let listener = UnixListener::bind(socket_path)?;
    let perms = std::fs::Permissions::from_mode(0o600);
    let _ = std::fs::set_permissions(socket_path, perms);
    Ok(listener)
}

/// Runs the UDS server loop until the listener is dropped or cancellation occurs.
pub async fn serve_listener(
    listener: UnixListener,
    engine: SwarmServerEngine,
    limits: Limits,
) -> std::io::Result<()> {
    loop {
        let (stream, _addr) = listener.accept().await?;
        let engine = engine.clone();
        tokio::spawn(async move {
            handle_connection(stream, engine, limits).await;
        });
    }
}

async fn handle_connection(
    stream: tokio::net::UnixStream,
    engine: SwarmServerEngine,
    limits: Limits,
) {
    let (mut reader, mut writer) = stream.into_split();
    let (tx, mut rx) = mpsc::channel::<Vec<u8>>(128);

    // Dedicated sequential writer task ensures no partial/interleaved frame writes
    let writer_task = tokio::spawn(async move {
        while let Some(frame) = rx.recv().await {
            if let Err(e) = writer.write_all(&frame).await {
                debug!("writer closed: {e}");
                break;
            }
        }
    });

    loop {
        let mut head = [0u8; HEADER_LEN];
        match reader.read_exact(&mut head).await {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => {
                debug!("reader EOF/error: {e}");
                break;
            }
        }

        let header = match Header::decode(&head, &limits) {
            Ok(h) => h,
            Err(e) => {
                let rid = u64::from_le_bytes(head[8..16].try_into().unwrap_or_default());
                if let Ok(err_bytes) =
                    encode_error::<serde_json::Value>(rid, "FRAME_ERROR", &e.to_string(), None)
                {
                    let _ = tx.send(err_bytes).await;
                }
                break;
            }
        };

        let mut meta = vec![0u8; header.meta_len as usize];
        if let Err(e) = reader.read_exact(&mut meta).await {
            debug!("failed reading meta: {e}");
            break;
        }

        let mut blob = vec![0u8; header.blob_len as usize];
        if let Err(e) = reader.read_exact(&mut blob).await {
            debug!("failed reading blob: {e}");
            break;
        }

        let in_frame = match InFrame::new(header, meta, blob, &limits) {
            Ok(f) => f,
            Err(e) => {
                let _ = tx
                    .send(
                        encode_error::<serde_json::Value>(
                            header.request_id,
                            "FRAME_ERROR",
                            &e.to_string(),
                            None,
                        )
                        .unwrap_or_default(),
                    )
                    .await;
                break;
            }
        };

        let engine = engine.clone();
        let tx = tx.clone();
        tokio::spawn(async move {
            let resp_bytes = engine.handle_frame(in_frame);
            let _ = tx.send(resp_bytes).await;
        });
    }

    drop(tx);
    let _ = writer_task.await;
}
