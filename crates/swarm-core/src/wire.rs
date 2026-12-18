//! Bounded framing for irpc over Iroh at our trust boundary.
//!
//! irpc 0.17 frames every remote message as `varint length | postcard`. It checks the
//! length against its own `MAX_MESSAGE_SIZE` (16 MiB) and then allocates the full claimed
//! length before any payload byte has arrived (`vec![0; size]` in `read_request` and in
//! streamed-item receivers). A peer could therefore make us allocate 16 MiB per stream
//! (hundreds of streams per connection) by sending a few bytes. We read requests (server
//! side) and streamed items (client side: `FetchArtifact` chunks, `Subscribe` events)
//! ourselves: the limit comes from [`Limits`](crate::limits::Limits) and the buffer only
//! grows as payload bytes actually arrive. The wire format is unchanged (still irpc's), so
//! this interoperates with stock irpc peers. One-shot replies are read by irpc with
//! `read_to_end(limit)`, which already grows with the data received.

use iroh::endpoint::{Connection, ConnectionError, RecvStream};
use irpc::channel::mpsc;
use irpc::channel::none::NoReceiver;
use irpc::rpc::RemoteService;
use irpc::{Channels, RpcMessage, WithChannels};
use serde::de::DeserializeOwned;

use crate::protocol::{SwarmClient, SwarmMessage, SwarmProtocol};

/// QUIC application close code for "frame larger than this node accepts".
pub const FRAME_TOO_LARGE_CLOSE: u32 = 0x5346;

/// Payload bytes read (and allocated) per step.
const STEP: usize = 16 * 1024;

// Requests are decoded as the bare protocol enum (no span-context wrapper).
const _: () = assert!(!<SwarmProtocol as irpc::Service>::SPAN_PROPAGATION);

#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    #[error("frame of {size} bytes exceeds the limit of {limit}")]
    TooLarge { size: u64, limit: u64 },
    #[error("stream error: {0}")]
    Io(String),
    #[error("invalid frame: {0}")]
    Decode(String),
}

fn io(e: impl std::fmt::Display) -> FrameError {
    FrameError::Io(e.to_string())
}

/// Reads a LEB128 length prefix; `None` if the stream ended before its first byte.
async fn read_varint(recv: &mut RecvStream) -> Result<Option<u64>, FrameError> {
    let mut value = 0u64;
    for i in 0..10 {
        let mut b = [0u8; 1];
        if recv.read(&mut b).await.map_err(io)?.is_none() {
            return if i == 0 {
                Ok(None)
            } else {
                Err(FrameError::Decode("truncated length prefix".into()))
            };
        }
        if i == 9 && b[0] > 1 {
            break;
        }
        value |= u64::from(b[0] & 0x7f) << (7 * i);
        if b[0] & 0x80 == 0 {
            return Ok(Some(value));
        }
    }
    Err(FrameError::Decode("length prefix overflows u64".into()))
}

/// Reads one length-prefixed frame of at most `limit` bytes; `None` at a clean end of
/// stream. Oversize frames are refused before any payload is read.
pub async fn read_frame(recv: &mut RecvStream, limit: u64) -> Result<Option<Vec<u8>>, FrameError> {
    let Some(size) = read_varint(recv).await? else {
        return Ok(None);
    };
    if size > limit {
        return Err(FrameError::TooLarge { size, limit });
    }
    let mut buf = Vec::with_capacity((size as usize).min(STEP));
    while buf.len() < size as usize {
        let start = buf.len();
        buf.resize(start + (size as usize - start).min(STEP), 0);
        recv.read_exact(&mut buf[start..]).await.map_err(io)?;
    }
    Ok(Some(buf))
}

/// Accepts the next request stream on `conn` and decodes it (bounded by `limit`) into the
/// service message with its remote channels. `None` when the peer closed the connection
/// normally (code 0).
pub async fn read_request(
    conn: &Connection,
    limit: u64,
) -> Result<Option<SwarmMessage>, FrameError> {
    let (send, mut recv) = match conn.accept_bi().await {
        Ok(pair) => pair,
        Err(ConnectionError::ApplicationClosed(c)) if c.error_code.into_inner() == 0 => {
            return Ok(None);
        }
        Err(e) => return Err(io(e)),
    };
    let Some(buf) = read_frame(&mut recv, limit).await? else {
        return Err(FrameError::Io(
            "request stream ended before a request".into(),
        ));
    };
    let msg: SwarmProtocol =
        postcard::from_bytes(&buf).map_err(|e| FrameError::Decode(e.to_string()))?;
    Ok(Some(msg.with_remote_channels(recv, send)))
}

/// Items of a server-streaming request: irpc's local channel, or a remote stream read
/// with a per-item bound.
pub enum Items<T> {
    Local(mpsc::Receiver<T>),
    Remote { recv: RecvStream, limit: u64 },
}

impl<T: RpcMessage + DeserializeOwned> Items<T> {
    /// Next item; `None` when the stream ended.
    pub async fn recv(&mut self) -> Result<Option<T>, FrameError> {
        match self {
            Items::Local(rx) => rx.recv().await.map_err(io),
            Items::Remote { recv, limit } => match read_frame(recv, *limit).await? {
                None => Ok(None),
                Some(buf) => postcard::from_bytes(&buf)
                    .map(Some)
                    .map_err(|e| FrameError::Decode(e.to_string())),
            },
        }
    }
}

/// `client.server_streaming(req, ..)` whose remote items are bounded by `item_limit`
/// bytes each (the local path is irpc's in-process channel, no serialization).
pub async fn server_streaming<Req, Res>(
    client: &SwarmClient,
    req: Req,
    local_cap: usize,
    item_limit: u64,
) -> Result<Items<Res>, FrameError>
where
    SwarmProtocol: From<Req>,
    SwarmMessage: From<WithChannels<Req, SwarmProtocol>>,
    Req: Channels<SwarmProtocol, Tx = mpsc::Sender<Res>, Rx = NoReceiver>,
    Res: RpcMessage,
{
    if client.as_local().is_some() {
        return client
            .server_streaming(req, local_cap)
            .await
            .map(Items::Local)
            .map_err(io);
    }
    match client.request().await.map_err(io)? {
        irpc::Request::Remote(request) => {
            let (_send, recv) = request.write(req).await.map_err(io)?;
            Ok(Items::Remote {
                recv,
                limit: item_limit,
            })
        }
        irpc::Request::Local(_) => Err(FrameError::Io("client changed to local".into())),
    }
}
