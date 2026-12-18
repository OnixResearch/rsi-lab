//! irpc over Iroh: endpoint setup (direct addresses only), admission-checking protocol
//! handler, and lazily (re)connecting peer clients.
//!
//! Endpoints are built from `presets::Minimal` (crypto provider only): relays disabled, no
//! address lookup / discovery publishing, no port mapping, no HTTPS/captive-portal probes.
//! Peers are dialed at the direct addresses given in configuration.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use iroh::endpoint::{Connection, NetReportConfig, PortmapperConfig, QuicTransportConfig, presets};
use iroh::protocol::{AcceptError, ProtocolHandler, Router};
use iroh::{Endpoint, EndpointAddr, PublicKey, RelayMode, SecretKey, TransportAddr};
use irpc_iroh::IrohLazyRemoteConnection;
use tracing::{debug, warn};

use crate::metrics::Counter;
use crate::node::{Node, Origin};
use crate::protocol::{
    ALPN, AgentId, NodeId, PROTOCOL_VERSION, SwarmClient, VERSION_MISMATCH_CLOSE, alpn_for,
    gated_versions, version_mismatch_reason,
};
use crate::wire::{FRAME_TOO_LARGE_CLOSE, FrameError, read_request};

pub fn node_id(key: &PublicKey) -> NodeId {
    NodeId(*key.as_bytes())
}

pub fn public_key(id: NodeId) -> anyhow::Result<PublicKey> {
    PublicKey::from_bytes(&id.0).context("invalid node id")
}

pub fn parse_node_id(s: &str) -> anyhow::Result<NodeId> {
    let key: PublicKey = s
        .parse()
        .with_context(|| format!("invalid node id {s:?}"))?;
    Ok(node_id(&key))
}

pub fn secret_to_hex(key: &SecretKey) -> String {
    crate::protocol::hex(&key.to_bytes())
}

pub fn secret_from_hex(s: &str) -> anyhow::Result<SecretKey> {
    let s = s.trim();
    anyhow::ensure!(s.len() == 64, "secret key must be 64 hex chars");
    let mut bytes = [0u8; 32];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).context("secret key is not hex")?;
    }
    Ok(SecretKey::from_bytes(&bytes))
}

/// Binds an Iroh endpoint on exactly `listen` with relays, discovery and port mapping off.
/// It accepts the current swarm ALPN plus the gated other-version ALPNs (see [`serve`]).
pub async fn bind_endpoint(secret: SecretKey, listen: SocketAddr) -> anyhow::Result<Endpoint> {
    let transport = QuicTransportConfig::builder()
        .max_idle_timeout(Some(Duration::from_secs(5).try_into()?))
        .keep_alive_interval(Duration::from_secs(1))
        .build();
    let alpns = std::iter::once(ALPN.to_vec())
        .chain(gated_versions().map(alpn_for))
        .collect();
    let endpoint = Endpoint::builder(presets::Minimal)
        .secret_key(secret)
        .alpns(alpns)
        .relay_mode(RelayMode::Disabled)
        .clear_address_lookup()
        .portmapper_config(PortmapperConfig::Disabled)
        .net_report_config(NetReportConfig::minimal())
        .transport_config(transport)
        .clear_ip_transports()
        .bind_addr(listen)?
        .bind()
        .await
        .context("binding iroh endpoint")?;
    Ok(endpoint)
}

/// How long [`rebind_endpoint`] waits for the previous socket on the address to go away.
const REBIND_WINDOW: Duration = Duration::from_secs(2);

/// [`bind_endpoint`] on the address of an endpoint that was just closed, as a restarted node
/// does. Iroh closes the UDP socket only once every clone of the old [`Endpoint`] is dropped,
/// and a crashed node's aborted tasks drop theirs asynchronously, so the first attempts can
/// fail with `AddrInUse`. Those are retried with a doubling backoff for up to 2 s; any other
/// error is returned at once.
pub async fn rebind_endpoint(secret: SecretKey, listen: SocketAddr) -> anyhow::Result<Endpoint> {
    let deadline = Instant::now() + REBIND_WINDOW;
    let mut backoff = Duration::from_millis(10);
    loop {
        match bind_endpoint(secret.clone(), listen).await {
            Err(e) if addr_in_use(&e) => {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(e.context(format!("{listen} still in use after {REBIND_WINDOW:?}")));
                }
                tokio::time::sleep(backoff.min(left)).await;
                backoff = (backoff * 2).min(Duration::from_millis(250));
            }
            result => return result,
        }
    }
}

fn addr_in_use(e: &anyhow::Error) -> bool {
    e.chain()
        .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
        .any(|io| io.kind() == std::io::ErrorKind::AddrInUse)
}

/// First bound socket address (useful after binding port 0).
pub fn bound_addr(endpoint: &Endpoint) -> anyhow::Result<SocketAddr> {
    endpoint
        .bound_sockets()
        .into_iter()
        .next()
        .context("endpoint has no bound socket")
}

/// irpc client for a peer; connects on first use and reconnects after connection loss.
pub fn peer_client(
    endpoint: &Endpoint,
    peer: NodeId,
    addrs: &[SocketAddr],
) -> anyhow::Result<SwarmClient> {
    peer_client_alpn(endpoint, peer, addrs, ALPN.to_vec())
}

/// [`peer_client`] speaking an explicit ALPN (compatibility tests emulate peers of other
/// wire versions with it).
pub fn peer_client_alpn(
    endpoint: &Endpoint,
    peer: NodeId,
    addrs: &[SocketAddr],
    alpn: Vec<u8>,
) -> anyhow::Result<SwarmClient> {
    let addr = EndpointAddr::from_parts(
        public_key(peer)?,
        addrs.iter().copied().map(TransportAddr::Ip),
    );
    Ok(SwarmClient::boxed(IrohLazyRemoteConnection::new(
        endpoint.clone(),
        addr,
        alpn,
    )))
}

/// Protocol handler that authenticates the remote endpoint id before dispatching any
/// request, then passes the id to the node for per-request role and sender-binding checks.
/// (irpc-iroh's `IrohProtocol` hides the remote id, hence this handler.) Requests are read
/// with [`crate::wire::read_request`]: bounded by the node's limits for the endpoint's role
/// before any payload byte is read or allocated; an oversize frame closes the connection
/// with [`FRAME_TOO_LARGE_CLOSE`] (`rejected_oversize_frame`).
#[derive(Clone)]
pub struct SwarmHandler {
    node: Arc<Node>,
}

impl std::fmt::Debug for SwarmHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwarmHandler")
            .field("node", &self.node.name)
            .finish()
    }
}

impl ProtocolHandler for SwarmHandler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let peer = node_id(&conn.remote_id());
        if !self.node.admission.admits(&peer) {
            self.node.metrics.incr(Counter::RejectedNotAdmitted);
            debug!(peer = %peer.short(), "rejecting unadmitted endpoint");
            conn.close(1u32.into(), b"not admitted");
            return Ok(());
        }
        let lifetime = self.node.lifetime.clone();
        let limit = self.node.limits.max_request_frame(
            self.node.admission.controllers.contains(&peer),
            &self.node.latent,
        );
        loop {
            let msg = tokio::select! {
                _ = lifetime.cancelled() => break,
                m = read_request(&conn, limit) => m,
            };
            match msg {
                Ok(Some(msg)) => {
                    let node = self.node.clone();
                    tokio::spawn(async move { node.handle(msg, Origin::Remote(peer)).await });
                }
                Ok(None) => break,
                Err(FrameError::TooLarge { size, limit }) => {
                    self.node.metrics.incr(Counter::RejectedOversizeFrame);
                    warn!(peer = %peer.short(), size, limit, "closing connection: request frame too large");
                    conn.close(FRAME_TOO_LARGE_CLOSE.into(), b"request frame too large");
                    break;
                }
                Err(e) => {
                    debug!(peer = %peer.short(), error = %e, "connection ended");
                    break;
                }
            }
        }
        Ok(())
    }
}

/// Accepts connections for another wire version only to close them immediately with
/// [`VERSION_MISMATCH_CLOSE`] and a reason naming both versions (counted as
/// `rejected_protocol_version`), so the peer fails early and readably instead of hitting
/// postcard decode errors.
#[derive(Clone)]
struct VersionGate {
    node: Arc<Node>,
    theirs: u16,
}

impl std::fmt::Debug for VersionGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VersionGate")
            .field("theirs", &self.theirs)
            .finish()
    }
}

impl ProtocolHandler for VersionGate {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let peer = node_id(&conn.remote_id());
        if !self.node.admission.admits(&peer) {
            self.node.metrics.incr(Counter::RejectedNotAdmitted);
            conn.close(1u32.into(), b"not admitted");
            return Ok(());
        }
        self.node.metrics.incr(Counter::RejectedProtocolVersion);
        warn!(
            peer = %peer.short(),
            ours = PROTOCOL_VERSION,
            theirs = self.theirs,
            "rejecting a peer that speaks another wire protocol version"
        );
        conn.close(
            VERSION_MISMATCH_CLOSE.into(),
            version_mismatch_reason(self.theirs).as_bytes(),
        );
        conn.closed().await;
        Ok(())
    }
}

/// Starts accepting swarm connections on `endpoint` for `node` (current ALPN), and
/// version-gated rejections for the other wire versions' ALPNs.
pub fn serve(endpoint: Endpoint, node: Arc<Node>) -> Router {
    let mut router = Router::builder(endpoint).accept(ALPN, SwarmHandler { node: node.clone() });
    for v in gated_versions() {
        router = router.accept(
            alpn_for(v),
            VersionGate {
                node: node.clone(),
                theirs: v,
            },
        );
    }
    router.spawn()
}

/// A configured peer node: identity, direct addresses, and the agents bound to it.
#[derive(Clone, Debug)]
pub struct PeerSpec {
    pub name: String,
    pub id: NodeId,
    pub addrs: Vec<SocketAddr>,
    pub agents: Vec<AgentId>,
}

/// Installs routes and agent bindings for `peers` on `node`.
pub fn connect_peers(node: &Node, endpoint: &Endpoint, peers: &[PeerSpec]) -> anyhow::Result<()> {
    for p in peers {
        node.add_route(p.id, peer_client(endpoint, p.id, &p.addrs)?);
        for a in &p.agents {
            node.directory.bind(a.clone(), p.id);
        }
    }
    Ok(())
}
