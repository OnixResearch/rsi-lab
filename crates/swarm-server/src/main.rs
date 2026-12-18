//! Standalone pure-Rust UDS model server CLI daemon.

use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use swarm_cuda::BackendMode;
use swarm_server::{
    DEFAULT_MAX_AGENTS, MemoryKind, SwarmServerConfig, SwarmServerEngine, bind_uds_listener,
    serve_listener,
};
use tracing::info;
use tracing_subscriber::EnvFilter;

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BackendArg {
    #[default]
    Auto,
    Cuda,
    Cpu,
}

impl From<BackendArg> for BackendMode {
    fn from(b: BackendArg) -> Self {
        match b {
            BackendArg::Auto => BackendMode::Auto,
            BackendArg::Cuda => BackendMode::Cuda,
            BackendArg::Cpu => BackendMode::Cpu,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MemoryArg {
    #[default]
    Rwkv7,
    Gdn,
}

impl From<MemoryArg> for MemoryKind {
    fn from(m: MemoryArg) -> Self {
        match m {
            MemoryArg::Rwkv7 => MemoryKind::Rwkv7,
            MemoryArg::Gdn => MemoryKind::Gdn,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "swarm-server",
    about = "Standalone pure-Rust UDS model server daemon for rwkv-clm"
)]
pub struct CliArgs {
    /// Unix domain socket path to bind
    #[arg(long, short)]
    pub socket: PathBuf,

    /// Hardware acceleration backend (auto, cuda, or cpu)
    #[arg(long, value_enum, default_value = "auto")]
    pub backend: BackendArg,

    /// Optional directory containing Projection.head checkpoint
    #[arg(long)]
    pub projection_dir: Option<PathBuf>,

    /// State memory architecture (rwkv7 or gdn)
    #[arg(long, value_enum, default_value = "rwkv7")]
    pub memory: MemoryArg,

    /// Maximum active agent slots
    #[arg(long, default_value_t = DEFAULT_MAX_AGENTS)]
    pub max_agents: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = CliArgs::parse();

    let config = SwarmServerConfig {
        socket: args.socket.clone(),
        backend: args.backend.into(),
        memory: args.memory.into(),
        projection_dir: args.projection_dir,
        max_agents: args.max_agents,
        limits: Default::default(),
    };

    info!(
        socket = %config.socket.display(),
        backend = ?config.backend,
        memory = ?config.memory,
        max_agents = config.max_agents,
        "initializing swarm-server engine"
    );

    let engine = SwarmServerEngine::new(config.clone())?;
    let listener = bind_uds_listener(&config.socket)?;

    info!(socket = %config.socket.display(), "swarm-server listening on UDS socket");

    tokio::select! {
        res = serve_listener(listener, engine, config.limits) => {
            if let Err(e) = res {
                tracing::error!("server error: {e}");
            }
        }
        _ = tokio::signal::ctrl_c() => {
            info!("received SIGINT/Ctrl-C, shutting down");
        }
    }

    if config.socket.exists() {
        let _ = std::fs::remove_file(&config.socket);
    }

    Ok(())
}
