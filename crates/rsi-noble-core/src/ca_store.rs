#![forbid(unsafe_code)]
//! Noble Content-Addressed (CA) Store adapter backed by `noble-iroh-store` Mantle castore (`snix`).
//!
//! Persists canonical `.nssa` sources and `noble-lower` compiled native ELF64 `.so` binaries in
//! Noble's BLAKE3 content-addressed Mantle store (`mantle/castore/<64-hex>/{content,node.postcard}`)
//! and re-verifies every retrieved byte stream against its BLAKE3 digest fail-closed.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::kernel::NobleCoreKernelId;
use crate::lower::{CompiledNobleElf, NobleLowerPort};

static STORE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Typed errors raised by the Noble Mantle CA store shell.
#[derive(Debug, Error)]
pub enum NobleCaStoreError {
    #[error("CA store I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to spawn `noble-iroh-store` at `{path}`: {source}")]
    SpawnFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("`noble-iroh-store {subcmd}` exited with status {status}: {detail}")]
    CliFailed {
        subcmd: String,
        status: i32,
        detail: String,
    },
    #[error("failed to parse `noble-iroh-store` JSON response: {0}")]
    Json(#[from] serde_json::Error),
    #[error("CA store integrity violation: expected BLAKE3 {expected}, got {actual}")]
    DigestMismatch { expected: String, actual: String },
    #[error("native lowering error: {0}")]
    Lower(#[from] crate::lower::NobleLowerError),
}

/// Receipt emitted by `noble-iroh-store mantle-put-chunked`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MantlePutReceipt {
    pub full_blob_blake3: String,
    pub manifest_root: String,
    pub chunks_total: u64,
    pub chunks_reused: u64,
    pub chunks_written: u64,
}

/// Receipt emitted by `noble-iroh-store mantle-export-bridge` / `mantle-verify-bridge`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MantleBridgeReceipt {
    pub status: String,
    pub backend: String,
    pub exported_slots: usize,
    pub castore_roots: usize,
    pub output_roots: usize,
    pub retention_interests: usize,
    pub export_blake3: String,
    #[serde(default)]
    pub out_path: Option<String>,
}

/// Receipt emitted by `noble-iroh-store bao-encode`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaoEncodeReceipt {
    pub status: String,
    pub bao_root: String,
    pub total_len: u64,
    pub chunk_count: u64,
    pub out: String,
}

/// Receipt emitted by `noble-iroh-store bao-verify`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaoVerifyReceipt {
    pub status: String,
    pub bao_root: String,
    pub verified_bytes: usize,
    pub chunk_count: u64,
}

/// Schema identifier emitted by `noble store index-nfd1 --json`.
pub const STORE_INDEX_NFD1_SCHEMA_V1: &str = "noble-store-index-nfd1/v1";

/// Schema identifier emitted by `noble store world-status --json`.
pub const STORE_WORLD_STATUS_SCHEMA_V1: &str = "noble-store-world-status/v1";

/// Receipt emitted by `noble store index-nfd1 --nssa ... --store-dir <DIR> --json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldIndexNfd1Receipt {
    pub schema: String,
    pub world_root: String,
    pub generation: u64,
    pub files_indexed: usize,
    pub total_nodes: usize,
    pub newly_indexed_subgraphs: usize,
    pub reused_subgraphs: usize,
    pub spec_subgraph_root: Option<String>,
    pub proof_status: String,
    pub execution_admitted: bool,
}

/// Receipt emitted by `noble store world-status --store-dir <DIR> --json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldStatusReceipt {
    pub schema: String,
    pub world_root: String,
    pub generation: u64,
    pub parent_world_root: Option<String>,
    pub spec_subgraph_root: Option<String>,
    pub pareto_egraph_root: Option<String>,
    pub equiv_edges_root: Option<String>,
    pub vein_promotions_blob: Option<String>,
    pub reachable_blobs: usize,
    pub execution_admitted: bool,
}

/// Receipt emitted by `noble-iroh-store world-commit --store-dir <DIR>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldCommitReceipt {
    pub status: String,
    pub store_dir: String,
    pub world_root_blake3: String,
    pub generation: u64,
    pub parent_world_root: Option<String>,
    #[serde(default)]
    pub spec_subgraph_root: Option<String>,
    #[serde(default)]
    pub pareto_egraph_root: Option<String>,
    #[serde(default)]
    pub equiv_edges_root: Option<String>,
    #[serde(default)]
    pub nfd1_blob_blake3: Option<String>,
    #[serde(default)]
    pub newly_indexed_subgraphs: usize,
    #[serde(default)]
    pub reused_subgraphs: usize,
}

/// Hexagonal port for Noble NMD1 Merkle-HAMT World Root & NFD1 Flat DAG operations (`noble@a5a50e32`).
pub trait NobleWorldStorePort {
    /// Index one or more `.nssa` files into NFD1 Flat DAG subgraphs and advance the NMD1 World Root.
    fn index_nfd1(
        &self,
        world_store_dir: &Path,
        nssa_paths: &[&Path],
        proof_blob: Option<&str>,
    ) -> Result<WorldIndexNfd1Receipt, NobleCaStoreError>;

    /// Inspect the live NMD1 Merkle-HAMT World Root snapshot and reachable CAS blob count.
    fn world_status(&self, world_store_dir: &Path) -> Result<WorldStatusReceipt, NobleCaStoreError>;

    /// Atomically commit (or MVCC rollback) a monotonic NMD1 Merkle-HAMT World Root snapshot.
    fn world_commit(
        &self,
        world_store_dir: &Path,
        nfd1_path: Option<&Path>,
        proof_blob: Option<&str>,
        vein_promotions_blob: Option<&str>,
        rollback_to: Option<&str>,
    ) -> Result<WorldCommitReceipt, NobleCaStoreError>;
}

/// Content-addressed record for ANY arbitrary verified `.nssa` kernel (e.g. autonomous RSI frontier)
/// lowered via `noble-lower` and persisted (`.nssa` + ELF64 `.so`) into the Noble Mantle CA Store.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaPublishedNssaRecord {
    pub fn_name: String,
    pub nssa_blob_blake3: String,
    pub nssa_manifest_root: String,
    pub nssa_chunks_reused: u64,
    pub ssa_blake3: String,
    pub elf_blob_blake3: String,
    pub elf_manifest_root: String,
    pub elf_chunks_reused: u64,
    pub regalloc_text_blake3: String,
    pub regalloc_text_len: usize,
    pub static_stack_bound_bytes: usize,
}

/// Content-addressed record binding a kernel ID to its Noble CA store `.nssa` and compiled `.so` digests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaStoredKernelRecord {
    pub kernel_id: NobleCoreKernelId,
    pub fn_name: String,
    pub nssa_blob_blake3: String,
    pub nssa_manifest_root: String,
    pub ssa_blake3: String,
    pub elf_blob_blake3: String,
    pub elf_manifest_root: String,
    pub regalloc_text_blake3: String,
    pub regalloc_text_len: usize,
    pub static_stack_bound_bytes: usize,
}

/// Hexagonal port for Noble's content-addressed BLAKE3 store.
pub trait NobleCaStorePort {
    /// Ensure the Noble CA store state directory is initialized and ready.
    fn init_store(&self) -> Result<(), NobleCaStoreError>;
    /// Store arbitrary immutable bytes into the Noble CA store with BLAKE3 verification.
    fn put_blob_verified(&self, bytes: &[u8]) -> Result<MantlePutReceipt, NobleCaStoreError>;
    /// Retrieve bytes by exact BLAKE3 digest and re-verify fail-closed before returning.
    fn get_blob_verified(&self, expected_blake3: &str) -> Result<Vec<u8>, NobleCaStoreError>;
}

/// Real Noble Mantle CA Store adapter invoking `~/.local/bin/noble-iroh-store` (`--backend snix`).
#[derive(Clone, Debug)]
pub struct NobleIrohCaStore {
    binary: PathBuf,
    state_dir: PathBuf,
}

impl NobleIrohCaStore {
    #[must_use]
    pub fn new(binary: impl Into<PathBuf>, state_dir: impl Into<PathBuf>) -> Self {
        Self {
            binary: binary.into(),
            state_dir: state_dir.into(),
        }
    }

    /// Discover `noble-iroh-store` binary and bind it to `state_dir`.
    #[must_use]
    pub fn discover(state_dir: impl Into<PathBuf>) -> Self {
        if let Ok(env_bin) = std::env::var("NOBLE_IROH_STORE_BIN") {
            let trimmed = env_bin.trim();
            if !trimmed.is_empty() {
                return Self::new(PathBuf::from(trimmed), state_dir);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let candidate = PathBuf::from(home).join(".local/bin/noble-iroh-store");
            if candidate.is_file() {
                return Self::new(candidate, state_dir);
            }
        }
        Self::new(PathBuf::from("noble-iroh-store"), state_dir)
    }

    #[must_use]
    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    #[must_use]
    pub fn binary_path(&self) -> &Path {
        &self.binary
    }

    fn run_subcmd(&self, subcmd: &str, args: &[&str]) -> Result<Vec<u8>, NobleCaStoreError> {
        let out = Command::new(&self.binary)
            .arg(subcmd)
            .args(args)
            .output()
            .map_err(|source| NobleCaStoreError::SpawnFailed {
                path: self.binary.clone(),
                source,
            })?;
        if !out.status.success() {
            let detail = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout)
            );
            return Err(NobleCaStoreError::CliFailed {
                subcmd: subcmd.to_owned(),
                status: out.status.code().unwrap_or(-1),
                detail: detail.trim().to_owned(),
            });
        }
        Ok(out.stdout)
    }

    /// Return the full JSON capability profile from `noble-iroh-store mantle-info --backend snix`.
    pub fn store_info(&self) -> Result<serde_json::Value, NobleCaStoreError> {
        fs::create_dir_all(&self.state_dir)?;
        let sd = self.state_dir.to_string_lossy().to_string();
        let stdout = self.run_subcmd("mantle-info", &["--state-dir", &sd, "--backend", "snix"])?;
        let val: serde_json::Value = serde_json::from_slice(&stdout)?;
        if val["status"].as_str() != Some("mantle_store_ready") {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "mantle-info".to_owned(),
                status: 1,
                detail: format!("unexpected status payload: {val}"),
            });
        }
        Ok(val)
    }

    /// Export a canonically hashed Mantle crunch-store bridge manifest, re-verifying every envelope on disk.
    pub fn export_bridge(&self, out_path: &Path) -> Result<MantleBridgeReceipt, NobleCaStoreError> {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let sd = self.state_dir.to_string_lossy().to_string();
        let out_s = out_path.to_string_lossy().to_string();
        let stdout = self.run_subcmd(
            "mantle-export-bridge",
            &["--state-dir", &sd, "--backend", "snix", "--out", &out_s],
        )?;
        let receipt: MantleBridgeReceipt = serde_json::from_slice(&stdout)?;
        if receipt.status != "mantle_bridge_exported" {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "mantle-export-bridge".to_owned(),
                status: 1,
                detail: format!("unexpected status `{}`", receipt.status),
            });
        }
        Ok(receipt)
    }

    /// Verify a Mantle crunch-store bridge manifest fail-closed against the live Mantle store.
    pub fn verify_bridge(
        &self,
        manifest_path: &Path,
    ) -> Result<MantleBridgeReceipt, NobleCaStoreError> {
        let sd = self.state_dir.to_string_lossy().to_string();
        let in_s = manifest_path.to_string_lossy().to_string();
        let stdout = self.run_subcmd(
            "mantle-verify-bridge",
            &["--state-dir", &sd, "--backend", "snix", "--in", &in_s],
        )?;
        let receipt: MantleBridgeReceipt = serde_json::from_slice(&stdout)?;
        if receipt.status != "mantle_bridge_verified" {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "mantle-verify-bridge".to_owned(),
                status: 1,
                detail: format!("unexpected status `{}`", receipt.status),
            });
        }
        Ok(receipt)
    }

    /// Encode an artifact into a 4 KiB chunk-group BLAKE3 Bao stream JSON file.
    pub fn bao_encode(
        &self,
        in_path: &Path,
        out_path: &Path,
    ) -> Result<BaoEncodeReceipt, NobleCaStoreError> {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let in_s = in_path.to_string_lossy().to_string();
        let out_s = out_path.to_string_lossy().to_string();
        let stdout = self.run_subcmd("bao-encode", &["--in", &in_s, "--out", &out_s])?;
        let receipt: BaoEncodeReceipt = serde_json::from_slice(&stdout)?;
        if receipt.status != "bao_stream_encoded" {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "bao-encode".to_owned(),
                status: 1,
                detail: format!("unexpected status `{}`", receipt.status),
            });
        }
        Ok(receipt)
    }

    /// Fail-closed incremental 4 KiB Bao stream verification against `expected_root`.
    pub fn bao_verify(
        &self,
        in_path: &Path,
        expected_root: &str,
        out_path: Option<&Path>,
    ) -> Result<BaoVerifyReceipt, NobleCaStoreError> {
        let in_s = in_path.to_string_lossy().to_string();
        let out_s = out_path.map(|p| p.to_string_lossy().to_string());
        let mut args = vec!["--in", in_s.as_str(), "--expected-root", expected_root];
        if let Some(ref o) = out_s {
            args.push("--out");
            args.push(o.as_str());
        }
        let stdout = self.run_subcmd("bao-verify", &args)?;
        let receipt: BaoVerifyReceipt = serde_json::from_slice(&stdout)?;
        if receipt.status != "bao_stream_verified" || receipt.bao_root != expected_root {
            return Err(NobleCaStoreError::DigestMismatch {
                expected: expected_root.to_owned(),
                actual: receipt.bao_root,
            });
        }
        Ok(receipt)
    }

    /// Populate and verify Noble's 14-node Self-Hosted Ouroboros Store DAG at `store_dir`.
    pub fn ouroboros_bootstrap(
        &self,
        store_dir: &Path,
        repo_root: Option<&Path>,
    ) -> Result<serde_json::Value, NobleCaStoreError> {
        fs::create_dir_all(store_dir)?;
        let sd = store_dir.to_string_lossy().to_string();
        let rr = repo_root.map(|p| p.to_string_lossy().to_string());
        let mut args = vec!["--store-dir", sd.as_str()];
        if let Some(ref r) = rr {
            args.push("--repo-root");
            args.push(r.as_str());
        }
        let stdout = self.run_subcmd("ouroboros-bootstrap", &args)?;
        Ok(serde_json::from_slice(&stdout)?)
    }

    /// Fail-closed audit of a deployed 14-node Self-Hosted Ouroboros Store DAG.
    pub fn ouroboros_verify(
        &self,
        store_dir: &Path,
    ) -> Result<serde_json::Value, NobleCaStoreError> {
        let sd = store_dir.to_string_lossy().to_string();
        let stdout = self.run_subcmd("ouroboros-verify", &["--store-dir", &sd])?;
        Ok(serde_json::from_slice(&stdout)?)
    }

    /// Resolve `noble` unified CLI binary (`NOBLE_BIN`, `$HOME/.local/bin/noble`, or `PATH`).
    #[must_use]
    pub fn discover_noble_bin() -> PathBuf {
        if let Ok(env_bin) = std::env::var("NOBLE_BIN") {
            let trimmed = env_bin.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let candidate = PathBuf::from(home).join(".local/bin/noble");
            if candidate.is_file() {
                return candidate;
            }
        }
        PathBuf::from("noble")
    }

    fn run_noble_store_subcmd(
        subcmd: &str,
        args: &[String],
    ) -> Result<Vec<u8>, NobleCaStoreError> {
        let noble_bin = Self::discover_noble_bin();
        let out = Command::new(&noble_bin)
            .arg("store")
            .arg(subcmd)
            .args(args)
            .output()
            .map_err(|source| NobleCaStoreError::SpawnFailed {
                path: noble_bin.clone(),
                source,
            })?;
        if !out.status.success() {
            let detail = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout)
            );
            return Err(NobleCaStoreError::CliFailed {
                subcmd: format!("noble store {subcmd}"),
                status: out.status.code().unwrap_or(-1),
                detail: detail.trim().to_owned(),
            });
        }
        Ok(out.stdout)
    }
}

impl NobleWorldStorePort for NobleIrohCaStore {
    fn index_nfd1(
        &self,
        world_store_dir: &Path,
        nssa_paths: &[&Path],
        proof_blob: Option<&str>,
    ) -> Result<WorldIndexNfd1Receipt, NobleCaStoreError> {
        if nssa_paths.is_empty() {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "noble store index-nfd1".to_owned(),
                status: 2,
                detail: "at least one --nssa path is required".to_owned(),
            });
        }
        fs::create_dir_all(world_store_dir)?;
        let mut args: Vec<String> = Vec::with_capacity(nssa_paths.len() * 2 + 5);
        for p in nssa_paths {
            args.push("--nssa".to_owned());
            args.push(p.to_string_lossy().to_string());
        }
        args.push("--store-dir".to_owned());
        args.push(world_store_dir.to_string_lossy().to_string());
        if let Some(pb) = proof_blob {
            args.push("--proof-blob".to_owned());
            args.push(pb.to_owned());
        }
        args.push("--json".to_owned());

        let stdout = Self::run_noble_store_subcmd("index-nfd1", &args)?;
        let receipt: WorldIndexNfd1Receipt = serde_json::from_slice(&stdout)?;
        if receipt.schema != STORE_INDEX_NFD1_SCHEMA_V1 {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "noble store index-nfd1".to_owned(),
                status: 1,
                detail: format!("unexpected schema `{}`", receipt.schema),
            });
        }
        if receipt.execution_admitted {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "noble store index-nfd1".to_owned(),
                status: 1,
                detail: "index-nfd1 must never set execution_admitted=true".to_owned(),
            });
        }
        Ok(receipt)
    }

    fn world_status(&self, world_store_dir: &Path) -> Result<WorldStatusReceipt, NobleCaStoreError> {
        let args = vec![
            "--store-dir".to_owned(),
            world_store_dir.to_string_lossy().to_string(),
            "--json".to_owned(),
        ];
        let stdout = Self::run_noble_store_subcmd("world-status", &args)?;
        let receipt: WorldStatusReceipt = serde_json::from_slice(&stdout)?;
        if receipt.schema != STORE_WORLD_STATUS_SCHEMA_V1 {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "noble store world-status".to_owned(),
                status: 1,
                detail: format!("unexpected schema `{}`", receipt.schema),
            });
        }
        if receipt.execution_admitted {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "noble store world-status".to_owned(),
                status: 1,
                detail: "world-status must never set execution_admitted=true".to_owned(),
            });
        }
        Ok(receipt)
    }

    fn world_commit(
        &self,
        world_store_dir: &Path,
        nfd1_path: Option<&Path>,
        proof_blob: Option<&str>,
        vein_promotions_blob: Option<&str>,
        rollback_to: Option<&str>,
    ) -> Result<WorldCommitReceipt, NobleCaStoreError> {
        fs::create_dir_all(world_store_dir)?;
        let sd = world_store_dir.to_string_lossy().to_string();
        let nfd1_s = nfd1_path.map(|p| p.to_string_lossy().to_string());
        let mut args: Vec<&str> = vec!["--store-dir", sd.as_str()];
        if let Some(ref p) = nfd1_s {
            args.push("--nfd1");
            args.push(p.as_str());
        }
        if let Some(pb) = proof_blob {
            args.push("--proof-blob");
            args.push(pb);
        }
        if let Some(vb) = vein_promotions_blob {
            args.push("--vein-promotions-blob");
            args.push(vb);
        }
        if let Some(rb) = rollback_to {
            args.push("--rollback-to");
            args.push(rb);
        }
        let stdout = self.run_subcmd("world-commit", &args)?;
        let receipt: WorldCommitReceipt = serde_json::from_slice(&stdout)?;
        let expected_status = if rollback_to.is_some() {
            "world_rolled_back"
        } else {
            "world_committed"
        };
        if receipt.status != expected_status {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "world-commit".to_owned(),
                status: 1,
                detail: format!(
                    "expected status `{expected_status}`, got `{}`",
                    receipt.status
                ),
            });
        }
        Ok(receipt)
    }
}

impl NobleCaStorePort for NobleIrohCaStore {
    fn init_store(&self) -> Result<(), NobleCaStoreError> {
        fs::create_dir_all(&self.state_dir)?;
        let sd = self.state_dir.to_string_lossy().to_string();
        let stdout = self.run_subcmd("mantle-info", &["--state-dir", &sd, "--backend", "snix"])?;
        let val: serde_json::Value = serde_json::from_slice(&stdout)?;
        if val["status"].as_str() != Some("mantle_store_ready") {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "mantle-info".to_owned(),
                status: 1,
                detail: format!("unexpected status payload: {val}"),
            });
        }
        Ok(())
    }

    fn put_blob_verified(&self, bytes: &[u8]) -> Result<MantlePutReceipt, NobleCaStoreError> {
        let expected = blake3::hash(bytes).to_hex().to_string();
        let seq = STORE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = std::env::temp_dir().join(format!(
            "rsi_noble_ca_put_{}_{}.bin",
            std::process::id(),
            seq
        ));
        fs::write(&tmp_path, bytes)?;
        let sd = self.state_dir.to_string_lossy().to_string();
        let inp = tmp_path.to_string_lossy().to_string();
        let res = self.run_subcmd(
            "mantle-put-chunked",
            &[
                "--state-dir",
                &sd,
                "--backend",
                "snix",
                "--input",
                &inp,
                "--chunk-bytes",
                "131072",
            ],
        );
        let _ = fs::remove_file(&tmp_path);
        let stdout = res?;
        let receipt: MantlePutReceipt = serde_json::from_slice(&stdout)?;
        if receipt.full_blob_blake3 != expected {
            return Err(NobleCaStoreError::DigestMismatch {
                expected,
                actual: receipt.full_blob_blake3,
            });
        }
        Ok(receipt)
    }

    fn get_blob_verified(&self, expected_blake3: &str) -> Result<Vec<u8>, NobleCaStoreError> {
        let seq = STORE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_out = std::env::temp_dir().join(format!(
            "rsi_noble_ca_get_{}_{}.bin",
            std::process::id(),
            seq
        ));
        let sd = self.state_dir.to_string_lossy().to_string();
        let out_s = tmp_out.to_string_lossy().to_string();
        let res = self.run_subcmd(
            "mantle-get-chunked",
            &[
                "--state-dir",
                &sd,
                "--backend",
                "snix",
                "--blake3",
                expected_blake3,
                "--out",
                &out_s,
            ],
        );
        let bytes = match res {
            Ok(_) => {
                let data = fs::read(&tmp_out);
                let _ = fs::remove_file(&tmp_out);
                data?
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_out);
                return Err(e);
            }
        };
        let actual = blake3::hash(&bytes).to_hex().to_string();
        if actual != expected_blake3 {
            return Err(NobleCaStoreError::DigestMismatch {
                expected: expected_blake3.to_owned(),
                actual,
            });
        }
        Ok(bytes)
    }
}

/// Compile a canonical `.nssa` kernel with `noble-lower` and publish BOTH `.nssa` and native `.so`
/// into the Noble Mantle CA store, returning its hash-pinned [`CaStoredKernelRecord`].
pub fn compile_and_publish_nssa_to_ca_store(
    lower: &dyn NobleLowerPort,
    ca_store: &dyn NobleCaStorePort,
    kernel_id: NobleCoreKernelId,
    nssa_source: &str,
) -> Result<(CaStoredKernelRecord, CompiledNobleElf), NobleCaStoreError> {
    let spec = kernel_id.spec();
    let compiled = lower.compile_nssa_to_elf(nssa_source, Some(spec.fn_name))?;
    let nssa_put = ca_store.put_blob_verified(nssa_source.as_bytes())?;
    let elf_put = ca_store.put_blob_verified(&compiled.elf_bytes)?;
    let record = CaStoredKernelRecord {
        kernel_id,
        fn_name: compiled.receipt.fn_name.clone(),
        nssa_blob_blake3: nssa_put.full_blob_blake3,
        nssa_manifest_root: nssa_put.manifest_root,
        ssa_blake3: compiled.receipt.ssa_blake3.clone(),
        elf_blob_blake3: elf_put.full_blob_blake3,
        elf_manifest_root: elf_put.manifest_root,
        regalloc_text_blake3: compiled.receipt.regalloc_text_blake3.clone(),
        regalloc_text_len: compiled.receipt.regalloc_text_len,
        static_stack_bound_bytes: compiled.receipt.static_stack_bound_bytes,
    };
    Ok((record, compiled))
}

/// Compile ANY verified `.nssa` source (e.g. an autonomously proposed Open-Ended Cross-Run RSI
/// frontier kernel) with `noble-lower` and publish BOTH `.nssa` and native ELF64 `.so` into the
/// Noble Mantle CA Store with fail-closed BLAKE3 verification.
pub fn compile_and_publish_arbitrary_nssa_to_ca_store(
    lower: &dyn NobleLowerPort,
    ca_store: &dyn NobleCaStorePort,
    nssa_source: &str,
    fn_name_override: Option<&str>,
) -> Result<CaPublishedNssaRecord, NobleCaStoreError> {
    let compiled = lower.compile_nssa_to_elf(nssa_source, fn_name_override)?;
    let nssa_put = ca_store.put_blob_verified(nssa_source.as_bytes())?;
    let elf_put = ca_store.put_blob_verified(&compiled.elf_bytes)?;
    Ok(CaPublishedNssaRecord {
        fn_name: compiled.receipt.fn_name,
        nssa_blob_blake3: nssa_put.full_blob_blake3,
        nssa_manifest_root: nssa_put.manifest_root,
        nssa_chunks_reused: nssa_put.chunks_reused,
        ssa_blake3: compiled.receipt.ssa_blake3,
        elf_blob_blake3: elf_put.full_blob_blake3,
        elf_manifest_root: elf_put.manifest_root,
        elf_chunks_reused: elf_put.chunks_reused,
        regalloc_text_blake3: compiled.receipt.regalloc_text_blake3,
        regalloc_text_len: compiled.receipt.regalloc_text_len,
        static_stack_bound_bytes: compiled.receipt.static_stack_bound_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nmd1_world_root_and_nfd1_flat_dag_index_status_commit_and_rollback_roundtrip() {
        let seq = STORE_SEQ.fetch_add(1, Ordering::Relaxed);
        let root_dir = std::env::temp_dir().join(format!(
            "rsi_noble_world_nmd1_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&root_dir);
        fs::create_dir_all(&root_dir).expect("create temp dir");

        let state_dir = root_dir.join("ca_state");
        let world_dir = root_dir.join("nmd1_world");
        let nssa_path = root_dir.join("rsi_paired_gate.nssa");
        fs::write(&nssa_path, NobleCoreKernelId::PairedGate.spec().nssa_source)
            .expect("write nssa");

        let store = NobleIrohCaStore::discover(&state_dir);

        // 1. Index NFD1 Flat DAG subgraphs -> generation 1
        let idx1 = store
            .index_nfd1(&world_dir, &[nssa_path.as_path()], None)
            .expect("index-nfd1 gen1");
        assert_eq!(idx1.schema, STORE_INDEX_NFD1_SCHEMA_V1);
        assert_eq!(idx1.generation, 1);
        assert_eq!(idx1.files_indexed, 1);
        assert!(idx1.newly_indexed_subgraphs > 0);
        assert_eq!(idx1.world_root.len(), 64);
        assert!(!idx1.execution_admitted);

        // 2. Re-index identical .nssa -> generation 2 with 100% subgraph reuse
        let idx2 = store
            .index_nfd1(&world_dir, &[nssa_path.as_path()], None)
            .expect("index-nfd1 gen2 dedup");
        assert_eq!(idx2.generation, 2);
        assert_eq!(idx2.newly_indexed_subgraphs, 0);
        assert!(idx2.reused_subgraphs >= idx1.newly_indexed_subgraphs);

        // 3. Inspect NMD1 World Root status
        let status = store.world_status(&world_dir).expect("world-status");
        assert_eq!(status.schema, STORE_WORLD_STATUS_SCHEMA_V1);
        assert_eq!(status.generation, 2);
        assert_eq!(status.world_root, idx2.world_root);
        assert_eq!(status.parent_world_root.as_deref(), Some(idx1.world_root.as_str()));
        assert!(status.reachable_blobs > 0);

        // 4. Commit generation 3 via `noble-iroh-store world-commit`
        let commit3 = store
            .world_commit(&world_dir, None, None, None, None)
            .expect("world-commit gen3");
        assert_eq!(commit3.status, "world_committed");
        assert_eq!(commit3.generation, 3);
        assert_eq!(
            commit3.parent_world_root.as_deref(),
            Some(idx2.world_root.as_str())
        );

        // 5. MVCC rollback back to generation 1
        let rb = store
            .world_commit(&world_dir, None, None, None, Some(&idx1.world_root))
            .expect("world-commit rollback");
        assert_eq!(rb.status, "world_rolled_back");
        assert_eq!(rb.generation, 1);
        assert_eq!(rb.world_root_blake3, idx1.world_root);

        let status_after_rb = store.world_status(&world_dir).expect("world-status after rb");
        assert_eq!(status_after_rb.generation, 1);
        assert_eq!(status_after_rb.world_root, idx1.world_root);

        let _ = fs::remove_dir_all(&root_dir);
    }
}
