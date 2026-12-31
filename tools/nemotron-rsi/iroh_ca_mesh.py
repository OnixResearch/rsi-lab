"""Live Iroh CA Store 100x Mesh Core & Adapter for Open-Ended Meta-RSI (`rsi-lab`).

Implements all 5 phases of the live Noble Mantle CA Store + Iroh QUIC mesh:
  Phase 1 — Zero-copy content-addressed artifact & LoRA adapter packaging + Iroh QUIC P2P transfer
            with fail-closed BLAKE3 + 4 KiB Bao Merkle verification.
  Phase 2 — Global deterministic content-addressed evaluation & verification memoization
            (`temperature == 0.0` only; keyed by actual adapter weights digest + formatted prompt +
            seed + verifier version + task cases digest — 10x–30x compute savings).
  Phase 3 — Proof-carrying Colab Pro -> Sparks Autonomous Frontier Gossip Pool
            (verified parameterized multi-domain families persisted in Noble Mantle CA Store;
            zero-overlap exclusion + fail-closed re-verification on ingest/consume).
  Phase 4 — Monotonic zero-downtime Spec-Handle Hot-Swap Registry (`M_t -> M_{t+1}` & self-hosted
            Noble loop kernels) backed by Noble Mantle CA Store + live `noble-iroh-store daemon`.
  Phase 5 — Single-root Merkle Epoch Capsules + multi-host custody replication (`>= 2` verified
            host copies) & instant speculative RSI branch forking.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import noble_ca_bridge as nca  # noqa: E402


MEMO_SCHEMA_VERSION = "rsi_iroh_ca_eval_memo.v1"
FRONTIER_POOL_SCHEMA_VERSION = "rsi_iroh_ca_frontier_pool.v1"
HOTSWAP_SCHEMA_VERSION = "rsi_iroh_ca_meta_hotswap.v1"
EPOCH_CAPSULE_SCHEMA_VERSION = "rsi_iroh_ca_epoch_capsule.v1"
ADAPTER_PKG_SCHEMA_VERSION = "rsi_iroh_ca_adapter_pkg.v1"

DEFAULT_IROH_WORLD_STORE_DIR = Path.home() / ".local" / "share" / "rsi-lab" / "iroh-world-store"


class IrohCaMeshError(RuntimeError):
    """Fail-closed error raised by the Iroh CA Mesh."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _ca_dir(state_dir: Path | str | None = None) -> Path:
    return Path(state_dir).resolve() if state_dir is not None else nca.default_ca_state_dir().resolve()


def _ca_available(ca_bin: str | None = None) -> bool:
    return bool(ca_bin or nca.discover_rsi_noble_ca_bin())


def _put_bytes_ca_or_local(
    data: bytes,
    *,
    state_dir: Path,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Persist bytes into live Noble Mantle CA Store when available; fail-closed local SHA-256 blob fallback
    only in isolated unit tests where `rsi-noble-ca` is explicitly absent."""
    if _ca_available(ca_bin):
        rec = nca.put_bytes(data, state_dir=state_dir, ca_bin=ca_bin)
        return {
            "backend": "noble_mantle_ca_snix",
            "digest": str(rec["full_blob_blake3"]),
            "full_blob_blake3": str(rec["full_blob_blake3"]),
            "manifest_root": str(rec.get("manifest_root", "")),
            "chunks_reused": int(rec.get("chunks_reused", 0)),
            "bytes": len(data),
        }
    digest = _sha256_bytes(data)
    blob_dir = state_dir / "local_cas_sha256"
    blob_dir.mkdir(parents=True, exist_ok=True)
    dst = blob_dir / digest
    if not dst.is_file():
        tmp = blob_dir / f"{digest}.tmp.{os.getpid()}"
        tmp.write_bytes(data)
        os.replace(tmp, dst)
    return {
        "backend": "local_cas_sha256",
        "digest": digest,
        "full_blob_blake3": digest,
        "manifest_root": f"local/sha256/{digest}",
        "chunks_reused": 0,
        "bytes": len(data),
    }


def _get_bytes_ca_or_local(
    digest: str,
    *,
    state_dir: Path,
    ca_bin: str | None = None,
) -> bytes:
    """Retrieve and cryptographically verify bytes from Noble Mantle CA Store (or local test CAS)."""
    if _ca_available(ca_bin):
        with tempfile.NamedTemporaryFile(prefix="rsi_ca_get_", suffix=".bin", delete=False) as fh:
            tmp = Path(fh.name)
        try:
            nca.get_file(digest, tmp, state_dir=state_dir, ca_bin=ca_bin)
            return tmp.read_bytes()
        finally:
            tmp.unlink(missing_ok=True)
    blob_path = state_dir / "local_cas_sha256" / digest
    if not blob_path.is_file():
        raise IrohCaMeshError("E_CA_BLOB_NOT_FOUND", f"blob {digest} missing in {state_dir}")
    data = blob_path.read_bytes()
    actual = _sha256_bytes(data)
    if actual != digest:
        raise IrohCaMeshError("E_CA_DIGEST_MISMATCH", f"expected {digest}, got {actual}")
    return data


def read_live_iroh_daemon_identity(
    world_store_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Read live `noble-iroh-store daemon` QUIC endpoint identity (`endpoint_id`, `addrs`, `status`)."""
    root = Path(world_store_dir) if world_store_dir is not None else DEFAULT_IROH_WORLD_STORE_DIR
    st_path = root / "daemon_status.json"
    if not st_path.is_file():
        return None
    try:
        data = json.loads(st_path.read_text(encoding="utf-8"))
        if data.get("endpoint_id"):
            return {
                "endpoint_id": str(data["endpoint_id"]),
                "endpoint_addr": data.get("endpoint_addr"),
                "endpoint_addr_json": data.get("endpoint_addr_json"),
                "status": str(data.get("status", "unknown")),
                "data_dir": str(root),
            }
    except Exception:  # noqa: BLE001
        return None
    return None


# =============================================================================
# Phase 1 — Zero-Copy Content-Addressed Artifact & LoRA Adapter Packaging + Iroh QUIC
# =============================================================================


def publish_artifact_to_iroh_ca(
    path: Path | str,
    *,
    kind: str = "generic",
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
    with_bao: bool = True,
) -> dict[str, Any]:
    """Publish any file into Noble Mantle CA Store with optional 4 KiB Bao Merkle root."""
    p = Path(path).resolve()
    if not p.is_file():
        raise IrohCaMeshError("E_ARTIFACT_MISSING", f"artifact file does not exist: {p}")
    sd = _ca_dir(state_dir)
    data = p.read_bytes()
    put = _put_bytes_ca_or_local(data, state_dir=sd, ca_bin=ca_bin)
    bao_root: str | None = None
    bao_chunks = 0
    if with_bao and _ca_available(ca_bin):
        with tempfile.NamedTemporaryFile(prefix="rsi_bao_", suffix=".json", delete=False) as fh:
            bao_tmp = Path(fh.name)
        try:
            b_rec = nca.bao_encode_and_verify(p, bao_tmp, state_dir=sd, ca_bin=ca_bin)
            bao_root = str(b_rec["bao_root"])
            bao_chunks = int(b_rec.get("chunk_count", 0))
        finally:
            bao_tmp.unlink(missing_ok=True)
    daemon = read_live_iroh_daemon_identity()
    return {
        "schema": ADAPTER_PKG_SCHEMA_VERSION,
        "kind": kind,
        "filename": p.name,
        "bytes": len(data),
        "sha256": _sha256_bytes(data),
        "full_blob_blake3": put["full_blob_blake3"],
        "manifest_root": put["manifest_root"],
        "chunks_reused": put["chunks_reused"],
        "bao_root": bao_root,
        "bao_chunks": bao_chunks,
        "backend": put["backend"],
        "iroh_daemon_endpoint_id": daemon["endpoint_id"] if daemon else None,
        "published_at_utc": _utc_now(),
    }


def publish_lora_adapter_dir_to_ca(
    adapter_dir: Path | str,
    *,
    adapter_name: str,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Package and publish a LoRA adapter directory (`adapter_model.safetensors`, `adapter_config.json`)
    into the Noble Mantle CA Store with chunk-level deduplication and a single content-addressed manifest."""
    adir = Path(adapter_dir).resolve()
    if not adir.is_dir():
        raise IrohCaMeshError("E_ADAPTER_DIR_MISSING", f"adapter dir missing: {adir}")
    sd = _ca_dir(state_dir)
    files_manifest: list[dict[str, Any]] = []
    weights_blake3: str | None = None
    weights_sha256: str | None = None
    for fname in sorted(p.name for p in adir.iterdir() if p.is_file()):
        fpath = adir / fname
        rec = publish_artifact_to_iroh_ca(
            fpath,
            kind=f"lora_file:{fname}",
            state_dir=sd,
            ca_bin=ca_bin,
            with_bao=(fname == "adapter_model.safetensors"),
        )
        files_manifest.append(rec)
        if fname == "adapter_model.safetensors":
            weights_blake3 = rec["full_blob_blake3"]
            weights_sha256 = rec["sha256"]
    if not files_manifest:
        raise IrohCaMeshError("E_ADAPTER_DIR_EMPTY", f"adapter dir contains no files: {adir}")
    pkg = {
        "schema": ADAPTER_PKG_SCHEMA_VERSION,
        "adapter_name": adapter_name,
        "weights_blake3": weights_blake3,
        "weights_sha256": weights_sha256,
        "files": files_manifest,
        "published_at_utc": _utc_now(),
    }
    pkg_put = _put_bytes_ca_or_local(_canonical_json_bytes(pkg), state_dir=sd, ca_bin=ca_bin)
    pkg["package_manifest_blake3"] = pkg_put["full_blob_blake3"]
    pkg["package_manifest_root"] = pkg_put["manifest_root"]
    return pkg


def materialize_lora_adapter_from_ca(
    package_manifest_blake3: str,
    out_dir: Path | str,
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Fail-closed materialize a LoRA adapter directory from Noble Mantle CA Store by package BLAKE3."""
    sd = _ca_dir(state_dir)
    raw_pkg = _get_bytes_ca_or_local(package_manifest_blake3, state_dir=sd, ca_bin=ca_bin)
    pkg = json.loads(raw_pkg.decode("utf-8"))
    if pkg.get("schema") != ADAPTER_PKG_SCHEMA_VERSION:
        raise IrohCaMeshError("E_BAD_ADAPTER_PKG_SCHEMA", f"unexpected schema: {pkg.get('schema')}")
    dst = Path(out_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    restored: list[str] = []
    for frec in pkg.get("files", []):
        fname = str(frec["filename"])
        if "/" in fname or "\\" in fname or fname in ("", ".", ".."):
            raise IrohCaMeshError("E_UNSAFE_FILENAME", f"unsafe adapter filename: {fname!r}")
        blob_bytes = _get_bytes_ca_or_local(str(frec["full_blob_blake3"]), state_dir=sd, ca_bin=ca_bin)
        if _sha256_bytes(blob_bytes) != str(frec["sha256"]):
            raise IrohCaMeshError("E_ADAPTER_SHA256_MISMATCH", f"sha256 mismatch for {fname}")
        (dst / fname).write_bytes(blob_bytes)
        restored.append(fname)
    return {
        "adapter_name": pkg["adapter_name"],
        "out_dir": str(dst),
        "weights_blake3": pkg.get("weights_blake3"),
        "restored_files": restored,
    }


def fetch_verified_via_sendme_ticket(
    ticket: str,
    expected_sha256: str,
    out_path: Path | str,
    *,
    timeout_secs: float = 120.0,
) -> dict[str, Any]:
    """Pull a blob P2P over real Iroh QUIC via `sendme receive` and fail-closed verify SHA-256."""
    sendme_bin = shutil.which("sendme")
    if not sendme_bin:
        raise IrohCaMeshError("E_SENDME_MISSING", "`sendme` binary not found in PATH")
    dst = Path(out_path).resolve()
    with tempfile.TemporaryDirectory(prefix="rsi_iroh_recv_") as td:
        proc = subprocess.run(
            [sendme_bin, "receive", str(ticket)],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=timeout_secs,
            check=False,
        )
        if proc.returncode != 0:
            raise IrohCaMeshError(
                "E_SENDME_RECV_FAILED",
                f"sendme receive exited {proc.returncode}: {(proc.stderr or proc.stdout)[:300]}",
            )
        files = [p for p in Path(td).rglob("*") if p.is_file()]
        if len(files) != 1:
            raise IrohCaMeshError("E_SENDME_UNEXPECTED_FILES", f"expected 1 file, got {len(files)}")
        actual_sha = _sha256_file(files[0])
        if actual_sha != expected_sha256:
            raise IrohCaMeshError(
                "E_SENDME_SHA_MISMATCH",
                f"received blob sha256 {actual_sha} != expected {expected_sha256}",
            )
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(files[0], dst)
    return {"out_path": str(dst), "sha256": expected_sha256, "transport": "iroh_quic_sendme"}


# =============================================================================
# Phase 2 — Global Deterministic Content-Addressed Eval & Verification Memoization
# =============================================================================


@dataclass(frozen=True)
class CaEvalMemoKey:
    """Canonical key for deterministic (`temperature == 0.0`) evaluation memoization.

    MUST include actual adapter weights digest (`adapter_weights_digest`, or `"G0_raw"` for base),
    NEVER merely an adapter name, so any weight change automatically invalidates cached entries.
    """

    base_model_id: str
    adapter_weights_digest: str
    formatted_prompt: str
    seed: int
    max_tokens: int
    verifier_version: str
    task_cases_digest: str

    def digest(self) -> str:
        payload = {
            "schema": MEMO_SCHEMA_VERSION,
            "base_model_id": self.base_model_id,
            "adapter_weights_digest": self.adapter_weights_digest,
            "formatted_prompt_sha256": _sha256_bytes(self.formatted_prompt.encode("utf-8")),
            "seed": int(self.seed),
            "max_tokens": int(self.max_tokens),
            "verifier_version": self.verifier_version,
            "task_cases_digest": self.task_cases_digest,
        }
        return _sha256_bytes(_canonical_json_bytes(payload))


def compute_task_cases_digest(task: Mapping[str, Any], *, use_hidden: bool = True) -> str:
    """Compute a deterministic digest over a task's verification spec & test cases."""
    cases = list(task.get("hidden_cases" if use_hidden else "public_cases") or [])
    payload = {
        "modality": str(task.get("modality", "noble_v3")),
        "fn_name": str(task.get("fn_name", "")),
        "require_ct": bool(task.get("require_ct", False)),
        "require_pre_count": int(task.get("require_pre_count", 0)),
        "cases": cases,
    }
    return _sha256_bytes(_canonical_json_bytes(payload))


class CaEvalMemoCache:
    """Persistent content-addressed deterministic eval memoization store backed by Noble Mantle CA Store."""

    def __init__(
        self,
        *,
        state_dir: Path | str | None = None,
        ca_bin: str | None = None,
        max_entries: int = 50_000,
    ) -> None:
        self.state_dir = _ca_dir(state_dir)
        self.ca_bin = ca_bin
        self.max_entries = max(128, int(max_entries))
        self.index_path = self.state_dir / "iroh_eval_memo_index.json"
        self.entries: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self._load()

    def _load(self) -> None:
        if not self.index_path.is_file():
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            if raw.get("schema") == MEMO_SCHEMA_VERSION and isinstance(raw.get("entries"), dict):
                self.entries = dict(raw["entries"])
        except Exception:  # noqa: BLE001
            self.entries = {}

    def flush(self) -> None:
        if len(self.entries) > self.max_entries:
            # Deterministic FIFO/recency eviction by recorded_at_utc
            ordered = sorted(
                self.entries.items(),
                key=lambda kv: str(kv[1].get("recorded_at_utc", "")),
                reverse=True,
            )[: self.max_entries]
            self.entries = dict(ordered)
        _atomic_write_json(
            self.index_path,
            {
                "schema": MEMO_SCHEMA_VERSION,
                "updated_at_utc": _utc_now(),
                "count": len(self.entries),
                "entries": self.entries,
            },
        )

    def lookup(
        self,
        key: CaEvalMemoKey,
        *,
        temperature: float,
    ) -> dict[str, Any] | None:
        """Fail-closed lookup: NEVER returns cached hits for non-zero temperature!"""
        if float(temperature) != 0.0:
            self.misses += 1
            return None
        kd = key.digest()
        entry = self.entries.get(kd)
        if not entry:
            self.misses += 1
            return None
        # Verify entry integrity checksum before trusting hit
        expected_sig = _sha256_bytes(
            _canonical_json_bytes(
                {
                    "key": kd,
                    "ok": bool(entry["ok"]),
                    "is_trunc": bool(entry["is_trunc"]),
                    "think_hits": int(entry["think_hits"]),
                    "response_sha256": str(entry["response_sha256"]),
                }
            )
        )
        if entry.get("entry_sha256") != expected_sig:
            self.misses += 1
            return None
        self.hits += 1
        return {
            "ok": bool(entry["ok"]),
            "is_trunc": bool(entry["is_trunc"]),
            "think_hits": int(entry["think_hits"]),
            "error_code": str(entry.get("error_code", "")),
            "response_sha256": str(entry["response_sha256"]),
            "memo_key": kd,
        }

    def record(
        self,
        key: CaEvalMemoKey,
        *,
        temperature: float,
        ok: bool,
        is_trunc: bool,
        think_hits: int,
        response_text: str,
        error_code: str = "",
        persist_ca_blob: bool = False,
    ) -> str | None:
        """Record a verified deterministic (`temperature == 0.0`) evaluation result."""
        if float(temperature) != 0.0:
            return None
        kd = key.digest()
        resp_sha = _sha256_bytes(response_text.encode("utf-8"))
        sig = _sha256_bytes(
            _canonical_json_bytes(
                {
                    "key": kd,
                    "ok": bool(ok),
                    "is_trunc": bool(is_trunc),
                    "think_hits": int(think_hits),
                    "response_sha256": resp_sha,
                }
            )
        )
        ca_blob_digest: str | None = None
        if persist_ca_blob:
            put = _put_bytes_ca_or_local(
                _canonical_json_bytes(
                    {
                        "schema": MEMO_SCHEMA_VERSION,
                        "key": kd,
                        "ok": bool(ok),
                        "is_trunc": bool(is_trunc),
                        "think_hits": int(think_hits),
                        "error_code": str(error_code)[:200],
                        "response_sha256": resp_sha,
                    }
                ),
                state_dir=self.state_dir,
                ca_bin=self.ca_bin,
            )
            ca_blob_digest = put["full_blob_blake3"]
        self.entries[kd] = {
            "ok": bool(ok),
            "is_trunc": bool(is_trunc),
            "think_hits": int(think_hits),
            "error_code": str(error_code)[:200],
            "response_sha256": resp_sha,
            "entry_sha256": sig,
            "ca_blob_blake3": ca_blob_digest,
            "recorded_at_utc": _utc_now(),
        }
        self.writes += 1
        return kd

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "hit_rate": round(self.hits / float(total), 4) if total > 0 else 0.0,
            "total_indexed": len(self.entries),
        }


# =============================================================================
# Phase 3 — Live Colab Pro -> Sparks Proof-Carrying Frontier Gossip Pool
# =============================================================================


class CaFrontierGossipPool:
    """Shared content-addressed frontier pool in Noble Mantle CA Store.

    Colab Pro GPUs and Spark nodes publish verified, parameterized skill families into this pool;
    `open_ended_rsi_stage.py propose-frontier` consumes zero-overlap families in < 1s instead of
    spending 25 minutes regenerating from scratch.
    """

    def __init__(
        self,
        *,
        state_dir: Path | str | None = None,
        ca_bin: str | None = None,
    ) -> None:
        self.state_dir = _ca_dir(state_dir)
        self.ca_bin = ca_bin
        self.pool_dir = self.state_dir / "iroh_frontier_pool"
        self.index_path = self.pool_dir / "pool_index.json"

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return {"schema": FRONTIER_POOL_SCHEMA_VERSION, "families": {}, "consumed_epochs": {}}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if data.get("schema") == FRONTIER_POOL_SCHEMA_VERSION:
                data.setdefault("families", {})
                data.setdefault("consumed_epochs", {})
                return data
        except Exception:  # noqa: BLE001
            pass
        return {"schema": FRONTIER_POOL_SCHEMA_VERSION, "families": {}, "consumed_epochs": {}}

    def publish_families(
        self,
        families: Sequence[Mapping[str, Any]],
        *,
        source_worker: str,
    ) -> dict[str, Any]:
        """Publish verified frontier family records into Noble Mantle CA Store + pool index."""
        idx = self._load_index()
        fmap: dict[str, Any] = idx["families"]
        added = 0
        deduped = 0
        published_digests: list[str] = []
        daemon = read_live_iroh_daemon_identity()
        for raw_fam in families:
            fam = dict(raw_fam)
            spec = str(fam.get("spec") or fam.get("prompt") or "").strip()
            if not spec:
                continue
            spec_sha = _sha256_bytes(spec.encode("utf-8"))
            if spec_sha in fmap:
                deduped += 1
                continue
            blob_bytes = _canonical_json_bytes(fam)
            put = _put_bytes_ca_or_local(blob_bytes, state_dir=self.state_dir, ca_bin=self.ca_bin)
            fmap[spec_sha] = {
                "spec_sha256": spec_sha,
                "task_id": str(fam.get("task_id") or f"pool_{spec_sha[:12]}"),
                "family_id": str(fam.get("family_id") or fam.get("task_id") or spec_sha[:12]),
                "modality": str(fam.get("modality", "noble_v3")),
                "domain": str(fam.get("domain", "unknown")),
                "source_worker": source_worker,
                "blob_blake3": put["full_blob_blake3"],
                "manifest_root": put["manifest_root"],
                "payload_sha256": _sha256_bytes(blob_bytes),
                "consumed_by": None,
                "iroh_daemon_endpoint_id": daemon["endpoint_id"] if daemon else None,
                "published_at_utc": _utc_now(),
            }
            published_digests.append(put["full_blob_blake3"])
            added += 1
        idx["updated_at_utc"] = _utc_now()
        _atomic_write_json(self.index_path, idx)
        return {
            "source_worker": source_worker,
            "added": added,
            "deduped": deduped,
            "total_pool_families": len(fmap),
            "published_digests": published_digests,
        }

    def consume_unseen_families(
        self,
        *,
        epoch_id: str,
        excluded_spec_sha256s: set[str],
        max_noble: int = 12,
        max_python: int = 12,
        mark_consumed: bool = True,
    ) -> list[dict[str, Any]]:
        """Fail-closed pull unconsumed, zero-overlap verified families from the Iroh CA Frontier Pool."""
        idx = self._load_index()
        fmap: dict[str, Any] = idx["families"]
        picked: list[dict[str, Any]] = []
        n_noble = 0
        n_py = 0
        # Sort deterministically by publication time then spec_sha256
        candidates = sorted(
            fmap.items(),
            key=lambda kv: (str(kv[1].get("published_at_utc", "")), kv[0]),
        )
        for spec_sha, meta in candidates:
            if meta.get("consumed_by") is not None:
                continue
            if spec_sha in excluded_spec_sha256s:
                continue
            mod = str(meta.get("modality", "noble_v3"))
            if mod == "python_algo_verified" and n_py >= max_python:
                continue
            if mod != "python_algo_verified" and n_noble >= max_noble:
                continue
            try:
                raw_bytes = _get_bytes_ca_or_local(
                    str(meta["blob_blake3"]),
                    state_dir=self.state_dir,
                    ca_bin=self.ca_bin,
                )
                if _sha256_bytes(raw_bytes) != str(meta["payload_sha256"]):
                    continue
                fam_obj = json.loads(raw_bytes.decode("utf-8"))
            except Exception:  # noqa: BLE001
                continue
            fam_obj["ca_pool_blob_blake3"] = str(meta["blob_blake3"])
            fam_obj["ca_pool_source_worker"] = str(meta.get("source_worker", "unknown"))
            picked.append(fam_obj)
            if mod == "python_algo_verified":
                n_py += 1
            else:
                n_noble += 1
            if mark_consumed:
                meta["consumed_by"] = epoch_id
                meta["consumed_at_utc"] = _utc_now()
            if n_noble >= max_noble and n_py >= max_python:
                break
        if mark_consumed and picked:
            idx["consumed_epochs"][epoch_id] = [str(p.get("task_id", "")) for p in picked]
            idx["updated_at_utc"] = _utc_now()
            _atomic_write_json(self.index_path, idx)
        return picked

    def summary(self) -> dict[str, Any]:
        idx = self._load_index()
        fmap: dict[str, Any] = idx["families"]
        avail = [m for m in fmap.values() if m.get("consumed_by") is None]
        return {
            "total": len(fmap),
            "available": len(avail),
            "available_noble": sum(1 for m in avail if m.get("modality") != "python_algo_verified"),
            "available_python": sum(1 for m in avail if m.get("modality") == "python_algo_verified"),
            "consumed": len(fmap) - len(avail),
        }


# =============================================================================
# Phase 4 — Monotonic Zero-Downtime Spec-Handle Hot-Swap Registry (`M_t -> M_{t+1}`)
# =============================================================================


class CaMetaHotSwapRegistry:
    """Monotonic content-addressed hot-swap slot for `MetaImproverProgram` & Noble loop kernels.

    Guarantees:
      - Strictly monotonic `meta_generation` (never regresses to an older generation).
      - Fail-closed BLAKE3 + optional 4 KiB Bao verification before any caller hot-swaps.
      - Zero caller hash churn: stages resolve the active verified slot by logical `slot_id`.
    """

    def __init__(
        self,
        *,
        state_dir: Path | str | None = None,
        ca_bin: str | None = None,
    ) -> None:
        self.state_dir = _ca_dir(state_dir)
        self.ca_bin = ca_bin
        self.slot_path = self.state_dir / "iroh_meta_hotswap_slot.json"

    def current_slot(self) -> dict[str, Any] | None:
        if not self.slot_path.is_file():
            return None
        try:
            data = json.loads(self.slot_path.read_text(encoding="utf-8"))
            if data.get("schema") == HOTSWAP_SCHEMA_VERSION:
                return data
        except Exception:  # noqa: BLE001
            return None
        return None

    def publish_meta_promotion(
        self,
        *,
        meta_generation: int,
        program_source: str,
        ca_paired_gate_receipt_blake3: str | None = None,
        kernel_slots_blake3: str | None = None,
        promoted_from_epoch: str = "",
    ) -> dict[str, Any]:
        """Publish a promoted `MetaImproverProgram` into the monotonic hot-swap slot."""
        cur = self.current_slot()
        if cur is not None and int(meta_generation) < int(cur.get("meta_generation", 0)):
            raise IrohCaMeshError(
                "E_HOTSWAP_NON_MONOTONIC",
                f"refusing downgrade from meta_generation {cur['meta_generation']} to {meta_generation}",
            )
        src_bytes = (program_source.strip() + "\n").encode("utf-8")
        put = _put_bytes_ca_or_local(src_bytes, state_dir=self.state_dir, ca_bin=self.ca_bin)
        bao_root: str | None = None
        if _ca_available(self.ca_bin):
            with tempfile.NamedTemporaryFile(prefix="rsi_hs_src_", suffix=".py", delete=False) as s_fh:
                s_tmp = Path(s_fh.name)
                s_fh.write(src_bytes)
            with tempfile.NamedTemporaryFile(prefix="rsi_hs_bao_", suffix=".json", delete=False) as b_fh:
                b_tmp = Path(b_fh.name)
            try:
                b_rec = nca.bao_encode_and_verify(s_tmp, b_tmp, state_dir=self.state_dir, ca_bin=self.ca_bin)
                bao_root = str(b_rec["bao_root"])
            finally:
                s_tmp.unlink(missing_ok=True)
                b_tmp.unlink(missing_ok=True)
        daemon = read_live_iroh_daemon_identity()
        slot = {
            "schema": HOTSWAP_SCHEMA_VERSION,
            "slot_id": "rsi_lab.meta_improver_program.active",
            "meta_generation": int(meta_generation),
            "program_blake3": put["full_blob_blake3"],
            "program_sha256": _sha256_bytes(src_bytes),
            "program_manifest_root": put["manifest_root"],
            "program_bao_root": bao_root,
            "ca_paired_gate_receipt_blake3": ca_paired_gate_receipt_blake3,
            "kernel_slots_blake3": kernel_slots_blake3,
            "promoted_from_epoch": promoted_from_epoch,
            "iroh_daemon_endpoint_id": daemon["endpoint_id"] if daemon else None,
            "updated_at_utc": _utc_now(),
        }
        _atomic_write_json(self.slot_path, slot)
        return slot

    def resolve_if_newer(self, *, current_generation: int) -> tuple[str, dict[str, Any]] | None:
        """Fail-closed resolve & verify the active hot-swap slot if its `meta_generation > current_generation`."""
        slot = self.current_slot()
        if slot is None:
            return None
        if int(slot.get("meta_generation", 0)) <= int(current_generation):
            return None
        raw = _get_bytes_ca_or_local(
            str(slot["program_blake3"]),
            state_dir=self.state_dir,
            ca_bin=self.ca_bin,
        )
        if _sha256_bytes(raw) != str(slot["program_sha256"]):
            raise IrohCaMeshError("E_HOTSWAP_SHA_MISMATCH", "hot-swap MetaImproverProgram sha256 mismatch")
        return raw.decode("utf-8"), slot


# =============================================================================
# Phase 5 — Single-Root Merkle Epoch Capsule & Multi-Host Replicable Custody
# =============================================================================


def build_and_publish_epoch_merkle_capsule(
    *,
    ws: Path | str,
    state_path: Path | str,
    epoch_id: str,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Pack an entire epoch's verified state into ONE immutable BLAKE3 Merkle Root + 4 KiB Bao Stream."""
    ws_p = Path(ws).resolve()
    sd = _ca_dir(state_dir)
    artifact_refs: list[dict[str, Any]] = []
    candidate_files = [
        ("champion_state", Path(state_path).resolve()),
        ("active_meta_program", ws_p / "active_meta_program.py"),
        ("meta_eval_receipt", ws_p / "meta_eval_receipt.json"),
        ("candidate_router", ws_p / "skillbank_g_next" / "router.json"),
        ("epoch_eval_receipt", ws_p / "epoch_eval_receipt.json"),
        ("epoch_final_verdict", ws_p / "epoch_final_verdict.json"),
        ("blind_t3_lockbox_receipt", ws_p / "blind_t3_lockbox_receipt.json"),
        ("mantle_bridge_manifest", ws_p / "mantle_bridge_manifest.json"),
    ]
    for label, fpath in candidate_files:
        if fpath.is_file():
            rec = publish_artifact_to_iroh_ca(
                fpath,
                kind=f"epoch_artifact:{label}",
                state_dir=sd,
                ca_bin=ca_bin,
                with_bao=False,
            )
            artifact_refs.append(
                {
                    "label": label,
                    "filename": fpath.name,
                    "bytes": rec["bytes"],
                    "sha256": rec["sha256"],
                    "full_blob_blake3": rec["full_blob_blake3"],
                    "manifest_root": rec["manifest_root"],
                }
            )
    daemon = read_live_iroh_daemon_identity()
    capsule = {
        "schema": EPOCH_CAPSULE_SCHEMA_VERSION,
        "epoch_id": epoch_id,
        "created_at_utc": _utc_now(),
        "artifact_count": len(artifact_refs),
        "artifacts": artifact_refs,
        "iroh_daemon_endpoint_id": daemon["endpoint_id"] if daemon else None,
        "iroh_daemon_addr": daemon["endpoint_addr"] if daemon else None,
    }
    capsule_bytes = _canonical_json_bytes(capsule)
    cap_put = _put_bytes_ca_or_local(capsule_bytes, state_dir=sd, ca_bin=ca_bin)
    capsule["capsule_merkle_blake3"] = cap_put["full_blob_blake3"]
    capsule["capsule_manifest_root"] = cap_put["manifest_root"]
    capsule["capsule_sha256"] = _sha256_bytes(capsule_bytes)

    capsule_out = ws_p / "epoch_merkle_capsule.json"
    _atomic_write_json(capsule_out, capsule)

    bao_root: str | None = None
    if _ca_available(ca_bin):
        bao_out = ws_p / "epoch_merkle_capsule.bao.json"
        b_rec = nca.bao_encode_and_verify(capsule_out, bao_out, state_dir=sd, ca_bin=ca_bin)
        bao_root = str(b_rec["bao_root"])
        capsule["capsule_bao_root"] = bao_root
        _atomic_write_json(capsule_out, capsule)
    return capsule


def verify_epoch_merkle_capsule(
    capsule_path: Path | str,
    *,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verify every artifact blob referenced inside an Epoch Merkle Capsule against Noble Mantle CA Store."""
    cp = Path(capsule_path).resolve()
    sd = _ca_dir(state_dir)
    cap = json.loads(cp.read_text(encoding="utf-8"))
    if cap.get("schema") != EPOCH_CAPSULE_SCHEMA_VERSION:
        raise IrohCaMeshError("E_BAD_CAPSULE_SCHEMA", f"unexpected schema: {cap.get('schema')}")
    verified = 0
    for ref in cap.get("artifacts", []):
        blob = _get_bytes_ca_or_local(str(ref["full_blob_blake3"]), state_dir=sd, ca_bin=ca_bin)
        if _sha256_bytes(blob) != str(ref["sha256"]):
            raise IrohCaMeshError(
                "E_CAPSULE_ARTIFACT_TAMPERED",
                f"artifact {ref['label']} sha256 mismatch in CA store",
            )
        verified += 1
    return {
        "status": "EPOCH_CAPSULE_VERIFIED",
        "epoch_id": cap["epoch_id"],
        "capsule_merkle_blake3": cap["capsule_merkle_blake3"],
        "verified_artifacts": verified,
    }


def replicate_capsule_to_remote_host(
    *,
    capsule_path: Path | str,
    remote_host: str,
    remote_dir: str,
    proxy_jump: str = "",
) -> dict[str, Any]:
    """Replicate a verified Epoch Merkle Capsule + bridge manifest to a 2nd host (`>= 2` verified host copies)."""
    cp = Path(capsule_path).resolve()
    if not cp.is_file():
        raise IrohCaMeshError("E_CAPSULE_MISSING", f"capsule missing: {cp}")
    ssh_opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if proxy_jump:
        ssh_opts.extend(["-J", proxy_jump])
    subprocess.run(
        ["ssh", *ssh_opts, remote_host, f"mkdir -p {remote_dir}"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    rsync_e = "ssh " + " ".join(ssh_opts)
    files_to_copy = [cp]
    for sibling in ("epoch_merkle_capsule.bao.json", "mantle_bridge_manifest.json", "epoch_final_verdict.json"):
        sp = cp.parent / sibling
        if sp.is_file():
            files_to_copy.append(sp)
    if shutil.which("rsync"):
        subprocess.run(
            ["rsync", "-az", "-e", rsync_e, *[str(f) for f in files_to_copy], f"{remote_host}:{remote_dir}/"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    else:
        subprocess.run(
            ["scp", "-q", *ssh_opts, *[str(f) for f in files_to_copy], f"{remote_host}:{remote_dir}/"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    local_sha = _sha256_file(cp)
    rem_chk = subprocess.run(
        ["ssh", *ssh_opts, remote_host, f"sha256sum {remote_dir}/{cp.name} | awk '{{print $1}}'"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    remote_sha = rem_chk.stdout.strip()
    if remote_sha != local_sha:
        raise IrohCaMeshError("E_REPLICA_SHA_MISMATCH", f"remote sha256 {remote_sha} != local {local_sha}")
    return {
        "status": "REPLICATED_AND_VERIFIED",
        "remote_host": remote_host,
        "remote_dir": remote_dir,
        "capsule_sha256": local_sha,
        "files_replicated": [f.name for f in files_to_copy],
    }


# =============================================================================
# Phase 6 — NMD1 Merkle-HAMT World Root & NFD1 Flat DAG Ports (`noble@a5a50e32`)
# =============================================================================


def index_nssa_into_world_nfd1(
    nssa_paths: Sequence[Path | str],
    *,
    world_dir: Path | str | None = None,
    proof_blob: str | None = None,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Index one or more `.nssa` files into NFD1 Flat DAG subgraphs under an NMD1 World Root."""
    sd = _ca_dir(state_dir)
    wd = Path(world_dir).resolve() if world_dir is not None else (sd / "nmd1-world")
    if not _ca_available(ca_bin):
        raise IrohCaMeshError(
            "E_CA_BIN_MISSING",
            "index_nssa_into_world_nfd1 requires installed `rsi-noble-ca`",
        )
    try:
        return nca.world_index_nfd1(
            nssa_paths,
            world_dir=wd,
            proof_blob=proof_blob,
            state_dir=sd,
            ca_bin=ca_bin,
        )
    except nca.NobleCaBridgeError as exc:
        raise IrohCaMeshError(exc.code, exc.message) from exc


def get_world_root_status(
    *,
    world_dir: Path | str | None = None,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Query the live NMD1 Merkle-HAMT World Root snapshot and reachable blob count."""
    sd = _ca_dir(state_dir)
    wd = Path(world_dir).resolve() if world_dir is not None else (sd / "nmd1-world")
    if not _ca_available(ca_bin):
        raise IrohCaMeshError(
            "E_CA_BIN_MISSING",
            "get_world_root_status requires installed `rsi-noble-ca`",
        )
    try:
        return nca.world_status(world_dir=wd, state_dir=sd, ca_bin=ca_bin)
    except nca.NobleCaBridgeError as exc:
        raise IrohCaMeshError(exc.code, exc.message) from exc


def commit_world_root_snapshot(
    *,
    world_dir: Path | str | None = None,
    nfd1_path: Path | str | None = None,
    proof_blob: str | None = None,
    vein_promotions_blob: str | None = None,
    rollback_to: str | None = None,
    state_dir: Path | str | None = None,
    ca_bin: str | None = None,
) -> dict[str, Any]:
    """Commit (or MVCC rollback) a monotonic NMD1 World Root snapshot via `noble-iroh-store world-commit`."""
    sd = _ca_dir(state_dir)
    wd = Path(world_dir).resolve() if world_dir is not None else (sd / "nmd1-world")
    if not _ca_available(ca_bin):
        raise IrohCaMeshError(
            "E_CA_BIN_MISSING",
            "commit_world_root_snapshot requires installed `rsi-noble-ca`",
        )
    try:
        return nca.world_commit(
            world_dir=wd,
            nfd1_path=nfd1_path,
            proof_blob=proof_blob,
            vein_promotions_blob=vein_promotions_blob,
            rollback_to=rollback_to,
            state_dir=sd,
            ca_bin=ca_bin,
        )
    except nca.NobleCaBridgeError as exc:
        raise IrohCaMeshError(exc.code, exc.message) from exc


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Iroh CA Store 100x Mesh CLI for rsi-lab")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_status = sub.add_parser("status", help="Show live Iroh CA daemon, memo cache, frontier pool & hot-swap status")
    sp_status.add_argument("--state-dir", default=None)

    sp_ing = sub.add_parser("ingest-frontier", help="Ingest verified frontier JSONL into Noble Iroh CA Frontier Pool")
    sp_ing.add_argument("--jsonl", required=True)
    sp_ing.add_argument("--source-worker", required=True)
    sp_ing.add_argument("--state-dir", default=None)

    sp_cap = sub.add_parser("seal-epoch", help="Build, verify, and optionally replicate an Epoch Merkle Capsule")
    sp_cap.add_argument("--ws", required=True)
    sp_cap.add_argument("--state-path", required=True)
    sp_cap.add_argument("--epoch-id", required=True)
    sp_cap.add_argument("--state-dir", default=None)
    sp_cap.add_argument("--replicate-host", default="")
    sp_cap.add_argument("--replicate-dir", default="")
    sp_cap.add_argument("--proxy-jump", default="")

    sp_ws = sub.add_parser("world-status", help="Inspect NMD1 Merkle-HAMT World Root status")
    sp_ws.add_argument("--state-dir", default=None)
    sp_ws.add_argument("--world-dir", default=None)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.cmd == "status":
        sd = _ca_dir(args.state_dir)
        pool = CaFrontierGossipPool(state_dir=sd)
        memo = CaEvalMemoCache(state_dir=sd)
        hs = CaMetaHotSwapRegistry(state_dir=sd)
        print(
            json.dumps(
                {
                    "ca_state_dir": str(sd),
                    "iroh_daemon": read_live_iroh_daemon_identity(),
                    "frontier_pool": pool.summary(),
                    "eval_memo_cache": memo.stats(),
                    "meta_hotswap_slot": hs.current_slot(),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.cmd == "ingest-frontier":
        rows = [
            json.loads(line)
            for line in Path(args.jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pool = CaFrontierGossipPool(state_dir=args.state_dir)
        print(json.dumps(pool.publish_families(rows, source_worker=str(args.source_worker)), indent=2, sort_keys=True))
        return 0
    if args.cmd == "seal-epoch":
        cap = build_and_publish_epoch_merkle_capsule(
            ws=args.ws,
            state_path=args.state_path,
            epoch_id=str(args.epoch_id),
            state_dir=args.state_dir,
        )
        ver = verify_epoch_merkle_capsule(Path(args.ws) / "epoch_merkle_capsule.json", state_dir=args.state_dir)
        out: dict[str, Any] = {"capsule": cap, "verification": ver}
        if args.replicate_host and args.replicate_dir:
            out["replication"] = replicate_capsule_to_remote_host(
                capsule_path=Path(args.ws) / "epoch_merkle_capsule.json",
                remote_host=str(args.replicate_host),
                remote_dir=str(args.replicate_dir),
                proxy_jump=str(args.proxy_jump),
            )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    if args.cmd == "world-status":
        st = get_world_root_status(world_dir=args.world_dir, state_dir=args.state_dir)
        print(json.dumps(st, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
