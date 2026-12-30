"""Phase B1 + C2 (100x RSI): Verified Content-Addressed Evaluation Cache (`ca://` CaStepCache Semantics).

Aligned with `OnixResearch/lattice@ad079f2a`'s `CaStepCache` (`src/operation_pack/ca_plane.rs`):
  - Deterministic cryptographic cache key over `(schema, model_id, adapter_id, adapter_sha256,
    task_id, prompt_sha256, decode_cap, temperature_q4, seed, verifier_sha256)`.
  - Atomic write-once commit (write temp -> fsync -> hard-link/rename) so concurrent Spark workers
    never observe partial JSON or corrupt an existing entry.
  - Fail-closed integrity check on every `get()`: recomputes `entry_sha256` over the payload and
    treats any tamper/corruption as a cache miss rather than serving invalid evidence.
  - Zero GPU waste when re-evaluating `M_parent` across `K=4` tournament candidates, `G0_raw`, or
    unchanged rolling anchors across epochs!
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Mapping


CACHE_SCHEMA = "rsi-lab.ca-step-cache.v1"


def canonical_eval_cache_key(
    *,
    model_id: str,
    adapter_id: str,
    adapter_sha256: str,
    task_id: str,
    prompt_text: str,
    decode_cap: int,
    temperature: float,
    seed: int,
    verifier_id: str = "noble-rust-to-nssa",
    extra_salt: str = "",
    split: str = "dev",
) -> str:
    """Compute canonical 64-hex digest identifying a deterministic evaluation step.

    Fails closed if `split` references a single-use blind lockbox (`AGENTS.md §1`).
    """
    if "lockbox" in str(split or "").strip().lower():
        raise ValueError(f"E_CA_CACHE_LOCKBOX_FORBIDDEN: refusing to cache single-use split={split!r}")
    prompt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    payload = {
        "schema": CACHE_SCHEMA,
        "model_id": str(model_id),
        "adapter_id": str(adapter_id),
        "adapter_sha256": str(adapter_sha256),
        "task_id": str(task_id),
        "prompt_sha256": prompt_sha,
        "decode_cap": int(decode_cap),
        "temperature_q4": int(round(float(temperature) * 10000.0)),
        "seed": int(seed),
        "verifier_id": str(verifier_id),
        "extra_salt": str(extra_salt),
        "split": str(split),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _payload_digest(value: Mapping[str, Any]) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class CaStepCacheStats:
    hits: int = 0
    misses: int = 0
    puts: int = 0
    tamper_rejects: int = 0
    saved_gpu_secs: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "puts": self.puts,
            "tamper_rejects": self.tamper_rejects,
            "hit_rate": round(self.hits / float(total), 4) if total > 0 else 0.0,
            "saved_gpu_secs": round(self.saved_gpu_secs, 2),
        }


class VerifiedCaStepCache:
    """Thread-safe write-once, integrity-checked local content-addressed step cache."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.stats = CaStepCacheStats()
        self._lock = threading.Lock()

    def _entry_path(self, key: str) -> Path:
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError(f"E_INVALID_CA_KEY: {key!r}")
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._entry_path(key)
        if not path.is_file():
            with self._lock:
                self.stats.misses += 1
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            with self._lock:
                self.stats.tamper_rejects += 1
                self.stats.misses += 1
            return None
        if (
            not isinstance(doc, dict)
            or doc.get("schema") != CACHE_SCHEMA
            or doc.get("key") != key
            or not isinstance(doc.get("value"), dict)
        ):
            with self._lock:
                self.stats.tamper_rejects += 1
                self.stats.misses += 1
            return None
        expected = str(doc.get("value_sha256") or "")
        actual = _payload_digest(doc["value"])
        if expected != actual:
            with self._lock:
                self.stats.tamper_rejects += 1
                self.stats.misses += 1
            return None
        with self._lock:
            self.stats.hits += 1
            self.stats.saved_gpu_secs += float(doc["value"].get("elapsed_secs", 0.0) or 0.0)
        return dict(doc["value"])

    def put(self, key: str, value: Mapping[str, Any]) -> bool:
        """Atomically persist `value` under `key` (write-once idempotent; returns True if newly written)."""
        path = self._entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        val_dict = dict(value)
        envelope = {
            "schema": CACHE_SCHEMA,
            "key": key,
            "value_sha256": _payload_digest(val_dict),
            "value": val_dict,
        }
        raw = (json.dumps(envelope, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".ca_tmp_", dir=str(path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            try:
                # Write-once atomic link (matches LAT2-M1 semantics in lattice@ad079f2a)
                os.link(str(tmp_path), str(path))
                with self._lock:
                    self.stats.puts += 1
                return True
            except FileExistsError:
                return False
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
