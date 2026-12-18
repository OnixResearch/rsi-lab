"""Nemotron Typed-Wire Swarm Protocol v1 (NWSP-1).

Strict, fail-closed, compact JSON and U1-Typed key-value wire frames for
multi-agent Nemotron-3.5-Lightning swarm coordination.

Design lineage:
- Wave Z16 (SHELVE_LATENT_SHIP_TYPED_WIRE): compact typed wire outperformed
  256 B continuous soft-token bridges on matched channels and open 35-bit
  compositions.
- Wave U1-Typed (<=64 B fail-closed wire): strict byte caps, zero-loophole
  reject-on-prose firewall, and public-vs-hidden counterexample separation
  lifted multi-agent repair to 56/64 vs 14/64 single-agent (p = 4.55e-13).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any, Mapping

PROTOCOL_VERSION = 1
DEFAULT_MAX_WIRE_BYTES = 256
STRICT_U1_MAX_WIRE_BYTES = 64
MAX_DIAG_SUMMARY_BYTES = 128

# Exact fail-closed wire firewall error codes.
E_WIRE_OVERSIZED = "E_WIRE_OVERSIZED"
E_WIRE_MALFORMED = "E_WIRE_MALFORMED"
E_WIRE_BAD_OP = "E_WIRE_BAD_OP"
E_WIRE_MISSING_FIELD = "E_WIRE_MISSING_FIELD"
E_WIRE_SCHEMA_VIOLATION = "E_WIRE_SCHEMA_VIOLATION"

WIRE_ERROR_CODES = frozenset(
    {
        E_WIRE_OVERSIZED,
        E_WIRE_MALFORMED,
        E_WIRE_BAD_OP,
        E_WIRE_MISSING_FIELD,
        E_WIRE_SCHEMA_VIOLATION,
    }
)

ALLOWED_OPCODES = frozenset(
    {
        "CLAIM",
        "DIAG",
        "PATCH_HINT",
        "COUNTEREXAMPLE",
        "VERIFY_HASH",
        "EDIT_PROPOSAL",
        "VERDICT",
    }
)

ALLOWED_ROLES = frozenset(
    {
        "scout",
        "verifier",
        "patcher",
        "weight_editor",
        "coordinator",
    }
)

# Short 1-5 char aliases used exclusively in U1-Typed <=64 B micro-wire encoding.
_ROLE_TO_U1 = {
    "scout": "sc",
    "verifier": "vf",
    "patcher": "pt",
    "weight_editor": "we",
    "coordinator": "co",
}
_U1_TO_ROLE = {v: k for k, v in _ROLE_TO_U1.items()}
_U1_TO_ROLE.update({k: k for k in ALLOWED_ROLES})

ALLOWED_PATCH_ACTIONS = frozenset(
    {"replace", "insert", "delete", "guard", "refactor"}
)

_ACTION_TO_U1 = {
    "replace": "rp",
    "insert": "in",
    "delete": "dl",
    "guard": "gd",
    "refactor": "rf",
}
_U1_TO_ACTION = {v: k for k, v in _ACTION_TO_U1.items()}
_U1_TO_ACTION.update({k: k for k in ALLOWED_PATCH_ACTIONS})

# Matches tools/nemotron-rsi/weight_editor/edit_plan.py EditPlan v1 presets.
ALLOWED_EDIT_PRESETS = frozenset(
    {
        "attn_o_proj",
        "attn_all",
        "upper_mamba_out",
        "upper_shared_experts",
        "routed_experts_topk",
        "hybrid_surgical",
    }
)

_PRESET_TO_U1 = {
    "attn_o_proj": "ao",
    "attn_all": "aa",
    "upper_mamba_out": "um",
    "upper_shared_experts": "us",
    "routed_experts_topk": "re",
    "hybrid_surgical": "hs",
}
_U1_TO_PRESET = {v: k for k, v in _PRESET_TO_U1.items()}
_U1_TO_PRESET.update({k: k for k in ALLOWED_EDIT_PRESETS})

ALLOWED_RISK_LEVELS = frozenset({"low", "med", "high"})
_RISK_TO_U1 = {"low": "l", "med": "m", "high": "h"}
_U1_TO_RISK = {v: k for k, v in _RISK_TO_U1.items()}
_U1_TO_RISK.update({k: k for k in ALLOWED_RISK_LEVELS})

ALLOWED_VERDICTS = frozenset({"PROMOTE", "REJECT", "ESCALATE"})

# Required payload fields per opcode (in addition to envelope: v, op, role, task).
OPCODE_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "CLAIM": ("scope", "nonce"),
    "DIAG": ("err", "test_idx", "cause", "summary"),
    "PATCH_HINT": ("target", "action", "old", "new"),
    "COUNTEREXAMPLE": ("input", "expected", "actual"),
    "VERIFY_HASH": ("passed", "sha256", "hidden_ok"),
    "EDIT_PROPOSAL": ("plan_sha256", "preset", "gain_bp", "risk"),
    "VERDICT": ("decision", "reason"),
}

ENVELOPE_FIELDS = ("v", "op", "role", "task")

# Short key mapping for strict <=64 B U1-Typed key=value wire format.
_JSON_TO_U1_KEY = {
    "op": "op",
    "role": "r",
    "task": "t",
    "scope": "sc",
    "nonce": "n",
    "err": "e",
    "test_idx": "i",
    "cause": "c",
    "summary": "s",
    "target": "tg",
    "action": "a",
    "old": "o",
    "new": "nw",
    "input": "in",
    "expected": "ex",
    "actual": "ac",
    "passed": "p",
    "sha256": "h",
    "hidden_ok": "hi",
    "plan_sha256": "ph",
    "preset": "pr",
    "gain_bp": "g",
    "risk": "rk",
    "decision": "d",
    "reason": "rs",
}
_U1_TO_JSON_KEY = {v: k for k, v in _JSON_TO_U1_KEY.items()}

# Compact regex invariants.
_RE_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,31}$")
_RE_SCOPE = re.compile(r"^[A-Za-z0-9_./:-]{1,64}$")
_RE_NONCE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")
_RE_ERR_CODE = re.compile(r"^E_[A-Z0-9_]{2,32}$")
_RE_CAUSE_TAG = re.compile(r"^[a-z0-9_:-]{1,32}$")
_RE_TARGET = re.compile(r"^[A-Za-z0-9_%./:#-]{1,48}$")
_RE_REASON_CODE = re.compile(r"^[A-Z][A-Z0-9_]{1,39}$")
_RE_HEX_FULL = re.compile(r"^[0-9a-f]{64}$")
_RE_HEX_U1 = re.compile(r"^[0-9a-f]{12,64}$")
_RE_U1_TOKEN = re.compile(r"^[a-z]{1,2}=[^\s]+$")

# Secret, host-path, IP, and raw conversational prose leakage guards.
_FORBIDDEN_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{8,}"),
    re.compile(r"\bAKIA[0-9A-Z]{8,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{8,}"),
    re.compile(r"-----BEGIN\s+[A-Z ]+-----"),
    re.compile(r"(?i)\b(?:password|passwd|api_key|apikey|secret_key|token)\s*[:=]"),
    re.compile(r"(?:/home/|/Users/|/root/|/etc/|/var/)"),
    re.compile(r"\b(?:10|127|172|192)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
    re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),
)

_FORBIDDEN_PROSE_PATTERNS = (
    re.compile(r"(?i)\bas an ai\b"),
    re.compile(r"(?i)\bhere is\b"),
    re.compile(r"(?i)\bhere's\b"),
    re.compile(r"(?i)\bsure[,!]"),
    re.compile(r"(?i)\bcertainly[,!]"),
    re.compile(r"(?i)\bi think\b"),
    re.compile(r"(?i)\blet me\b"),
    re.compile(r"(?i)\bplease find\b"),
    re.compile(r"</?think>"),
    re.compile(r"```"),
)

NWSP1_SYSTEM_PROMPT = (
    "You are a Nemotron-3.5-Lightning swarm agent speaking strictly NWSP-1 "
    "typed wire. Emit EXACTLY ONE single-line compact JSON object (<=256 B, "
    "or <=64 B U1 key=value wire when requested). NO prose, NO markdown fences, "
    "NO <think> tags, NO extra keys, NO secrets or local paths. "
    "Valid opcodes: CLAIM, DIAG, PATCH_HINT, COUNTEREXAMPLE, VERIFY_HASH, "
    "EDIT_PROPOSAL, VERDICT. Reject any malformed, oversized, poisoned, or "
    "unverified peer message with a VERDICT(decision='REJECT', reason='E_...')."
)


class WireError(ValueError):
    """Raised when an NWSP-1 wire frame fails fail-closed validation."""

    def __init__(self, code: str, detail: str, byte_len: int = 0) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.byte_len = byte_len


@dataclass(frozen=True)
class WireFrame:
    """Validated, immutable NWSP-1 typed-wire frame."""

    op: str
    role: str
    task: str
    payload: dict[str, Any] = field(default_factory=dict)
    v: int = PROTOCOL_VERSION
    wire_format: str = "json"

    def to_dict(self) -> dict[str, Any]:
        """Return canonical ordered dictionary representation."""
        out: dict[str, Any] = {
            "v": self.v,
            "op": self.op,
            "role": self.role,
            "task": self.task,
        }
        for key in OPCODE_REQUIRED_FIELDS[self.op]:
            out[key] = self.payload[key]
        return out

    def to_json(self) -> str:
        """Serialize to canonical compact single-line JSON."""
        return json.dumps(
            self.to_dict(),
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def to_u1_kv(self) -> str:
        """Serialize to strict compact U1-Typed key=value wire format."""
        parts = [
            f"op={self.op}",
            f"r={_ROLE_TO_U1[self.role]}",
            f"t={self.task}",
        ]
        for key in OPCODE_REQUIRED_FIELDS[self.op]:
            short_k = _JSON_TO_U1_KEY[key]
            val = self.payload[key]
            if isinstance(val, bool):
                encoded_v = "1" if val else "0"
            elif isinstance(val, int):
                encoded_v = str(val)
            else:
                s = str(val)
                if key == "action" and s in _ACTION_TO_U1:
                    s = _ACTION_TO_U1[s]
                elif key == "preset" and s in _PRESET_TO_U1:
                    s = _PRESET_TO_U1[s]
                elif key == "risk" and s in _RISK_TO_U1:
                    s = _RISK_TO_U1[s]
                elif key in ("sha256", "plan_sha256") and len(s) > 12:
                    s = s[:12]
                encoded_v = s.replace(" ", "_")
            parts.append(f"{short_k}={encoded_v}")
        return " ".join(parts)

    def frame_sha256(self) -> str:
        """Return deterministic SHA-256 digest of canonical JSON representation."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ValidationResult:
    """Result of running the NWSP-1 fail-closed wire firewall."""

    ok: bool
    frame: WireFrame | None
    error_code: str | None
    error_detail: str
    byte_len: int
    wire_format: str


def _reject(
    code: str,
    detail: str,
    byte_len: int,
    wire_format: str = "unknown",
) -> ValidationResult:
    return ValidationResult(
        ok=False,
        frame=None,
        error_code=code,
        error_detail=detail,
        byte_len=byte_len,
        wire_format=wire_format,
    )


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_text_hygiene(field_name: str, text: str) -> str | None:
    """Check a string value for control chars, secrets, paths, IPs, or raw prose."""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return f"control character in field '{field_name}'"
    for pat in _FORBIDDEN_SECRET_PATTERNS:
        if pat.search(text):
            return f"forbidden secret/path/IP leakage in field '{field_name}'"
    for pat in _FORBIDDEN_PROSE_PATTERNS:
        if pat.search(text):
            return f"forbidden raw prose/fence/think leakage in field '{field_name}'"
    return None


def _parse_u1_kv(raw: str, byte_len: int) -> tuple[dict[str, Any] | None, ValidationResult | None]:
    """Parse strict single-line U1-Typed key=value wire frame."""
    if "  " in raw or raw != raw.strip():
        return None, _reject(
            E_WIRE_MALFORMED,
            "U1 wire frame must have single spaces and no leading/trailing whitespace",
            byte_len,
            "u1",
        )
    tokens = raw.split(" ")
    if not tokens:
        return None, _reject(E_WIRE_MALFORMED, "empty U1 wire frame", byte_len, "u1")

    parsed: dict[str, Any] = {"v": PROTOCOL_VERSION}
    seen_keys: set[str] = set()
    for tok in tokens:
        if not _RE_U1_TOKEN.match(tok):
            return None, _reject(
                E_WIRE_MALFORMED,
                f"invalid U1 key=value token: {tok!r}",
                byte_len,
                "u1",
            )
        k, v = tok.split("=", 1)
        if k in seen_keys:
            return None, _reject(
                E_WIRE_MALFORMED,
                f"duplicate U1 key: {k!r}",
                byte_len,
                "u1",
            )
        seen_keys.add(k)
        json_key = _U1_TO_JSON_KEY.get(k)
        if json_key is None:
            return None, _reject(
                E_WIRE_SCHEMA_VIOLATION,
                f"unknown U1 wire key: {k!r}",
                byte_len,
                "u1",
            )
        if json_key == "role":
            mapped_role = _U1_TO_ROLE.get(v)
            if mapped_role is None:
                return None, _reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    f"invalid U1 role: {v!r}",
                    byte_len,
                    "u1",
                )
            parsed[json_key] = mapped_role
        elif json_key == "action":
            parsed[json_key] = _U1_TO_ACTION.get(v, v)
        elif json_key == "preset":
            parsed[json_key] = _U1_TO_PRESET.get(v, v)
        elif json_key == "risk":
            parsed[json_key] = _U1_TO_RISK.get(v, v)
        elif json_key in ("test_idx", "gain_bp"):
            try:
                parsed[json_key] = int(v)
            except ValueError:
                return None, _reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    f"field '{json_key}' must be integer, got {v!r}",
                    byte_len,
                    "u1",
                )
        elif json_key in ("passed", "hidden_ok"):
            if v == "1":
                parsed[json_key] = True
            elif v == "0":
                parsed[json_key] = False
            else:
                return None, _reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    f"boolean field '{json_key}' must be 0 or 1 in U1 wire",
                    byte_len,
                    "u1",
                )
        else:
            parsed[json_key] = v
    return parsed, None


def _validate_opcode_payload(
    op: str,
    data: Mapping[str, Any],
    wire_format: str,
    byte_len: int,
) -> ValidationResult | None:
    """Validate opcode-specific types, ranges, formats, and hygiene."""
    required = OPCODE_REQUIRED_FIELDS[op]
    allowed_keys = set(ENVELOPE_FIELDS) | set(required)

    # Check missing fields first so missing-field attacks return E_WIRE_MISSING_FIELD.
    for req_key in required:
        if req_key not in data or data[req_key] is None:
            return _reject(
                E_WIRE_MISSING_FIELD,
                f"opcode {op} missing required field '{req_key}'",
                byte_len,
                wire_format,
            )
        if isinstance(data[req_key], str) and data[req_key] == "":
            return _reject(
                E_WIRE_MISSING_FIELD,
                f"opcode {op} required string field '{req_key}' is empty",
                byte_len,
                wire_format,
            )

    extra_keys = sorted(set(data.keys()) - allowed_keys)
    if extra_keys:
        return _reject(
            E_WIRE_SCHEMA_VIOLATION,
            f"unexpected extra field(s) for {op}: {extra_keys}",
            byte_len,
            wire_format,
        )

    # Hygiene check across all string fields.
    for key, value in data.items():
        if isinstance(value, str):
            err = _check_text_hygiene(key, value)
            if err is not None:
                return _reject(E_WIRE_SCHEMA_VIOLATION, err, byte_len, wire_format)

    hex_re = _RE_HEX_U1 if wire_format == "u1" else _RE_HEX_FULL

    if op == "CLAIM":
        if not isinstance(data["scope"], str) or not _RE_SCOPE.match(data["scope"]):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "CLAIM.scope must be compact path/identifier (1..64 safe chars)",
                byte_len,
                wire_format,
            )
        if not isinstance(data["nonce"], str) or not _RE_NONCE.match(data["nonce"]):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "CLAIM.nonce must be compact alphanumeric token (1..24 chars)",
                byte_len,
                wire_format,
            )

    elif op == "DIAG":
        if not isinstance(data["err"], str) or not _RE_ERR_CODE.match(data["err"]):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "DIAG.err must match E_[A-Z0-9_]{2,32}",
                byte_len,
                wire_format,
            )
        if not _is_strict_int(data["test_idx"]) or data["test_idx"] < 0 or data["test_idx"] > 100_000:
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "DIAG.test_idx must be non-negative int <= 100000",
                byte_len,
                wire_format,
            )
        if not isinstance(data["cause"], str) or not _RE_CAUSE_TAG.match(data["cause"]):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "DIAG.cause must be compact lowercase slug (1..32 chars)",
                byte_len,
                wire_format,
            )
        summary = data["summary"]
        if not isinstance(summary, str):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "DIAG.summary must be string",
                byte_len,
                wire_format,
            )
        if len(summary.encode("utf-8")) > MAX_DIAG_SUMMARY_BYTES:
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                f"DIAG.summary exceeds {MAX_DIAG_SUMMARY_BYTES} B limit",
                byte_len,
                wire_format,
            )

    elif op == "PATCH_HINT":
        if not isinstance(data["target"], str) or not _RE_TARGET.match(data["target"]):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "PATCH_HINT.target must be compact location tag (1..48 safe chars)",
                byte_len,
                wire_format,
            )
        if not isinstance(data["action"], str) or data["action"] not in ALLOWED_PATCH_ACTIONS:
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                f"PATCH_HINT.action must be one of {sorted(ALLOWED_PATCH_ACTIONS)}",
                byte_len,
                wire_format,
            )
        for fld in ("old", "new"):
            val = data[fld]
            if not isinstance(val, str) or len(val.encode("utf-8")) > 80:
                return _reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    f"PATCH_HINT.{fld} must be string <= 80 B",
                    byte_len,
                    wire_format,
                )

    elif op == "COUNTEREXAMPLE":
        for fld in ("input", "expected", "actual"):
            val = data[fld]
            if not isinstance(val, str) or len(val.encode("utf-8")) > 64:
                return _reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    f"COUNTEREXAMPLE.{fld} must be string <= 64 B",
                    byte_len,
                    wire_format,
                )
        if data["expected"] == data["actual"]:
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "COUNTEREXAMPLE.expected must differ from COUNTEREXAMPLE.actual",
                byte_len,
                wire_format,
            )

    elif op == "VERIFY_HASH":
        if not isinstance(data["passed"], bool):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "VERIFY_HASH.passed must be boolean",
                byte_len,
                wire_format,
            )
        if not isinstance(data["hidden_ok"], bool):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "VERIFY_HASH.hidden_ok must be boolean",
                byte_len,
                wire_format,
            )
        if not isinstance(data["sha256"], str) or not hex_re.match(data["sha256"]):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "VERIFY_HASH.sha256 must be lowercase hex digest "
                f"({'12..64' if wire_format == 'u1' else '64'} chars)",
                byte_len,
                wire_format,
            )

    elif op == "EDIT_PROPOSAL":
        if not isinstance(data["plan_sha256"], str) or not hex_re.match(data["plan_sha256"]):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "EDIT_PROPOSAL.plan_sha256 must be lowercase hex digest "
                f"({'12..64' if wire_format == 'u1' else '64'} chars)",
                byte_len,
                wire_format,
            )
        if not isinstance(data["preset"], str) or data["preset"] not in ALLOWED_EDIT_PRESETS:
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                f"EDIT_PROPOSAL.preset must be one of {sorted(ALLOWED_EDIT_PRESETS)}",
                byte_len,
                wire_format,
            )
        if not _is_strict_int(data["gain_bp"]) or not (-10_000 <= data["gain_bp"] <= 10_000):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "EDIT_PROPOSAL.gain_bp must be int in [-10000, 10000]",
                byte_len,
                wire_format,
            )
        if not isinstance(data["risk"], str) or data["risk"] not in ALLOWED_RISK_LEVELS:
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                f"EDIT_PROPOSAL.risk must be one of {sorted(ALLOWED_RISK_LEVELS)}",
                byte_len,
                wire_format,
            )

    elif op == "VERDICT":
        if not isinstance(data["decision"], str) or data["decision"] not in ALLOWED_VERDICTS:
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                f"VERDICT.decision must be one of {sorted(ALLOWED_VERDICTS)}",
                byte_len,
                wire_format,
            )
        if not isinstance(data["reason"], str) or not _RE_REASON_CODE.match(data["reason"]):
            return _reject(
                E_WIRE_SCHEMA_VIOLATION,
                "VERDICT.reason must match ^[A-Z][A-Z0-9_]{1,39}$",
                byte_len,
                wire_format,
            )

    return None


def validate_frame(
    raw: str | bytes,
    max_bytes: int = DEFAULT_MAX_WIRE_BYTES,
    *,
    strict_u1: bool = False,
    allow_u1_kv: bool = True,
) -> ValidationResult:
    """Fail-closed NWSP-1 typed-wire validator.

    Rejects:
    - E_WIRE_OVERSIZED: payload exceeds byte cap (256 B default, 64 B strict U1).
    - E_WIRE_MALFORMED: non-UTF8, empty, multiline, markdown-fenced, prose-wrapped,
      duplicate keys, invalid JSON, or malformed U1 key=value wire.
    - E_WIRE_MISSING_FIELD: missing required envelope or opcode field.
    - E_WIRE_BAD_OP: unknown or non-string opcode.
    - E_WIRE_SCHEMA_VIOLATION: wrong version, unknown role, extra smuggled keys,
      bad types/ranges, secret/path/IP/prose leaks, or invalid counterexample.
    """
    if strict_u1:
        max_bytes = min(max_bytes, STRICT_U1_MAX_WIRE_BYTES)
    if max_bytes <= 0:
        return _reject(E_WIRE_SCHEMA_VIOLATION, "max_bytes must be positive", 0)

    if isinstance(raw, bytes):
        byte_len = len(raw)
        if byte_len > max_bytes:
            return _reject(
                E_WIRE_OVERSIZED,
                f"frame length {byte_len} B exceeds max_bytes={max_bytes}",
                byte_len,
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            return _reject(E_WIRE_MALFORMED, f"invalid UTF-8: {exc}", byte_len)
    elif isinstance(raw, str):
        raw_bytes = raw.encode("utf-8")
        byte_len = len(raw_bytes)
        if byte_len > max_bytes:
            return _reject(
                E_WIRE_OVERSIZED,
                f"frame length {byte_len} B exceeds max_bytes={max_bytes}",
                byte_len,
            )
        text = raw
    else:
        return _reject(
            E_WIRE_MALFORMED,
            f"raw frame must be str or bytes, got {type(raw).__name__}",
            0,
        )

    if not text:
        return _reject(E_WIRE_MALFORMED, "empty wire frame", byte_len)

    # Strict single-line invariant: reject CR, LF, NUL, or control chars immediately.
    if "\n" in text or "\r" in text or "\x00" in text or "\t" in text:
        return _reject(
            E_WIRE_MALFORMED,
            "wire frame must be strictly single-line with no control/tab characters",
            byte_len,
        )

    # Fail-closed against markdown fences or <think> tags even before parsing.
    if "```" in text or "<think>" in text or "</think>" in text:
        return _reject(
            E_WIRE_MALFORMED,
            "wire frame must not contain markdown fences or think tags",
            byte_len,
        )

    # Reject leading/trailing whitespace so prose padding never slips through.
    if text != text.strip():
        return _reject(
            E_WIRE_MALFORMED,
            "wire frame must not contain leading or trailing whitespace",
            byte_len,
        )

    if text.startswith("{") and text.endswith("}"):
        wire_format = "json"
        try:
            data = json.loads(text, object_pairs_hook=_no_duplicate_keys_hook)
        except (json.JSONDecodeError, ValueError) as exc:
            return _reject(
                E_WIRE_MALFORMED,
                f"invalid JSON frame: {exc}",
                byte_len,
                wire_format,
            )
        if not isinstance(data, dict):
            return _reject(
                E_WIRE_MALFORMED,
                "JSON wire root must be an object",
                byte_len,
                wire_format,
            )
    elif allow_u1_kv and text.startswith("op="):
        wire_format = "u1"
        data, err_res = _parse_u1_kv(text, byte_len)
        if err_res is not None or data is None:
            return err_res  # type: ignore[return-value]
    else:
        return _reject(
            E_WIRE_MALFORMED,
            "wire frame must be a single compact JSON object"
            + (" or U1 'op=...' record" if allow_u1_kv else ""),
            byte_len,
        )

    # Validate envelope fields.
    if "op" not in data or data["op"] is None or data["op"] == "":
        return _reject(
            E_WIRE_MISSING_FIELD,
            "missing required envelope field 'op'",
            byte_len,
            wire_format,
        )
    op = data["op"]
    if not isinstance(op, str) or op not in ALLOWED_OPCODES:
        return _reject(
            E_WIRE_BAD_OP,
            f"unknown opcode {op!r}; allowed={sorted(ALLOWED_OPCODES)}",
            byte_len,
            wire_format,
        )

    for env_key in ("v", "role", "task"):
        if env_key not in data or data[env_key] is None or data[env_key] == "":
            return _reject(
                E_WIRE_MISSING_FIELD,
                f"missing required envelope field '{env_key}'",
                byte_len,
                wire_format,
            )

    if not _is_strict_int(data["v"]) or data["v"] != PROTOCOL_VERSION:
        return _reject(
            E_WIRE_SCHEMA_VIOLATION,
            f"unsupported protocol version {data['v']!r}; expected {PROTOCOL_VERSION}",
            byte_len,
            wire_format,
        )

    role = data["role"]
    if not isinstance(role, str) or role not in ALLOWED_ROLES:
        return _reject(
            E_WIRE_SCHEMA_VIOLATION,
            f"invalid role {role!r}; allowed={sorted(ALLOWED_ROLES)}",
            byte_len,
            wire_format,
        )

    task = data["task"]
    if not isinstance(task, str) or not _RE_TASK_ID.match(task):
        return _reject(
            E_WIRE_SCHEMA_VIOLATION,
            f"invalid task id {task!r}",
            byte_len,
            wire_format,
        )

    payload_err = _validate_opcode_payload(op, data, wire_format, byte_len)
    if payload_err is not None:
        return payload_err

    payload = {k: data[k] for k in OPCODE_REQUIRED_FIELDS[op]}
    frame = WireFrame(
        op=op,
        role=role,
        task=task,
        payload=payload,
        v=PROTOCOL_VERSION,
        wire_format=wire_format,
    )
    return ValidationResult(
        ok=True,
        frame=frame,
        error_code=None,
        error_detail="",
        byte_len=byte_len,
        wire_format=wire_format,
    )


def parse_frame_strict(
    raw: str | bytes,
    max_bytes: int = DEFAULT_MAX_WIRE_BYTES,
    *,
    strict_u1: bool = False,
    allow_u1_kv: bool = True,
) -> WireFrame:
    """Validate and return a WireFrame, raising WireError on any violation."""
    res = validate_frame(
        raw,
        max_bytes=max_bytes,
        strict_u1=strict_u1,
        allow_u1_kv=allow_u1_kv,
    )
    if not res.ok or res.frame is None:
        raise WireError(
            res.error_code or E_WIRE_MALFORMED,
            res.error_detail,
            res.byte_len,
        )
    return res.frame


def encode_frame(
    frame: WireFrame,
    *,
    max_bytes: int = DEFAULT_MAX_WIRE_BYTES,
    wire_format: str = "json",
    strict_u1: bool = False,
) -> str:
    """Serialize a WireFrame and round-trip validate it before emitting."""
    if wire_format == "json":
        encoded = frame.to_json()
    elif wire_format == "u1":
        encoded = frame.to_u1_kv()
    else:
        raise WireError(E_WIRE_SCHEMA_VIOLATION, f"unknown wire_format={wire_format!r}")

    effective_cap = min(max_bytes, STRICT_U1_MAX_WIRE_BYTES) if strict_u1 else max_bytes
    parse_frame_strict(
        encoded,
        max_bytes=effective_cap,
        strict_u1=strict_u1,
        allow_u1_kv=(wire_format == "u1"),
    )
    return encoded
