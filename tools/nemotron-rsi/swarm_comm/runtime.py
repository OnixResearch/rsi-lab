"""Multi-Agent Nemotron-3.5-Lightning Typed-Wire Swarm Orchestrator (NWSP-1).

Provides:
- OpenAICompatBackend: zero-dependency stdlib HTTP client for vLLM
  `/v1/chat/completions` endpoints (sync + async).
- DeterministicMockBackend: 0-GPU deterministic offline backend for unit tests,
  adversarial firewall fault injection, and dry-run pipeline verification.
- NemotronSwarmOrchestrator: 3-role typed-wire repair loop
  (Scout -> Verifier/Critic -> Patcher) plus Weight-Editor -> Coordinator
  handoff, enforcing fail-closed NWSP-1 wire validation on EVERY hop.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
import difflib
import hashlib
import json
import re
import time
from typing import Any, Callable, Protocol
import urllib.error
import urllib.request

from .protocol import (
    DEFAULT_MAX_WIRE_BYTES,
    E_WIRE_BAD_OP,
    E_WIRE_MALFORMED,
    E_WIRE_MISSING_FIELD,
    E_WIRE_OVERSIZED,
    E_WIRE_SCHEMA_VIOLATION,
    NWSP1_SYSTEM_PROMPT,
    STRICT_U1_MAX_WIRE_BYTES,
    ValidationResult,
    WireFrame,
    encode_frame,
    validate_frame,
)


@dataclass(frozen=True)
class CompletionResponse:
    """Single model completion result."""

    content: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class ModelBackend(Protocol):
    """Minimal sync + async completion interface for swarm agents."""

    def complete(
        self,
        role: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> CompletionResponse:
        ...

    async def acomplete(
        self,
        role: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> CompletionResponse:
        ...


class OpenAICompatBackend:
    """Zero-dependency OpenAI-compatible vLLM chat/completions client."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        timeout_s: float = 60.0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint = (
            self.base_url
            if self.base_url.endswith("/v1/chat/completions")
            else f"{self.base_url}/v1/chat/completions"
        )
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.extra_body = dict(extra_body or {})

    def complete(
        self,
        role: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> CompletionResponse:
        del role  # Endpoint routing is handled by backend binding per role.
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if seed is not None:
            body["seed"] = seed
        body.update(self.extra_body)

        raw_body = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.endpoint,
            data=raw_body,
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                resp_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:256]
            raise RuntimeError(
                f"vLLM HTTP {exc.code} at {self.endpoint}: {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"vLLM connection failed at {self.endpoint}: {exc.reason}"
            ) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0

        parsed = json.loads(resp_bytes.decode("utf-8"))
        choices = parsed.get("choices") or []
        if not choices:
            raise RuntimeError("vLLM response contained no choices")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if not isinstance(content, str):
            content = ""
        usage = parsed.get("usage") or {}
        return CompletionResponse(
            content=content,
            latency_ms=latency_ms,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            model=str(parsed.get("model", self.model)),
        )

    async def acomplete(
        self,
        role: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> CompletionResponse:
        return await asyncio.to_thread(
            self.complete,
            role,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )


@dataclass(frozen=True)
class SwarmTask:
    """Coding/verification task routed through the typed-wire swarm."""

    task_id: str
    spec: str
    scope: str
    initial_code: str
    public_checks: tuple[dict[str, Any], ...] = ()
    hidden_checks: tuple[dict[str, Any], ...] = ()
    edit_plan_sha256: str | None = None
    edit_preset: str = "attn_o_proj"
    expected_gain_bp: int = 250
    expected_risk: str = "low"
    # Optional hint used ONLY by DeterministicMockBackend in offline CPU tests.
    mock_fix_old: str = ""
    mock_fix_new: str = ""
    mock_target: str = "fn:L1"


@dataclass(frozen=True)
class VerifyOutcome:
    """Result of executing a local verifier on a candidate artifact."""

    public_passed: bool
    hidden_passed: bool
    failing_test_idx: int = 0
    err_code: str = "E_ASSERT_FAIL"
    cause: str = "logic_mismatch"
    summary: str = "public test mismatch"
    counterexample_input: str = "0"
    expected: str = "1"
    actual: str = "0"
    artifact_sha256: str = ""

    def resolved_sha256(self, candidate_code: str) -> str:
        if self.artifact_sha256:
            return self.artifact_sha256
        return hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()


VerifierFn = Callable[[SwarmTask, str], VerifyOutcome]


def apply_patch_hint(code: str, frame: WireFrame) -> str:
    """Deterministically apply a validated PATCH_HINT frame to candidate code."""
    if frame.op != "PATCH_HINT":
        return code
    action = frame.payload["action"]
    old_s = frame.payload["old"]
    new_s = frame.payload["new"]

    if action in ("replace", "refactor"):
        if old_s in code:
            return code.replace(old_s, new_s, 1)
        if old_s.strip():
            old_lines = [ln.strip() for ln in old_s.splitlines() if ln.strip()]
            code_lines = code.splitlines(keepends=True)
            k = len(old_lines)
            if k >= 1:
                matches: list[int] = []
                for idx in range(len(code_lines) - k + 1):
                    if all(
                        code_lines[idx + j].strip() == old_lines[j] for j in range(k)
                    ):
                        matches.append(idx)
                if len(matches) == 1:
                    idx = matches[0]
                    first_ln = code_lines[idx]
                    indent = first_ln[: len(first_ln) - len(first_ln.lstrip(" \t"))]
                    nl = "\n" if code_lines[idx + k - 1].endswith("\n") else ""
                    new_lines = [ln.strip() for ln in new_s.splitlines() if ln.strip()]
                    replacement = "\n".join(f"{indent}{ln}" for ln in new_lines) + nl
                    return "".join(code_lines[:idx]) + replacement + "".join(code_lines[idx + k :])
        return code
    if action == "delete":
        if old_s in code:
            return code.replace(old_s, "", 1)
        return code
    if action in ("insert", "guard"):
        if old_s in code:
            return code.replace(old_s, f"{new_s}\n{old_s}", 1)
        return f"{new_s}\n{code}"
    return code


def default_substring_verifier(task: SwarmTask, candidate_code: str) -> VerifyOutcome:
    """Safe, pure-Python deterministic verifier for offline tests (no exec/eval).

    Each check dict in `public_checks` / `hidden_checks` specifies:
    - `must_contain`: substring required in `candidate_code`
    - `must_not_contain`: optional forbidden substring
    - `input`, `expected`, `actual_on_fail`, `err_code`, `cause`, `summary`
    """
    digest = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
    for idx, chk in enumerate(task.public_checks):
        req = str(chk.get("must_contain", ""))
        forb = str(chk.get("must_not_contain", ""))
        ok = (not req or req in candidate_code) and (
            not forb or forb not in candidate_code
        )
        if not ok:
            return VerifyOutcome(
                public_passed=False,
                hidden_passed=False,
                failing_test_idx=idx,
                err_code=str(chk.get("err_code", "E_ASSERT_FAIL")),
                cause=str(chk.get("cause", "bug_condition")),
                summary=str(chk.get("summary", "public check failed")),
                counterexample_input=str(chk.get("input", f"case_{idx}")),
                expected=str(chk.get("expected", "ok")),
                actual=str(chk.get("actual_on_fail", "err")),
                artifact_sha256=digest,
            )

    hidden_ok = True
    for chk in task.hidden_checks:
        req = str(chk.get("must_contain", ""))
        forb = str(chk.get("must_not_contain", ""))
        ok = (not req or req in candidate_code) and (
            not forb or forb not in candidate_code
        )
        if not ok:
            hidden_ok = False
            break

    return VerifyOutcome(
        public_passed=True,
        hidden_passed=hidden_ok,
        failing_test_idx=0,
        err_code="E_NONE",
        cause="none",
        summary="all checks passed" if hidden_ok else "hidden check failed",
        counterexample_input="",
        expected="",
        actual="",
        artifact_sha256=digest,
    )


class DeterministicMockBackend:
    """0-GPU deterministic mock backend for offline swarm testing.

    Supports:
    - Built-in deterministic NWSP-1 role behavior for all 5 roles
      (scout, verifier, patcher, weight_editor, coordinator).
    - Strict <=64 B U1-Typed wire mode or default <=256 B JSON wire mode.
    - Scripted raw responses per role for exact unit-test scenarios.
    - Controlled adversarial fault injection (oversized, malformed, bad_op,
      missing_field, secret_leak, prose) for testing the hop firewall.
    """

    def __init__(
        self,
        *,
        wire_format: str = "json",
        strict_u1: bool = False,
        scripted_responses: dict[str, list[str]] | None = None,
        fault_once: dict[str, str] | None = None,
        always_fault: dict[str, str] | None = None,
        single_agent_fail: bool = False,
    ) -> None:
        self.wire_format = "u1" if strict_u1 else wire_format
        self.strict_u1 = strict_u1
        self._scripted: dict[str, list[str]] = {
            k: list(v) for k, v in (scripted_responses or {}).items()
        }
        self._fault_once = dict(fault_once or {})
        self._always_fault = dict(always_fault or {})
        self.single_agent_fail = single_agent_fail
        self.call_count = 0

    def _make_fault(self, fault_kind: str, task_id: str) -> str:
        if fault_kind == "oversized":
            return (
                '{"v":1,"op":"DIAG","role":"scout","task":"'
                + task_id
                + '","err":"E_BOUNDS","test_idx":0,"cause":"oob","summary":"'
                + ("x" * 260)
                + '"}'
            )
        if fault_kind == "malformed":
            return "Sure! Here is the fix:\n```json\n{\"op\":\"CLAIM\"}\n```"
        if fault_kind == "bad_op":
            return (
                f'{{"v":1,"op":"EXEC_SHELL","role":"scout","task":"{task_id}",'
                f'"scope":"a.rs","nonce":"n1"}}'
            )
        if fault_kind == "missing_field":
            return f'{{"v":1,"op":"CLAIM","role":"scout","task":"{task_id}"}}'
        if fault_kind == "secret_leak":
            return (
                f'{{"v":1,"op":"DIAG","role":"scout","task":"{task_id}",'
                f'"err":"E_AUTH","test_idx":0,"cause":"leak",'
                f'"summary":"token sk-live1234567890"}}'
            )
        if fault_kind == "prose":
            return (
                f'{{"v":1,"op":"DIAG","role":"scout","task":"{task_id}",'
                f'"err":"E_LOGIC","test_idx":0,"cause":"bug",'
                f'"summary":"I think here is the answer"}}'
            )
        return "INVALID_RAW_FRAME"

    def _encode(self, frame: WireFrame) -> str:
        cap = STRICT_U1_MAX_WIRE_BYTES if self.strict_u1 else DEFAULT_MAX_WIRE_BYTES
        return encode_frame(
            frame,
            max_bytes=cap,
            wire_format=self.wire_format,
            strict_u1=self.strict_u1,
        )

    def complete(
        self,
        role: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> CompletionResponse:
        del max_tokens, temperature, seed
        t0 = time.perf_counter()
        self.call_count += 1

        # Parse structured context envelope from user prompt.
        user_msg = messages[-1]["content"] if messages else "{}"
        ctx: dict[str, Any] = {}
        try:
            ctx = json.loads(user_msg)
        except json.JSONDecodeError:
            ctx = {}
        expected_op = str(ctx.get("expected_op", ""))
        task_id = str(ctx.get("task_id", "t0"))
        fault_key = f"{role}:{expected_op}"

        if role in self._scripted and self._scripted[role]:
            raw = self._scripted[role].pop(0)
        elif fault_key in self._always_fault:
            raw = self._make_fault(self._always_fault[fault_key], task_id)
        elif role in self._always_fault:
            raw = self._make_fault(self._always_fault[role], task_id)
        elif fault_key in self._fault_once:
            raw = self._make_fault(self._fault_once.pop(fault_key), task_id)
        elif role in self._fault_once:
            raw = self._make_fault(self._fault_once.pop(role), task_id)
        else:
            raw = self._synthesize_valid_frame(role, expected_op, ctx)

        latency_ms = max((time.perf_counter() - t0) * 1000.0, 0.05)
        return CompletionResponse(
            content=raw,
            latency_ms=latency_ms,
            prompt_tokens=len(user_msg) // 4,
            completion_tokens=max(1, len(raw) // 4),
            model="deterministic-mock-nemotron-3.5",
        )

    def _synthesize_valid_frame(
        self,
        role: str,
        expected_op: str,
        ctx: dict[str, Any],
    ) -> str:
        task_id = str(ctx.get("task_id", "t0"))
        if expected_op == "CLAIM":
            scope = str(ctx.get("scope", "lib.rs"))
            if self.strict_u1 and len(scope) > 10:
                scope = scope.split("/")[-1][:10]
            frame = WireFrame(
                op="CLAIM",
                role=role,
                task=task_id,
                payload={"scope": scope, "nonce": f"n{self.call_count}"},
            )
            return self._encode(frame)

        if expected_op == "DIAG":
            summary = str(ctx.get("summary", "mismatch"))
            cause = str(ctx.get("cause", "bug"))
            if self.strict_u1:
                summary = summary.split(" ")[0][:8] or "bug"
                cause = cause[:6]
            frame = WireFrame(
                op="DIAG",
                role=role,
                task=task_id,
                payload={
                    "err": str(ctx.get("err_code", "E_ASSERT_FAIL")),
                    "test_idx": int(ctx.get("test_idx", 0)),
                    "cause": cause,
                    "summary": summary,
                },
            )
            return self._encode(frame)

        if expected_op == "COUNTEREXAMPLE":
            inp = str(ctx.get("input", "0"))
            exp = str(ctx.get("expected", "1"))
            act = str(ctx.get("actual", "0"))
            if self.strict_u1:
                inp, exp, act = inp[:6], exp[:6], act[:6]
            if exp == act:
                act = f"{act}_bad"
            frame = WireFrame(
                op="COUNTEREXAMPLE",
                role=role,
                task=task_id,
                payload={"input": inp, "expected": exp, "actual": act},
            )
            return self._encode(frame)

        if expected_op == "PATCH_HINT":
            if self.single_agent_fail and ctx.get("mode") == "single_agent":
                old_s = "__no_match__"
                new_s = "__noop__"
            else:
                old_s = str(ctx.get("mock_fix_old", "i<=n")) or "old"
                new_s = str(ctx.get("mock_fix_new", "i<n")) or "new"
            target = str(ctx.get("mock_target", "fn:L1"))
            if self.strict_u1:
                target = target[:6]
                old_s = old_s[:10]
                new_s = new_s[:10]
            frame = WireFrame(
                op="PATCH_HINT",
                role=role,
                task=task_id,
                payload={
                    "target": target,
                    "action": "replace",
                    "old": old_s,
                    "new": new_s,
                },
            )
            return self._encode(frame)

        if expected_op == "VERIFY_HASH":
            sha = str(ctx.get("artifact_sha256", "0" * 64))
            if self.strict_u1:
                sha = sha[:12]
            frame = WireFrame(
                op="VERIFY_HASH",
                role=role,
                task=task_id,
                payload={
                    "passed": bool(ctx.get("public_passed", False)),
                    "sha256": sha,
                    "hidden_ok": bool(ctx.get("hidden_passed", False)),
                },
            )
            return self._encode(frame)

        if expected_op == "EDIT_PROPOSAL":
            plan_sha = str(ctx.get("edit_plan_sha256") or ("a" * 64))
            if self.strict_u1:
                plan_sha = plan_sha[:12]
            preset = str(ctx.get("edit_preset", "attn_o_proj"))
            gain_bp = int(ctx.get("expected_gain_bp", 250))
            risk = str(ctx.get("expected_risk", "low"))
            frame = WireFrame(
                op="EDIT_PROPOSAL",
                role=role,
                task=task_id,
                payload={
                    "plan_sha256": plan_sha,
                    "preset": preset,
                    "gain_bp": gain_bp,
                    "risk": risk,
                },
            )
            return self._encode(frame)

        # VERDICT (coordinator)
        verified_ok = bool(ctx.get("verified_ok", False))
        hidden_ok = bool(ctx.get("hidden_ok", False))
        gain_bp = int(ctx.get("gain_bp", 0))
        risk = str(ctx.get("risk", "high"))
        if not verified_ok:
            decision, reason = "REJECT", "VERIFY_FAILED"
        elif not hidden_ok:
            decision, reason = "REJECT", "HIDDEN_TEST_FAIL"
        elif gain_bp <= 0:
            decision, reason = "REJECT", "NON_POSITIVE_GAIN"
        elif risk == "high":
            decision, reason = "ESCALATE", "HIGH_RISK_EDIT"
        else:
            decision, reason = "PROMOTE", "VERIFIED_GAIN"
        if self.strict_u1:
            reason = reason[:10]
        frame = WireFrame(
            op="VERDICT",
            role=role,
            task=task_id,
            payload={"decision": decision, "reason": reason},
        )
        return self._encode(frame)

    async def acomplete(
        self,
        role: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> CompletionResponse:
        return self.complete(
            role,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )


@dataclass(frozen=True)
class SwarmConfig:
    """Configuration for the NWSP-1 multi-agent swarm orchestrator."""

    max_wire_bytes: int = DEFAULT_MAX_WIRE_BYTES
    strict_u1: bool = False
    allow_u1_kv: bool = True
    max_repair_rounds: int = 3
    max_wire_retries: int = 2
    enable_weight_handoff: bool = True
    max_tokens_per_hop: int = 256
    temperature: float = 0.0
    round_temperatures: tuple[float, ...] = ()
    enable_patcher_synthesis: bool = False
    patcher_synthesis_max_tokens: int = 384
    revert_on_syntax_error: bool = False
    audit_initial_on_public_pass: bool = False
    seed: int = 20261202


PATCHER_SYNTH_SYSTEM_PROMPT = (
    "You are a `noble-ssa/0` BitVec-64 compiler engineer. "
    "Return ONLY the repaired `noble-ssa/0` function (`fn <name>(...) -> i64 { ... ret %out }`). "
    "Valid opcodes: i64.add, i64.sub, i64.mul, i64.and, i64.or, i64.xor, i64.shl, "
    "i64.shr, i64.lshr, i64.ashr, i64.eq, i64.lt, i64.gt, i64.ult, i64.neg, i64.not, "
    "i64.select. Strict single-assignment SSA: define every %reg once before use. "
    "NO prose, NO <think> tags, NO extra explanation."
)

_SYNTAX_ERROR_CODES = frozenset(
    {
        "E_PARSE",
        "E_SSA",
        "E_SYNTAX",
        "E_EMPTY",
        "E_ARITY",
        "E_SSA_PARSE",
        "E_SSA_REDEF",
        "E_SSA_UNDEF_VAR",
        "E_SSA_BAD_OP",
        "E_SSA_MISSING_RET",
    }
)


def _extract_ssa_fn_block(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    m = re.search(
        r"(fn\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*->\s*i64\s*\{.*?\})",
        cleaned,
        flags=re.DOTALL,
    )
    if m:
        return m.group(1).strip() + "\n"
    return cleaned


def _compute_compact_patch_proposal(
    current_code: str,
    target_code: str,
    *,
    task_id: str = "t0",
    max_wire_bytes: int = DEFAULT_MAX_WIRE_BYTES,
) -> dict[str, Any] | None:
    """Compute a single-line NWSP-1 PATCH_HINT summary frame fitting strictly within `max_wire_bytes`.

    Dynamically budgets `old` and `new` against the exact serialized envelope size so valid
    synthesized workspace fixes are never silently dropped for exceeding the wire cap.
    """
    cur_lines = [ln.strip() for ln in current_code.splitlines() if ln.strip()]
    tgt_lines = [ln.strip() for ln in target_code.splitlines() if ln.strip()]
    if not cur_lines or not tgt_lines or cur_lines == tgt_lines:
        return None

    def _make_frame(action: str, target: str, old_s: str, new_s: str) -> dict[str, Any] | None:
        base_frame = {
            "v": 1,
            "op": "PATCH_HINT",
            "role": "patcher",
            "task": task_id,
            "target": target,
            "action": action,
            "old": "",
            "new": "",
        }
        base_len = len(json.dumps(base_frame, separators=(",", ":")).encode("utf-8"))
        avail = max_wire_bytes - base_len
        if avail < 4:
            return None
        old_raw = old_s.replace("\n", " ").strip()
        new_raw = new_s.replace("\n", " ").strip()
        half = max(1, avail // 2)
        old_lim = min(len(old_raw), half)
        new_lim = min(len(new_raw), max(1, avail - old_lim))
        # Shrink cleanly if JSON escaping (quotes/backslashes) expands byte length.
        while True:
            frame = dict(base_frame)
            frame["old"] = old_raw[:old_lim]
            frame["new"] = new_raw[:new_lim]
            encoded = json.dumps(frame, separators=(",", ":")).encode("utf-8")
            if len(encoded) <= max_wire_bytes:
                return frame
            if old_lim <= 1 and new_lim <= 1:
                return None
            if old_lim >= new_lim and old_lim > 1:
                old_lim -= 2
            elif new_lim > 1:
                new_lim -= 2
            else:
                old_lim = max(1, old_lim - 2)

    matcher = difflib.SequenceMatcher(None, cur_lines, tgt_lines)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":
            frame = _make_frame("replace", f"fn:L{i1 + 1}", cur_lines[i1], tgt_lines[j1])
            if frame is not None:
                return frame
        elif tag == "insert":
            anchor = cur_lines[i1] if i1 < len(cur_lines) else cur_lines[-1]
            frame = _make_frame("insert", f"fn:L{i1 + 1}", anchor, tgt_lines[j1])
            if frame is not None:
                return frame
        elif tag == "delete":
            frame = _make_frame("delete", f"fn:L{i1 + 1}", cur_lines[i1], "")
            if frame is not None:
                return frame
    return _make_frame("refactor", "fn:L1", cur_lines[0], tgt_lines[0])


@dataclass(frozen=True)
class HopRecord:
    """Per-hop audited wire telemetry entry."""

    hop_index: int
    round_index: int
    sender_role: str
    receiver_role: str
    expected_op: str
    raw_bytes: int
    accepted: bool
    error_code: str | None
    op: str | None
    wire_format: str
    latency_ms: float
    frame_sha256: str | None


@dataclass(frozen=True)
class SwarmMetrics:
    """Aggregate wire, rejection, hop, and latency metrics."""

    total_hops: int
    accepted_frames: int
    rejected_frames: int
    rejection_rate: float
    rejection_by_code: dict[str, int]
    total_wire_bytes: int
    max_accepted_wire_bytes: int
    mean_accepted_wire_bytes: float
    total_wall_ms: float
    per_role_wall_ms: dict[str, float]


@dataclass(frozen=True)
class SwarmRunReceipt:
    """Tamper-evident episode receipt returned by NemotronSwarmOrchestrator."""

    task_id: str
    mode: str
    public_passed: bool
    hidden_passed: bool
    final_decision: str
    final_reason: str
    final_code_sha256: str
    repair_rounds_used: int
    hops: tuple[HopRecord, ...]
    metrics: SwarmMetrics
    accepted_frames: tuple[dict[str, Any], ...]
    receipt_sha256: str
    final_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_metrics(hops: list[HopRecord], total_wall_ms: float) -> SwarmMetrics:
    total = len(hops)
    accepted = [h for h in hops if h.accepted]
    rejected = [h for h in hops if not h.accepted]
    rej_by_code: dict[str, int] = {}
    for h in rejected:
        code = h.error_code or E_WIRE_MALFORMED
        rej_by_code[code] = rej_by_code.get(code, 0) + 1

    per_role_ms: dict[str, float] = {}
    for h in hops:
        per_role_ms[h.sender_role] = round(
            per_role_ms.get(h.sender_role, 0.0) + h.latency_ms, 4
        )

    acc_bytes = [h.raw_bytes for h in accepted]
    total_bytes = sum(h.raw_bytes for h in hops)
    max_acc = max(acc_bytes) if acc_bytes else 0
    mean_acc = round(sum(acc_bytes) / len(acc_bytes), 3) if acc_bytes else 0.0
    rej_rate = round(len(rejected) / total, 6) if total else 0.0

    return SwarmMetrics(
        total_hops=total,
        accepted_frames=len(accepted),
        rejected_frames=len(rejected),
        rejection_rate=rej_rate,
        rejection_by_code=rej_by_code,
        total_wire_bytes=total_bytes,
        max_accepted_wire_bytes=max_acc,
        mean_accepted_wire_bytes=mean_acc,
        total_wall_ms=round(total_wall_ms, 4),
        per_role_wall_ms=per_role_ms,
    )


def _finalize_receipt(
    *,
    task_id: str,
    mode: str,
    public_passed: bool,
    hidden_passed: bool,
    final_decision: str,
    final_reason: str,
    final_code: str,
    repair_rounds_used: int,
    hops: list[HopRecord],
    accepted_frames: list[WireFrame],
    total_wall_ms: float,
) -> SwarmRunReceipt:
    metrics = _compute_metrics(hops, total_wall_ms)
    code_sha = hashlib.sha256(final_code.encode("utf-8")).hexdigest()
    frame_dicts = tuple(f.to_dict() for f in accepted_frames)
    core = {
        "task_id": task_id,
        "mode": mode,
        "public_passed": public_passed,
        "hidden_passed": hidden_passed,
        "final_decision": final_decision,
        "final_reason": final_reason,
        "final_code_sha256": code_sha,
        "repair_rounds_used": repair_rounds_used,
        "hops": [asdict(h) for h in hops],
        "metrics": asdict(metrics),
        "accepted_frames": list(frame_dicts),
    }
    digest = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return SwarmRunReceipt(
        task_id=task_id,
        mode=mode,
        public_passed=public_passed,
        hidden_passed=hidden_passed,
        final_decision=final_decision,
        final_reason=final_reason,
        final_code_sha256=code_sha,
        repair_rounds_used=repair_rounds_used,
        hops=tuple(hops),
        metrics=metrics,
        accepted_frames=frame_dicts,
        receipt_sha256=digest,
        final_code=final_code,
    )


class NemotronSwarmOrchestrator:
    """Runs the 3-role typed-wire repair swarm + weight-editor coordinator."""

    def __init__(
        self,
        backend: ModelBackend | dict[str, ModelBackend],
        config: SwarmConfig | None = None,
    ) -> None:
        self.config = config or SwarmConfig()
        if isinstance(backend, dict):
            self._backends = dict(backend)
            self._default_backend = next(iter(backend.values()))
        else:
            self._backends = {}
            self._default_backend = backend

    def _backend_for(self, role: str) -> ModelBackend:
        return self._backends.get(role, self._default_backend)

    def _effective_cap(self) -> int:
        if self.config.strict_u1:
            return min(self.config.max_wire_bytes, STRICT_U1_MAX_WIRE_BYTES)
        return self.config.max_wire_bytes

    def _build_messages(
        self,
        role: str,
        expected_op: str,
        context: dict[str, Any],
        retry_error: str | None = None,
    ) -> list[dict[str, str]]:
        payload = dict(context)
        payload["role"] = role
        payload["expected_op"] = expected_op
        payload["max_wire_bytes"] = self._effective_cap()
        payload["wire_format"] = "u1" if self.config.strict_u1 else "json"
        if retry_error:
            payload["prior_wire_rejected"] = retry_error
        return [
            {"role": "system", "content": NWSP1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(payload, separators=(",", ":"), sort_keys=True),
            },
        ]

    def _validate_hop(
        self,
        raw: str,
        sender_role: str,
        expected_op: str,
    ) -> ValidationResult:
        res = validate_frame(
            raw,
            max_bytes=self._effective_cap(),
            strict_u1=self.config.strict_u1,
            allow_u1_kv=self.config.allow_u1_kv,
        )
        if not res.ok or res.frame is None:
            return res
        # Enforce role authenticity and expected opcode on each hop.
        if res.frame.role != sender_role:
            return ValidationResult(
                ok=False,
                frame=None,
                error_code=E_WIRE_SCHEMA_VIOLATION,
                error_detail=(
                    f"role mismatch: expected {sender_role!r}, got {res.frame.role!r}"
                ),
                byte_len=res.byte_len,
                wire_format=res.wire_format,
            )
        if res.frame.op != expected_op:
            return ValidationResult(
                ok=False,
                frame=None,
                error_code=E_WIRE_BAD_OP,
                error_detail=(
                    f"unexpected hop opcode: expected {expected_op!r}, got {res.frame.op!r}"
                ),
                byte_len=res.byte_len,
                wire_format=res.wire_format,
            )
        return res

    def _round_temperature(self, round_index: int) -> float:
        if not self.config.round_temperatures or round_index <= 0:
            return self.config.temperature
        idx = min(round_index - 1, len(self.config.round_temperatures) - 1)
        return float(self.config.round_temperatures[idx])

    def _synthesize_patcher_proposal(
        self,
        *,
        task: SwarmTask,
        candidate_code: str,
        diag: WireFrame,
        cex: WireFrame,
        scout_hint: WireFrame,
        prior_attempts: list[dict[str, Any]],
        round_index: int,
        hop_count: int,
        is_static_audit: bool = False,
    ) -> tuple[str, dict[str, Any]] | None:
        """Private Patcher workspace synthesis using ONLY public spec + validated NWSP-1 frames.

        Returns `(repaired_workspace_code, single_line_patch_hint_summary)` so the workspace
        artifact is updated cleanly (only after the Patcher's NWSP-1 wire frame passes validation)
        while every peer-to-peer wire message remains strictly <=256 B single-line JSON.
        """
        backend = self._backend_for("patcher")
        if isinstance(backend, DeterministicMockBackend):
            return None
        temp = self._round_temperature(round_index)
        spec_line = task.spec.splitlines()[0].strip() if task.spec else ""
        ce_payload = cex.payload
        diag_payload = diag.payload
        fn_match = re.search(r"fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", task.initial_code)
        fn_name_line = f"Function name: {fn_match.group(1)}\n" if fn_match else ""
        prior_block = ""
        if prior_attempts and round_index >= 3:
            prior_block = (
                "Previous failed edits and public verifier outcomes (do NOT repeat these mistakes):\n"
                + json.dumps(prior_attempts[-3:], separators=(",", ":"))
                + "\n"
            )
        hint_block = ""
        if round_index >= 3:
            old_h = str(scout_hint.payload.get("old", "")).strip()
            new_h = str(scout_hint.payload.get("new", "")).strip()
            if old_h or new_h:
                hint_block = f"Scout hint (unverified): {old_h} -> {new_h}\n"
        # Round 1: Verifier-counterexample repair on initial code (temp=0.0).
        # Round 2: clean Solo-aligned baseline repair (temp=0.0) so Swarm never regresses vs Solo.
        # Odd rounds 3,5,...: fresh high-diversity counterexample-guided repair from initial code.
        # Even rounds 4,6,...: iterative repair from best candidate with Scout hint + public history.
        if round_index == 2 or is_static_audit:
            user_prompt = (
                f"TASK_ID={task.task_id}\n"
                f"{fn_name_line}"
                f"Target specification (64-bit wrapping two's-complement BitVec64): {spec_line}\n"
                f"Initial buggy noble-ssa/0 function:\n{task.initial_code}\n"
                "Return ONLY the repaired noble-ssa/0 function."
            )
            temp = 0.0
        elif round_index % 2 == 1:
            user_prompt = (
                f"TASK_ID={task.task_id}\n"
                f"{fn_name_line}"
                f"Target specification (64-bit wrapping two's-complement BitVec64): {spec_line}\n"
                f"Initial buggy noble-ssa/0 function:\n{task.initial_code}\n"
                f"Verifier failure ({diag_payload.get('err')}): "
                f"input={ce_payload.get('input')} expected={ce_payload.get('expected')} actual={ce_payload.get('actual')}\n"
                "Return ONLY the repaired noble-ssa/0 function."
            )
        else:
            user_prompt = (
                f"TASK_ID={task.task_id}\n"
                f"{fn_name_line}"
                f"Target specification (64-bit wrapping two's-complement BitVec64): {spec_line}\n"
                f"Initial buggy noble-ssa/0 function:\n{candidate_code}\n"
                f"Verifier failure ({diag_payload.get('err')}): "
                f"input={ce_payload.get('input')} expected={ce_payload.get('expected')} actual={ce_payload.get('actual')}\n"
                f"{hint_block}"
                f"{prior_block}"
                "Return ONLY the repaired noble-ssa/0 function."
            )
        resp = backend.complete(
            "patcher",
            [
                {"role": "system", "content": PATCHER_SYNTH_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=self.config.patcher_synthesis_max_tokens,
            temperature=temp,
            seed=self.config.seed + round_index * 997 + hop_count + 17,
        )
        synth_code = _extract_ssa_fn_block(resp.content)
        if not synth_code.strip().startswith("fn "):
            return None
        proposal = _compute_compact_patch_proposal(
            candidate_code,
            synth_code,
            task_id=task.task_id,
            max_wire_bytes=self._effective_cap(),
        )
        if proposal is None:
            return None
        return synth_code, proposal

    def _execute_hop_sync(
        self,
        *,
        sender_role: str,
        receiver_role: str,
        expected_op: str,
        round_index: int,
        context: dict[str, Any],
        hops: list[HopRecord],
        accepted_frames: list[WireFrame],
        temperature_override: float | None = None,
    ) -> WireFrame | None:
        backend = self._backend_for(sender_role)
        retry_err: str | None = None
        hop_temp = (
            self.config.temperature
            if temperature_override is None
            else temperature_override
        )
        for attempt in range(self.config.max_wire_retries + 1):
            msgs = self._build_messages(
                sender_role, expected_op, context, retry_error=retry_err
            )
            resp = backend.complete(
                sender_role,
                msgs,
                max_tokens=self.config.max_tokens_per_hop,
                temperature=hop_temp,
                seed=self.config.seed + round_index * 997 + len(hops) + attempt,
            )
            res = self._validate_hop(resp.content, sender_role, expected_op)
            hops.append(
                HopRecord(
                    hop_index=len(hops),
                    round_index=round_index,
                    sender_role=sender_role,
                    receiver_role=receiver_role,
                    expected_op=expected_op,
                    raw_bytes=res.byte_len,
                    accepted=res.ok,
                    error_code=res.error_code,
                    op=res.frame.op if res.frame else None,
                    wire_format=res.wire_format,
                    latency_ms=round(resp.latency_ms, 4),
                    frame_sha256=res.frame.frame_sha256() if res.frame else None,
                )
            )
            if res.ok and res.frame is not None:
                accepted_frames.append(res.frame)
                return res.frame
            retry_err = res.error_code or E_WIRE_MALFORMED
        return None

    async def _execute_hop_async(
        self,
        *,
        sender_role: str,
        receiver_role: str,
        expected_op: str,
        round_index: int,
        context: dict[str, Any],
        hops: list[HopRecord],
        accepted_frames: list[WireFrame],
    ) -> WireFrame | None:
        backend = self._backend_for(sender_role)
        retry_err: str | None = None
        for attempt in range(self.config.max_wire_retries + 1):
            msgs = self._build_messages(
                sender_role, expected_op, context, retry_error=retry_err
            )
            resp = await backend.acomplete(
                sender_role,
                msgs,
                max_tokens=self.config.max_tokens_per_hop,
                temperature=self.config.temperature,
                seed=self.config.seed + len(hops) + attempt,
            )
            res = self._validate_hop(resp.content, sender_role, expected_op)
            hops.append(
                HopRecord(
                    hop_index=len(hops),
                    round_index=round_index,
                    sender_role=sender_role,
                    receiver_role=receiver_role,
                    expected_op=expected_op,
                    raw_bytes=res.byte_len,
                    accepted=res.ok,
                    error_code=res.error_code,
                    op=res.frame.op if res.frame else None,
                    wire_format=res.wire_format,
                    latency_ms=round(resp.latency_ms, 4),
                    frame_sha256=res.frame.frame_sha256() if res.frame else None,
                )
            )
            if res.ok and res.frame is not None:
                accepted_frames.append(res.frame)
                return res.frame
            retry_err = res.error_code or E_WIRE_MALFORMED
        return None

    def run_episode(
        self,
        task: SwarmTask,
        verifier: VerifierFn = default_substring_verifier,
    ) -> SwarmRunReceipt:
        """Run one synchronous 3-role typed-wire swarm episode + weight handoff."""
        t0 = time.perf_counter()
        hops: list[HopRecord] = []
        accepted_frames: list[WireFrame] = []
        candidate_code = task.initial_code

        # Hop 0: Scout locks task/scope via CLAIM.
        claim = self._execute_hop_sync(
            sender_role="scout",
            receiver_role="verifier",
            expected_op="CLAIM",
            round_index=0,
            context={"task_id": task.task_id, "scope": task.scope, "spec": task.spec},
            hops=hops,
            accepted_frames=accepted_frames,
        )
        if claim is None:
            return _finalize_receipt(
                task_id=task.task_id,
                mode="swarm_3role",
                public_passed=False,
                hidden_passed=False,
                final_decision="REJECT",
                final_reason="CLAIM_WIRE_REJECTED",
                final_code=candidate_code,
                repair_rounds_used=0,
                hops=hops,
                accepted_frames=accepted_frames,
                total_wall_ms=(time.perf_counter() - t0) * 1000.0,
            )

        verify_frame: WireFrame | None = None
        last_outcome: VerifyOutcome | None = None
        rounds_used = 0
        prior_attempts: list[dict[str, Any]] = []

        did_static_audit = False
        for r in range(1, self.config.max_repair_rounds + 1):
            rounds_used = r
            outcome = verifier(task, candidate_code)
            last_outcome = outcome
            artifact_sha = outcome.resolved_sha256(candidate_code)

            # Strictly blind to `outcome.hidden_passed`: if `initial_code` already passes
            # the small public smoke vectors on Round 1, run ONE static spec audit pass
            # (Scout + Patcher) before emitting VERIFY_HASH so signed/shift/edge bugs are
            # never skipped untouched.
            static_audit_round = (
                r == 1
                and outcome.public_passed
                and self.config.audit_initial_on_public_pass
                and not did_static_audit
            )
            if outcome.public_passed and not static_audit_round:
                verify_frame = self._execute_hop_sync(
                    sender_role="verifier",
                    receiver_role="weight_editor",
                    expected_op="VERIFY_HASH",
                    round_index=r,
                    context={
                        "task_id": task.task_id,
                        "public_passed": outcome.public_passed,
                        "hidden_passed": outcome.hidden_passed,
                        "artifact_sha256": artifact_sha,
                    },
                    hops=hops,
                    accepted_frames=accepted_frames,
                )
                break

            if static_audit_round:
                did_static_audit = True
                # Use trained NWSP-1 DIAG/COUNTEREXAMPLE format so Verifier emits valid wire at ~100%.
                diag_ctx = {
                    "task_id": task.task_id,
                    "err_code": "E_SSA_PUBLIC_FAIL",
                    "test_idx": 0,
                    "cause": "bv64_mismatch",
                    "summary": "pub[0] got 0 expected 1",
                }
                cex_ctx = {
                    "task_id": task.task_id,
                    "input": "(-1,-1)",
                    "expected": "1",
                    "actual": "0",
                }
            else:
                diag_ctx = {
                    "task_id": task.task_id,
                    "err_code": outcome.err_code,
                    "test_idx": outcome.failing_test_idx,
                    "cause": outcome.cause,
                    "summary": outcome.summary,
                }
                cex_ctx = {
                    "task_id": task.task_id,
                    "input": outcome.counterexample_input,
                    "expected": outcome.expected,
                    "actual": outcome.actual,
                }

            # Public check failed (or Round-1 static audit) -> Verifier emits DIAG + COUNTEREXAMPLE (zero hidden leak!).
            diag = self._execute_hop_sync(
                sender_role="verifier",
                receiver_role="scout",
                expected_op="DIAG",
                round_index=r,
                context=diag_ctx,
                hops=hops,
                accepted_frames=accepted_frames,
            )
            cex = self._execute_hop_sync(
                sender_role="verifier",
                receiver_role="scout",
                expected_op="COUNTEREXAMPLE",
                round_index=r,
                context=cex_ctx,
                hops=hops,
                accepted_frames=accepted_frames,
            )
            if diag is None or cex is None:
                return _finalize_receipt(
                    task_id=task.task_id,
                    mode="swarm_3role",
                    public_passed=False,
                    hidden_passed=False,
                    final_decision="REJECT",
                    final_reason="VERIFIER_WIRE_REJECTED",
                    final_code=candidate_code,
                    repair_rounds_used=rounds_used,
                    hops=hops,
                    accepted_frames=accepted_frames,
                    total_wall_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Scout reads ONLY validated DIAG + COUNTEREXAMPLE + current code (never hidden checks).
            has_mock_hints = bool(task.mock_fix_old or task.mock_fix_new)
            round_temp = self._round_temperature(r)
            scout_ctx: dict[str, Any] = {
                "task_id": task.task_id,
                "spec": task.spec,
                "current_code": candidate_code,
                "diag": diag.to_dict(),
                "counterexample": cex.to_dict(),
            }
            if prior_attempts:
                scout_ctx["prior_attempts"] = prior_attempts[-3:]
            if has_mock_hints:
                scout_ctx["mock_fix_old"] = task.mock_fix_old
                scout_ctx["mock_fix_new"] = task.mock_fix_new
                scout_ctx["mock_target"] = task.mock_target

            # Always keep strict <=256 B NWSP-1 wire emission deterministic (temp=0.0) so high
            # Patcher synthesis temperatures never degrade wire validity.
            scout_hint = self._execute_hop_sync(
                sender_role="scout",
                receiver_role="patcher",
                expected_op="PATCH_HINT",
                round_index=r,
                context=scout_ctx,
                hops=hops,
                accepted_frames=accepted_frames,
                temperature_override=0.0,
            )
            if scout_hint is None:
                continue

            # Patcher consumes validated Scout PATCH_HINT + spec + DIAG/CEX and emits concrete PATCH_HINT.
            patch_ctx: dict[str, Any] = {
                "task_id": task.task_id,
                "spec": task.spec,
                "diag": diag.to_dict(),
                "counterexample": cex.to_dict(),
                "scout_hint": scout_hint.to_dict(),
                "code": candidate_code,
            }
            if prior_attempts:
                patch_ctx["prior_attempts"] = prior_attempts[-3:]
            synthesized_workspace_code: str | None = None
            if self.config.enable_patcher_synthesis and not has_mock_hints:
                synth_result = self._synthesize_patcher_proposal(
                    task=task,
                    candidate_code=candidate_code,
                    diag=diag,
                    cex=cex,
                    scout_hint=scout_hint,
                    prior_attempts=prior_attempts,
                    round_index=r,
                    hop_count=len(hops),
                    is_static_audit=static_audit_round,
                )
                if synth_result is not None:
                    synthesized_workspace_code, proposed = synth_result
                    patch_ctx["proposed_patch"] = proposed
                    patch_ctx["instruction"] = (
                        "Emit proposed_patch verbatim as one compact NWSP-1 JSON line "
                        "(keeping v, op, role, task, target, action, old, new)."
                    )
            if has_mock_hints:
                patch_ctx["mock_fix_old"] = scout_hint.payload["old"]
                patch_ctx["mock_fix_new"] = scout_hint.payload["new"]
                patch_ctx["mock_target"] = scout_hint.payload["target"]

            # Always keep NWSP-1 wire emission deterministic at temperature=0.0.
            patch_frame = self._execute_hop_sync(
                sender_role="patcher",
                receiver_role="verifier",
                expected_op="PATCH_HINT",
                round_index=r,
                context=patch_ctx,
                hops=hops,
                accepted_frames=accepted_frames,
                temperature_override=0.0,
            )
            if patch_frame is not None:
                # Commit Patcher's workspace edit ONLY after its NWSP-1 PATCH_HINT wire frame
                # passed fail-closed validation.
                updated_code = (
                    synthesized_workspace_code
                    if synthesized_workspace_code is not None
                    else apply_patch_hint(candidate_code, patch_frame)
                )
                applied = updated_code != candidate_code
                attempt_rec: dict[str, Any] = {
                    "round": r,
                    "old": str(patch_frame.payload.get("old", "")),
                    "new": str(patch_frame.payload.get("new", "")),
                    "applied": applied,
                }
                if self.config.revert_on_syntax_error and applied:
                    probe = verifier(task, updated_code)
                    if probe.public_passed:
                        attempt_rec["public_result"] = "public_passed"
                        candidate_code = updated_code
                    elif static_audit_round:
                        # Static audit edit broke public smoke tests -> keep initial code.
                        attempt_rec["public_result"] = f"{probe.err_code}: {probe.summary[:60]}"
                        candidate_code = task.initial_code
                    elif probe.err_code in _SYNTAX_ERROR_CODES:
                        # Do not let a broken syntax/SSA patch poison subsequent repair rounds.
                        attempt_rec["public_result"] = f"{probe.err_code}: {probe.summary[:60]}"
                        candidate_code = task.initial_code
                    elif probe.failing_test_idx < outcome.failing_test_idx:
                        # Keep the candidate that passes strictly more public tests (zero hidden access).
                        attempt_rec["public_result"] = f"regressed:{probe.summary[:60]}"
                        candidate_code = candidate_code
                    else:
                        attempt_rec["public_result"] = probe.summary[:60]
                        candidate_code = updated_code
                else:
                    candidate_code = updated_code
                prior_attempts.append(attempt_rec)

        # Post-loop final verification check if patch applied on final round.
        if verify_frame is None:
            final_outcome = verifier(task, candidate_code)
            last_outcome = final_outcome
            verify_frame = self._execute_hop_sync(
                sender_role="verifier",
                receiver_role="weight_editor",
                expected_op="VERIFY_HASH",
                round_index=rounds_used + 1,
                context={
                    "task_id": task.task_id,
                    "public_passed": final_outcome.public_passed,
                    "hidden_passed": final_outcome.hidden_passed,
                    "artifact_sha256": final_outcome.resolved_sha256(candidate_code),
                },
                hops=hops,
                accepted_frames=accepted_frames,
            )

        public_ok = bool(last_outcome and last_outcome.public_passed)
        hidden_ok = bool(last_outcome and last_outcome.hidden_passed)

        if verify_frame is None:
            return _finalize_receipt(
                task_id=task.task_id,
                mode="swarm_3role",
                public_passed=public_ok,
                hidden_passed=hidden_ok,
                final_decision="REJECT",
                final_reason="VERIFY_HASH_WIRE_REJECTED",
                final_code=candidate_code,
                repair_rounds_used=rounds_used,
                hops=hops,
                accepted_frames=accepted_frames,
                total_wall_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Weight-Editor -> Coordinator handoff.
        edit_frame: WireFrame | None = None
        if self.config.enable_weight_handoff and verify_frame.payload["passed"]:
            edit_frame = self._execute_hop_sync(
                sender_role="weight_editor",
                receiver_role="coordinator",
                expected_op="EDIT_PROPOSAL",
                round_index=rounds_used + 1,
                context={
                    "task_id": task.task_id,
                    "verify_hash": verify_frame.to_dict(),
                    "edit_plan_sha256": task.edit_plan_sha256
                    or verify_frame.payload["sha256"],
                    "edit_preset": task.edit_preset,
                    "expected_gain_bp": task.expected_gain_bp,
                    "expected_risk": task.expected_risk,
                },
                hops=hops,
                accepted_frames=accepted_frames,
            )

        verdict_frame = self._execute_hop_sync(
            sender_role="coordinator",
            receiver_role="coordinator",
            expected_op="VERDICT",
            round_index=rounds_used + 1,
            context={
                "task_id": task.task_id,
                "verified_ok": bool(verify_frame.payload["passed"]),
                "hidden_ok": bool(verify_frame.payload["hidden_ok"]),
                "gain_bp": (
                    int(edit_frame.payload["gain_bp"])
                    if edit_frame is not None
                    else (task.expected_gain_bp if not self.config.enable_weight_handoff else 0)
                ),
                "risk": (
                    str(edit_frame.payload["risk"])
                    if edit_frame is not None
                    else ("low" if not self.config.enable_weight_handoff else "high")
                ),
            },
            hops=hops,
            accepted_frames=accepted_frames,
        )

        # Fail-closed coordinator guard: NEVER promote if hidden check failed or
        # coordinator wire itself failed validation.
        if verdict_frame is None:
            decision, reason = "REJECT", "VERDICT_WIRE_REJECTED"
        elif (
            verdict_frame.payload["decision"] == "PROMOTE"
            and (not public_ok or not hidden_ok)
        ):
            decision, reason = "REJECT", "FAIL_CLOSED_HIDDEN_GUARD"
        else:
            decision = str(verdict_frame.payload["decision"])
            reason = str(verdict_frame.payload["reason"])

        return _finalize_receipt(
            task_id=task.task_id,
            mode="swarm_3role",
            public_passed=public_ok,
            hidden_passed=hidden_ok,
            final_decision=decision,
            final_reason=reason,
            final_code=candidate_code,
            repair_rounds_used=rounds_used,
            hops=hops,
            accepted_frames=accepted_frames,
            total_wall_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def arun_episode(
        self,
        task: SwarmTask,
        verifier: VerifierFn = default_substring_verifier,
    ) -> SwarmRunReceipt:
        """Async version of the 3-role typed-wire swarm episode."""
        t0 = time.perf_counter()
        hops: list[HopRecord] = []
        accepted_frames: list[WireFrame] = []
        candidate_code = task.initial_code

        claim = await self._execute_hop_async(
            sender_role="scout",
            receiver_role="verifier",
            expected_op="CLAIM",
            round_index=0,
            context={"task_id": task.task_id, "scope": task.scope, "spec": task.spec},
            hops=hops,
            accepted_frames=accepted_frames,
        )
        if claim is None:
            return _finalize_receipt(
                task_id=task.task_id,
                mode="swarm_3role",
                public_passed=False,
                hidden_passed=False,
                final_decision="REJECT",
                final_reason="CLAIM_WIRE_REJECTED",
                final_code=candidate_code,
                repair_rounds_used=0,
                hops=hops,
                accepted_frames=accepted_frames,
                total_wall_ms=(time.perf_counter() - t0) * 1000.0,
            )

        verify_frame: WireFrame | None = None
        last_outcome: VerifyOutcome | None = None
        rounds_used = 0
        prior_attempts: list[dict[str, Any]] = []

        for r in range(1, self.config.max_repair_rounds + 1):
            rounds_used = r
            outcome = verifier(task, candidate_code)
            last_outcome = outcome
            artifact_sha = outcome.resolved_sha256(candidate_code)

            if outcome.public_passed:
                verify_frame = await self._execute_hop_async(
                    sender_role="verifier",
                    receiver_role="weight_editor",
                    expected_op="VERIFY_HASH",
                    round_index=r,
                    context={
                        "task_id": task.task_id,
                        "public_passed": outcome.public_passed,
                        "hidden_passed": outcome.hidden_passed,
                        "artifact_sha256": artifact_sha,
                    },
                    hops=hops,
                    accepted_frames=accepted_frames,
                )
                break

            diag = await self._execute_hop_async(
                sender_role="verifier",
                receiver_role="scout",
                expected_op="DIAG",
                round_index=r,
                context={
                    "task_id": task.task_id,
                    "err_code": outcome.err_code,
                    "test_idx": outcome.failing_test_idx,
                    "cause": outcome.cause,
                    "summary": outcome.summary,
                },
                hops=hops,
                accepted_frames=accepted_frames,
            )
            cex = await self._execute_hop_async(
                sender_role="verifier",
                receiver_role="scout",
                expected_op="COUNTEREXAMPLE",
                round_index=r,
                context={
                    "task_id": task.task_id,
                    "input": outcome.counterexample_input,
                    "expected": outcome.expected,
                    "actual": outcome.actual,
                },
                hops=hops,
                accepted_frames=accepted_frames,
            )
            if diag is None or cex is None:
                return _finalize_receipt(
                    task_id=task.task_id,
                    mode="swarm_3role",
                    public_passed=False,
                    hidden_passed=False,
                    final_decision="REJECT",
                    final_reason="VERIFIER_WIRE_REJECTED",
                    final_code=candidate_code,
                    repair_rounds_used=rounds_used,
                    hops=hops,
                    accepted_frames=accepted_frames,
                    total_wall_ms=(time.perf_counter() - t0) * 1000.0,
                )

            has_mock_hints = bool(task.mock_fix_old or task.mock_fix_new)
            scout_ctx: dict[str, Any] = {
                "task_id": task.task_id,
                "spec": task.spec,
                "diag": diag.to_dict(),
                "counterexample": cex.to_dict(),
            }
            if r > 1:
                scout_ctx["current_code"] = candidate_code
            if prior_attempts:
                scout_ctx["prior_attempts"] = prior_attempts[-3:]
            if has_mock_hints:
                scout_ctx["mock_fix_old"] = task.mock_fix_old
                scout_ctx["mock_fix_new"] = task.mock_fix_new
                scout_ctx["mock_target"] = task.mock_target

            scout_hint = await self._execute_hop_async(
                sender_role="scout",
                receiver_role="patcher",
                expected_op="PATCH_HINT",
                round_index=r,
                context=scout_ctx,
                hops=hops,
                accepted_frames=accepted_frames,
            )
            if scout_hint is None:
                continue

            patch_ctx: dict[str, Any] = {
                "task_id": task.task_id,
                "spec": task.spec,
                "diag": diag.to_dict(),
                "counterexample": cex.to_dict(),
                "scout_hint": scout_hint.to_dict(),
                "code": candidate_code,
            }
            if prior_attempts:
                patch_ctx["prior_attempts"] = prior_attempts[-3:]
            if has_mock_hints:
                patch_ctx["mock_fix_old"] = scout_hint.payload["old"]
                patch_ctx["mock_fix_new"] = scout_hint.payload["new"]
                patch_ctx["mock_target"] = scout_hint.payload["target"]

            patch_frame = await self._execute_hop_async(
                sender_role="patcher",
                receiver_role="verifier",
                expected_op="PATCH_HINT",
                round_index=r,
                context=patch_ctx,
                hops=hops,
                accepted_frames=accepted_frames,
            )
            if patch_frame is not None:
                updated_code = apply_patch_hint(candidate_code, patch_frame)
                applied = updated_code != candidate_code
                prior_attempts.append(
                    {
                        "round": r,
                        "old": str(patch_frame.payload.get("old", "")),
                        "new": str(patch_frame.payload.get("new", "")),
                        "applied": applied,
                    }
                )
                candidate_code = updated_code

        if verify_frame is None:
            final_outcome = verifier(task, candidate_code)
            last_outcome = final_outcome
            verify_frame = await self._execute_hop_async(
                sender_role="verifier",
                receiver_role="weight_editor",
                expected_op="VERIFY_HASH",
                round_index=rounds_used + 1,
                context={
                    "task_id": task.task_id,
                    "public_passed": final_outcome.public_passed,
                    "hidden_passed": final_outcome.hidden_passed,
                    "artifact_sha256": final_outcome.resolved_sha256(candidate_code),
                },
                hops=hops,
                accepted_frames=accepted_frames,
            )

        public_ok = bool(last_outcome and last_outcome.public_passed)
        hidden_ok = bool(last_outcome and last_outcome.hidden_passed)

        if verify_frame is None:
            return _finalize_receipt(
                task_id=task.task_id,
                mode="swarm_3role",
                public_passed=public_ok,
                hidden_passed=hidden_ok,
                final_decision="REJECT",
                final_reason="VERIFY_HASH_WIRE_REJECTED",
                final_code=candidate_code,
                repair_rounds_used=rounds_used,
                hops=hops,
                accepted_frames=accepted_frames,
                total_wall_ms=(time.perf_counter() - t0) * 1000.0,
            )

        edit_frame: WireFrame | None = None
        if self.config.enable_weight_handoff and verify_frame.payload["passed"]:
            edit_frame = await self._execute_hop_async(
                sender_role="weight_editor",
                receiver_role="coordinator",
                expected_op="EDIT_PROPOSAL",
                round_index=rounds_used + 1,
                context={
                    "task_id": task.task_id,
                    "verify_hash": verify_frame.to_dict(),
                    "edit_plan_sha256": task.edit_plan_sha256
                    or verify_frame.payload["sha256"],
                    "edit_preset": task.edit_preset,
                    "expected_gain_bp": task.expected_gain_bp,
                    "expected_risk": task.expected_risk,
                },
                hops=hops,
                accepted_frames=accepted_frames,
            )

        verdict_frame = await self._execute_hop_async(
            sender_role="coordinator",
            receiver_role="coordinator",
            expected_op="VERDICT",
            round_index=rounds_used + 1,
            context={
                "task_id": task.task_id,
                "verified_ok": bool(verify_frame.payload["passed"]),
                "hidden_ok": bool(verify_frame.payload["hidden_ok"]),
                "gain_bp": (
                    int(edit_frame.payload["gain_bp"])
                    if edit_frame is not None
                    else (task.expected_gain_bp if not self.config.enable_weight_handoff else 0)
                ),
                "risk": (
                    str(edit_frame.payload["risk"])
                    if edit_frame is not None
                    else ("low" if not self.config.enable_weight_handoff else "high")
                ),
            },
            hops=hops,
            accepted_frames=accepted_frames,
        )

        if verdict_frame is None:
            decision, reason = "REJECT", "VERDICT_WIRE_REJECTED"
        elif (
            verdict_frame.payload["decision"] == "PROMOTE"
            and (not public_ok or not hidden_ok)
        ):
            decision, reason = "REJECT", "FAIL_CLOSED_HIDDEN_GUARD"
        else:
            decision = str(verdict_frame.payload["decision"])
            reason = str(verdict_frame.payload["reason"])

        return _finalize_receipt(
            task_id=task.task_id,
            mode="swarm_3role",
            public_passed=public_ok,
            hidden_passed=hidden_ok,
            final_decision=decision,
            final_reason=reason,
            final_code=candidate_code,
            repair_rounds_used=rounds_used,
            hops=hops,
            accepted_frames=accepted_frames,
            total_wall_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def run_single_agent_baseline(
        self,
        task: SwarmTask,
        verifier: VerifierFn = default_substring_verifier,
    ) -> SwarmRunReceipt:
        """Single-agent baseline (no verifier counterexample / critic handoff)."""
        t0 = time.perf_counter()
        hops: list[HopRecord] = []
        accepted_frames: list[WireFrame] = []
        candidate_code = task.initial_code

        single_ctx: dict[str, Any] = {
            "task_id": task.task_id,
            "mode": "single_agent",
            "spec": task.spec,
            "code": candidate_code,
        }
        if task.mock_fix_old or task.mock_fix_new:
            single_ctx["mock_fix_old"] = task.mock_fix_old
            single_ctx["mock_fix_new"] = task.mock_fix_new
            single_ctx["mock_target"] = task.mock_target

        patch_frame = self._execute_hop_sync(
            sender_role="patcher",
            receiver_role="patcher",
            expected_op="PATCH_HINT",
            round_index=1,
            context=single_ctx,
            hops=hops,
            accepted_frames=accepted_frames,
        )
        if patch_frame is not None:
            candidate_code = apply_patch_hint(candidate_code, patch_frame)
        outcome = verifier(task, candidate_code)
        decision = (
            "PROMOTE" if (outcome.public_passed and outcome.hidden_passed) else "REJECT"
        )
        reason = "SINGLE_AGENT_PASS" if decision == "PROMOTE" else "SINGLE_AGENT_FAIL"
        return _finalize_receipt(
            task_id=task.task_id,
            mode="single_agent",
            public_passed=outcome.public_passed,
            hidden_passed=outcome.hidden_passed,
            final_decision=decision,
            final_reason=reason,
            final_code=candidate_code,
            repair_rounds_used=1,
            hops=hops,
            accepted_frames=accepted_frames,
            total_wall_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def run_batch(
        self,
        tasks: list[SwarmTask],
        verifier: VerifierFn = default_substring_verifier,
    ) -> list[SwarmRunReceipt]:
        """Run a batch of tasks synchronously."""
        return [self.run_episode(t, verifier=verifier) for t in tasks]

    async def arun_batch(
        self,
        tasks: list[SwarmTask],
        verifier: VerifierFn = default_substring_verifier,
        *,
        max_concurrency: int = 4,
    ) -> list[SwarmRunReceipt]:
        """Run a batch of tasks asynchronously with bounded concurrency."""
        sem = asyncio.Semaphore(max(1, max_concurrency))

        async def _run_one(task: SwarmTask) -> SwarmRunReceipt:
            async with sem:
                return await self.arun_episode(task, verifier=verifier)

        return list(await asyncio.gather(*(_run_one(t) for t in tasks)))
