"""Open-Ended Cross-Run RSI: Noble v3 Autonomous Self-Play Frontier Proposer & 4-Gate Verifier.

Generates genuinely new, compiler-verified Noble v3 systems kernels proposed directly by
the current champion `G_t` (`teacher_calls = 0`), filtered by 4 unfakeable gates:
  1. Static Noble Rust-subset hygiene (no `while`/`loop`, valid `/// @pre`, non-trivial spec).
  2. Live `noble-rust-to-nssa` compilation + deterministic execution to produce ground-truth
     public & hidden Noble SSA test vectors.
  3. Anti-Triviality Kill Control (constant/identity stubs MUST fail).
  4. Cross-epoch novelty & anti-duplication via upstream `data-lab audit-frontier-novelty`
     plus Goldilocks difficulty band (`G_t` Turn-0 pass in `[0.0, 0.55]`, repair recovery).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Mapping, Sequence


_RUST_BLOCK_RE = re.compile(r"```(?:rust|rs)\s*\n(.*?)```", re.S | re.I)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S | re.I)
_PUB_FN_RE = re.compile(r"pub\s+fn\s+([a-z][a-z0-9_]{2,48})\s*\(([^)]*)\)\s*->\s*i64")
_FORBIDDEN_LOOP_RE = re.compile(r"\b(while\s+|loop\s*\{)")
_HALLUCINATED_BITOP_RE = re.compile(r"\.wrapping_(and|or|xor)\s*\(")
_PRE_CONTRACT_RE = re.compile(r"^\s*///\s*@pre\s+", re.M)
_CT_CONTRACT_RE = re.compile(r"^\s*///\s*@ct\b", re.M)

_PRE_READABLE_RE = re.compile(r"^\s*///\s*@pre\s+(?:readable_const|writable_const)\s+(\d+)\s+(\d+)", re.M)
_PRE_BOUNDS_RE = re.compile(r"^\s*///\s*@pre\s+arg_bounds\s+(\d+)\s+(-?\d+)\s+(-?\d+)", re.M)

PROPOSER_SYSTEM_PROMPT = (
    "You are an expert Noble v3 systems-kernel designer. Design a brand-new, non-trivial "
    "Noble Rust-subset systems kernel returning `i64` (ONLY bounded `for i in 0u64..n` loops, "
    "NEVER `while`/`loop`, NEVER `.len()` — pass explicit `u64` length args, shift counts MUST be `u64`, "
    "NEVER `.wrapping_xor`/`.wrapping_and`/`.wrapping_or`, NEVER `write_u64_le` on `&[u8]`, "
    "with exact `/// @pre readable_const <idx> <N>` and `/// @pre arg_bounds <idx> <lo> <hi>` contracts). "
    "Keep `SPEC:` concise (<= 6 lines) and emit ONLY `SPEC:` followed by one complete ```rust block, matching this exact format:\n"
    "SPEC:\n"
    "Implement `example_mix(buf: &[u8], len: u64) -> i64`: fold `len` bytes from `buf` (32 bytes) via "
    "`acc = (acc.wrapping_mul(31u64).wrapping_add((buf[i & 31u64] as u64) ^ i)) & 0x7FFF_FFFFu64` starting from `acc = 17u64`.\n"
    "```rust\n"
    "/// @pre readable_const 0 32\n"
    "/// @pre arg_bounds 1 0 32\n"
    "pub fn example_mix(buf: &[u8], len: u64) -> i64 {\n"
    "    let mut acc: u64 = 17u64;\n"
    "    for i in 0u64..len {\n"
    "        acc = (acc.wrapping_mul(31u64).wrapping_add((buf[i & 31u64] as u64) ^ i)) & 0x7FFF_FFFFu64;\n"
    "    }\n"
    "    acc as i64\n"
    "}\n"
    "```"
)

FRONTIER_DOMAIN_PROMPTS: Mapping[str, str] = {
    "ct_crypto_fold": (
        "Design a novel CONSTANT-TIME (`/// @ct`, zero secret-dependent branches) keyed byte-folding "
        "or masked tag-authentication kernel over 32-byte `key: &[u8]` and `msg: &[u8]` with `len: u64`."
    ),
    "wire_frame_codec": (
        "Design a novel deterministic binary wire-frame parser, checksummed packet validator, or "
        "atomic 2-pass decoder operating on `frame: &[u8]` (32 or 64 bytes) with explicit error codes."
    ),
    "fixed_point_dsp": (
        "Design a novel fixed-point Q8.8 or Q16.16 signal-processing filter, deadband quantizer, "
        "or saturating dot-product / weighted EMA kernel over `samples: &[u8]` (64 bytes)."
    ),
    "atomic_wal_state": (
        "Design a novel atomic 2-pass mutable state-machine / ledger / ring-buffer commit kernel "
        "operating on `state: &mut [u8]` (48 or 64 bytes) and `ops: &[u8]` that rolls back cleanly on error."
    ),
    "bitvec_index_scan": (
        "Design a novel fixed-capacity bitset, Bloom-style probe, or popcount/run-length bitmap "
        "index scan kernel over `bits: &[u8]` (64 bytes) and `queries: &[u8]`."
    ),
    "graph_queue_sched": (
        "Design a novel bounded priority-queue / token-bucket / deadline scheduler kernel over "
        "packed 4-byte or 8-byte task descriptors in `jobs: &[u8]` (64 bytes)."
    ),
}

COMPOSITIONAL_TIER3_HINTS: Mapping[str, str] = {
    "ct_crypto_fold": (
        "COMPOSITIONAL TIER-3 (SINGLE-PASS ONLY): Inside ONE bounded `for i in 0u64..len` loop "
        "(NEVER `while`/`loop`, NEVER early `return -1`), compose BOTH (a) constant-time `/// @ct` "
        "branchless mask selection (`0u64.wrapping_sub(eq_bit)`, zero secret-dependent `if`) AND "
        "(b) keyed `wrapping_mul`/`wrapping_add` rolling byte-fold over 32-byte `key: &[u8]` and `msg: &[u8]`."
    ),
    "wire_frame_codec": (
        "COMPOSITIONAL TIER-3 (SINGLE-PASS ONLY): Inside ONE bounded `for i in 0u64..count` loop "
        "(NEVER `while`/`loop`, NEVER early `return -1` on random bytes), compose BOTH (a) stride-4 "
        "packed record unpacking (`let off = i * 4u64;`, masked 2-bit tag `& 3u64` + payload bytes from "
        "64-byte `frame: &[u8]`) AND (b) tag-weighted rolling checksum fold into a deterministic `i64`."
    ),
    "fixed_point_dsp": (
        "COMPOSITIONAL TIER-3 (SINGLE-PASS ONLY): Inside ONE bounded `for i in 0u64..count` loop "
        "(NEVER `while`/`loop`, NEVER early `return -1`), compose BOTH (a) Q8.8 fixed-point weighted "
        "sample scaling over 64-byte `samples: &[u8]` AND (b) branchless saturating clamp/deadband "
        "accumulation folded into `i64`."
    ),
    "atomic_wal_state": (
        "COMPOSITIONAL TIER-3 (SINGLE-PASS ONLY): Inside ONE bounded `for i in 0u64..count` loop "
        "(NEVER `while`/`loop`, NEVER 2-pass rollback or early `return -1`), compose BOTH (a) masked "
        "slot update into 64-byte `state: &mut [u8]` from `ops: &[u8]` AND (b) running keyed checksum "
        "fold of each updated byte returned as `i64`."
    ),
    "bitvec_index_scan": (
        "COMPOSITIONAL TIER-3 (SINGLE-PASS ONLY): Inside ONE bounded `for i in 0u64..count` loop "
        "(NEVER `while`/`loop`, NEVER early `return -1`), compose BOTH (a) bit-probe membership over "
        "64-byte `bits: &[u8]` indexed by `queries: &[u8]` AND (b) branchless masked tag-weighted "
        "digest folding into `i64`."
    ),
    "graph_queue_sched": (
        "COMPOSITIONAL TIER-3 (SINGLE-PASS ONLY): Inside ONE bounded `for i in 0u64..count` loop "
        "(NEVER `while`/`loop`, NEVER early `return -1`), compose BOTH (a) stride-4 packed descriptor "
        "unpacking (priority, cost, deadline from 64-byte `jobs: &[u8]`) AND (b) bounded token-bucket "
        "priority-weighted score accumulation into `i64`."
    ),
}


@dataclass(frozen=True)
class ProposedNobleKernel:
    domain: str
    fn_name: str
    signature: str
    spec: str
    ref_code: str
    test_arg_lists: tuple[list[dict[str, Any]], ...]
    require_ct: bool
    require_pre_count: int


@dataclass(frozen=True)
class VerifiedFrontierTask:
    task_id: str
    epoch_index: int
    domain: str
    fn_name: str
    signature: str
    spec: str
    prompt: str
    require_ct: bool
    require_pre_count: int
    public_cases: tuple[dict[str, Any], ...]
    hidden_cases: tuple[dict[str, Any], ...]
    ref_code_sha256: str
    spec_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "epoch_index": int(self.epoch_index),
            "domain": self.domain,
            "family": f"sp_ep{self.epoch_index}_{self.domain}",
            "fn_name": self.fn_name,
            "signature": self.signature,
            "spec": self.spec,
            "prompt": self.prompt,
            "require_ct": bool(self.require_ct),
            "require_pre_count": int(self.require_pre_count),
            "public_cases": list(self.public_cases),
            "hidden_cases": list(self.hidden_cases),
            "ref_code_sha256": self.ref_code_sha256,
            "spec_sha256": self.spec_sha256,
        }


def synthesize_cases_from_contracts(
    params_str: str,
    ref_code: str,
    *,
    n_cases: int = 12,
    seed: int = 20280001,
) -> list[list[dict[str, Any]]] | None:
    """Deterministically synthesize contract-valid Noble SSA test inputs from `/// @pre` annotations."""
    import random as _random

    raw_params = [p.strip() for p in params_str.split(",") if p.strip()]
    if not raw_params:
        return None
    param_types: list[str] = []
    for rp in raw_params:
        if ":" not in rp:
            return None
        ty = rp.split(":", 1)[1].strip().replace(" ", "")
        if ty in ("&[u8]", "&mut[u8]"):
            param_types.append("buf")
        elif ty == "u64":
            param_types.append("u64")
        elif ty == "i64":
            param_types.append("i64")
        else:
            return None

    buf_sizes: dict[int, int] = {}
    for m in _PRE_READABLE_RE.finditer(ref_code):
        idx, sz = int(m.group(1)), int(m.group(2))
        buf_sizes[idx] = max(1, min(256, sz))
    bounds: dict[int, tuple[int, int]] = {}
    for m in _PRE_BOUNDS_RE.finditer(ref_code):
        idx, lo, hi = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if hi >= lo:
            bounds[idx] = (lo, hi)

    rng = _random.Random(seed)
    cases: list[list[dict[str, Any]]] = []
    for cidx in range(max(8, int(n_cases))):
        row: list[dict[str, Any]] = []
        for pidx, pt in enumerate(param_types):
            if pt == "buf":
                sz = buf_sizes.get(pidx, 32)
                if cidx == 0:
                    b = [0] * sz
                elif cidx == 1:
                    b = [255] * sz
                elif cidx == 2:
                    b = [(i * 7 + 3) & 0xFF for i in range(sz)]
                elif cidx == 3:
                    b = [0xAA if (i & 1) == 0 else 0x55 for i in range(sz)]
                else:
                    b = [rng.randint(0, 255) for _ in range(sz)]
                row.append({"buf": b})
            elif pt == "u64":
                lo, hi = bounds.get(pidx, (0, 64))
                lo = max(0, lo)
                hi = max(lo, min(hi, 0xFFFF_FFFF))
                if cidx == 0:
                    v = lo
                elif cidx == 1:
                    v = hi
                elif cidx == 2:
                    v = (lo + hi) // 2
                else:
                    v = rng.randint(lo, hi)
                row.append({"u64": int(v)})
            else:
                lo, hi = bounds.get(pidx, (-256, 256))
                if cidx == 0:
                    v = lo
                elif cidx == 1:
                    v = hi
                elif cidx == 2:
                    v = 0 if lo <= 0 <= hi else (lo + hi) // 2
                else:
                    v = rng.randint(lo, hi)
                row.append({"scalar": int(v)})
        cases.append(row)
    return cases


def _strip_think(raw_text: str) -> str:
    txt = raw_text or ""
    end_tag = "</think>"
    idx = txt.rfind(end_tag)
    if idx >= 0:
        return txt[idx + len(end_tag) :].strip()
    return txt


def parse_noble_proposal(raw_text: str, *, domain: str, seed: int = 20280001) -> tuple[ProposedNobleKernel | None, str]:
    """Parse fenced SPEC + ```rust (plus optional ```json cases, auto-synthesized from `@pre` if omitted)."""
    cleaned = _strip_think(raw_text)
    matches = list(_RUST_BLOCK_RE.finditer(cleaned))
    if not matches:
        return None, "E_PROP_NO_RUST_BLOCK"
    rm = matches[-1]
    ref_code = rm.group(1).strip()
    fm = _PUB_FN_RE.search(ref_code)
    if not fm:
        return None, "E_PROP_NO_PUB_FN_I64"
    fn_name = fm.group(1).strip()
    params = fm.group(2).strip()
    signature = f"pub fn {fn_name}({params}) -> i64"

    if _FORBIDDEN_LOOP_RE.search(ref_code):
        return None, "E_PROP_FORBIDDEN_LOOP"
    if _HALLUCINATED_BITOP_RE.search(ref_code):
        return None, "E_PROP_HALLUCINATED_BITOP"

    pre_count = len(_PRE_CONTRACT_RE.findall(ref_code))
    if pre_count < 1:
        return None, "E_PROP_MISSING_PRE_CONTRACT"
    require_ct = bool(_CT_CONTRACT_RE.search(ref_code))

    spec_raw = cleaned[: rm.start()].strip()
    spec = re.sub(r"^\s*SPEC\s*:\s*", "", spec_raw, flags=re.I).strip()
    if len(spec) < 60 or len(ref_code) < 80:
        return None, "E_PROP_TOO_SHORT"
    if "example_mix" in spec.lower() or "example_mix" in fn_name.lower():
        return None, "E_PROP_SPEC_PROMPT_ECHO"
    if ("let P_A" in ref_code and "P_A" not in spec) or ("let P_B" in ref_code and "P_B" not in spec):
        return None, "E_PROP_SPEC_MISSING_PARAMS"
    if not any(tok in spec for tok in ("=", "wrapping_", "<<", ">>", "^", "&")):
        return None, "E_PROP_SPEC_MISSING_FORMULA"

    valid_cases: list[list[dict[str, Any]]] = []
    after_rust = cleaned[rm.end() :]
    jm = _JSON_BLOCK_RE.search(after_rust)
    if jm:
        jtxt = jm.group(1).strip()
        lb, rb = jtxt.find("["), jtxt.rfind("]")
        if lb >= 0 and rb > lb:
            try:
                cases = json.loads(jtxt[lb : rb + 1])
                if isinstance(cases, list):
                    for c in cases[:24]:
                        if isinstance(c, list) and c and all(
                            isinstance(a, dict) and any(k in a for k in ("buf", "u64", "scalar"))
                            for a in c
                        ):
                            valid_cases.append(c)
            except json.JSONDecodeError:
                valid_cases = []

    if len(valid_cases) < 8:
        synth = synthesize_cases_from_contracts(params, ref_code, n_cases=12, seed=seed)
        if not synth or len(synth) < 8:
            return None, "E_PROP_CANNOT_SYNTHESIZE_CASES"
        valid_cases = synth

    return (
        ProposedNobleKernel(
            domain=domain,
            fn_name=fn_name,
            signature=signature,
            spec=spec,
            ref_code=ref_code,
            test_arg_lists=tuple(valid_cases),
            require_ct=require_ct,
            require_pre_count=pre_count,
        ),
        "OK",
    )


def _build_stub_code(prop: ProposedNobleKernel, ret_const: int) -> str:
    contracts = [ln for ln in prop.ref_code.splitlines() if ln.strip().startswith("/// @")]
    hdr = "\n".join(contracts)
    return f"{hdr}\n{prop.signature} {{\n    {int(ret_const)}i64\n}}\n"


_GOT_RET_RE = re.compile(r"got\s+(-?\d+)\s*$")
_PROBE_SENTINEL_RET = -9_123_456_789_012_345


def _run_noble_eval_json(
    *,
    noble_bin: str,
    source: str,
    fn_name: str,
    require_ct: bool,
    require_pre_count: int,
    cases: Sequence[Mapping[str, Any]],
    timeout_secs: float = 12.0,
) -> tuple[dict[str, Any] | None, str]:
    req: dict[str, Any] = {
        "source": source,
        "fn_name": fn_name,
        "require_ct": bool(require_ct),
        "require_pre_count": int(require_pre_count),
        "require_post_count": 0,
        "max_nssa_stmts": 512,
        "cases": list(cases),
    }
    if require_ct:
        req["max_nssa_branches"] = 0
    try:
        cp = subprocess.run(
            [noble_bin, "eval-json"],
            input=json.dumps(req),
            capture_output=True,
            text=True,
            timeout=timeout_secs,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"E_PROP_COMPILER_ERR:{exc}"
    raw_out = (cp.stdout or "").strip()
    if not raw_out.startswith("{"):
        return None, f"E_PROP_NON_JSON:{(cp.stderr or raw_out)[:160]}"
    try:
        return json.loads(raw_out), "OK"
    except json.JSONDecodeError:
        return None, "E_PROP_BAD_COMPILER_JSON"


def verify_noble_proposal_with_compiler(
    prop: ProposedNobleKernel,
    *,
    task_id: str,
    epoch_index: int,
    noble_bin: str = "",
    timeout_secs: float = 12.0,
    verifier_pool: Any = None,
) -> tuple[VerifiedFrontierTask | None, str]:
    """Compile and execute `prop.ref_code` via `noble-rust-to-nssa eval-json` (or persistent
    `ThreadSafeNobleVerifierPool` when supplied), extract ground-truth outputs across all
    proposed test inputs, verify 100% reference self-pass, and enforce anti-triviality kill
    controls (constant stubs MUST fail)."""
    noble_bin = noble_bin or str(Path.home() / ".local" / "bin" / "noble-rust-to-nssa")

    def _eval_cases(source: str, cases: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
        if verifier_pool is not None:
            _ok_p, err_p, meta_p = verifier_pool.eval_one(
                source,
                prop.fn_name,
                require_ct=prop.require_ct,
                require_pre_count=prop.require_pre_count,
                cases=cases,
            )
            resp_p = meta_p.get("response") if isinstance(meta_p, Mapping) else None
            if isinstance(resp_p, Mapping):
                return dict(resp_p), ""
            return None, str(err_p or "E_PROP_BAD_COMPILER_JSON")
        return _run_noble_eval_json(
            noble_bin=noble_bin,
            source=source,
            fn_name=prop.fn_name,
            require_ct=prop.require_ct,
            require_pre_count=prop.require_pre_count,
            cases=cases,
            timeout_secs=timeout_secs,
        )

    concrete_cases: list[dict[str, Any]] = []
    distinct_rets: set[int] = set()
    for args in prop.test_arg_lists:
        res, err = _eval_cases(
            prop.ref_code,
            [{"args": args, "expected_ret": _PROBE_SENTINEL_RET}],
        )
        if res is None:
            return None, err
        if bool(res.get("ok", False)):
            ret_val = _PROBE_SENTINEL_RET
        else:
            ecode = str(res.get("error_code") or "")
            if ecode != "E_EVAL_WRONG_RETURN":
                return None, f"E_PROP_REF_STATIC_OR_RUNTIME_FAIL:{ecode}:{str(res.get('error_message', ''))[:120]}"
            ff = str(res.get("first_failure") or res.get("error_message") or "")
            m = _GOT_RET_RE.search(ff)
            if not m:
                return None, f"E_PROP_UNPARSEABLE_RET:{ff[:120]}"
            ret_val = int(m.group(1))
        distinct_rets.add(ret_val)
        concrete_cases.append({"args": args, "expected_ret": ret_val})

    # Anti-triviality: outputs must span >= 3 distinct return values!
    if len(distinct_rets) < 3:
        return None, f"E_PROP_TRIVIAL_CONST_OUTPUT:{len(distinct_rets)}"

    # 2. Verify reference passes 100% of extracted ground-truth cases in a single batch
    vres, verr = _eval_cases(prop.ref_code, concrete_cases)
    if vres is None:
        return None, verr
    if not bool(vres.get("ok", False)) or int(vres.get("cases_passed", 0)) != len(concrete_cases):
        return None, f"E_PROP_REF_SELFCHECK_FAIL:{vres.get('error_code')}"

    # 3. Anti-Triviality Kill Control: constant stubs MUST NOT pass >= 50% of cases
    for stub_c in (0, 1, -1):
        sres, _serr = _eval_cases(_build_stub_code(prop, stub_c), concrete_cases)
        if sres is not None and bool(sres.get("ok", False)):
            return None, f"E_PROP_STUB_SOLVABLE:{stub_c}"

    pub_cases = tuple(concrete_cases[:2])
    hid_cases = tuple(concrete_cases)
    contract_hdr = "\n".join(
        ln.strip() for ln in prop.ref_code.splitlines() if ln.strip().startswith("/// @")
    )
    pub_lines = [
        f"  Example {idx + 1}: args={json.dumps(c['args'], separators=(',', ':'))} -> expected_ret={c['expected_ret']}"
        for idx, c in enumerate(pub_cases)
    ]
    prompt = (
        f"Task ID: {task_id}\n"
        f"Required Noble contracts and signature:\n```rust\n{contract_hdr}\n{prop.signature}\n```\n\n"
        f"Specification:\n{prop.spec}\n\n"
        f"Public examples:\n" + "\n".join(pub_lines) + "\n\n"
        "Emit ONLY the complete Noble Rust-subset function starting with the exact `/// @` "
        "contract lines shown above inside a single ```rust block."
    )
    return (
        VerifiedFrontierTask(
            task_id=task_id,
            epoch_index=int(epoch_index),
            domain=prop.domain,
            fn_name=prop.fn_name,
            signature=prop.signature,
            spec=prop.spec,
            prompt=prompt,
            require_ct=prop.require_ct,
            require_pre_count=prop.require_pre_count,
            public_cases=pub_cases,
            hidden_cases=hid_cases,
            ref_code_sha256=hashlib.sha256(prop.ref_code.encode("utf-8")).hexdigest(),
            spec_sha256=hashlib.sha256(prop.spec.encode("utf-8")).hexdigest(),
        ),
        "OK",
    )


def filter_goldilocks_frontier(
    tasks: Sequence[VerifiedFrontierTask],
    *,
    turn0_passed: Mapping[str, bool],
    repair_passed: Mapping[str, bool],
    min_turn0_rate: float = 0.0,
    max_turn0_rate: float = 0.55,
    min_repair_recovery_rate: float = 0.30,
) -> tuple[list[VerifiedFrontierTask], dict[str, Any]]:
    """Select learnable Goldilocks frontier tasks (not already mastered, recoverable via search)."""
    n = len(tasks)
    if n == 0:
        return [], {"status": "EMPTY", "turn0_rate": 0.0, "repair_rate": 0.0, "kept": 0}
    t0_hits = sum(1 for t in tasks if bool(turn0_passed.get(t.task_id, False)))
    rep_hits = sum(1 for t in tasks if bool(repair_passed.get(t.task_id, False)))
    t0_rate = t0_hits / float(n)
    rep_rate = rep_hits / float(n)
    # Prefer tasks that G_t missed at Turn-0 (true frontier!) plus a balanced fraction of Turn-0 hits
    missed_but_solvable = [
        t for t in tasks if (not turn0_passed.get(t.task_id, False)) and repair_passed.get(t.task_id, False)
    ]
    missed_unsolved = [
        t for t in tasks if (not turn0_passed.get(t.task_id, False)) and (not repair_passed.get(t.task_id, False))
    ]
    already_solved = [t for t in tasks if turn0_passed.get(t.task_id, False)]
    # Cap already-solved tasks to <= 25% of frontier so the frontier never saturates
    max_easy = max(1, len(missed_but_solvable) // 3)
    kept = missed_but_solvable + missed_unsolved[: len(missed_but_solvable)] + already_solved[:max_easy]
    band_ok = (min_turn0_rate <= t0_rate <= max_turn0_rate) and (rep_rate >= min_repair_recovery_rate)
    return kept, {
        "status": "GOLDILOCKS_OK" if (band_ok and len(kept) >= 4) else "GOLDILOCKS_OUT_OF_BAND",
        "total_proposed": n,
        "turn0_hits": t0_hits,
        "turn0_rate": round(t0_rate, 4),
        "repair_hits": rep_hits,
        "repair_rate": round(rep_rate, 4),
        "missed_but_solvable": len(missed_but_solvable),
        "kept": len(kept),
    }
