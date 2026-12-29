"""Noble v3 Verified Systems Kernel RSI Benchmark (`Sprint 76: Nemotron-NobleV3-RSI`).

Four real-world Noble v3 Rust-subset -> `.nssa` systems kernel clusters (`K = 4` zero-label router):
  Cluster 0 (`ct_crypto`): Constant-Time Bitwise Crypto (`@ct public(...) secret(...)`, 0 branches)
    - Tier-1 (`noble_t1_ct_fold`): constant-time rolling keyed fold over `&[u8]`
    - Tier-2 (`noble_t2_ct_tag_select`): constant-time keyed fold + branchless tag match & select
  Cluster 1 (`wire_parse`): Hostile-Input Canonical Binary Protocol Parsers
    - Tier-1 (`noble_t1_tlv_frame`): single canonical binary TLV frame validator + payload checksum
    - Tier-2 (`noble_t2_tlv_stream`): multi-record canonical TLV stream validator + rolling checksum
  Cluster 2 (`tensor_quant`): Quantized ML Inference & Q16.16 Fixed-Point Kernels (Noble `v3-tensor`)
    - Tier-1 (`noble_t1_q4_dot`): branchless int8 x packed-int4 dot product + bias + symmetric clamp
    - Tier-2 (`noble_t2_q16_gemv_relu`): full Q16.16 floor-arithmetic-right-shift GEMV + guards + clamp
  Cluster 3 (`state_ledger`): Mutable StoreWorld `&mut [u8]` Kernels (`counter_ring` / `kv_slab`)
    - Tier-1 (`noble_t1_ring_commit`): bounds/credit-checked ring-buffer append with `u64`/`u32` LE I/O
    - Tier-2 (`noble_t2_slab_batch`): atomic two-pass transactional batch apply over 4-slot `u64` slab

Every candidate is verified LIVE by `OnixResearch/noble-lang` (`noble-rust-to-nssa eval-json`):
  1. Pure Rust-subset parser + strict signedness + raw-pointer/recursion rejection
  2. Static + concrete `@ct` constant-time side-channel checker & `@pre`/`@post` boundary precheck
  3. Canonical `.nssa` lowering + `noble-ssa-ast::parse_store_world_ssa` + branch budget check
  4. Independent `StoreWorldSsaProgram` interpreter across >= 16 boundary + randomized fuzz vectors
     checking BOTH exact `i64` return values AND post-call `&mut [u8]` buffer state.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import sleep_scale_tasks as sst  # noqa: E402

NOBLE_BIN = Path.home() / ".local" / "bin" / "noble-rust-to-nssa"

NOBLE_T1_FAMILIES: tuple[str, ...] = (
    "noble_t1_ct_fold",
    "noble_t1_tlv_frame",
    "noble_t1_q4_dot",
    "noble_t1_slab_op",
)

NOBLE_T2_FAMILIES: tuple[str, ...] = (
    "noble_t2_ct_tag_select",
    "noble_t2_tlv_stream",
    "noble_t2_q16_gemv_relu",
    "noble_t2_slab_batch",
)

NOBLE_OOD_FAMILIES: tuple[str, ...] = (
    "ss_oof_py_minmax_partition_k",
    "ss_oof_bv64_gray_window_opt",
)

NOBLE_V3_SYSTEM_PROMPT = (
    "You are an expert Noble v3 verified systems kernel engineer writing pure Noble Rust-subset kernels "
    "that transpile to canonical Noble SSA (`.nssa`).\n"
    "Response format (be concise — NO prose, ZERO `//` comments inside the body, emit ONLY one ```rust code block):\n"
    "Emit ONLY the complete function with the EXACT `/// @pre`, `/// @post`, and `/// @ct` doc comments requested by the task "
    "(do NOT invent extra `@pre`, `@post`, or `@ct` lines), then stop immediately.\n"
    "Noble Rust-subset compiler rules (strictly enforced by `noble-rust-to-nssa`):\n"
    "- Supported types: `u8`, `u32`, `u64`, `i64`, `bool`, `&[u8]`, `&mut [u8]` (NO raw pointers, NO `.as_ptr()`, NO `*`/`&` expressions, NO `match`, NO `usize`, NO arrays/structs/tuples, NO `.len()` or `.clamp()`).\n"
    "- Every `let` MUST have an initializer (`let mut rc: i64 = 0i64;`); uninitialized `let x: u64;` is a parse error. `if cond { a } else { b }` expressions are supported (for pure value expressions, NEVER `return` inside an `if`-expression).\n"
    "- Structured early `return <expr>;` inside `if`/`else`/`for` statements is supported natively (keep a final `return <expr>;` at the end).\n"
    "- Loops: ONLY bounded `for i in 0..limit { ... }` (NEVER write `while` or `loop` — they are rejected by Noble termination safety); `break;` is allowed inside `if cond { break; }`.\n"
    "- Literals & ops: suffix every integer literal (`0u64`, `1i64`, hex like `0xFFFF_0000_0000_0000u64`); NEVER mix `i64` and `u64` without explicit `as u64` / `as i64`; NO `/` or `%`; ONLY `wrapping_add`, `wrapping_sub`, `wrapping_mul`, `wrapping_neg`, `<<`, `>>`, `&`, `|`, `^`, `!` (NEVER `.wrapping_xor` — use `^`).\n"
    "- Buffer I/O helpers take the slice and any u64 offset (including dynamic offsets like `(slot & 3u64) << 3u64`): `read_u16_be(io, off)`, `read_u64_le(state, off)`, `write_u64_le(state, off, val)`.\n"
    "- Signed `i64 >> k` is FORBIDDEN; cast to `u64` first. For signed floor right shift by `16` (or `8`), use `let lsr: u64 = (scaled as u64) >> 16u64; let mut res: i64 = lsr as i64; if scaled < 0i64 { res = (lsr | 0xFFFF_0000_0000_0000u64) as i64; }` (or `0xFF00_0000_0000_0000u64` for `>> 8u64`).\n"
    "- Mask dynamic buffer indices to fit `@pre readable_const N B` (e.g. `buf[i & 31u64] as u64`).\n"
    "- When `/// @ct public(...) secret(...)` is required: ZERO `if` branches and ZERO buffer indices may depend on any secret parameter; build a 64-bit mask from a `0u64`/`1u64` bit via `let m: u64 = 0u64.wrapping_sub(cond_bit);` (or `cond_bit.wrapping_neg()`) and select via `(x & m) | (y & !m)`.\n"
    "Minimal valid Noble Rust-subset syntax example (single terminal `return rc;`, slice passed directly to helpers):\n"
    "```rust\n"
    "/// @pre writable_const 0 16\n"
    "/// @pre readable_const 1 16\n"
    "/// @pre arg_bounds 2 0 16\n"
    "pub fn example_kernel(state: &mut [u8], io: &[u8], n: u64) -> i64 {\n"
    "    let mut rc: i64 = -1i64;\n"
    "    if n >= 1u64 {\n"
    "        let mut acc: u64 = read_u64_le(state, 0u64);\n"
    "        for i in 0..n {\n"
    "            acc = acc.wrapping_add(io[i & 15u64] as u64);\n"
    "        }\n"
    "        write_u64_le(state, 0u64, acc);\n"
    "        rc = acc as i64;\n"
    "    }\n"
    "    return rc;\n"
    "}\n"
    "```"
)

_RE_RUST_FENCE = re.compile(r"```(?:rust|rs)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class NobleV3Spec:
    """Typed verifier contract for a Noble v3 Rust-subset -> `.nssa` kernel task."""

    fn_name: str
    require_ct: bool
    require_pre_count: int
    require_post_count: int
    max_nssa_stmts: int | None
    max_nssa_branches: int | None
    cases_json: tuple[dict[str, Any], ...]


_RE_LET_INIT = re.compile(
    r"^\s*let\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=;]+)?(?:=\s*[^;]+)?;\s*$"
)
_RE_FOR_LOOP = re.compile(r"^\s*for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+")


def strip_dead_shadowed_for_inits(code: str) -> str:
    """Drop dead `let [mut] <v> ...;` lines immediately shadowed by `for <v> in ... {`.

    Domain-agnostic Rust dead-code cleanup: when multi-turn repair converts a
    `let mut j: u64 = 0u64; while j < n { ... }` loop into `for j in 0..n { ... }`,
    it can leave the dead `let mut j: u64 = 0u64;` immediately above the `for` header.
    During SFT, that dead declaration primes the model's autoregressive prior to emit
    forbidden `while j < n` loops. Only drops the `let` line when `<v>` is shadowed by
    the immediately following `for <v>` and is never referenced after that `for` block.
    """
    lines = code.splitlines()
    drop: set[int] = set()
    n = len(lines)
    for i in range(n):
        m_let = _RE_LET_INIT.match(lines[i])
        if not m_let:
            continue
        var = m_let.group(1)
        var_re = re.compile(rf"\b{re.escape(var)}\b")
        j = i + 1
        m_for = None
        while j < n and (j - i) <= 8:
            st = lines[j].strip()
            if not st:
                j += 1
                continue
            cand_for = _RE_FOR_LOOP.match(lines[j])
            if cand_for and cand_for.group(1) == var:
                m_for = cand_for
                break
            if "{" in st or "}" in st or var_re.search(st):
                break
            j += 1
        if m_for is None:
            continue
        # Rust evaluates the `for` iterator expression BEFORE shadowing `var`, so
        # preserve `let mut j = n; for j in 0..j { ... }`!
        for_rhs = lines[j].split(" in ", 1)[1]
        if var_re.search(for_rhs):
            continue
        # Find closing brace of the `for` block to check post-loop references.
        depth = 0
        opened = False
        end_k = n
        for k in range(j, n):
            for ch in lines[k]:
                if ch == "{":
                    depth += 1
                    opened = True
                elif ch == "}":
                    depth -= 1
            if opened and depth <= 0:
                end_k = k + 1
                break
        if not opened or end_k > n:
            continue
        rest = "\n".join(lines[end_k:])
        if not re.search(rf"\b{re.escape(var)}\b", rest):
            drop.add(i)
    if not drop:
        return code
    return "\n".join(line for idx, line in enumerate(lines) if idx not in drop)


def extract_noble_rust_solution(raw_text: str) -> str:
    """Extract the Noble Rust-subset function from a model completion."""
    text = raw_text.strip()
    matches = _RE_RUST_FENCE.findall(text)
    if matches:
        for blk in matches:
            if "pub fn " in blk or "fn " in blk:
                return blk.strip()
        return matches[0].strip()
    idx = text.find("/// @")
    if idx != -1:
        return text[idx:].strip()
    idx2 = text.find("pub fn ")
    if idx2 != -1:
        return text[idx2:].strip()
    return text


def _build_noble_eval_request(src: str, noble_spec: NobleV3Spec) -> dict[str, Any]:
    return {
        "source": src,
        "expected_fn": noble_spec.fn_name,
        "require_ct": noble_spec.require_ct,
        "require_pre_count": noble_spec.require_pre_count,
        "require_post_count": noble_spec.require_post_count,
        "max_nssa_stmts": noble_spec.max_nssa_stmts,
        "max_nssa_branches": noble_spec.max_nssa_branches,
        "cases": list(noble_spec.cases_json),
    }


def _parse_noble_eval_response(resp: dict[str, Any], noble_spec: NobleV3Spec) -> sst.PyVerifyResult:
    total = len(noble_spec.cases_json)
    if bool(resp.get("ok")):
        return sst.PyVerifyResult(
            ok=True,
            err_code="OK",
            passed_cases=int(resp.get("cases_passed", total)),
            total_cases=int(resp.get("cases_total", total)),
            first_failure_feedback="",
        )
    err_code = str(resp.get("error_code") or "E_NOBLE_FAIL")
    parts: list[str] = []
    line = int(resp.get("line") or 0)
    col = int(resp.get("column") or 0)
    loc = f"line {line}:{col}: " if line > 0 and col > 0 else (f"line {line}: " if line > 0 else "")
    msg = str(resp.get("error_message") or resp.get("first_failure") or "verification failed")
    parts.append(f"{loc}{msg}")
    fail_idx = int(resp.get("cases_passed", 0))
    if err_code in ("E_EVAL_WRONG_RETURN", "E_EVAL_WRONG_BUFFER", "E_EVAL_TRAP") and 0 <= fail_idx < len(noble_spec.cases_json):
        fcase = noble_spec.cases_json[fail_idx]
        arg_descs: list[str] = []
        for a in fcase.get("args", ()):
            if "buf" in a:
                b = a["buf"]
                head = ",".join(str(x) for x in b[:16])
                arg_descs.append(f"buf({len(b)})=[{head}{'...' if len(b) > 16 else ''}]")
            elif "u64" in a:
                arg_descs.append(f"{a['u64']}u64")
            elif "scalar" in a:
                arg_descs.append(f"{a['scalar']}i64")
            elif "i64" in a:
                arg_descs.append(f"{a['i64']}i64")
        parts.append(f"failing_case_args=({', '.join(arg_descs)})")
    if resp.get("counterexample"):
        parts.append(f"counterexample: {resp['counterexample']}")
    if resp.get("hint"):
        parts.append(f"hint: {resp['hint']}")
    return sst.PyVerifyResult(
        ok=False,
        err_code=err_code,
        passed_cases=fail_idx,
        total_cases=int(resp.get("cases_total", total)),
        first_failure_feedback=" | ".join(parts)[:1000],
    )


def verify_noble_solution(
    raw_text: str,
    *,
    noble_spec: NobleV3Spec,
    binary: Path = NOBLE_BIN,
) -> sst.PyVerifyResult:
    """Verify a candidate Noble Rust-subset kernel via `noble-rust-to-nssa eval-json`."""
    total = len(noble_spec.cases_json)
    src = extract_noble_rust_solution(raw_text)
    if not src or ("pub fn " not in src and "fn " not in src):
        return sst.PyVerifyResult(
            ok=False,
            err_code="E_NOBLE_EXTRACT",
            passed_cases=0,
            total_cases=total,
            first_failure_feedback=(
                f"Could not extract a `pub fn {noble_spec.fn_name}(...) -> i64` implementation. "
                "Emit ONLY the complete Rust function (with `/// @pre`/`/// @post`/`/// @ct` comments) inside one ```rust block."
            ),
        )
    req_payload = _build_noble_eval_request(src, noble_spec)
    try:
        proc = subprocess.run(
            [str(binary), "eval-json"],
            input=json.dumps(req_payload),
            text=True,
            capture_output=True,
            timeout=10.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return sst.PyVerifyResult(
            ok=False,
            err_code="E_NOBLE_TIMEOUT",
            passed_cases=0,
            total_cases=total,
            first_failure_feedback="noble-rust-to-nssa eval-json timed out (>10s).",
        )
    except OSError as exc:
        return sst.PyVerifyResult(
            ok=False,
            err_code="E_NOBLE_EXEC",
            passed_cases=0,
            total_cases=total,
            first_failure_feedback=f"Failed to invoke {binary}: {exc}",
        )
    if proc.returncode != 0:
        return sst.PyVerifyResult(
            ok=False,
            err_code="E_NOBLE_CLI_ERR",
            passed_cases=0,
            total_cases=total,
            first_failure_feedback=(proc.stderr or proc.stdout or f"exit={proc.returncode}")[:600],
        )
    try:
        resp = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return sst.PyVerifyResult(
            ok=False,
            err_code="E_NOBLE_JSON",
            passed_cases=0,
            total_cases=total,
            first_failure_feedback=f"Malformed eval-json stdout: {exc}",
        )
    return _parse_noble_eval_response(resp, noble_spec)


def verify_noble_batch_fast(
    items: Sequence[tuple[str, NobleV3Spec]],
    *,
    max_workers: int = 12,
    binary: Path = NOBLE_BIN,
) -> list[sst.PyVerifyResult]:
    """Verify a batch of Noble v3 Rust-subset candidates in ONE parallel `eval-batch` process."""
    if not items:
        return []
    out: list[sst.PyVerifyResult | None] = [None] * len(items)
    batch_indices: list[int] = []
    batch_reqs: list[dict[str, Any]] = []

    for idx, (raw_text, noble_spec) in enumerate(items):
        total = len(noble_spec.cases_json)
        src = extract_noble_rust_solution(raw_text)
        if not src or ("pub fn " not in src and "fn " not in src):
            out[idx] = sst.PyVerifyResult(
                ok=False,
                err_code="E_NOBLE_EXTRACT",
                passed_cases=0,
                total_cases=total,
                first_failure_feedback=(
                    f"Could not extract a `pub fn {noble_spec.fn_name}(...) -> i64` implementation. "
                    "Emit ONLY the complete Rust function (with `/// @pre`/`/// @post`/`/// @ct` comments) inside one ```rust block."
                ),
            )
            continue
        batch_indices.append(idx)
        batch_reqs.append(_build_noble_eval_request(src, noble_spec))

    if batch_reqs:
        workers = max(1, min(max_workers, len(batch_reqs)))
        ndjson = "\n".join(json.dumps(r, separators=(",", ":")) for r in batch_reqs) + "\n"
        timeout_secs = max(30.0, 2.0 * len(batch_reqs))
        proc = subprocess.run(
            [str(binary), "eval-batch", "--jobs", str(workers)],
            input=ndjson,
            text=True,
            capture_output=True,
            timeout=timeout_secs,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"noble-rust-to-nssa eval-batch failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:400]}"
            )
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        if len(lines) != len(batch_reqs):
            raise RuntimeError(
                f"noble-rust-to-nssa eval-batch row mismatch: expected {len(batch_reqs)}, got {len(lines)}"
            )
        for pos, line in enumerate(lines):
            idx = batch_indices[pos]
            resp = json.loads(line)
            out[idx] = _parse_noble_eval_response(resp, items[idx][1])

    assert all(r is not None for r in out)
    return [r for r in out if r is not None]


def _u64(x: int) -> int:
    return x & 0xFFFF_FFFF_FFFF_FFFF


def _s64(x: int) -> int:
    v = x & 0xFFFF_FFFF_FFFF_FFFF
    return v - (1 << 64) if v >= (1 << 63) else v


def _rotl64(x: int, r: int) -> int:
    x = _u64(x)
    return _u64((x << r) | (x >> (64 - r)))


# =============================================================================
# Cluster 0 (`ct_crypto`): Constant-Time Bitwise Crypto (0 branches, @ct)
# =============================================================================


def _gen_noble_t1_ct_fold(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    iv = rng.randint(0x1001, 0xFFFF)
    mul_k = rng.randrange(3, 511, 2)
    rot = rng.randint(1, 7)
    rshift = 64 - rot
    xor_c = rng.randint(1, 255)
    add_odd = rng.randint(17, 409)
    add_even = rng.randint(411, 997)
    out_mask = rng.choice([0xFFFF, 0x3FFFF, 0x7FFFF, 0xFFFFF])

    def _ref(key: list[int], length: int, seed: int) -> int:
        acc = _u64(seed ^ iv)
        for i in range(length):
            b = (key[i & 31] ^ xor_c) & 0xFF
            rot_a = _rotl64(acc, rot)
            delta = add_odd if (b & 1) == 1 else add_even
            acc = _u64(rot_a + _u64(b * mul_k) + delta)
        return acc & out_mask

    cases_json: list[dict[str, Any]] = []
    pub_examples: list[tuple[tuple[Any, ...], Any]] = []
    raw_vectors: list[tuple[list[int], int, int]] = [
        ([0] * 32, 0, 0),
        ([1, 2, 3, 4] + [0] * 28, 4, 17),
        ([0xFF] * 32, 32, 0x1234_5678),
    ]
    for _ in range(15):
        buf = [rng.randint(0, 255) for _ in range(32)]
        ln = rng.randint(0, 32)
        sd = rng.randint(0, 0xFFFF_FFFF)
        raw_vectors.append((buf, ln, sd))
    for idx, (buf, ln, sd) in enumerate(raw_vectors):
        exp = _ref(buf, ln, sd)
        cases_json.append(
            {
                "args": [{"buf": buf}, {"u64": ln}, {"u64": sd}],
                "expected_ret": exp,
            }
        )
        if idx < 2:
            pub_examples.append(((buf[:8], ln, sd), exp))

    ref_code = (
        "/// @pre readable_const 0 32\n"
        "/// @pre arg_bounds 1 0 32\n"
        "/// @post ret >= 0\n"
        "/// @ct public(len) secret(key, seed)\n"
        "pub fn noble_ct_fold(key: &[u8], len: u64, seed: u64) -> i64 {\n"
        f"    let mut acc: u64 = seed ^ {iv}u64;\n"
        "    for i in 0..len {\n"
        f"        let b: u64 = (key[i & 31u64] as u64) ^ {xor_c}u64;\n"
        "        let odd: u64 = b & 1u64;\n"
        "        let odd_m: u64 = 0u64.wrapping_sub(odd);\n"
        "        let even_m: u64 = 0u64.wrapping_sub(1u64 ^ odd);\n"
        f"        let delta: u64 = ({add_odd}u64 & odd_m) | ({add_even}u64 & even_m);\n"
        f"        let rot_a: u64 = (acc << {rot}u64) | (acc >> {rshift}u64);\n"
        f"        acc = rot_a.wrapping_add(b.wrapping_mul({mul_k}u64)).wrapping_add(delta);\n"
        "    }\n"
        f"    return (acc & {out_mask}u64) as i64;\n"
        "}"
    )
    stub_code = (
        "/// @pre readable_const 0 32\n"
        "/// @pre arg_bounds 1 0 32\n"
        "/// @post ret >= 0\n"
        "/// @ct public(len) secret(key, seed)\n"
        "pub fn noble_ct_fold(key: &[u8], len: u64, seed: u64) -> i64 {\n"
        "    return 0i64;\n"
        "}"
    )
    spec = NobleV3Spec(
        fn_name="noble_ct_fold",
        require_ct=True,
        require_pre_count=2,
        require_post_count=1,
        max_nssa_stmts=128,
        max_nssa_branches=0,
        cases_json=tuple(cases_json),
    )
    stmt = (
        "Implement a STRICTLY BRANCHLESS constant-time Noble v3 Rust-subset kernel `noble_ct_fold(key: &[u8], len: u64, seed: u64) -> i64` "
        "with ZERO conditional branches (`if` is forbidden; `max_nssa_branches = 0`) and exact required contracts:\n"
        "  `/// @pre readable_const 0 32`\n"
        "  `/// @pre arg_bounds 1 0 32`\n"
        "  `/// @post ret >= 0`\n"
        "  `/// @ct public(len) secret(key, seed)`\n"
        "Algorithm:\n"
        f"1. Initialize `acc: u64 = seed ^ {iv}u64`.\n"
        "2. For `i` in `0..len`:\n"
        f"   - Load byte `b = (key[i & 31u64] as u64) ^ {xor_c}u64`.\n"
        f"   - Branchlessly select `delta = {add_odd}u64` if `(b & 1u64) == 1u64` else `{add_even}u64` using pure bitmasking (NO `if`).\n"
        f"   - Left-rotate `acc` by `{rot}` bits (`(acc << {rot}u64) | (acc >> {rshift}u64)`).\n"
        f"   - Update `acc = rot_a.wrapping_add(b.wrapping_mul({mul_k}u64)).wrapping_add(delta)`.\n"
        f"3. Return `(acc & {out_mask}u64) as i64`."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="noble_t1_ct_fold",
        domain="noble_rust",
        tier=tier,
        fn_name="noble_ct_fold",
        signature="pub fn noble_ct_fold(key: &[u8], len: u64, seed: u64) -> i64",
        problem_statement=stmt,
        public_examples=tuple(pub_examples),
        test_cases=tuple((tuple(c["args"]), c["expected_ret"]) for c in cases_json),
        reference_code=ref_code,
        stub_code=stub_code,
        semantic_fingerprint=sst._fingerprint(
            "noble_t1_ct_fold",
            {"iv": iv, "mul_k": mul_k, "rot": rot, "xor_c": xor_c, "add_odd": add_odd, "add_even": add_even, "out_mask": out_mask},
        ),
        noble_spec=spec,
    )


def _gen_noble_t2_ct_tag_select(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    iv = rng.randint(0x2001, 0xFFFF)
    mul_k = rng.randrange(5, 511, 2)
    rot = rng.randint(1, 7)
    rshift = 64 - rot
    xor_c = rng.randint(1, 255)
    tag_mask = rng.choice([0xFFFF, 0x3FFFF, 0xFFFFF])
    ok_val = rng.randint(100, 9999)
    err_val = rng.randint(10000, 19999)

    def _ref(key: list[int], msg: list[int], length: int, expected_tag: int) -> int:
        acc = _u64(iv)
        for i in range(length):
            b = ((msg[i & 31] ^ key[i & 31]) ^ xor_c) & 0xFF
            rot_a = _rotl64(acc, rot)
            acc = _u64(rot_a + _u64(b * mul_k))
        tag = acc & tag_mask
        return ok_val if tag == (expected_tag & tag_mask) else err_val

    def _tag_only(key: list[int], msg: list[int], length: int) -> int:
        acc = _u64(iv)
        for i in range(length):
            b = ((msg[i & 31] ^ key[i & 31]) ^ xor_c) & 0xFF
            rot_a = _rotl64(acc, rot)
            acc = _u64(rot_a + _u64(b * mul_k))
        return acc & tag_mask

    cases_json: list[dict[str, Any]] = []
    pub_examples: list[tuple[tuple[Any, ...], Any]] = []
    for idx in range(20):
        key = [rng.randint(0, 255) for _ in range(32)]
        msg = [rng.randint(0, 255) for _ in range(32)]
        ln = 0 if idx == 0 else (32 if idx == 1 else rng.randint(1, 32))
        true_tag = _tag_only(key, msg, ln)
        if idx % 2 == 0:
            # Exact match (possibly with noisy upper bits above tag_mask)
            exp_tag = true_tag | ((rng.randint(0, 15) << 24) if idx > 0 else 0)
        else:
            # 1-bit flip mismatch
            exp_tag = true_tag ^ (1 << (idx % 16))
        exp = _ref(key, msg, ln, exp_tag)
        cases_json.append(
            {
                "args": [{"buf": key}, {"buf": msg}, {"u64": ln}, {"u64": exp_tag}],
                "expected_ret": exp,
            }
        )
        if idx < 2:
            pub_examples.append(((key[:4], msg[:4], ln, exp_tag), exp))

    ref_code = (
        "/// @pre readable_const 0 32\n"
        "/// @pre readable_const 1 32\n"
        "/// @pre arg_bounds 2 0 32\n"
        "/// @post ret >= 0\n"
        "/// @ct public(len) secret(key, msg, expected_tag)\n"
        "pub fn noble_ct_tag_select(key: &[u8], msg: &[u8], len: u64, expected_tag: u64) -> i64 {\n"
        f"    let mut acc: u64 = {iv}u64;\n"
        "    for i in 0..len {\n"
        f"        let b: u64 = ((msg[i & 31u64] as u64) ^ (key[i & 31u64] as u64)) ^ {xor_c}u64;\n"
        f"        let rot_a: u64 = (acc << {rot}u64) | (acc >> {rshift}u64);\n"
        f"        acc = rot_a.wrapping_add(b.wrapping_mul({mul_k}u64));\n"
        "    }\n"
        f"    let tag: u64 = acc & {tag_mask}u64;\n"
        f"    let diff: u64 = tag ^ (expected_tag & {tag_mask}u64);\n"
        "    let nz: u64 = (diff | 0u64.wrapping_sub(diff)) >> 63u64;\n"
        "    let is_eq: u64 = 1u64 ^ nz;\n"
        "    let eq_mask: u64 = 0u64.wrapping_sub(is_eq);\n"
        "    let ne_mask: u64 = 0u64.wrapping_sub(nz);\n"
        f"    let out: u64 = ({ok_val}u64 & eq_mask) | ({err_val}u64 & ne_mask);\n"
        "    return out as i64;\n"
        "}"
    )
    stub_code = (
        "/// @pre readable_const 0 32\n"
        "/// @pre readable_const 1 32\n"
        "/// @pre arg_bounds 2 0 32\n"
        "/// @post ret >= 0\n"
        "/// @ct public(len) secret(key, msg, expected_tag)\n"
        "pub fn noble_ct_tag_select(key: &[u8], msg: &[u8], len: u64, expected_tag: u64) -> i64 {\n"
        f"    return {err_val}i64;\n"
        "}"
    )
    spec = NobleV3Spec(
        fn_name="noble_ct_tag_select",
        require_ct=True,
        require_pre_count=3,
        require_post_count=1,
        max_nssa_stmts=128,
        max_nssa_branches=0,
        cases_json=tuple(cases_json),
    )
    stmt = (
        "Implement a STRICTLY BRANCHLESS constant-time Noble v3 authenticated tag-verification kernel "
        "`noble_ct_tag_select(key: &[u8], msg: &[u8], len: u64, expected_tag: u64) -> i64`.\n"
        "ZERO `if` statements allowed (`max_nssa_branches = 0`; any secret-dependent branch fails `@ct`).\n"
        "Required contracts:\n"
        "  `/// @pre readable_const 0 32`\n"
        "  `/// @pre readable_const 1 32`\n"
        "  `/// @pre arg_bounds 2 0 32`\n"
        "  `/// @post ret >= 0`\n"
        "  `/// @ct public(len) secret(key, msg, expected_tag)`\n"
        "Algorithm:\n"
        f"1. Initialize `acc: u64 = {iv}u64`.\n"
        "2. For `i` in `0..len`:\n"
        f"   - `b = ((msg[i & 31u64] as u64) ^ (key[i & 31u64] as u64)) ^ {xor_c}u64`.\n"
        f"   - `rot_a = (acc << {rot}u64) | (acc >> {rshift}u64)`.\n"
        f"   - `acc = rot_a.wrapping_add(b.wrapping_mul({mul_k}u64))`.\n"
        f"3. Compute `tag = acc & {tag_mask}u64` and compare branchlessly against `expected_tag & {tag_mask}u64`.\n"
        f"4. Return `{ok_val}i64` if equal, else `{err_val}i64`, using pure branchless bitmasking (NO `if`)."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="noble_t2_ct_tag_select",
        domain="noble_rust",
        tier=tier,
        fn_name="noble_ct_tag_select",
        signature="pub fn noble_ct_tag_select(key: &[u8], msg: &[u8], len: u64, expected_tag: u64) -> i64",
        problem_statement=stmt,
        public_examples=tuple(pub_examples),
        test_cases=tuple((tuple(c["args"]), c["expected_ret"]) for c in cases_json),
        reference_code=ref_code,
        stub_code=stub_code,
        semantic_fingerprint=sst._fingerprint(
            "noble_t2_ct_tag_select",
            {"iv": iv, "mul_k": mul_k, "rot": rot, "xor_c": xor_c, "tag_mask": tag_mask, "ok_val": ok_val, "err_val": err_val},
        ),
        noble_spec=spec,
    )


# =============================================================================
# Cluster 1 (`wire_parse`): Hostile-Input Canonical Binary Protocol Parsers
# =============================================================================


def _gen_noble_t1_tlv_frame(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    magic = rng.randint(0xA0, 0xFE)
    bad_mask = rng.choice([0x80, 0xC0, 0xE0, 0xF0])
    min_pay = rng.randint(1, 4)
    max_pay = rng.randint(16, 40)
    xor_salt = rng.randint(1, 255)
    err_short = -rng.randint(1, 3)
    err_magic = -rng.randint(10, 15)
    err_flags = -rng.randint(20, 25)
    err_len = -rng.randint(30, 35)
    err_chk = -rng.randint(40, 45)

    def _ref(io: list[int], length: int) -> int:
        if length < 5:
            return err_short
        if io[0] != magic:
            return err_magic
        if (io[1] & bad_mask) != 0:
            return err_flags
        plen = (io[2] << 8) | io[3]
        if plen < min_pay or plen > max_pay or (5 + plen) != length:
            return err_len
        acc = 0
        chk = io[1] ^ xor_salt
        for i in range(plen):
            b = io[(4 + i) & 63]
            chk = (chk + b) & 0xFF
            acc += (b ^ xor_salt) & 0xFF
        if io[(4 + plen) & 63] != chk:
            return err_chk
        return acc

    def _pad64(raw: list[int]) -> list[int]:
        return (raw + [0] * 64)[:64]

    def _mk_valid(flags: int, pay: list[int], corrupt_chk: bool = False) -> tuple[list[int], int]:
        plen = len(pay)
        chk = (flags ^ xor_salt) & 0xFF
        for b in pay:
            chk = (chk + b) & 0xFF
        if corrupt_chk:
            chk ^= 1
        raw = [magic, flags, (plen >> 8) & 0xFF, plen & 0xFF] + pay + [chk]
        return _pad64(raw), len(raw)

    raw_cases: list[tuple[list[int], int]] = [
        (_pad64([magic, 0, 0, 0]), 4),  # short
        (_pad64([magic ^ 1, 0, 0, min_pay] + [7] * min_pay + [0]), 5 + min_pay),  # bad magic
        (_pad64([magic, bad_mask, 0, min_pay] + [7] * min_pay + [0]), 5 + min_pay),  # bad flags
        (_pad64([magic, 0, 0, min_pay] + [7] * (min_pay + 1) + [0]), 5 + min_pay + 1),  # trailing byte
        (_pad64([magic, 0, 0, 0, 0]), 5),  # plen < min_pay
        (_pad64([magic, 0, 0, max_pay + 1] + [1] * (max_pay + 1) + [0]), 5 + max_pay + 1),  # plen > max_pay
        _mk_valid(0, [rng.randint(0, 255) for _ in range(min_pay)], corrupt_chk=True),  # bad checksum!
        _mk_valid(0, [rng.randint(0, 255) for _ in range(min_pay)], corrupt_chk=False),  # valid min
        _mk_valid((~bad_mask) & 0xFF, [rng.randint(0, 255) for _ in range(max_pay)], corrupt_chk=False),  # valid max
    ]
    for idx_r in range(11):
        plen = rng.randint(min_pay, max_pay)
        flags = rng.randint(0, 255) & (~bad_mask & 0xFF)
        pay = [rng.randint(0, 255) for _ in range(plen)]
        raw_cases.append(_mk_valid(flags, pay, corrupt_chk=(idx_r == 3)))

    cases_json: list[dict[str, Any]] = []
    pub_examples: list[tuple[tuple[Any, ...], Any]] = []
    for idx, (buf, ln) in enumerate(raw_cases):
        exp = _ref(buf, ln)
        cases_json.append({"args": [{"buf": buf}, {"u64": ln}], "expected_ret": exp})
        if idx in (6, 7):
            pub_examples.append(((buf[:ln], ln), exp))

    ref_code = (
        "/// @pre readable_const 0 64\n"
        "/// @pre arg_bounds 1 0 64\n"
        "pub fn noble_tlv_frame(io: &[u8], len: u64) -> i64 {\n"
        "    if len < 5u64 {\n"
        f"        return {err_short}i64;\n"
        "    }\n"
        f"    if (io[0u64] as u64) != {magic}u64 {{\n"
        f"        return {err_magic}i64;\n"
        "    }\n"
        "    let flags: u64 = io[1u64] as u64;\n"
        f"    if (flags & {bad_mask}u64) != 0u64 {{\n"
        f"        return {err_flags}i64;\n"
        "    }\n"
        "    let plen: u64 = read_u16_be(io, 2u64);\n"
        f"    if plen < {min_pay}u64 || plen > {max_pay}u64 || plen.wrapping_add(5u64) != len {{\n"
        f"        return {err_len}i64;\n"
        "    }\n"
        "    let mut acc: u64 = 0u64;\n"
        f"    let mut chk: u64 = (flags ^ {xor_salt}u64) & 255u64;\n"
        "    for i in 0..plen {\n"
        "        let raw_b: u64 = io[i.wrapping_add(4u64) & 63u64] as u64;\n"
        "        chk = chk.wrapping_add(raw_b) & 255u64;\n"
        f"        acc = acc.wrapping_add(raw_b ^ {xor_salt}u64);\n"
        "    }\n"
        "    let wire_chk: u64 = io[plen.wrapping_add(4u64) & 63u64] as u64;\n"
        "    if wire_chk != chk {\n"
        f"        return {err_chk}i64;\n"
        "    }\n"
        "    return acc as i64;\n"
        "}"
    )
    stub_code = (
        "/// @pre readable_const 0 64\n"
        "/// @pre arg_bounds 1 0 64\n"
        "pub fn noble_tlv_frame(io: &[u8], len: u64) -> i64 {\n"
        f"    return {err_short}i64;\n"
        "}"
    )
    spec = NobleV3Spec(
        fn_name="noble_tlv_frame",
        require_ct=False,
        require_pre_count=2,
        require_post_count=0,
        max_nssa_stmts=192,
        max_nssa_branches=None,
        cases_json=tuple(cases_json),
    )
    stmt = (
        "Implement a hostile-input canonical binary frame validator `noble_tlv_frame(io: &[u8], len: u64) -> i64`.\n"
        "Required contracts:\n"
        "  `/// @pre readable_const 0 64`\n"
        "  `/// @pre arg_bounds 1 0 64`\n"
        "Wire format: `[magic, flags, plen_hi, plen_lo, payload[plen], chk]` (total `5 + plen` bytes).\n"
        "Validation rules (checked strictly in order):\n"
        f"1. If `len < 5`, return `{err_short}`.\n"
        f"2. If `io[0] != {magic}`, return `{err_magic}`.\n"
        f"3. Let `flags = io[1] as u64`. If `(flags & {bad_mask}) != 0`, return `{err_flags}`.\n"
        f"4. Parse big-endian u16 `plen = read_u16_be(io, 2u64)`. If `plen < {min_pay}` or `plen > {max_pay}` or `5 + plen != len`, return `{err_len}`.\n"
        f"5. Loop `for i in 0..plen` (NEVER `while`): accumulate `chk = (chk + raw_b) & 255u64` starting from `chk = (flags ^ {xor_salt}u64) & 255u64`, "
        f"and `acc += (raw_b ^ {xor_salt}u64)` where `raw_b = io[(4u64 + i) & 63u64] as u64`.\n"
        f"6. If `io[(4u64 + plen) & 63u64] as u64 != chk`, return `{err_chk}`; otherwise return `acc as i64`."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="noble_t1_tlv_frame",
        domain="noble_rust",
        tier=tier,
        fn_name="noble_tlv_frame",
        signature="pub fn noble_tlv_frame(io: &[u8], len: u64) -> i64",
        problem_statement=stmt,
        public_examples=tuple(pub_examples),
        test_cases=tuple((tuple(c["args"]), c["expected_ret"]) for c in cases_json),
        reference_code=ref_code,
        stub_code=stub_code,
        semantic_fingerprint=sst._fingerprint(
            "noble_t1_tlv_frame",
            {
                "magic": magic,
                "bad_mask": bad_mask,
                "min_pay": min_pay,
                "max_pay": max_pay,
                "xor_salt": xor_salt,
                "errs": [err_short, err_magic, err_flags, err_len, err_chk],
            },
        ),
        noble_spec=spec,
    )


def _gen_noble_t2_tlv_stream(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    magic = rng.randint(0x81, 0xFE)
    version = rng.randint(1, 7)
    tag_lo = rng.randint(1, 8)
    tag_hi = tag_lo + rng.randint(6, 20)
    min_rlen = rng.randint(1, 2)
    max_rlen = rng.randint(8, 18)
    max_recs = rng.randint(4, 8)
    mul_k = rng.randrange(3, 63, 2)
    err_hdr = -1
    err_magic = -2
    err_ver = -3
    err_tag = -4
    err_rlen = -5
    err_trunc = -6
    err_count = -7

    def _ref(io: list[int], length: int) -> int:
        if length < 2:
            return err_hdr
        if io[0] != magic:
            return err_magic
        if io[1] != version:
            return err_ver
        off = 2
        recs = 0
        acc = 0
        while off < length:
            if off + 2 > length:
                return err_trunc
            tag = io[off]
            rlen = io[off + 1]
            off += 2
            if tag < tag_lo or tag > tag_hi:
                return err_tag
            if rlen < min_rlen or rlen > max_rlen:
                return err_rlen
            if off + rlen > length:
                return err_trunc
            recs += 1
            if recs > max_recs:
                return err_count
            for j in range(rlen):
                b = io[(off + j) & 127] ^ tag
                acc = _u64(acc * mul_k + b)
            off += rlen
        if recs == 0:
            return err_count
        return acc & 0x7FFF_FFFF

    def _pad128(raw: list[int]) -> list[int]:
        return (raw + [0] * 128)[:128]

    def _mk_stream(n_recs: int) -> list[int]:
        out = [magic, version]
        for _ in range(n_recs):
            t = rng.randint(tag_lo, tag_hi)
            rl = rng.randint(min_rlen, min(max_rlen, 10))
            out.extend([t, rl] + [rng.randint(0, 255) for _ in range(rl)])
        return out

    raw_cases: list[tuple[list[int], int]] = [
        (_pad128([magic]), 1),  # err_hdr
        (_pad128([magic ^ 1, version, tag_lo, min_rlen] + [1] * min_rlen), 4 + min_rlen),  # err_magic
        (_pad128([magic, version ^ 1, tag_lo, min_rlen] + [1] * min_rlen), 4 + min_rlen),  # err_ver
        (_pad128([magic, version]), 2),  # 0 records -> err_count
        (_pad128([magic, version, tag_lo]), 3),  # truncated record header -> err_trunc
        (_pad128([magic, version, tag_hi + 1, min_rlen] + [1] * min_rlen), 4 + min_rlen),  # err_tag
        (_pad128([magic, version, tag_lo, 0]), 4),  # rlen < min_rlen -> err_rlen
        (_pad128([magic, version, tag_lo, max_rlen + 1] + [1] * (max_rlen + 1)), 4 + max_rlen + 1),  # err_rlen
        (_pad128([magic, version, tag_lo, min_rlen + 2] + [1] * min_rlen), 4 + min_rlen),  # truncated payload -> err_trunc
    ]
    over = _mk_stream(max_recs + 1)
    if len(over) <= 128:
        raw_cases.append((_pad128(over), len(over)))  # err_count
    for _ in range(12):
        s = _mk_stream(rng.randint(1, max_recs))
        if len(s) <= 128:
            raw_cases.append((_pad128(s), len(s)))

    cases_json: list[dict[str, Any]] = []
    pub_examples: list[tuple[tuple[Any, ...], Any]] = []
    for idx, (buf, ln) in enumerate(raw_cases):
        exp = _ref(buf, ln)
        cases_json.append({"args": [{"buf": buf}, {"u64": ln}], "expected_ret": exp})
        if idx in (5, len(raw_cases) - 1):
            pub_examples.append(((buf[: min(ln, 20)], ln), exp))

    ref_code = (
        "/// @pre readable_const 0 128\n"
        "/// @pre arg_bounds 1 0 128\n"
        "pub fn noble_tlv_stream(io: &[u8], len: u64) -> i64 {\n"
        "    let mut rc: i64 = -1i64;\n"
        "    if len >= 2u64 {\n"
        f"        if (io[0u64] as u64) != {magic}u64 {{\n"
        "            rc = -2i64;\n"
        f"        }} else if (io[1u64] as u64) != {version}u64 {{\n"
        "            rc = -3i64;\n"
        "        } else {\n"
        "            let mut off: u64 = 2u64;\n"
        "            let mut recs: u64 = 0u64;\n"
        "            let mut acc: u64 = 0u64;\n"
        "            let mut err: i64 = 0i64;\n"
        "            for _step in 0..32u64 {\n"
        "                if off >= len || err != 0i64 {\n"
        "                    break;\n"
        "                }\n"
        "                if off.wrapping_add(2u64) > len {\n"
        "                    err = -6i64;\n"
        "                } else {\n"
        "                    let tag: u64 = io[off & 127u64] as u64;\n"
        "                    let rlen: u64 = io[off.wrapping_add(1u64) & 127u64] as u64;\n"
        "                    off = off.wrapping_add(2u64);\n"
        f"                    if tag < {tag_lo}u64 || tag > {tag_hi}u64 {{\n"
        "                        err = -4i64;\n"
        f"                    }} else if rlen < {min_rlen}u64 || rlen > {max_rlen}u64 {{\n"
        "                        err = -5i64;\n"
        "                    } else if off.wrapping_add(rlen) > len {\n"
        "                        err = -6i64;\n"
        "                    } else {\n"
        "                        recs = recs.wrapping_add(1u64);\n"
        f"                        if recs > {max_recs}u64 {{\n"
        "                            err = -7i64;\n"
        "                        } else {\n"
        "                            for j in 0..rlen {\n"
        "                                let b: u64 = (io[off.wrapping_add(j) & 127u64] as u64) ^ tag;\n"
        f"                                acc = acc.wrapping_mul({mul_k}u64).wrapping_add(b);\n"
        "                            }\n"
        "                            off = off.wrapping_add(rlen);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if err != 0i64 {\n"
        "                rc = err;\n"
        "            } else if recs == 0u64 {\n"
        "                rc = -7i64;\n"
        "            } else {\n"
        "                rc = (acc & 2147483647u64) as i64;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return rc;\n"
        "}"
    )
    stub_code = (
        "/// @pre readable_const 0 128\n"
        "/// @pre arg_bounds 1 0 128\n"
        "pub fn noble_tlv_stream(io: &[u8], len: u64) -> i64 {\n"
        "    return -1i64;\n"
        "}"
    )
    spec = NobleV3Spec(
        fn_name="noble_tlv_stream",
        require_ct=False,
        require_pre_count=2,
        require_post_count=0,
        max_nssa_stmts=256,
        max_nssa_branches=None,
        cases_json=tuple(cases_json),
    )
    stmt = (
        "Implement a multi-record hostile-input canonical TLV stream validator `noble_tlv_stream(io: &[u8], len: u64) -> i64`.\n"
        "Required contracts:\n"
        "  `/// @pre readable_const 0 128`\n"
        "  `/// @pre arg_bounds 1 0 128`\n"
        "Wire format: 2-byte header `[magic, version]` followed by 1 or more records `[tag, rlen, payload[rlen]]`.\n"
        "Validation rules (checked strictly in order):\n"
        f"1. Header: `len < 2` -> `-1`; `io[0] != {magic}` -> `-2`; `io[1] != {version}` -> `-3`.\n"
        "2. Iterate records with a bounded loop (`for _step in 0..32u64`, breaking when `off >= len`):\n"
        "   - If `off + 2 > len`, return `-6`.\n"
        "   - Read `tag = io[off]` and `rlen = io[off + 1]`, advance `off += 2`.\n"
        f"   - If `tag < {tag_lo}` or `tag > {tag_hi}`, return `-4`.\n"
        f"   - If `rlen < {min_rlen}` or `rlen > {max_rlen}`, return `-5`.\n"
        "   - If `off + rlen > len`, return `-6`.\n"
        f"   - Increment `recs += 1`; if `recs > {max_recs}`, return `-7`.\n"
        f"   - For `j in 0..rlen`: `b = (io[(off + j) & 127u64] as u64) ^ tag`; `acc = acc.wrapping_mul({mul_k}u64).wrapping_add(b)`.\n"
        "   - Advance `off += rlen`.\n"
        "3. After loop: if `recs == 0`, return `-7`; otherwise return `(acc & 2147483647u64) as i64`."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="noble_t2_tlv_stream",
        domain="noble_rust",
        tier=tier,
        fn_name="noble_tlv_stream",
        signature="pub fn noble_tlv_stream(io: &[u8], len: u64) -> i64",
        problem_statement=stmt,
        public_examples=tuple(pub_examples),
        test_cases=tuple((tuple(c["args"]), c["expected_ret"]) for c in cases_json),
        reference_code=ref_code,
        stub_code=stub_code,
        semantic_fingerprint=sst._fingerprint(
            "noble_t2_tlv_stream",
            {
                "magic": magic,
                "version": version,
                "tag_lo": tag_lo,
                "tag_hi": tag_hi,
                "min_rlen": min_rlen,
                "max_rlen": max_rlen,
                "max_recs": max_recs,
                "mul_k": mul_k,
            },
        ),
        noble_spec=spec,
    )


# =============================================================================
# Cluster 2 (`tensor_quant`): Quantized ML Inference & Q16.16 Kernels (v3-tensor)
# =============================================================================


def _gen_noble_t1_q4_dot(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    bias = rng.randint(-400, 400)
    scale_q8 = rng.choice([64, 96, 128, 192, 256, 320]) * rng.choice([-1, 1])
    clamp_lim = rng.randint(100, 1200)

    def _ref(act: list[int], wq4: list[int], n_pairs: int) -> int:
        acc = bias
        for i in range(n_pairs):
            wb = wq4[i & 31]
            w_lo = ((wb & 15) ^ 8) - 8
            w_hi = (((wb >> 4) & 15) ^ 8) - 8
            a0 = (act[(i * 2) & 63] ^ 128) - 128
            a1 = (act[(i * 2 + 1) & 63] ^ 128) - 128
            acc += a0 * w_lo + a1 * w_hi
        res = (acc * scale_q8) >> 8
        if res < -clamp_lim:
            res = -clamp_lim
        elif res > clamp_lim:
            res = clamp_lim
        return res

    raw_cases: list[tuple[list[int], list[int], int]] = [
        ([0] * 64, [0] * 32, 0),
        ([1] * 64, [0x11] * 32, 1),    # negative floor-shift check when scale_q8 < 0
        ([127] * 64, [0x77] * 32, 16), # positive saturation
        ([128] * 64, [0x77] * 32, 16), # negative saturation
        ([128] * 64, [0x88] * 32, 8),
    ]
    for _ in range(15):
        act = [rng.randint(0, 255) for _ in range(64)]
        wq4 = [rng.randint(0, 255) for _ in range(32)]
        np_ = rng.randint(0, 32)
        raw_cases.append((act, wq4, np_))

    cases_json: list[dict[str, Any]] = []
    pub_examples: list[tuple[tuple[Any, ...], Any]] = []
    for idx, (act, wq4, np_) in enumerate(raw_cases):
        exp = _ref(act, wq4, np_)
        cases_json.append(
            {
                "args": [{"buf": act}, {"buf": wq4}, {"u64": np_}],
                "expected_ret": exp,
            }
        )
        if idx in (1, 5):
            pub_examples.append(((act[:4], wq4[:2], np_), exp))

    ref_code = (
        "/// @pre readable_const 0 64\n"
        "/// @pre readable_const 1 32\n"
        "/// @pre arg_bounds 2 0 32\n"
        "pub fn noble_q4_dot(act: &[u8], w_q4: &[u8], n_pairs: u64) -> i64 {\n"
        f"    let mut acc: i64 = {bias}i64;\n"
        "    for i in 0..n_pairs {\n"
        "        let wb: u64 = w_q4[i & 31u64] as u64;\n"
        "        let w_lo: i64 = (((wb & 15u64) ^ 8u64) as i64).wrapping_sub(8i64);\n"
        "        let w_hi: i64 = ((((wb >> 4u64) & 15u64) ^ 8u64) as i64).wrapping_sub(8i64);\n"
        "        let idx0: u64 = (i << 1u64) & 63u64;\n"
        "        let idx1: u64 = ((i << 1u64).wrapping_add(1u64)) & 63u64;\n"
        "        let a0: i64 = (((act[idx0] as u64) ^ 128u64) as i64).wrapping_sub(128i64);\n"
        "        let a1: i64 = (((act[idx1] as u64) ^ 128u64) as i64).wrapping_sub(128i64);\n"
        "        acc = acc.wrapping_add(a0.wrapping_mul(w_lo)).wrapping_add(a1.wrapping_mul(w_hi));\n"
        "    }\n"
        f"    let scaled: i64 = acc.wrapping_mul({scale_q8}i64);\n"
        "    let lsr: u64 = (scaled as u64) >> 8u64;\n"
        "    let mut res: i64 = lsr as i64;\n"
        "    if scaled < 0i64 {\n"
        "        res = (lsr | 18374686479671623680u64) as i64;\n"
        "    }\n"
        f"    if res < -{clamp_lim}i64 {{\n"
        f"        res = -{clamp_lim}i64;\n"
        f"    }} else if res > {clamp_lim}i64 {{\n"
        f"        res = {clamp_lim}i64;\n"
        "    }\n"
        "    return res;\n"
        "}"
    )
    stub_code = (
        "/// @pre readable_const 0 64\n"
        "/// @pre readable_const 1 32\n"
        "/// @pre arg_bounds 2 0 32\n"
        "pub fn noble_q4_dot(act: &[u8], w_q4: &[u8], n_pairs: u64) -> i64 {\n"
        "    return 0i64;\n"
        "}"
    )
    spec = NobleV3Spec(
        fn_name="noble_q4_dot",
        require_ct=False,
        require_pre_count=3,
        require_post_count=0,
        max_nssa_stmts=180,
        max_nssa_branches=None,
        cases_json=tuple(cases_json),
    )
    stmt = (
        "Implement a Noble v3-tensor quantized `int8` x packed-`int4` Q8.8 dot-product kernel "
        "`noble_q4_dot(act: &[u8], w_q4: &[u8], n_pairs: u64) -> i64`.\n"
        "Required contracts:\n"
        "  `/// @pre readable_const 0 64`\n"
        "  `/// @pre readable_const 1 32`\n"
        "  `/// @pre arg_bounds 2 0 32`\n"
        "Algorithm:\n"
        f"1. Initialize signed `acc: i64 = {bias}i64`.\n"
        "2. For `i` in `0..n_pairs`:\n"
        "   - Unpack packed signed two's-complement int4 nibbles from `wb = w_q4[i & 31u64] as u64`:\n"
        "     `w_lo = (((wb & 15u64) ^ 8u64) as i64) - 8i64` in `[-8, 7]` and "
        "`w_hi = ((((wb >> 4u64) & 15u64) ^ 8u64) as i64) - 8i64` in `[-8, 7]`.\n"
        "   - Unpack signed int8 activations `a0` at `act[(i << 1u64) & 63u64]` and `a1` at `act[((i << 1u64) + 1u64) & 63u64]` "
        "via `(((u8 as u64) ^ 128u64) as i64) - 128i64` in `[-128, 127]`.\n"
        "   - Accumulate `acc += a0 * w_lo + a1 * w_hi`.\n"
        f"3. Multiply `scaled = acc.wrapping_mul({scale_q8}i64)` and perform an EXACT signed floor arithmetic right shift by `8` bits "
        "(Noble forbids `i64 >> 8`; shift `(scaled as u64) >> 8u64` and OR with top-8-bit mask `0xFF00_0000_0000_0000u64` when `scaled < 0i64`).\n"
        f"4. Clamp `res` symmetrically into `[-{clamp_lim}i64, {clamp_lim}i64]` and return `res`."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="noble_t1_q4_dot",
        domain="noble_rust",
        tier=tier,
        fn_name="noble_q4_dot",
        signature="pub fn noble_q4_dot(act: &[u8], w_q4: &[u8], n_pairs: u64) -> i64",
        problem_statement=stmt,
        public_examples=tuple(pub_examples),
        test_cases=tuple((tuple(c["args"]), c["expected_ret"]) for c in cases_json),
        reference_code=ref_code,
        stub_code=stub_code,
        semantic_fingerprint=sst._fingerprint("noble_t1_q4_dot", {"bias": bias, "scale_q8": scale_q8, "clamp_lim": clamp_lim}),
        noble_spec=spec,
    )


def _gen_noble_t2_q16_gemv_relu(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    max_pairs = rng.choice([16, 24, 32])
    max_scale = rng.choice([65536, 131072, 262144])
    bias = rng.randint(-300, 300)
    lo_clamp = rng.randint(-500, -10)
    hi_clamp = rng.randint(50, 1500)
    err_sentinel = -rng.randint(900000, 999999)

    def _ref(act: list[int], wq4: list[int], n_pairs: int, scale_q16: int) -> int:
        if n_pairs > max_pairs or scale_q16 < -max_scale or scale_q16 > max_scale:
            return err_sentinel
        acc = bias
        for i in range(n_pairs):
            wb = wq4[i & 31]
            w_lo = ((wb & 15) ^ 8) - 8
            w_hi = (((wb >> 4) & 15) ^ 8) - 8
            a0 = (act[(i * 2) & 63] ^ 128) - 128
            a1 = (act[(i * 2 + 1) & 63] ^ 128) - 128
            acc += a0 * w_lo + a1 * w_hi
        scaled = acc * scale_q16
        res = scaled >> 16  # Python >> is exact floor arithmetic right shift!
        if res < lo_clamp:
            res = lo_clamp
        elif res > hi_clamp:
            res = hi_clamp
        return res

    raw_cases: list[tuple[list[int], list[int], int, int]] = [
        ([0] * 64, [0] * 32, max_pairs + 1, 65536),  # n_pairs OOB
        ([0] * 64, [0] * 32, 4, max_scale + 1),      # scale > max
        ([0] * 64, [0] * 32, 4, -max_scale - 1),     # scale < -max
        ([1] * 64, [0x11] * 32, 2, -1),              # negative floor-shift edge (-1 >> 16 == -1!)
        ([255] * 64, [0x11] * 32, 2, 1),             # negative acc small positive scale
        ([127] * 64, [0x77] * 32, max_pairs, max_scale),   # hi clamp
        ([128] * 64, [0x77] * 32, max_pairs, max_scale),   # lo clamp
    ]
    for _ in range(15):
        act = [rng.randint(0, 255) for _ in range(64)]
        wq4 = [rng.randint(0, 255) for _ in range(32)]
        np_ = rng.randint(0, max_pairs)
        sc = rng.randint(-max_scale, max_scale)
        raw_cases.append((act, wq4, np_, sc))

    cases_json: list[dict[str, Any]] = []
    pub_examples: list[tuple[tuple[Any, ...], Any]] = []
    for idx, (act, wq4, np_, sc) in enumerate(raw_cases):
        exp = _ref(act, wq4, np_, sc)
        cases_json.append(
            {
                "args": [{"buf": act}, {"buf": wq4}, {"u64": np_}, {"scalar": sc}],
                "expected_ret": exp,
            }
        )
        if idx in (3, 7):
            pub_examples.append(((act[:4], wq4[:2], np_, sc), exp))

    ref_code = (
        "/// @pre readable_const 0 64\n"
        "/// @pre readable_const 1 32\n"
        "/// @pre arg_bounds 2 0 32\n"
        "pub fn noble_q16_gemv_relu(act: &[u8], w_q4: &[u8], n_pairs: u64, scale_q16: i64) -> i64 {\n"
        f"    let mut rc: i64 = {err_sentinel}i64;\n"
        f"    if n_pairs <= {max_pairs}u64 && scale_q16 >= -{max_scale}i64 && scale_q16 <= {max_scale}i64 {{\n"
        f"        let mut acc: i64 = {bias}i64;\n"
        "        for i in 0..n_pairs {\n"
        "            let wb: u64 = w_q4[i & 31u64] as u64;\n"
        "            let w_lo: i64 = (((wb & 15u64) ^ 8u64) as i64).wrapping_sub(8i64);\n"
        "            let w_hi: i64 = ((((wb >> 4u64) & 15u64) ^ 8u64) as i64).wrapping_sub(8i64);\n"
        "            let idx0: u64 = (i << 1u64) & 63u64;\n"
        "            let idx1: u64 = ((i << 1u64).wrapping_add(1u64)) & 63u64;\n"
        "            let a0: i64 = (((act[idx0] as u64) ^ 128u64) as i64).wrapping_sub(128i64);\n"
        "            let a1: i64 = (((act[idx1] as u64) ^ 128u64) as i64).wrapping_sub(128i64);\n"
        "            acc = acc.wrapping_add(a0.wrapping_mul(w_lo)).wrapping_add(a1.wrapping_mul(w_hi));\n"
        "        }\n"
        "        let scaled: i64 = acc.wrapping_mul(scale_q16);\n"
        "        let lsr: u64 = (scaled as u64) >> 16u64;\n"
        "        let sign_mask16: u64 = 18446462598732840960u64;\n"
        "        let mut res: i64 = lsr as i64;\n"
        "        if scaled < 0i64 {\n"
        "            res = (lsr | sign_mask16) as i64;\n"
        "        }\n"
        f"        if res < {lo_clamp}i64 {{\n"
        f"            res = {lo_clamp}i64;\n"
        f"        }} else if res > {hi_clamp}i64 {{\n"
        f"            res = {hi_clamp}i64;\n"
        "        }\n"
        "        rc = res;\n"
        "    }\n"
        "    return rc;\n"
        "}"
    )
    stub_code = (
        "/// @pre readable_const 0 64\n"
        "/// @pre readable_const 1 32\n"
        "/// @pre arg_bounds 2 0 32\n"
        "pub fn noble_q16_gemv_relu(act: &[u8], w_q4: &[u8], n_pairs: u64, scale_q16: i64) -> i64 {\n"
        f"    return {err_sentinel}i64;\n"
        "}"
    )
    spec = NobleV3Spec(
        fn_name="noble_q16_gemv_relu",
        require_ct=False,
        require_pre_count=3,
        require_post_count=0,
        max_nssa_stmts=200,
        max_nssa_branches=None,
        cases_json=tuple(cases_json),
    )
    stmt = (
        "Implement a full Noble v3-tensor Q16.16 rescaled `int8` x packed-`int4` GEMV kernel "
        "`noble_q16_gemv_relu(act: &[u8], w_q4: &[u8], n_pairs: u64, scale_q16: i64) -> i64`.\n"
        "Required contracts:\n"
        "  `/// @pre readable_const 0 64`\n"
        "  `/// @pre readable_const 1 32`\n"
        "  `/// @pre arg_bounds 2 0 32`\n"
        "Algorithm:\n"
        f"1. Guard: if `n_pairs > {max_pairs}u64` or `scale_q16 < -{max_scale}i64` or `scale_q16 > {max_scale}i64`, return `{err_sentinel}i64`.\n"
        f"2. Starting from signed `acc: i64 = {bias}i64`, for `i` in `0..n_pairs`:\n"
        "   - Unpack packed signed two's-complement int4 nibbles from `wb = w_q4[i & 31u64] as u64`: "
        "`w_lo = (((wb & 15u64) ^ 8u64) as i64) - 8i64` in `[-8, 7]` and "
        "`w_hi = ((((wb >> 4u64) & 15u64) ^ 8u64) as i64) - 8i64` in `[-8, 7]`.\n"
        "   - Unpack signed int8 activations `a0` at `act[(i << 1u64) & 63u64]` and `a1` at `act[((i << 1u64) + 1u64) & 63u64]` "
        "via `(((u8 as u64) ^ 128u64) as i64) - 128i64` in `[-128, 127]`.\n"
        "   - Accumulate `acc += a0 * w_lo + a1 * w_hi`.\n"
        "3. Compute `scaled = acc.wrapping_mul(scale_q16)` and perform an EXACT floor arithmetic right shift by `16` bits "
        "(Note: Noble forbids `i64 >> 16`; shift `(scaled as u64) >> 16u64` and OR with `0xFFFF_0000_0000_0000u64` / `18446462598732840960u64` when `scaled < 0i64`).\n"
        f"4. Clamp the rescaled result into `[{lo_clamp}i64, {hi_clamp}i64]` and return it."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="noble_t2_q16_gemv_relu",
        domain="noble_rust",
        tier=tier,
        fn_name="noble_q16_gemv_relu",
        signature="pub fn noble_q16_gemv_relu(act: &[u8], w_q4: &[u8], n_pairs: u64, scale_q16: i64) -> i64",
        problem_statement=stmt,
        public_examples=tuple(pub_examples),
        test_cases=tuple((tuple(c["args"]), c["expected_ret"]) for c in cases_json),
        reference_code=ref_code,
        stub_code=stub_code,
        semantic_fingerprint=sst._fingerprint(
            "noble_t2_q16_gemv_relu",
            {
                "max_pairs": max_pairs,
                "max_scale": max_scale,
                "bias": bias,
                "lo_clamp": lo_clamp,
                "hi_clamp": hi_clamp,
                "err_sentinel": err_sentinel,
            },
        ),
        noble_spec=spec,
    )


# =============================================================================
# Cluster 3 (`state_ledger`): Mutable StoreWorld `&mut [u8]` Kernels
# =============================================================================


def _pack_u64_le(v: int) -> list[int]:
    return list((v & 0xFFFF_FFFF_FFFF_FFFF).to_bytes(8, "little"))


def _pack_u32_le(v: int) -> list[int]:
    return list((v & 0xFFFF_FFFF).to_bytes(4, "little"))


def _unpack_u64_le(buf: list[int], off: int) -> int:
    return int.from_bytes(bytes(buf[off : off + 8]), "little")


def _gen_noble_t1_slab_op(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    fee = rng.randint(1, 6)
    max_bal = rng.randint(400, 1800)
    chk_salt = rng.randint(0x101, 0xFFFF)

    def _ref(state_in: list[int], opc: int, sa: int, amt: int) -> tuple[int, list[int]]:
        st = list(state_in)
        if sa >= 2:
            return -2, st
        bals = [_unpack_u64_le(st, 0), _unpack_u64_le(st, 8)]
        seq = _unpack_u64_le(st, 16)
        fee_pool = _unpack_u64_le(st, 24)
        applied = _unpack_u64_le(st, 32)
        if opc == 1:
            if bals[sa] + amt > max_bal:
                return -3, st
            bals[sa] += amt
        elif opc == 2:
            if bals[sa] < amt + fee:
                return -4, st
            bals[sa] -= amt + fee
            fee_pool += fee
        else:
            return -5, st
        st[0:8] = _pack_u64_le(bals[0])
        st[8:16] = _pack_u64_le(bals[1])
        st[16:24] = _pack_u64_le(seq + 1)
        st[24:32] = _pack_u64_le(fee_pool)
        st[32:40] = _pack_u64_le(applied + 1)
        chk = bals[0] ^ bals[1] ^ fee_pool ^ chk_salt
        st[40:48] = _pack_u64_le(chk)
        return _s64(bals[sa]), st

    def _mk_state(bals: list[int], seq: int = 1, fp: int = 0, app: int = 0) -> list[int]:
        s = [0] * 48
        s[0:8] = _pack_u64_le(bals[0])
        s[8:16] = _pack_u64_le(bals[1])
        s[16:24] = _pack_u64_le(seq)
        s[24:32] = _pack_u64_le(fp)
        s[32:40] = _pack_u64_le(app)
        return s

    raw_cases: list[tuple[list[int], int, int, int]] = [
        (_mk_state([100, 100]), 1, 2, 10),                   # bad slot
        (_mk_state([max_bal - 5, 100]), 1, 0, 10),           # overflow
        (_mk_state([10, 100]), 2, 0, 10),                    # overdraft (need 10 + fee)
        (_mk_state([100, 100]), 9, 1, 5),                    # bad opcode
        (_mk_state([50, 70], seq=2, fp=3, app=1), 1, 1, 30), # valid credit on slot 1
        (_mk_state([50, 80], seq=2, fp=3, app=1), 2, 0, 25), # valid debit on slot 0
    ]
    for _ in range(12):
        bals = [rng.randint(20, max_bal // 2) for _ in range(2)]
        opc = rng.choice([1, 2])
        sa = rng.randint(0, 1)
        amt = rng.randint(0, 80)
        raw_cases.append((_mk_state(bals, seq=rng.randint(0, 20), fp=rng.randint(0, 40), app=rng.randint(0, 10)), opc, sa, amt))

    cases_json: list[dict[str, Any]] = []
    pub_examples: list[tuple[tuple[Any, ...], Any]] = []
    for idx, (st, opc, sa, amt) in enumerate(raw_cases):
        exp_ret, exp_st = _ref(st, opc, sa, amt)
        cases_json.append(
            {
                "args": [{"buf": st}, {"u64": opc}, {"u64": sa}, {"u64": amt}],
                "expected_ret": exp_ret,
                "expected_bufs": [{"arg_idx": 0, "bytes": exp_st}],
            }
        )
        if idx in (2, 4):
            pub_examples.append(((opc, sa, amt), exp_ret))

    ref_code = (
        "/// @pre writable_const 0 48\n"
        "pub fn noble_slab_op(state: &mut [u8], opcode: u64, sa: u64, amt: u64) -> i64 {\n"
        "    if sa >= 2u64 {\n"
        "        return -2i64;\n"
        "    }\n"
        "    let mut b0: u64 = read_u64_le(state, 0u64);\n"
        "    let mut b1: u64 = read_u64_le(state, 8u64);\n"
        "    let seq: u64 = read_u64_le(state, 16u64);\n"
        "    let mut fee_pool: u64 = read_u64_le(state, 24u64);\n"
        "    let applied: u64 = read_u64_le(state, 32u64);\n"
        "    let va: u64 = if sa == 0u64 { b0 } else { b1 };\n"
        "    let mut nv: u64 = va;\n"
        "    if opcode == 1u64 {\n"
        f"        if va.wrapping_add(amt) > {max_bal}u64 {{\n"
        "            return -3i64;\n"
        "        }\n"
        "        nv = va.wrapping_add(amt);\n"
        "    } else if opcode == 2u64 {\n"
        f"        if va < amt.wrapping_add({fee}u64) {{\n"
        "            return -4i64;\n"
        "        }\n"
        f"        nv = va.wrapping_sub(amt.wrapping_add({fee}u64));\n"
        f"        fee_pool = fee_pool.wrapping_add({fee}u64);\n"
        "    } else {\n"
        "        return -5i64;\n"
        "    }\n"
        "    if sa == 0u64 { b0 = nv; } else { b1 = nv; }\n"
        "    write_u64_le(state, 0u64, b0);\n"
        "    write_u64_le(state, 8u64, b1);\n"
        "    write_u64_le(state, 16u64, seq.wrapping_add(1u64));\n"
        "    write_u64_le(state, 24u64, fee_pool);\n"
        "    write_u64_le(state, 32u64, applied.wrapping_add(1u64));\n"
        f"    let chk: u64 = b0 ^ b1 ^ fee_pool ^ {chk_salt}u64;\n"
        "    write_u64_le(state, 40u64, chk);\n"
        "    return nv as i64;\n"
        "}"
    )
    stub_code = (
        "/// @pre writable_const 0 48\n"
        "pub fn noble_slab_op(state: &mut [u8], opcode: u64, sa: u64, amt: u64) -> i64 {\n"
        "    return -2i64;\n"
        "}"
    )
    spec = NobleV3Spec(
        fn_name="noble_slab_op",
        require_ct=False,
        require_pre_count=1,
        require_post_count=0,
        max_nssa_stmts=256,
        max_nssa_branches=None,
        cases_json=tuple(cases_json),
    )
    stmt = (
        "Implement a StoreWorld 2-vault mutable ledger single-op commit kernel `noble_slab_op(state: &mut [u8], opcode: u64, sa: u64, amt: u64) -> i64`.\n"
        "Required contract:\n"
        "  `/// @pre writable_const 0 48`\n"
        "State buffer layout (`state[0..48]`, little-endian `u64`s via `read_u64_le` / `write_u64_le`): `b0@0, b1@8, seq@16, fee_pool@24, applied@32, checksum@40`.\n"
        "Rules (on any error do NOT mutate `state`):\n"
        "1. Require `sa < 2u64` (else return `-2i64`; `sa == 0` selects `b0`, `sa == 1` selects `b1`).\n"
        f"2. `opcode == 1` (credit): require `va + amt <= {max_bal}` (else `-3`), then update selected vault to `va + amt`.\n"
        f"3. `opcode == 2` (debit): require `va >= amt + {fee}` (else `-4`), then subtract `amt + {fee}` from selected vault and add `{fee}` to `fee_pool`.\n"
        "4. Any other opcode returns `-5`.\n"
        "5. On success, write `b0` to `0`, `b1` to `8`, `seq + 1` to `16`, `fee_pool` to `24`, `applied + 1` to `32`, "
        f"`b0 ^ b1 ^ fee_pool ^ {chk_salt}u64` to `40`, and return updated vault balance `nv as i64`."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="noble_t1_slab_op",
        domain="noble_rust",
        tier=tier,
        fn_name="noble_slab_op",
        signature="pub fn noble_slab_op(state: &mut [u8], opcode: u64, sa: u64, amt: u64) -> i64",
        problem_statement=stmt,
        public_examples=tuple(pub_examples),
        test_cases=tuple((tuple(c["args"]), c["expected_ret"]) for c in cases_json),
        reference_code=ref_code,
        stub_code=stub_code,
        semantic_fingerprint=sst._fingerprint(
            "noble_t1_slab_op_v2",
            {"fee": fee, "max_bal": max_bal, "chk_salt": chk_salt},
        ),
        noble_spec=spec,
    )


def _gen_noble_t2_slab_batch(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    fee = rng.randint(1, 5)
    max_bal = rng.randint(500, 2000)
    chk_salt = rng.randint(0x101, 0xFFFF)

    def _ref(slab_in: list[int], ops: list[int], n_ops: int) -> tuple[int, list[int]]:
        slab = list(slab_in)
        if n_ops > 16:
            return -1, slab
        bals = [_unpack_u64_le(slab, 0), _unpack_u64_le(slab, 8)]
        seq = _unpack_u64_le(slab, 16)
        fee_pool = _unpack_u64_le(slab, 24)
        applied = _unpack_u64_le(slab, 32)
        for i in range(n_ops):
            base = (i * 4) & 63
            opc = ops[base]
            sa = ops[(base + 1) & 63]
            sb = ops[(base + 2) & 63]
            amt = ops[(base + 3) & 63]
            if opc == 1:
                if sa >= 2:
                    return -2, slab
                if bals[sa] + amt > max_bal:
                    return -3, slab
                bals[sa] += amt
            elif opc == 2:
                if sa >= 2:
                    return -2, slab
                if bals[sa] < amt + fee:
                    return -4, slab
                bals[sa] -= amt + fee
                fee_pool += fee
            elif opc == 3:
                if sa >= 2 or sb >= 2 or sa == sb:
                    return -2, slab
                if bals[sa] < amt + fee:
                    return -4, slab
                if bals[sb] + amt > max_bal:
                    return -3, slab
                bals[sa] -= amt + fee
                bals[sb] += amt
                fee_pool += fee
            else:
                return -5, slab
        slab[0:8] = _pack_u64_le(bals[0])
        slab[8:16] = _pack_u64_le(bals[1])
        slab[16:24] = _pack_u64_le(seq + n_ops)
        slab[24:32] = _pack_u64_le(fee_pool)
        slab[32:40] = _pack_u64_le(applied + n_ops)
        chk = bals[0] ^ bals[1] ^ fee_pool ^ chk_salt
        slab[40:48] = _pack_u64_le(chk)
        return _s64(fee_pool), slab

    def _mk_slab(bals: list[int], seq: int = 1, fp: int = 0, app: int = 0) -> list[int]:
        s = [0] * 48
        s[0:8] = _pack_u64_le(bals[0])
        s[8:16] = _pack_u64_le(bals[1])
        s[16:24] = _pack_u64_le(seq)
        s[24:32] = _pack_u64_le(fp)
        s[32:40] = _pack_u64_le(app)
        return s

    def _pad_ops(rows: list[tuple[int, int, int, int]]) -> tuple[list[int], int]:
        out: list[int] = []
        for r in rows:
            out.extend(r)
        return (out + [0] * 64)[:64], len(rows)

    raw_cases: list[tuple[list[int], list[int], int]] = [
        # Atomic rollback: op 0 succeeds (credit), op 1 fails (overdraft) -> slab MUST be unchanged!
        (_mk_slab([100, 100]), *_pad_ops([(1, 0, 0, 50), (2, 1, 0, 200)])),
        # Bad opcode on op 1 -> atomic rollback
        (_mk_slab([100, 100]), *_pad_ops([(1, 0, 0, 10), (9, 0, 0, 1)])),
        # Self transfer sa == sb -> -2 + rollback
        (_mk_slab([100, 100]), *_pad_ops([(3, 1, 1, 10)])),
        # Overflow max_bal -> -3 + rollback
        (_mk_slab([max_bal - 5, 100]), *_pad_ops([(1, 0, 0, 10)])),
        # Valid multi-op batch (credit + debit + transfer)
        (_mk_slab([200, 150], seq=3, fp=7, app=2), *_pad_ops([(1, 1, 0, 40), (2, 0, 0, 20), (3, 1, 0, 30)])),
        # Zero ops -> commits checksum cleanly
        (_mk_slab([10, 20], seq=5, fp=9, app=4), *_pad_ops([])),
    ]
    for _ in range(12):
        bals = [rng.randint(80, max_bal // 2) for _ in range(2)]
        n_op = rng.randint(1, 6)
        ops_list: list[tuple[int, int, int, int]] = []
        for _ in range(n_op):
            opc = rng.choice([1, 2, 3])
            sa = rng.randint(0, 1)
            sb = 1 - sa
            amt = rng.randint(1, 40)
            ops_list.append((opc, sa, sb, amt))
        raw_cases.append((_mk_slab(bals, seq=rng.randint(0, 20), fp=rng.randint(0, 50), app=rng.randint(0, 10)), *_pad_ops(ops_list)))

    cases_json: list[dict[str, Any]] = []
    pub_examples: list[tuple[tuple[Any, ...], Any]] = []
    for idx, (sl, opb, nop) in enumerate(raw_cases):
        exp_ret, exp_sl = _ref(sl, opb, nop)
        cases_json.append(
            {
                "args": [{"buf": sl}, {"buf": opb}, {"u64": nop}],
                "expected_ret": exp_ret,
                "expected_bufs": [{"arg_idx": 0, "bytes": exp_sl}],
            }
        )
        if idx in (0, 4):
            pub_examples.append(((opb[: nop * 4], nop), exp_ret))

    ref_code = (
        "/// @pre writable_const 0 48\n"
        "/// @pre readable_const 1 64\n"
        "/// @pre arg_bounds 2 0 16\n"
        "pub fn noble_slab_batch(state: &mut [u8], ops: &[u8], n_ops: u64) -> i64 {\n"
        "    if n_ops > 16u64 {\n"
        "        return -1i64;\n"
        "    }\n"
        "    let mut b0: u64 = read_u64_le(state, 0u64);\n"
        "    let mut b1: u64 = read_u64_le(state, 8u64);\n"
        "    let seq: u64 = read_u64_le(state, 16u64);\n"
        "    let mut fee_pool: u64 = read_u64_le(state, 24u64);\n"
        "    let applied: u64 = read_u64_le(state, 32u64);\n"
        "    for i in 0..n_ops {\n"
        "        let base: u64 = (i << 2u64) & 63u64;\n"
        "        let opc: u64 = ops[base] as u64;\n"
        "        let sa: u64 = ops[base.wrapping_add(1u64) & 63u64] as u64;\n"
        "        let sb: u64 = ops[base.wrapping_add(2u64) & 63u64] as u64;\n"
        "        let amt: u64 = ops[base.wrapping_add(3u64) & 63u64] as u64;\n"
        "        let va: u64 = if sa == 0u64 { b0 } else { b1 };\n"
        "        let vb: u64 = if sb == 0u64 { b0 } else { b1 };\n"
        "        if opc == 1u64 {\n"
        "            if sa >= 2u64 { return -2i64; }\n"
        f"            if va.wrapping_add(amt) > {max_bal}u64 {{ return -3i64; }}\n"
        "            let nv: u64 = va.wrapping_add(amt);\n"
        "            if sa == 0u64 { b0 = nv; } else { b1 = nv; }\n"
        "        } else if opc == 2u64 {\n"
        "            if sa >= 2u64 { return -2i64; }\n"
        f"            if va < amt.wrapping_add({fee}u64) {{ return -4i64; }}\n"
        f"            let nv: u64 = va.wrapping_sub(amt.wrapping_add({fee}u64));\n"
        "            if sa == 0u64 { b0 = nv; } else { b1 = nv; }\n"
        f"            fee_pool = fee_pool.wrapping_add({fee}u64);\n"
        "        } else if opc == 3u64 {\n"
        "            if sa >= 2u64 || sb >= 2u64 || sa == sb { return -2i64; }\n"
        f"            if va < amt.wrapping_add({fee}u64) {{ return -4i64; }}\n"
        f"            if vb.wrapping_add(amt) > {max_bal}u64 {{ return -3i64; }}\n"
        f"            let nva: u64 = va.wrapping_sub(amt.wrapping_add({fee}u64));\n"
        "            let nvb: u64 = vb.wrapping_add(amt);\n"
        "            if sa == 0u64 { b0 = nva; } else { b1 = nva; }\n"
        "            if sb == 0u64 { b0 = nvb; } else { b1 = nvb; }\n"
        f"            fee_pool = fee_pool.wrapping_add({fee}u64);\n"
        "        } else {\n"
        "            return -5i64;\n"
        "        }\n"
        "    }\n"
        "    write_u64_le(state, 0u64, b0);\n"
        "    write_u64_le(state, 8u64, b1);\n"
        "    write_u64_le(state, 16u64, seq.wrapping_add(n_ops));\n"
        "    write_u64_le(state, 24u64, fee_pool);\n"
        "    write_u64_le(state, 32u64, applied.wrapping_add(n_ops));\n"
        f"    let chk: u64 = b0 ^ b1 ^ fee_pool ^ {chk_salt}u64;\n"
        "    write_u64_le(state, 40u64, chk);\n"
        "    return fee_pool as i64;\n"
        "}"
    )
    stub_code = (
        "/// @pre writable_const 0 48\n"
        "/// @pre readable_const 1 64\n"
        "/// @pre arg_bounds 2 0 16\n"
        "pub fn noble_slab_batch(state: &mut [u8], ops: &[u8], n_ops: u64) -> i64 {\n"
        "    return -1i64;\n"
        "}"
    )
    spec = NobleV3Spec(
        fn_name="noble_slab_batch",
        require_ct=False,
        require_pre_count=3,
        require_post_count=0,
        max_nssa_stmts=512,
        max_nssa_branches=None,
        cases_json=tuple(cases_json),
    )
    stmt = (
        "Implement an ATOMIC StoreWorld 2-vault mutable ledger batch commit kernel `noble_slab_batch(state: &mut [u8], ops: &[u8], n_ops: u64) -> i64`.\n"
        "Required contracts:\n"
        "  `/// @pre writable_const 0 48`\n"
        "  `/// @pre readable_const 1 64`\n"
        "  `/// @pre arg_bounds 2 0 16`\n"
        "State buffer layout (`state[0..48]`, little-endian `u64`s via `read_u64_le` / `write_u64_le`): `b0@0, b1@8, seq@16, fee_pool@24, applied@32, checksum@40`.\n"
        "Loop `for i in 0..n_ops` (NEVER `while`/`loop`): each op is 4 bytes in `ops` at `base = (i << 2u64) & 63u64`: `[opcode, sa, sb, amt]`.\n"
        "Rules (operate on local register copies `b0, b1, fee_pool` so ANY error returns immediately leaving `state` 100% UNMODIFIED!):\n"
        "1. If `n_ops > 16u64`, return `-1i64`.\n"
        f"2. `opcode == 1` (credit): require `sa < 2` (else `-2`), `va + amt <= {max_bal}` (else `-3`), then update selected vault (`sa == 0` -> `b0`, `sa == 1` -> `b1`).\n"
        f"3. `opcode == 2` (debit): require `sa < 2` (else `-2`), `va >= amt + {fee}` (else `-4`), then subtract `amt + {fee}` from selected vault and add `{fee}` to `fee_pool`.\n"
        f"4. `opcode == 3` (transfer): require `sa < 2 && sb < 2 && sa != sb` (else `-2`), `va >= amt + {fee}` (else `-4`), `vb + amt <= {max_bal}` (else `-3`), then subtract `amt + {fee}` from `sa`, add `amt` to `sb`, and add `{fee}` to `fee_pool`.\n"
        "5. Any other opcode returns `-5`.\n"
        "6. If ALL ops succeed, write `b0` to `0`, `b1` to `8`, `seq + n_ops` to `16`, `fee_pool` to `24`, `applied + n_ops` to `32`, "
        f"`b0 ^ b1 ^ fee_pool ^ {chk_salt}u64` to `40`, and return `fee_pool as i64`."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="noble_t2_slab_batch",
        domain="noble_rust",
        tier=tier,
        fn_name="noble_slab_batch",
        signature="pub fn noble_slab_batch(state: &mut [u8], ops: &[u8], n_ops: u64) -> i64",
        problem_statement=stmt,
        public_examples=tuple(pub_examples),
        test_cases=tuple((tuple(c["args"]), c["expected_ret"]) for c in cases_json),
        reference_code=ref_code,
        stub_code=stub_code,
        semantic_fingerprint=sst._fingerprint(
            "noble_t2_slab_batch_v2",
            {"fee": fee, "max_bal": max_bal, "chk_salt": chk_salt},
        ),
        noble_spec=spec,
    )


NOBLE_T1_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    "noble_t1_ct_fold": _gen_noble_t1_ct_fold,
    "noble_t1_tlv_frame": _gen_noble_t1_tlv_frame,
    "noble_t1_q4_dot": _gen_noble_t1_q4_dot,
    "noble_t1_slab_op": _gen_noble_t1_slab_op,
}

NOBLE_T2_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    "noble_t2_ct_tag_select": _gen_noble_t2_ct_tag_select,
    "noble_t2_tlv_stream": _gen_noble_t2_tlv_stream,
    "noble_t2_q16_gemv_relu": _gen_noble_t2_q16_gemv_relu,
    "noble_t2_slab_batch": _gen_noble_t2_slab_batch,
}

NOBLE_ALL_BUILDERS = {**NOBLE_T1_BUILDERS, **NOBLE_T2_BUILDERS}


__all__ = [
    "NOBLE_BIN",
    "NobleV3Spec",
    "NOBLE_V3_SYSTEM_PROMPT",
    "NOBLE_T1_FAMILIES",
    "NOBLE_T2_FAMILIES",
    "NOBLE_OOD_FAMILIES",
    "NOBLE_T1_BUILDERS",
    "NOBLE_T2_BUILDERS",
    "NOBLE_ALL_BUILDERS",
    "extract_noble_rust_solution",
    "verify_noble_solution",
    "verify_noble_batch_fast",
]
