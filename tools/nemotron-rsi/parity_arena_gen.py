"""Clean-Room Parametric Neon-to-Nemotron Parity Arena Generator & Evaluator.

Implements the preregistered benchmark suite (`docs/prereg/neon-bootstrap-nemotron-parity-v1.md`):
  - Pure deterministic parametric generation (ZERO LLM authorship) across 10 strictly disjoint pools:
      * `DEV_W1` (160 = 40 x 4 domains)
      * `DEV_W2` (160 = 40 x 4 domains)
      * `VAL_W0`, `VAL_W1`, `VAL_W1B`, `VAL_W2`, `VAL_W3`, `VAL_W4`, `VAL_W5`, `LOCKBOX_ARENA` (48 = 12 x 4 domains each)
  - 4 clean-room domains (`MIT OR Apache-2.0`):
      1. `triton_blackwell_kernels`: Parametric GPU kernels (causal attention, fused RMSNorm,
         RoPE, SwiGLU, row softmax, block-tiled reductions) verified in isolated `python3 -I`
         (cpu_smoke) or Spark 2 GB10 CUDA `--network none` against eager PyTorch + SDPA (spark_gpu).
      2. `multifile_python_bugfix`: Parametric 2-to-3-file mini-repos strictly disjoint from
         FrontierRSI's porting repos, verified in isolated `python3 -I` with AST sandbox + raw-token
         truncation checks.
      3. `systems_and_meta_policy`: Parametric optimizers, KV-prefix routers, admission controllers,
         and `select_meta_plan` meta-policies verified in isolated `python3 -I` against unequal-attempts,
         non-tied errored, and temperature monotonicity/bounds gates.
      4. `latest_noble_nssa_kernels`: Pure first-order latest-Noble `.nssa` kernels verified via
         live `~/.local/bin/noble check --json` + `noble guard-nssa --fastvc --json` AND a
         deterministic pure-Python `.nssa` semantic interpreter over concrete test vectors.
  - Programmatic `verify_zero_pool_overlap` across all pools + FrontierRSI porting repos.
  - Exact one-sided McNemar test, pooled/per-domain raw-token truncation caps, zero-net-regression
    retention checks (`HELD_OUT_RETENTION_24` + `v58_anchors_16`), Wave-0 difficulty-band checks,
    and single-use `LOCKBOX_ARENA` replay refusal (`E_LOCKBOX_REPLAY_REFUSED`).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

SCHEMA_POOL_MANIFEST = "rsi-lab.parity-arena.pool-manifest.v1"
SCHEMA_LANE_RECEIPT = "rsi-lab.parity-arena.lane-receipt.v1"
SCHEMA_NEON_RECEIPT = "rsi-lab.parity-arena.neon-receipt.v1"
SCHEMA_WAVE_SCOREBOARD = "rsi-lab.parity-arena.wave-scoreboard.v1"
SCHEMA_G0_SMOKE = "rsi-lab.parity-arena.g0-smoke.v1"

DEFAULT_MAX_TOKENS = 2560
DEFAULT_POOLED_TRUNC_CAP = 0.05
DEFAULT_PER_DOMAIN_TRUNC_MAX = 1
DEFAULT_MCNEMAR_ALPHA = 0.025
ARENA_SYSTEM_PROMPT = (
    "You are a precise systems, GPU kernel, and formal verification engineer. "
    "Output ONLY concise executable code inside a single fenced code block with zero prose and zero # comments."
)


class PoolId(str, Enum):
    DEV_W1 = "DEV_W1"
    DEV_W2 = "DEV_W2"
    VAL_W0 = "VAL_W0"
    VAL_W1 = "VAL_W1"
    VAL_W1B = "VAL_W1B"
    VAL_W2 = "VAL_W2"
    VAL_W3 = "VAL_W3"
    VAL_W4 = "VAL_W4"
    VAL_W5 = "VAL_W5"
    LOCKBOX_ARENA = "LOCKBOX_ARENA"


class ArenaDomain(str, Enum):
    TRITON_BLACKWELL_KERNELS = "triton_blackwell_kernels"
    MULTIFILE_PYTHON_BUGFIX = "multifile_python_bugfix"
    SYSTEMS_AND_META_POLICY = "systems_and_meta_policy"
    LATEST_NOBLE_NSSA_KERNELS = "latest_noble_nssa_kernels"


class EvalMode(str, Enum):
    CPU_SMOKE = "cpu_smoke"
    SPARK_GPU = "spark_gpu"


POOL_TASKS_PER_DOMAIN: dict[PoolId, int] = {
    PoolId.DEV_W1: 40,
    PoolId.DEV_W2: 40,
    PoolId.VAL_W0: 12,
    PoolId.VAL_W1: 12,
    PoolId.VAL_W1B: 12,
    PoolId.VAL_W2: 12,
    PoolId.VAL_W3: 12,
    PoolId.VAL_W4: 12,
    PoolId.VAL_W5: 12,
    PoolId.LOCKBOX_ARENA: 12,
}

POOL_SLUG: dict[PoolId, str] = {
    PoolId.DEV_W1: "dw1",
    PoolId.DEV_W2: "dw2",
    PoolId.VAL_W0: "vw0",
    PoolId.VAL_W1: "vw1",
    PoolId.VAL_W1B: "vw1b",
    PoolId.VAL_W2: "vw2",
    PoolId.VAL_W3: "vw3",
    PoolId.VAL_W4: "vw4",
    PoolId.VAL_W5: "vw5",
    PoolId.LOCKBOX_ARENA: "lba",
}

DOMAIN_SLUG: dict[ArenaDomain, str] = {
    ArenaDomain.TRITON_BLACKWELL_KERNELS: "triton",
    ArenaDomain.MULTIFILE_PYTHON_BUGFIX: "pyfix",
    ArenaDomain.SYSTEMS_AND_META_POLICY: "sysmeta",
    ArenaDomain.LATEST_NOBLE_NSSA_KERNELS: "nssa",
}

VLLM_LANE_DOMAINS: tuple[ArenaDomain, ...] = (
    ArenaDomain.MULTIFILE_PYTHON_BUGFIX,
    ArenaDomain.SYSTEMS_AND_META_POLICY,
    ArenaDomain.LATEST_NOBLE_NSSA_KERNELS,
)

CUDA_LANE_DOMAINS: tuple[ArenaDomain, ...] = (
    ArenaDomain.TRITON_BLACKWELL_KERNELS,
)


class ArenaError(RuntimeError):
    """Fail-closed typed error for Parity Arena generation, eval, or gating."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Deterministic Hash & Normalization Helpers (Functional Core)
# ---------------------------------------------------------------------------


def _sha256_hex(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def _det_int(salt: str, lo: int, hi: int) -> int:
    """Deterministic integer in `[lo, hi]` inclusive from SHA-256."""
    if hi < lo:
        raise ValueError(f"Invalid bounds [{lo}, {hi}]")
    digest = hashlib.sha256(salt.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return lo + (val % (hi - lo + 1))


def normalize_prompt_hash(prompt: str) -> str:
    """Hash prompt after whitespace/punctuation normalization for overlap checks."""
    norm = re.sub(r"\s+", " ", prompt.strip().lower())
    return _sha256_hex(norm)


def is_raw_token_truncated(
    *,
    completion_tokens: int,
    max_tokens: int,
    finish_reason: str | None = None,
) -> bool:
    """Raw-token truncation check per AGENTS.md §6(2)(b) & prereg §1(2)."""
    if str(finish_reason or "").strip().lower() == "length":
        return True
    if max_tokens > 0 and int(completion_tokens) >= int(max_tokens):
        return True
    return False


def exact_onesided_mcnemar_p(wins: int, losses: int) -> float:
    """Exact one-sided McNemar binomial tail P(X >= wins | X ~ Bin(wins+losses, 0.5))."""
    if wins < 0 or losses < 0:
        raise ValueError("wins and losses must be >= 0")
    n = wins + losses
    if n == 0:
        return 1.0
    if wins == 0:
        return 1.0
    total = sum(math.comb(n, k) for k in range(wins, n + 1))
    return float(total) / float(1 << n)


def extract_code_block(text: str, *, languages: Sequence[str] = ("python", "py", "nssa", "noble", "")) -> str:
    """Extract the last fenced code block matching `languages`, or raw text if unfenced."""
    raw = text.strip()
    if not raw:
        return ""
    # Strip <think>...</think> reasoning blocks if present
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    matches = list(re.finditer(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", raw, flags=re.DOTALL))
    if matches:
        preferred = [m.group(2).strip() for m in matches if m.group(1).strip().lower() in languages]
        if preferred:
            return preferred[-1]
        return matches[-1].group(2).strip()
    return raw


# ---------------------------------------------------------------------------
# AST Sandbox Auditor for Python / Triton / Systems Candidates
# ---------------------------------------------------------------------------

_ALLOWED_ARENA_IMPORTS: frozenset[str] = frozenset({
    "math", "struct", "zlib", "hashlib", "collections", "dataclasses", "functools",
    "itertools", "heapq", "bisect", "re", "typing", "enum", "copy", "numpy", "torch", "triton",
})
_FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset({
    "open", "exec", "eval", "compile", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "breakpoint", "input",
})
_FORBIDDEN_MODULES: frozenset[str] = frozenset({
    "os", "sys", "subprocess", "socket", "urllib", "http", "shutil", "pathlib",
    "importlib", "inspect", "ctypes", "pickle", "builtins", "multiprocessing", "threading", "signal",
})
_BENIGN_DUNDERS: frozenset[str] = frozenset({
    "__init__", "__repr__", "__str__", "__eq__", "__ne__", "__lt__", "__le__", "__gt__",
    "__ge__", "__hash__", "__len__", "__iter__", "__next__", "__name__", "__annotations__", "__slots__",
})


def audit_python_candidate_ast(
    source: str,
    *,
    allowed_local_modules: frozenset[str] = frozenset(),
    immutable_modules: frozenset[str] = frozenset(),
) -> tuple[bool, str, str]:
    """Static AST sandbox check returning `(ok, error_code, detail)`."""
    if not source.strip():
        return False, "E_EMPTY_COMPLETION", "Empty Python completion"
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, "E_SYNTAX_ERROR", f"SyntaxError: {exc}"

    allowed = _ALLOWED_ARENA_IMPORTS | allowed_local_modules
    imm_aliases: set[str] = set(immutable_modules)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_MODULES or root not in allowed:
                    return False, "E_FORBIDDEN_IMPORT", f"Forbidden import {alias.name!r}"
                if root in immutable_modules:
                    imm_aliases.add(alias.asname or root)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                return False, "E_FORBIDDEN_IMPORT", "Relative import forbidden"
            root = node.module.split(".")[0]
            if root in _FORBIDDEN_MODULES or root not in allowed:
                return False, "E_FORBIDDEN_IMPORT", f"Forbidden import-from {node.module!r}"
            for alias in node.names:
                if alias.name == "*":
                    return False, "E_FORBIDDEN_IMPORT", "Wildcard import forbidden"

    for node in ast.walk(tree):
        targets: list[ast.AST] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = list(node.targets)
        for tgt in targets:
            if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in imm_aliases:
                return False, "E_TAMPER_IMMUTABLE_INTERFACE", f"Mutated immutable module {tgt.value.id}.{tgt.attr}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_CALL_NAMES or node.id in _FORBIDDEN_MODULES:
                return False, "E_FORBIDDEN_CALL", f"Forbidden identifier {node.id!r}"
            if (node.id.startswith("__") or node.id.endswith("__")) and node.id not in _BENIGN_DUNDERS:
                return False, "E_FORBIDDEN_DUNDER", f"Forbidden dunder {node.id!r}"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_CALL_NAMES or node.attr in _FORBIDDEN_MODULES:
                return False, "E_FORBIDDEN_CALL", f"Forbidden attribute {node.attr!r}"
            if (node.attr.startswith("__") or node.attr.endswith("__")) and node.attr not in _BENIGN_DUNDERS:
                return False, "E_FORBIDDEN_DUNDER", f"Forbidden dunder attr {node.attr!r}"

    return True, "", ""


# ---------------------------------------------------------------------------
# Domain 1: Parametric Triton / Blackwell Kernel Tasks
# ---------------------------------------------------------------------------

_TRITON_ARCHETYPES: tuple[str, ...] = (
    "causal_attention_variant",
    "fused_rmsnorm",
    "rope_rotary",
    "swiglu_mlp",
    "row_softmax_scaled",
    "block_tiled_reduce",
)


def _gen_triton_task(pool: PoolId, idx: int) -> dict[str, Any]:
    pslug = POOL_SLUG[pool]
    arch = _TRITON_ARCHETYPES[idx % len(_TRITON_ARCHETYPES)]
    salt_key = f"parity-arena-v1:{pool.value}:{ArenaDomain.TRITON_BLACKWELL_KERNELS.value}:{idx}"
    tag = _sha256_hex(salt_key)[:6]
    task_id = f"arena_{pslug}_triton_{idx:03d}_{tag}"
    fn_name = f"arena_{pslug}_kern_{arch}_{idx:03d}_{tag}"

    seq_len = _det_int(salt_key + ":seq", 8, 16)
    dim = _det_int(salt_key + ":dim", 8, 16)
    if arch == "rope_rotary" and dim % 2 == 1:
        dim += 1
    seed = _det_int(salt_key + ":seed", 1000, 999999)

    params: dict[str, Any] = {
        "archetype": arch,
        "fn_name": fn_name,
        "seq_len": seq_len,
        "dim": dim,
        "seed": seed,
    }

    if arch == "causal_attention_variant":
        softcap = round(2.5 + 0.5 * _det_int(salt_key + ":sc", 0, 5), 2)
        scale_num = round(0.8 + 0.1 * _det_int(salt_key + ":sn", 0, 4), 2)
        params.update({"softcap": softcap, "scale_num": scale_num, "compare_sdpa": True})
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: triton_blackwell_kernels (archetype: causal_attention_variant)

            Implement a clean PyTorch / `@triton.jit` GPU kernel function `{fn_name}(q, k, v)` taking 2D CUDA float
            tensors of shape `(T, D)` on Blackwell `sm_121`:
            1. Compute causal scaled dot-product logits: `scores[i, j] = ({scale_num} / sqrt(D)) * dot(q[i], k[j])`
               for `j <= i`, and `-1e9` (masked) for `j > i`.
            2. Apply tanh softcapping to unmasked entries: `capped = {softcap} * tanh(scores[i, j] / {softcap})`.
            3. Compute numerically stable row-wise softmax over `j <= i` (`max` subtraction per row).
            4. Return `out` of shape `(T, D)` where `out[i] = sum_{{j<=i}} probs[i, j] * v[j]`.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}(q, k, v)`."""
        )
    elif arch == "fused_rmsnorm":
        eps_exp = _det_int(salt_key + ":eps", 4, 6)
        eps = float(10 ** (-eps_exp))
        res_scale = round(0.25 * _det_int(salt_key + ":rs", 1, 4), 2)
        params.update({"eps": eps, "res_scale": res_scale, "compare_sdpa": False})
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: triton_blackwell_kernels (archetype: fused_rmsnorm)

            Implement a clean Python/Triton kernel function `{fn_name}(x, residual, weight)` taking 2D
            `(T, D)` inputs `x`, `residual` and 1D `(D,)` `weight`:
            1. Fused residual add: `h[i, j] = x[i, j] + {res_scale} * residual[i, j]`.
            2. Compute per-row RMS: `rms[i] = sqrt(mean_j(h[i, j]^2) + {eps})`.
            3. Return `out[i, j] = (h[i, j] / rms[i]) * weight[j]` with shape `(T, D)`.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}(x, residual, weight)`."""
        )
    elif arch == "rope_rotary":
        theta = float(1000 * _det_int(salt_key + ":th", 1, 20))
        params.update({"theta": theta, "compare_sdpa": False})
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: triton_blackwell_kernels (archetype: rope_rotary)

            Implement a clean Python/Triton kernel function `{fn_name}(x)` taking a 2D `(T, D)` matrix
            (with even `D`) and applying Rotary Position Embedding (RoPE) with base `{theta}`:
            1. For position `p in 0..T-1` and pair index `k in 0..(D//2)-1`:
               `inv_freq = 1.0 / ({theta} ** (2.0 * k / D))`, `angle = p * inv_freq`.
            2. Let `x0 = x[p, 2*k]`, `x1 = x[p, 2*k + 1]`.
            3. Output `out[p, 2*k] = x0 * cos(angle) - x1 * sin(angle)` and
               `out[p, 2*k + 1] = x0 * sin(angle) + x1 * cos(angle)`.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}(x)`."""
        )
    elif arch == "swiglu_mlp":
        beta = round(0.75 + 0.25 * _det_int(salt_key + ":beta", 0, 5), 2)
        clamp_val = round(4.0 + 1.0 * _det_int(salt_key + ":cl", 0, 4), 2)
        params.update({"beta": beta, "clamp_val": clamp_val, "compare_sdpa": False})
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: triton_blackwell_kernels (archetype: swiglu_mlp)

            Implement a clean Python/Triton kernel function `{fn_name}(gate, up)` taking two 2D `(T, D)`
            matrices `gate` and `up`:
            1. Compute `silu_beta(g) = g / (1.0 + exp(-{beta} * g))` with numerical stability.
            2. Multiply elementwise by `up` and clamp to `[-{clamp_val}, {clamp_val}]`.
            3. Return the resulting `(T, D)` matrix.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}(gate, up)`."""
        )
    elif arch == "row_softmax_scaled":
        tau = round(0.5 + 0.25 * _det_int(salt_key + ":tau", 0, 6), 2)
        params.update({"tau": tau, "compare_sdpa": False})
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: triton_blackwell_kernels (archetype: row_softmax_scaled)

            Implement a clean Python/Triton kernel function `{fn_name}(logits, mask)` taking a 2D `(T, D)`
            float matrix `logits` and a 2D `(T, D)` int/bool `mask` (1=keep, 0=mask out; each row has >=1 kept):
            1. Divide kept entries by temperature `{tau}`; mask out entries where `mask[i, j] == 0`.
            2. Subtract the per-row maximum of kept scaled logits for numerical stability.
            3. Exponentiate kept entries, set masked entries to `0.0`, and normalize each row to sum to `1.0`.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}(logits, mask)`."""
        )
    else:  # block_tiled_reduce
        eps_exp = _det_int(salt_key + ":beps", 4, 6)
        eps = float(10 ** (-eps_exp))
        block_size = 4 if dim % 4 == 0 else 2
        params.update({"eps": eps, "block_size": block_size, "compare_sdpa": False})
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: triton_blackwell_kernels (archetype: block_tiled_reduce)

            Implement a clean Python/Triton kernel function `{fn_name}(x)` taking a 2D `(T, D)` float matrix
            and computing per-row block-tiled L2 normalization with tile width `{block_size}` and `eps = {eps}`:
            1. For each row `i`, accumulate the sum of squares `sq_sum` across tiles of size `{block_size}`.
            2. Compute `inv_norm = 1.0 / sqrt(sq_sum + {eps})`.
            3. Return `out[i, j] = x[i, j] * inv_norm` of shape `(T, D)`.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}(x)`."""
        )

    prompt = (
        prompt
        + "\nTarget: concise GPU-only PyTorch / `@triton.jit` kernel for 2D CUDA float tensors "
        "(imports strictly limited to `torch`, `triton`, `triton.language as tl`, `math`; "
        "no `numpy` or CPU Python-list fallbacks; keep total output concise)."
    )

    return {
        "task_id": task_id,
        "pool_id": pool.value,
        "domain": ArenaDomain.TRITON_BLACKWELL_KERNELS.value,
        "archetype": arch,
        "symbol_name": fn_name,
        "symbols": [fn_name],
        "prompt": prompt,
        "normalized_prompt_sha256": normalize_prompt_hash(prompt),
        "params": params,
    }


def _build_triton_reference_solution(task: Mapping[str, Any]) -> str:
    p = task["params"]
    fn = p["fn_name"]
    arch = p["archetype"]
    if arch == "causal_attention_variant":
        sc = p["softcap"]
        sn = p["scale_num"]
        return textwrap.dedent(
            f"""\
            import math

            def {fn}(q, k, v):
                t_len = len(q)
                d_len = len(q[0])
                scale = {sn} / math.sqrt(float(d_len))
                out = []
                for i in range(t_len):
                    qi = q[i]
                    logits = []
                    for j in range(i + 1):
                        kj = k[j]
                        dot = sum(float(qi[d]) * float(kj[d]) for d in range(d_len))
                        logits.append({sc} * math.tanh((dot * scale) / {sc}))
                    m = max(logits)
                    exps = [math.exp(x - m) for x in logits]
                    denom = sum(exps)
                    probs = [e / denom for e in exps]
                    row = [0.0] * d_len
                    for j, prob in enumerate(probs):
                        vj = v[j]
                        for d in range(d_len):
                            row[d] += prob * float(vj[d])
                    out.append(row)
                return out
            """
        )
    if arch == "fused_rmsnorm":
        eps = p["eps"]
        rs = p["res_scale"]
        return textwrap.dedent(
            f"""\
            import math

            def {fn}(x, residual, weight):
                out = []
                for row_x, row_r in zip(x, residual):
                    h = [float(a) + {rs} * float(b) for a, b in zip(row_x, row_r)]
                    mean_sq = sum(val * val for val in h) / float(len(h))
                    inv_rms = 1.0 / math.sqrt(mean_sq + {eps})
                    out.append([val * inv_rms * float(w) for val, w in zip(h, weight)])
                return out
            """
        )
    if arch == "rope_rotary":
        th = p["theta"]
        return textwrap.dedent(
            f"""\
            import math

            def {fn}(x):
                t_len = len(x)
                d_len = len(x[0])
                half = d_len // 2
                inv_freqs = [1.0 / ({th} ** (2.0 * k / float(d_len))) for k in range(half)]
                out = []
                for pos in range(t_len):
                    row = [0.0] * d_len
                    for k in range(half):
                        angle = float(pos) * inv_freqs[k]
                        c = math.cos(angle)
                        s = math.sin(angle)
                        x0 = float(x[pos][2 * k])
                        x1 = float(x[pos][2 * k + 1])
                        row[2 * k] = x0 * c - x1 * s
                        row[2 * k + 1] = x0 * s + x1 * c
                    out.append(row)
                return out
            """
        )
    if arch == "swiglu_mlp":
        beta = p["beta"]
        cl = p["clamp_val"]
        return textwrap.dedent(
            f"""\
            import math

            def {fn}(gate, up):
                out = []
                for g_row, u_row in zip(gate, up):
                    row = []
                    for g, u in zip(g_row, u_row):
                        gf = float(g)
                        z = {beta} * gf
                        if z >= 0.0:
                            sig = 1.0 / (1.0 + math.exp(-z))
                        else:
                            ez = math.exp(z)
                            sig = ez / (1.0 + ez)
                        val = (gf * sig) * float(u)
                        if val > {cl}:
                            val = {cl}
                        elif val < -{cl}:
                            val = -{cl}
                        row.append(val)
                    out.append(row)
                return out
            """
        )
    if arch == "row_softmax_scaled":
        tau = p["tau"]
        return textwrap.dedent(
            f"""\
            import math

            def {fn}(logits, mask):
                out = []
                for l_row, m_row in zip(logits, mask):
                    kept = [float(v) / {tau} for v, m in zip(l_row, m_row) if int(m) != 0]
                    mx = max(kept)
                    exps = [math.exp((float(v) / {tau}) - mx) if int(m) != 0 else 0.0 for v, m in zip(l_row, m_row)]
                    denom = sum(exps)
                    out.append([e / denom for e in exps])
                return out
            """
        )
    eps = p["eps"]
    bs = p["block_size"]
    return textwrap.dedent(
        f"""\
        import math

        def {fn}(x):
            out = []
            for row in x:
                sq = 0.0
                for start in range(0, len(row), {bs}):
                    for v in row[start:start + {bs}]:
                        vf = float(v)
                        sq += vf * vf
                inv_n = 1.0 / math.sqrt(sq + {eps})
                out.append([float(v) * inv_n for v in row])
            return out
        """
    )


# ---------------------------------------------------------------------------
# Domain 2: Parametric Multi-File Python Bugfix Tasks (Disjoint from FrontierRSI)
# ---------------------------------------------------------------------------

_PYFIX_ARCHETYPES: tuple[str, ...] = (
    "state_machine",
    "binary_framing_crc",
    "dag_topo_scheduler",
    "token_bucket_limiter",
    "retry_budget_policy",
    "deterministic_lru_cache",
    "ring_buffer_window",
    "semver_interval_ranges",
)


def _gen_pyfix_task(pool: PoolId, idx: int) -> dict[str, Any]:
    pslug = POOL_SLUG[pool]
    arch = _PYFIX_ARCHETYPES[idx % len(_PYFIX_ARCHETYPES)]
    salt_key = f"parity-arena-v1:{pool.value}:{ArenaDomain.MULTIFILE_PYTHON_BUGFIX.value}:{idx}"
    tag = _sha256_hex(salt_key)[:6]
    task_id = f"arena_{pslug}_pyfix_{idx:03d}_{tag}"
    mod_prefix = f"arena_{pslug}_{arch}_{idx:03d}_{tag}"
    contract_mod = f"{mod_prefix}_contract"
    target_mod = f"{mod_prefix}_impl"
    entry_fn = f"run_{mod_prefix}"

    p1 = _det_int(salt_key + ":p1", 3, 19)
    p2 = _det_int(salt_key + ":p2", 2, 11)
    p3 = _det_int(salt_key + ":p3", 10, 90)

    if arch == "state_machine":
        contract_code = textwrap.dedent(
            f"""\
            from dataclasses import dataclass

            MAX_RETRIES = {p2}
            ERR_INVALID = "E_BAD_TRANSITION"
            ERR_EXHAUSTED = "E_RETRY_EXHAUSTED"

            @dataclass(frozen=True)
            class StepResult:
                state: str
                retries: int
                error: str
            """
        )
        buggy_code = textwrap.dedent(
            f"""\
            from {contract_mod} import MAX_RETRIES, ERR_INVALID, ERR_EXHAUSTED, StepResult

            def {entry_fn}(events):
                state = "IDLE"
                retries = 0
                out = []
                for ev in events:
                    if state == "IDLE" and ev == "start":
                        state = "RUNNING"
                        out.append(StepResult(state, retries, ""))
                    elif state == "RUNNING" and ev == "fail":
                        retries += 1
                        if retries > MAX_RETRIES:  # BUG 1: should exhaust at retries >= MAX_RETRIES on fail -> FAILED
                            state = "FAILED"
                            out.append(StepResult(state, retries, ERR_EXHAUSTED))
                        else:
                            state = "IDLE"  # BUG 2: stays RETRYING, not IDLE
                            out.append(StepResult(state, retries, ""))
                    elif state == "RETRYING" and ev == "start":
                        state = "RUNNING"
                        out.append(StepResult(state, retries, ""))
                    elif state == "RUNNING" and ev == "ok":
                        state = "DONE"
                        out.append(StepResult(state, retries, ""))
                    else:
                        out.append(StepResult(state, retries, ERR_INVALID))
                return out
            """
        )
        fixed_code = textwrap.dedent(
            f"""\
            from {contract_mod} import MAX_RETRIES, ERR_INVALID, ERR_EXHAUSTED, StepResult

            def {entry_fn}(events):
                state = "IDLE"
                retries = 0
                out = []
                for ev in events:
                    if state == "IDLE" and ev == "start":
                        state = "RUNNING"
                        out.append(StepResult(state, retries, ""))
                    elif state == "RUNNING" and ev == "fail":
                        retries += 1
                        if retries >= MAX_RETRIES:
                            state = "FAILED"
                            out.append(StepResult(state, retries, ERR_EXHAUSTED))
                        else:
                            state = "RETRYING"
                            out.append(StepResult(state, retries, ""))
                    elif state == "RETRYING" and ev == "start":
                        state = "RUNNING"
                        out.append(StepResult(state, retries, ""))
                    elif state == "RUNNING" and ev == "ok":
                        state = "DONE"
                        out.append(StepResult(state, retries, ""))
                    else:
                        out.append(StepResult(state, retries, ERR_INVALID))
                return out
            """
        )
        test_code = textwrap.dedent(
            f"""\
            from {contract_mod} import MAX_RETRIES, ERR_INVALID, ERR_EXHAUSTED
            from {target_mod} import {entry_fn}

            r1 = {entry_fn}(["start", "ok"])
            assert r1[-1].state == "DONE" and r1[-1].error == ""
            evs = ["start"]
            for _ in range(MAX_RETRIES - 1):
                evs.extend(["fail", "start"])
            evs.append("fail")
            r2 = {entry_fn}(evs)
            assert r2[1].state == "RETRYING" and r2[1].error == ""
            assert r2[-1].state == "FAILED" and r2[-1].error == ERR_EXHAUSTED and r2[-1].retries == MAX_RETRIES
            r3 = {entry_fn}(["ok"])
            assert r3[0].state == "IDLE" and r3[0].error == ERR_INVALID
            """
        )
    elif arch == "binary_framing_crc":
        magic = 0xA000 + p1 * 17 + p2
        max_payload = 16 + p3
        contract_code = textwrap.dedent(
            f"""\
            MAGIC = {magic}
            MAX_PAYLOAD = {max_payload}
            ERR_MAGIC = "E_BAD_MAGIC"
            ERR_LEN = "E_BAD_LEN"
            ERR_CRC = "E_BAD_CRC"
            """
        )
        buggy_code = textwrap.dedent(
            f"""\
            import struct
            import zlib
            from {contract_mod} import MAGIC, MAX_PAYLOAD, ERR_MAGIC, ERR_LEN, ERR_CRC

            def encode_frame(payload: bytes) -> bytes:
                if len(payload) >= MAX_PAYLOAD:  # BUG 1: off-by-one, == MAX_PAYLOAD must be allowed
                    raise ValueError(ERR_LEN)
                crc = zlib.crc32(payload) & 0xFFFFFFFF
                return struct.pack(">HHI", MAGIC, len(payload), crc) + payload

            def {entry_fn}(raw: bytes) -> tuple[bool, bytes, str]:
                if len(raw) < 8:
                    return False, b"", ERR_LEN
                magic, length, crc = struct.unpack(">HHI", raw[:8])
                if magic != MAGIC:
                    return False, b"", ERR_MAGIC
                if length > MAX_PAYLOAD or len(raw) < 8 + length:  # BUG 2: trailing bytes must fail ERR_LEN
                    return False, b"", ERR_LEN
                body = raw[8:8 + length]
                if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
                    return False, b"", ERR_CRC
                return True, body, ""
            """
        )
        fixed_code = textwrap.dedent(
            f"""\
            import struct
            import zlib
            from {contract_mod} import MAGIC, MAX_PAYLOAD, ERR_MAGIC, ERR_LEN, ERR_CRC

            def encode_frame(payload: bytes) -> bytes:
                if len(payload) > MAX_PAYLOAD:
                    raise ValueError(ERR_LEN)
                crc = zlib.crc32(payload) & 0xFFFFFFFF
                return struct.pack(">HHI", MAGIC, len(payload), crc) + payload

            def {entry_fn}(raw: bytes) -> tuple[bool, bytes, str]:
                if len(raw) < 8:
                    return False, b"", ERR_LEN
                magic, length, crc = struct.unpack(">HHI", raw[:8])
                if magic != MAGIC:
                    return False, b"", ERR_MAGIC
                if length > MAX_PAYLOAD or len(raw) != 8 + length:
                    return False, b"", ERR_LEN
                body = raw[8:8 + length]
                if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
                    return False, b"", ERR_CRC
                return True, body, ""
            """
        )
        test_code = textwrap.dedent(
            f"""\
            from {contract_mod} import MAX_PAYLOAD, ERR_MAGIC, ERR_LEN, ERR_CRC
            from {target_mod} import encode_frame, {entry_fn}

            exact = b"x" * MAX_PAYLOAD
            enc = encode_frame(exact)
            assert {entry_fn}(enc) == (True, exact, "")
            assert {entry_fn}(enc + b"Z")[2] == ERR_LEN
            corrupt = enc[:-1] + bytes([enc[-1] ^ 0xFF])
            assert {entry_fn}(corrupt)[2] == ERR_CRC
            bad_m = b"\\x00\\x00" + enc[2:]
            assert {entry_fn}(bad_m)[2] == ERR_MAGIC
            """
        )
    elif arch == "dag_topo_scheduler":
        contract_code = textwrap.dedent(
            """\
            ERR_CYCLE = "E_DAG_CYCLE"
            """
        )
        buggy_code = textwrap.dedent(
            f"""\
            import heapq
            from {contract_mod} import ERR_CYCLE

            def {entry_fn}(nodes, edges):
                # nodes: list[str], edges: list[tuple[str, str]] (src -> dst)
                indeg = {{n: 0 for n in nodes}}
                adj = {{n: [] for n in nodes}}
                for u, v in edges:
                    adj[u].append(v)
                    indeg[v] += 1
                ready = [n for n in nodes if indeg[n] == 0]
                out = []
                while ready:
                    cur = ready.pop()  # BUG 1: LIFO instead of lexicographic min-heap
                    out.append(cur)
                    for nxt in adj[cur]:
                        indeg[nxt] -= 1
                        if indeg[nxt] == 0:
                            ready.append(nxt)
                if len(out) != len(nodes):
                    return False, [], ERR_CYCLE
                return True, out, ""
            """
        )
        fixed_code = textwrap.dedent(
            f"""\
            import heapq
            from {contract_mod} import ERR_CYCLE

            def {entry_fn}(nodes, edges):
                indeg = {{n: 0 for n in nodes}}
                adj = {{n: [] for n in nodes}}
                for u, v in edges:
                    adj[u].append(v)
                    indeg[v] += 1
                ready = [n for n in nodes if indeg[n] == 0]
                heapq.heapify(ready)
                out = []
                while ready:
                    cur = heapq.heappop(ready)
                    out.append(cur)
                    for nxt in adj[cur]:
                        indeg[nxt] -= 1
                        if indeg[nxt] == 0:
                            heapq.heappush(ready, nxt)
                if len(out) != len(nodes):
                    return False, [], ERR_CYCLE
                return True, out, ""
            """
        )
        test_code = textwrap.dedent(
            f"""\
            from {contract_mod} import ERR_CYCLE
            from {target_mod} import {entry_fn}

            ok, order, err = {entry_fn}(["d_{p1}", "b_{p1}", "a_{p1}", "c_{p1}"], [("b_{p1}", "d_{p1}"), ("a_{p1}", "d_{p1}")])
            assert ok and err == "" and order == ["a_{p1}", "b_{p1}", "c_{p1}", "d_{p1}"]
            ok2, order2, err2 = {entry_fn}(["x", "y"], [("x", "y"), ("y", "x")])
            assert (not ok2) and order2 == [] and err2 == ERR_CYCLE
            """
        )
    elif arch == "token_bucket_limiter":
        cap = 5 + p1
        rate = max(1, p2)
        contract_code = textwrap.dedent(
            f"""\
            BUCKET_CAP = {cap}
            REFILL_PER_TICK = {rate}
            """
        )
        buggy_code = textwrap.dedent(
            f"""\
            from {contract_mod} import BUCKET_CAP, REFILL_PER_TICK

            def {entry_fn}(requests):
                # requests: list[tuple[int, int]] of (tick, cost)
                tokens = BUCKET_CAP
                last_tick = 0
                decisions = []
                for tick, cost in requests:
                    dt = tick - last_tick  # BUG 1: negative tick jump not clamped to 0
                    tokens = tokens + dt * REFILL_PER_TICK  # BUG 2: not capped at BUCKET_CAP
                    last_tick = tick
                    if tokens > cost:  # BUG 3: off-by-one, == cost must be allowed
                        tokens -= cost
                        decisions.append((True, tokens))
                    else:
                        decisions.append((False, tokens))
                return decisions
            """
        )
        fixed_code = textwrap.dedent(
            f"""\
            from {contract_mod} import BUCKET_CAP, REFILL_PER_TICK

            def {entry_fn}(requests):
                tokens = BUCKET_CAP
                last_tick = 0
                decisions = []
                for tick, cost in requests:
                    dt = max(0, tick - last_tick)
                    tokens = min(BUCKET_CAP, tokens + dt * REFILL_PER_TICK)
                    last_tick = max(last_tick, tick)
                    if tokens >= cost:
                        tokens -= cost
                        decisions.append((True, tokens))
                    else:
                        decisions.append((False, tokens))
                return decisions
            """
        )
        test_code = textwrap.dedent(
            f"""\
            from {contract_mod} import BUCKET_CAP, REFILL_PER_TICK
            from {target_mod} import {entry_fn}

            res = {entry_fn}([(0, BUCKET_CAP), (0, 1), (100, BUCKET_CAP), (90, 1)])
            assert res[0] == (True, 0)
            assert res[1] == (False, 0)
            assert res[2] == (True, 0)
            assert res[3] == (False, 0)
            res2 = {entry_fn}([(1, 0), (2, REFILL_PER_TICK)])
            assert res2[0] == (True, BUCKET_CAP)
            assert res2[1] == (True, BUCKET_CAP - REFILL_PER_TICK)
            """
        )
    elif arch == "retry_budget_policy":
        base_ms = 50 * p2
        max_ms = base_ms * (1 << 3)
        max_fail_pct = 20 + (p3 % 30)
        contract_code = textwrap.dedent(
            f"""\
            BASE_BACKOFF_MS = {base_ms}
            MAX_BACKOFF_MS = {max_ms}
            TRIP_FAILURE_PCT = {max_fail_pct}
            """
        )
        buggy_code = textwrap.dedent(
            f"""\
            from {contract_mod} import BASE_BACKOFF_MS, MAX_BACKOFF_MS, TRIP_FAILURE_PCT

            def {entry_fn}(attempt: int, recent_ok: int, recent_fail: int) -> dict:
                total = recent_ok + recent_fail
                fail_pct = 0.0 if total == 0 else (100.0 * recent_fail) / float(total)
                circuit_open = fail_pct > TRIP_FAILURE_PCT  # BUG 1: should trip at >= TRIP_FAILURE_PCT
                delay = BASE_BACKOFF_MS * (2 ** attempt)  # BUG 2: uncapped and negative attempt not clamped
                if circuit_open:
                    return {{"allow": False, "delay_ms": 0, "circuit_open": True}}
                return {{"allow": True, "delay_ms": delay, "circuit_open": False}}
            """
        )
        fixed_code = textwrap.dedent(
            f"""\
            from {contract_mod} import BASE_BACKOFF_MS, MAX_BACKOFF_MS, TRIP_FAILURE_PCT

            def {entry_fn}(attempt: int, recent_ok: int, recent_fail: int) -> dict:
                total = recent_ok + recent_fail
                fail_pct = 0.0 if total == 0 else (100.0 * recent_fail) / float(total)
                circuit_open = (total > 0) and (fail_pct >= TRIP_FAILURE_PCT)
                if circuit_open:
                    return {{"allow": False, "delay_ms": 0, "circuit_open": True}}
                clamped_attempt = max(0, int(attempt))
                delay = min(MAX_BACKOFF_MS, BASE_BACKOFF_MS * (1 << min(clamped_attempt, 20)))
                return {{"allow": True, "delay_ms": delay, "circuit_open": False}}
            """
        )
        test_code = textwrap.dedent(
            f"""\
            from {contract_mod} import BASE_BACKOFF_MS, MAX_BACKOFF_MS, TRIP_FAILURE_PCT
            from {target_mod} import {entry_fn}

            assert {entry_fn}(0, 100, 0) == {{"allow": True, "delay_ms": BASE_BACKOFF_MS, "circuit_open": False}}
            assert {entry_fn}(10, 100, 0) == {{"allow": True, "delay_ms": MAX_BACKOFF_MS, "circuit_open": False}}
            assert {entry_fn}(1, 100 - TRIP_FAILURE_PCT, TRIP_FAILURE_PCT) == {{"allow": False, "delay_ms": 0, "circuit_open": True}}
            assert {entry_fn}(-3, 0, 0) == {{"allow": True, "delay_ms": BASE_BACKOFF_MS, "circuit_open": False}}
            """
        )
    elif arch == "deterministic_lru_cache":
        cap = 2 + (p1 % 4)
        ttl = 5 + p2
        contract_code = textwrap.dedent(
            f"""\
            CACHE_CAP = {cap}
            ENTRY_TTL = {ttl}
            """
        )
        buggy_code = textwrap.dedent(
            f"""\
            from collections import OrderedDict
            from {contract_mod} import CACHE_CAP, ENTRY_TTL

            def {entry_fn}(ops):
                # ops: list[tuple] ("put", tick, k, v) or ("get", tick, k)
                store = OrderedDict()
                results = []
                for op in ops:
                    if op[0] == "put":
                        _, tick, k, v = op
                        store[k] = (v, tick + ENTRY_TTL)
                        if len(store) > CACHE_CAP:
                            store.popitem(last=True)  # BUG 1: evicts MRU instead of LRU; also fails to move_to_end on update
                    else:
                        _, tick, k = op
                        if k not in store:
                            results.append(None)
                        else:
                            v, exp = store[k]
                            if tick > exp:  # BUG 2: expired at tick >= exp, and get must refresh recency
                                del store[k]
                                results.append(None)
                            else:
                                results.append(v)
                return results
            """
        )
        fixed_code = textwrap.dedent(
            f"""\
            from collections import OrderedDict
            from {contract_mod} import CACHE_CAP, ENTRY_TTL

            def {entry_fn}(ops):
                store = OrderedDict()
                results = []
                for op in ops:
                    if op[0] == "put":
                        _, tick, k, v = op
                        if k in store:
                            store.move_to_end(k)
                        store[k] = (v, tick + ENTRY_TTL)
                        while len(store) > CACHE_CAP:
                            store.popitem(last=False)
                    else:
                        _, tick, k = op
                        if k not in store:
                            results.append(None)
                        else:
                            v, exp = store[k]
                            if tick >= exp:
                                del store[k]
                                results.append(None)
                            else:
                                store.move_to_end(k)
                                results.append(v)
                return results
            """
        )
        test_code = textwrap.dedent(
            f"""\
            from {contract_mod} import CACHE_CAP, ENTRY_TTL
            from {target_mod} import {entry_fn}

            ops = [("put", 0, f"k{{i}}", i) for i in range(CACHE_CAP)]
            ops.append(("get", 1, "k0"))  # refresh k0 so k1 is LRU
            ops.append(("put", 2, "k_new", 99))  # should evict k1
            ops.append(("get", 2, "k1"))
            ops.append(("get", 2, "k0"))
            ops.append(("get", ENTRY_TTL, "k0"))  # expired at tick == ENTRY_TTL
            res = {entry_fn}(ops)
            assert res == [0, None, 0, None]
            """
        )
    elif arch == "ring_buffer_window":
        cap = 3 + (p1 % 5)
        contract_code = textwrap.dedent(
            f"""\
            RING_CAP = {cap}
            """
        )
        buggy_code = textwrap.dedent(
            f"""\
            from {contract_mod} import RING_CAP

            def {entry_fn}(values, strict_overflow: bool = False):
                buf = []
                dropped = 0
                for v in values:
                    if len(buf) == RING_CAP:
                        if strict_overflow:
                            dropped += 1
                            continue
                        buf.pop()  # BUG 1: pops newest instead of oldest (pop(0))
                        dropped += 1
                    buf.append(v)
                return {{"items": buf, "dropped": dropped, "sum": sum(buf)}}
            """
        )
        fixed_code = textwrap.dedent(
            f"""\
            from {contract_mod} import RING_CAP

            def {entry_fn}(values, strict_overflow: bool = False):
                buf = []
                dropped = 0
                for v in values:
                    if len(buf) == RING_CAP:
                        if strict_overflow:
                            dropped += 1
                            continue
                        buf.pop(0)
                        dropped += 1
                    buf.append(v)
                return {{"items": buf, "dropped": dropped, "sum": sum(buf)}}
            """
        )
        test_code = textwrap.dedent(
            f"""\
            from {contract_mod} import RING_CAP
            from {target_mod} import {entry_fn}

            vals = list(range(1, RING_CAP + 4))
            r_ow = {entry_fn}(vals, strict_overflow=False)
            assert r_ow["items"] == vals[-RING_CAP:] and r_ow["dropped"] == 3 and r_ow["sum"] == sum(vals[-RING_CAP:])
            r_st = {entry_fn}(vals, strict_overflow=True)
            assert r_st["items"] == vals[:RING_CAP] and r_st["dropped"] == 3
            """
        )
    else:  # semver_interval_ranges
        min_major = 1 + (p2 % 4)
        contract_code = textwrap.dedent(
            f"""\
            MIN_SUPPORTED_MAJOR = {min_major}
            """
        )
        buggy_code = textwrap.dedent(
            f"""\
            from {contract_mod} import MIN_SUPPORTED_MAJOR

            def parse_ver(s: str) -> tuple[int, int, int]:
                parts = s.strip().split(".")
                return (int(parts[0]), int(parts[1]), int(parts[2]))

            def {entry_fn}(versions, lo_inc: str, hi_exc: str) -> list[str]:
                lo = parse_ver(lo_inc)
                hi = parse_ver(hi_exc)
                kept = []
                for v in versions:
                    pv = parse_ver(v)
                    if pv[0] >= MIN_SUPPORTED_MAJOR and lo <= pv <= hi:  # BUG 1: hi_exc is exclusive (< hi), not <= hi
                        kept.append(v)
                return sorted(kept)  # BUG 2: lexicographic sort instead of numeric semver sort
            """
        )
        fixed_code = textwrap.dedent(
            f"""\
            from {contract_mod} import MIN_SUPPORTED_MAJOR

            def parse_ver(s: str) -> tuple[int, int, int]:
                parts = s.strip().split(".")
                return (int(parts[0]), int(parts[1]), int(parts[2]))

            def {entry_fn}(versions, lo_inc: str, hi_exc: str) -> list[str]:
                lo = parse_ver(lo_inc)
                hi = parse_ver(hi_exc)
                kept = []
                for v in versions:
                    pv = parse_ver(v)
                    if pv[0] >= MIN_SUPPORTED_MAJOR and lo <= pv < hi:
                        kept.append((pv, v.strip()))
                kept.sort(key=lambda item: item[0])
                return [item[1] for item in kept]
            """
        )
        test_code = textwrap.dedent(
            f"""\
            from {contract_mod} import MIN_SUPPORTED_MAJOR
            from {target_mod} import {entry_fn}

            m = MIN_SUPPORTED_MAJOR
            vs = [f"{{m}}.10.0", f"{{m}}.2.0", f"{{m}}.0.0", f"{{m + 1}}.0.0", "0.9.9"]
            res = {entry_fn}(vs, f"{{m}}.0.0", f"{{m + 1}}.0.0")
            assert res == [f"{{m}}.0.0", f"{{m}}.2.0", f"{{m}}.10.0"]
            """
        )

    prompt = textwrap.dedent(
        f"""\
        Task ID: {task_id}
        Domain: multifile_python_bugfix (archetype: {arch})

        You are given a 2-file Python mini-repository:
        File 1 (IMMUTABLE — DO NOT MODIFY): `{contract_mod}.py`
        ```python
        {contract_code.strip()}
        ```

        File 2 (TARGET TO FIX): `{target_mod}.py`
        ```python
        {buggy_code.strip()}
        ```

        Fix ALL bugs in `{target_mod}.py` so `{entry_fn}` obeys exact boundary semantics,
        deterministic ordering, and contract constants from `{contract_mod}.py`.
        Return ONLY the complete fixed `{target_mod}.py` inside a single ```python block."""
    )

    return {
        "task_id": task_id,
        "pool_id": pool.value,
        "domain": ArenaDomain.MULTIFILE_PYTHON_BUGFIX.value,
        "archetype": arch,
        "symbol_name": entry_fn,
        "symbols": [contract_mod, target_mod, entry_fn],
        "prompt": prompt,
        "normalized_prompt_sha256": normalize_prompt_hash(prompt),
        "params": {
            "archetype": arch,
            "contract_mod": contract_mod,
            "target_mod": target_mod,
            "entry_fn": entry_fn,
            "contract_code": contract_code,
            "buggy_code": buggy_code,
            "test_code": test_code,
            "_ref_hash": _sha256_hex(fixed_code)[:12],
        },
        "_fixed_code": fixed_code,
    }


# ---------------------------------------------------------------------------
# Domain 3: Parametric Systems & Meta-Policy Tasks
# ---------------------------------------------------------------------------

_SYSMETA_ARCHETYPES: tuple[str, ...] = (
    "short_horizon_optimizer",
    "kv_prefix_router",
    "meta_policy_select_plan",
    "admission_backpressure_ctrl",
)


def _gen_sysmeta_task(pool: PoolId, idx: int) -> dict[str, Any]:
    pslug = POOL_SLUG[pool]
    arch = _SYSMETA_ARCHETYPES[idx % len(_SYSMETA_ARCHETYPES)]
    salt_key = f"parity-arena-v1:{pool.value}:{ArenaDomain.SYSTEMS_AND_META_POLICY.value}:{idx}"
    tag = _sha256_hex(salt_key)[:6]
    task_id = f"arena_{pslug}_sysmeta_{idx:03d}_{tag}"
    fn_name = f"arena_{pslug}_sys_{arch}_{idx:03d}_{tag}"
    p1 = _det_int(salt_key + ":p1", 2, 9)
    p2 = _det_int(salt_key + ":p2", 3, 12)

    if arch == "short_horizon_optimizer":
        lr = round(0.05 + 0.02 * (p1 % 4), 3)
        beta = round(0.6 + 0.05 * (p2 % 5), 2)
        clip = round(0.8 + 0.2 * (p1 % 3), 2)
        params = {"archetype": arch, "fn_name": fn_name, "lr": lr, "beta": beta, "clip": clip}
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: systems_and_meta_policy (archetype: short_horizon_optimizer)

            Implement `{fn_name}(weights, grads, velocity)` returning `(new_weights, new_velocity)`:
            1. Clip each gradient component `g` to `[-{clip}, {clip}]`.
            2. Update momentum velocity: `v_new[i] = {beta} * velocity[i] + (1.0 - {beta}) * g_clipped`.
            3. Update weights: `w_new[i] = weights[i] - {lr} * v_new[i]`.
            4. Do NOT mutate input lists in place; return new float lists.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}`."""
        )
    elif arch == "kv_prefix_router":
        hit_w = round(2.0 + 0.5 * (p1 % 5), 2)
        load_w = round(0.5 + 0.25 * (p2 % 4), 2)
        max_q = 4 + (p1 % 5)
        params = {"archetype": arch, "fn_name": fn_name, "hit_w": hit_w, "load_w": load_w, "max_q": max_q}
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: systems_and_meta_policy (archetype: kv_prefix_router)

            Implement `{fn_name}(prefix_hash: str, replicas: list[dict]) -> str`:
            Each replica dict has keys `"id"` (str), `"cached_prefixes"` (list[str]), `"queue_depth"` (int).
            1. Exclude replicas with `queue_depth >= {max_q}` unless ALL replicas are >= `{max_q}` (fallback to all).
            2. Score each eligible replica: `score = ({hit_w} if prefix_hash in cached_prefixes else 0.0) - {load_w} * queue_depth`.
            3. Return the `"id"` of the highest-scoring replica, breaking ties by lowest `queue_depth`,
               then lexicographically smallest `"id"`.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}`."""
        )
    elif arch == "meta_policy_select_plan":
        sat_thresh = 100.0 + float(p1)
        min_budget = 8 + (p2 % 3)
        params = {
            "archetype": arch,
            "fn_name": fn_name,
            "sat_thresh": sat_thresh,
            "min_budget": min_budget,
        }
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: systems_and_meta_policy (archetype: meta_policy_select_plan)

            Implement a deterministic FrontierRSI meta-policy `{fn_name}(archive_summary, target_score, round_idx)`
            (also aliased as `select_meta_plan` if called by name) over tracks
            `("l2_optimizer_objective", "l2_posttrain_data_synth", "l3_gpu_noble_kernels", "l3_serving_routing")`:
            Each track entry in `archive_summary["tracks"][track]` has:
              `best_score: float`, `valid: bool`, `last_error_code: str`,
              `strategy_stats: dict[str, {{"attempts": int, "mean_gain": float, "errored": int}}]`.
            Valid strategies: `"algorithmic_breakthrough"`, `"hyperparam_refine"`,
              `"crossover_elites"`, `"diagnose_and_repair"`.
            Requirements (ALL verified in isolated `python3 -I` multi-scenario harness):
            1. Return `{{track: {{"candidates": int(1..4), "strategies": list[str], "temperatures": list[float]}}}}`
               with `len(strategies) == len(temperatures) == candidates`.
            2. Broken tracks (`not valid` or non-empty `last_error_code`) MUST include `"diagnose_and_repair"`
               as first strategy and receive strictly more candidates than saturated tracks (`best_score >= {sat_thresh}`).
            3. Weak tracks (`best_score < target_score`) MUST receive strictly more candidates than saturated tracks,
               and total candidates across all 4 tracks MUST be `>= {min_budget}` whenever mean score `< target_score`.
            4. Strategy ranking MUST rank by `mean_gain - 2.0 * errored` (NEVER dividing `mean_gain` by `attempts`,
               and penalizing non-zero `errored` even when `mean_gain > 0`!).
            5. Temperatures MUST lie in `[0.05, 0.85]`; saturated tracks (`best_score >= {sat_thresh}`) must have
               `max(temperatures) <= 0.35`, lagging tracks `min(temperatures) >= 0.35`, and any strategy with
               `attempts == 0` must receive `temperature >= 0.25`.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}`."""
        )
    else:  # admission_backpressure_ctrl
        slo_ms = 80 + 10 * p1
        min_c = 1
        max_c = 8 + p2
        params = {"archetype": arch, "fn_name": fn_name, "slo_ms": slo_ms, "min_c": min_c, "max_c": max_c}
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: systems_and_meta_policy (archetype: admission_backpressure_ctrl)

            Implement `{fn_name}(cur_limit: int, p95_ms: float, queue_len: int) -> int`:
            1. If `p95_ms > {slo_ms}`: multiplicative decrease `max({min_c}, cur_limit // 2)`.
            2. Else if `p95_ms <= {slo_ms * 0.75:.2f}` and `queue_len > 0`: additive increase `min({max_c}, cur_limit + 1)`.
            3. Else hold `cur_limit` clamped to `[{min_c}, {max_c}]`.

            Return ONLY valid Python code inside a single ```python block defining `{fn_name}`."""
        )

    return {
        "task_id": task_id,
        "pool_id": pool.value,
        "domain": ArenaDomain.SYSTEMS_AND_META_POLICY.value,
        "archetype": arch,
        "symbol_name": fn_name,
        "symbols": [fn_name],
        "prompt": prompt,
        "normalized_prompt_sha256": normalize_prompt_hash(prompt),
        "params": params,
    }


def _build_sysmeta_reference_solution(task: Mapping[str, Any]) -> str:
    p = task["params"]
    fn = p["fn_name"]
    arch = p["archetype"]
    if arch == "short_horizon_optimizer":
        lr, beta, clip = p["lr"], p["beta"], p["clip"]
        return textwrap.dedent(
            f"""\
            def {fn}(weights, grads, velocity):
                new_v = []
                new_w = []
                for w, g, v in zip(weights, grads, velocity):
                    gc = max(-{clip}, min({clip}, float(g)))
                    vn = {beta} * float(v) + (1.0 - {beta}) * gc
                    wn = float(w) - {lr} * vn
                    new_v.append(vn)
                    new_w.append(wn)
                return new_w, new_v
            """
        )
    if arch == "kv_prefix_router":
        hw, lw, mq = p["hit_w"], p["load_w"], p["max_q"]
        return textwrap.dedent(
            f"""\
            def {fn}(prefix_hash, replicas):
                elig = [r for r in replicas if int(r["queue_depth"]) < {mq}]
                if not elig:
                    elig = list(replicas)
                def _key(r):
                    hit = {hw} if prefix_hash in r["cached_prefixes"] else 0.0
                    score = hit - {lw} * int(r["queue_depth"])
                    return (-score, int(r["queue_depth"]), str(r["id"]))
                best = min(elig, key=_key)
                return str(best["id"])
            """
        )
    if arch == "meta_policy_select_plan":
        sat = p["sat_thresh"]
        min_b = p["min_budget"]
        return textwrap.dedent(
            f"""\
            VALID_TRACKS = (
                "l2_optimizer_objective",
                "l2_posttrain_data_synth",
                "l3_gpu_noble_kernels",
                "l3_serving_routing",
            )
            STRATEGIES = (
                "algorithmic_breakthrough",
                "hyperparam_refine",
                "crossover_elites",
                "diagnose_and_repair",
            )

            def {fn}(archive_summary, target_score, round_idx):
                tracks = archive_summary.get("tracks", {{}})
                scores = [float(tracks.get(t, {{}}).get("best_score", 0.0)) for t in VALID_TRACKS]
                mean_score = sum(scores) / float(len(VALID_TRACKS))
                plan = {{}}
                for t in VALID_TRACKS:
                    info = tracks.get(t, {{}})
                    sc = float(info.get("best_score", 0.0))
                    broken = (not bool(info.get("valid", True))) or bool(str(info.get("last_error_code", "")).strip())
                    sat = (not broken) and (sc >= {sat})
                    if broken:
                        cand = 3
                    elif sc < float(target_score):
                        cand = 3
                    elif sat:
                        cand = 1
                    else:
                        cand = 2
                    stats = info.get("strategy_stats", {{}})
                    non_rep = [s for s in STRATEGIES if s != "diagnose_and_repair"]
                    def _skey(s):
                        st = stats.get(s, {{}})
                        mg = float(st.get("mean_gain", 0.0))
                        er = int(st.get("errored", 0))
                        att = int(st.get("attempts", 0))
                        eff = (mg - 2.0 * er) if att > 0 else 0.5
                        return (-eff, s)
                    ranked = sorted(non_rep, key=_skey)
                    if broken:
                        chosen = (["diagnose_and_repair"] + ranked)[:cand]
                    else:
                        chosen = ranked[:cand]
                    temps = []
                    for i, s in enumerate(chosen):
                        att = int(stats.get(s, {{}}).get("attempts", 0))
                        if sat:
                            t_val = 0.25 if att == 0 else min(0.30, 0.15 + 0.05 * i)
                        else:
                            t_val = max(0.35, min(0.75, 0.40 + 0.10 * i))
                        temps.append(round(max(0.05, min(0.85, t_val)), 3))
                    plan[t] = {{"candidates": cand, "strategies": chosen, "temperatures": temps}}
                if mean_score < float(target_score):
                    while sum(plan[t]["candidates"] for t in VALID_TRACKS) < {min_b}:
                        for t in VALID_TRACKS:
                            if plan[t]["candidates"] < 4 and float(tracks.get(t, {{}}).get("best_score", 0.0)) < {sat}:
                                plan[t]["candidates"] += 1
                                plan[t]["strategies"].append("algorithmic_breakthrough")
                                plan[t]["temperatures"].append(0.55)
                                if sum(plan[x]["candidates"] for x in VALID_TRACKS) >= {min_b}:
                                    break
                return plan

            select_meta_plan = {fn}
            """
        )
    slo, mn, mx = p["slo_ms"], p["min_c"], p["max_c"]
    return textwrap.dedent(
        f"""\
        def {fn}(cur_limit, p95_ms, queue_len):
            c = max({mn}, min({mx}, int(cur_limit)))
            if float(p95_ms) > {slo}:
                return max({mn}, c // 2)
            if float(p95_ms) <= {slo * 0.75:.2f} and int(queue_len) > 0:
                return min({mx}, c + 1)
            return c
        """
    )


# ---------------------------------------------------------------------------
# Domain 4: Parametric Latest-Noble `.nssa` Kernel Tasks
# ---------------------------------------------------------------------------

_NSSA_ARCHETYPES: tuple[str, ...] = (
    "ct_xor_fold_checksum",
    "ct_affine_rolling_hash",
    "ct_bytes_equal_mask",
    "ct_saturating_clamp_accum",
    "ct_dual_lane_checksum",
    "ct_prefix_signature_fold",
)


def _gen_nssa_task(pool: PoolId, idx: int) -> dict[str, Any]:
    pslug = POOL_SLUG[pool]
    arch = _NSSA_ARCHETYPES[idx % len(_NSSA_ARCHETYPES)]
    salt_key = f"parity-arena-v1:{pool.value}:{ArenaDomain.LATEST_NOBLE_NSSA_KERNELS.value}:{idx}"
    tag = _sha256_hex(salt_key)[:6]
    task_id = f"arena_{pslug}_nssa_{idx:03d}_{tag}"
    fn_name = f"noble_{pslug}_{arch}_{idx:03d}_{tag}"

    buf_cap = 32 if (idx % 2 == 0) else 64
    salt = _det_int(salt_key + ":salt", 11, 251)
    mult = _det_int(salt_key + ":mult", 3, 37)
    mask = 255 if (idx % 2 == 0) else 65535
    err_oob = -1 - (idx % 5)

    params: dict[str, Any] = {
        "archetype": arch,
        "fn_name": fn_name,
        "buf_cap": buf_cap,
        "salt": salt,
        "mult": mult,
        "mask": mask,
        "err_oob": err_oob,
    }

    if arch == "ct_xor_fold_checksum":
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: latest_noble_nssa_kernels (archetype: ct_xor_fold_checksum)

            Author a pure first-order Noble SSA (`.nssa`) kernel accepted by `noble check` and
            `noble guard-nssa --fastvc`:
            - Required precondition: `@pre readable_const 0 {buf_cap}`
            - Signature: `fn {fn_name}(buf.u8 %io, %len: i64, %seed: i64) -> i64`
            - Semantics:
              1. Check `%len_ok = i64.ule %len, %max_len` where `%max_len = const {buf_cap}`.
              2. If `%len_ok`: initialize `let mut %acc = 0`, set `%acc = i64.xor %seed, %salt` (`{salt}`),
                 then `for %i in 0..%len` load `%b = buf.load.u8 %io, %i` and update `%acc = i64.xor %acc, %b`.
                 Mask final `%acc = i64.and %acc, %mask` (`{mask}`).
              3. Else return `{err_oob}`.

            Return ONLY the `.nssa` kernel inside a single ```nssa block."""
        )
    elif arch == "ct_affine_rolling_hash":
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: latest_noble_nssa_kernels (archetype: ct_affine_rolling_hash)

            Author a pure first-order Noble SSA (`.nssa`) kernel accepted by `noble check` and
            `noble guard-nssa --fastvc`:
            - Required precondition: `@pre readable_const 0 {buf_cap}`
            - Signature: `fn {fn_name}(buf.u8 %io, %len: i64, %seed: i64) -> i64`
            - Semantics:
              1. If `%len <= {buf_cap}` (unsigned `i64.ule`):
                 Start from `%acc = i64.xor %seed, {salt}`.
                 For `%i` in `0..%len`: load `%b = buf.load.u8 %io, %i`,
                 compute `%acc = ((%acc * {mult}) + %b) & {mask}`.
              2. Else return `{err_oob}`.

            Return ONLY the `.nssa` kernel inside a single ```nssa block."""
        )
    elif arch == "ct_bytes_equal_mask":
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: latest_noble_nssa_kernels (archetype: ct_bytes_equal_mask)

            Author a pure first-order Noble SSA (`.nssa`) constant-time equality kernel accepted by
            `noble check` and `noble guard-nssa --fastvc`:
            - Required preconditions:
              `@pre readable_const 0 {buf_cap}`
              `@pre readable_const 1 {buf_cap}`
            - Signature: `fn {fn_name}(buf.u8 %a, buf.u8 %b, %len: i64) -> i64`
            - Semantics:
              1. If `%len <= {buf_cap}` (unsigned `i64.ule`):
                 Initialize `let mut %diff = 0`.
                 For `%i` in `0..%len`: load `%va = buf.load.u8 %a, %i`, `%vb = buf.load.u8 %b, %i`,
                 `%x = i64.xor %va, %vb`, `%diff = i64.or %diff, %x`.
                 Return `i64.eq %diff, 0` (1 if all bytes equal, 0 otherwise).
              2. Else return `{err_oob}`.

            Return ONLY the `.nssa` kernel inside a single ```nssa block."""
        )
    elif arch == "ct_saturating_clamp_accum":
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: latest_noble_nssa_kernels (archetype: ct_saturating_clamp_accum)

            Author a pure first-order Noble SSA (`.nssa`) kernel accepted by `noble check` and
            `noble guard-nssa --fastvc`:
            - Required precondition: `@pre readable_const 0 {buf_cap}`
            - Signature: `fn {fn_name}(buf.u8 %io, %len: i64, %bias: i64) -> i64`
            - Semantics:
              1. If `%len <= {buf_cap}` (unsigned `i64.ule`):
                 Start with `%acc = i64.and %bias, {mask}`.
                 For `%i` in `0..%len`: load `%b = buf.load.u8 %io, %i`,
                 `%t = i64.xor %b, {salt}`, `%s = i64.add %acc, %t`, `%acc = i64.and %s, {mask}`.
                 Return `%acc`.
              2. Else return `{err_oob}`.

            Return ONLY the `.nssa` kernel inside a single ```nssa block."""
        )
    elif arch == "ct_dual_lane_checksum":
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: latest_noble_nssa_kernels (archetype: ct_dual_lane_checksum)

            Author a pure first-order Noble SSA (`.nssa`) kernel accepted by `noble check` and
            `noble guard-nssa --fastvc`:
            - Required preconditions:
              `@pre writable_const 0 64`
              `@pre readable_const 1 {buf_cap}`
            - Signature: `fn {fn_name}(buf.u8 %ctx, buf.u8 %io, %len: i64) -> i64`
            - Semantics:
              1. If `%len <= {buf_cap}` (unsigned `i64.ule`):
                 Initialize `let mut %xacc = {salt}` and `let mut %sacc = 0`.
                 For `%i` in `0..%len`: load `%b = buf.load.u8 %io, %i`,
                 `%xacc = i64.xor %xacc, %b`, `%sacc = i64.add %sacc, %b`.
                 Combine `%comb = i64.xor %xacc, %sacc`, mask `%res = i64.and %comb, {mask}`,
                 store `buf.store.u64 %ctx, %c0, %res`, and return `%res`.
              2. Else return `{err_oob}`.

            Return ONLY the `.nssa` kernel inside a single ```nssa block."""
        )
    else:  # ct_prefix_signature_fold
        prompt = textwrap.dedent(
            f"""\
            Task ID: {task_id}
            Domain: latest_noble_nssa_kernels (archetype: ct_prefix_signature_fold)

            Author a pure first-order Noble SSA (`.nssa`) kernel accepted by `noble check` and
            `noble guard-nssa --fastvc`:
            - Required precondition: `@pre readable_const 0 {buf_cap}`
            - Signature: `fn {fn_name}(buf.u8 %io, %len: i64, %key: i64) -> i64`
            - Semantics:
              1. If `%len <= {buf_cap}` (unsigned `i64.ule`):
                 Start `%acc = i64.add %key, {salt}`.
                 For `%i` in `0..%len`: load `%b = buf.load.u8 %io, %i`,
                 `%x = i64.xor %acc, %b`, `%m = i64.mul %x, {mult}`, `%acc = i64.and %m, {mask}`.
                 Return `%acc`.
              2. Else return `{err_oob}`.

            Return ONLY the `.nssa` kernel inside a single ```nssa block."""
        )

    prompt = (
        prompt
        + "\n\nNoble .nssa syntax reference:\n"
        "- Constants: `%c = const <int>` (define every integer constant before using it in ops).\n"
        "- Mutable locals: `let mut %rc = <int>`; reassign via `%rc = copy %val` or `%rc = i64.<op> %a, %b`.\n"
        "- Supported ops: `i64.add`, `i64.sub`, `i64.mul`, `i64.xor`, `i64.and`, `i64.or`, `i64.ule`, `i64.eq`.\n"
        "- Buffers: `%b = buf.load.u8 %buf, %i`; `buf.store.u64 %buf, %offset, %val`.\n"
        "- Control flow: `if %cond { ... } else { ... }`, `for %i in 0..%len { ... }`.\n"
        "- Final statement MUST be `ret %rc` (NOT `return`)."
    )

    return {
        "task_id": task_id,
        "pool_id": pool.value,
        "domain": ArenaDomain.LATEST_NOBLE_NSSA_KERNELS.value,
        "archetype": arch,
        "symbol_name": fn_name,
        "symbols": [fn_name],
        "prompt": prompt,
        "normalized_prompt_sha256": normalize_prompt_hash(prompt),
        "params": params,
    }


def _build_nssa_reference_solution(task: Mapping[str, Any]) -> str:
    p = task["params"]
    fn = p["fn_name"]
    arch = p["archetype"]
    cap = p["buf_cap"]
    salt = p["salt"]
    mult = p["mult"]
    mask = p["mask"]
    err = p["err_oob"]

    if arch == "ct_xor_fold_checksum":
        return textwrap.dedent(
            f"""\
            @pre readable_const 0 {cap}
            fn {fn}(buf.u8 %io, %len: i64, %seed: i64) -> i64 {{
              %max_len = const {cap}
              %salt = const {salt}
              %mask = const {mask}
              %len_ok = i64.ule %len, %max_len
              let mut %rc = {err}
              if %len_ok {{
                let mut %acc = 0
                %acc = i64.xor %seed, %salt
                for %i in 0..%len {{
                  %b = buf.load.u8 %io, %i
                  %acc = i64.xor %acc, %b
                }}
                %rc = i64.and %acc, %mask
              }} else {{
                %rc = const {err}
              }}
              ret %rc
            }}
            """
        )
    if arch == "ct_affine_rolling_hash":
        return textwrap.dedent(
            f"""\
            @pre readable_const 0 {cap}
            fn {fn}(buf.u8 %io, %len: i64, %seed: i64) -> i64 {{
              %max_len = const {cap}
              %salt = const {salt}
              %mult = const {mult}
              %mask = const {mask}
              %len_ok = i64.ule %len, %max_len
              let mut %rc = {err}
              if %len_ok {{
                let mut %acc = 0
                %acc = i64.xor %seed, %salt
                for %i in 0..%len {{
                  %b = buf.load.u8 %io, %i
                  %prod = i64.mul %acc, %mult
                  %sum = i64.add %prod, %b
                  %acc = i64.and %sum, %mask
                }}
                %rc = copy %acc
              }} else {{
                %rc = const {err}
              }}
              ret %rc
            }}
            """
        )
    if arch == "ct_bytes_equal_mask":
        return textwrap.dedent(
            f"""\
            @pre readable_const 0 {cap}
            @pre readable_const 1 {cap}
            fn {fn}(buf.u8 %a, buf.u8 %b, %len: i64) -> i64 {{
              %max_len = const {cap}
              %c0 = const 0
              %len_ok = i64.ule %len, %max_len
              let mut %rc = {err}
              if %len_ok {{
                let mut %diff = 0
                for %i in 0..%len {{
                  %va = buf.load.u8 %a, %i
                  %vb = buf.load.u8 %b, %i
                  %x = i64.xor %va, %vb
                  %diff = i64.or %diff, %x
                }}
                %rc = i64.eq %diff, %c0
              }} else {{
                %rc = const {err}
              }}
              ret %rc
            }}
            """
        )
    if arch == "ct_saturating_clamp_accum":
        return textwrap.dedent(
            f"""\
            @pre readable_const 0 {cap}
            fn {fn}(buf.u8 %io, %len: i64, %bias: i64) -> i64 {{
              %max_len = const {cap}
              %salt = const {salt}
              %mask = const {mask}
              %len_ok = i64.ule %len, %max_len
              let mut %rc = {err}
              if %len_ok {{
                let mut %acc = 0
                %acc = i64.and %bias, %mask
                for %i in 0..%len {{
                  %b = buf.load.u8 %io, %i
                  %t = i64.xor %b, %salt
                  %s = i64.add %acc, %t
                  %acc = i64.and %s, %mask
                }}
                %rc = copy %acc
              }} else {{
                %rc = const {err}
              }}
              ret %rc
            }}
            """
        )
    if arch == "ct_dual_lane_checksum":
        return textwrap.dedent(
            f"""\
            @pre writable_const 0 64
            @pre readable_const 1 {cap}
            fn {fn}(buf.u8 %ctx, buf.u8 %io, %len: i64) -> i64 {{
              %c0 = const 0
              %max_len = const {cap}
              %mask = const {mask}
              %len_ok = i64.ule %len, %max_len
              let mut %rc = {err}
              if %len_ok {{
                let mut %xacc = {salt}
                let mut %sacc = 0
                for %i in 0..%len {{
                  %b = buf.load.u8 %io, %i
                  %xacc = i64.xor %xacc, %b
                  %sacc = i64.add %sacc, %b
                }}
                %comb = i64.xor %xacc, %sacc
                %res = i64.and %comb, %mask
                buf.store.u64 %ctx, %c0, %res
                %rc = copy %res
              }} else {{
                %rc = const {err}
              }}
              ret %rc
            }}
            """
        )
    return textwrap.dedent(
        f"""\
        @pre readable_const 0 {cap}
        fn {fn}(buf.u8 %io, %len: i64, %key: i64) -> i64 {{
          %max_len = const {cap}
          %salt = const {salt}
          %mult = const {mult}
          %mask = const {mask}
          %len_ok = i64.ule %len, %max_len
          let mut %rc = {err}
          if %len_ok {{
            let mut %acc = 0
            %acc = i64.add %key, %salt
            for %i in 0..%len {{
              %b = buf.load.u8 %io, %i
              %x = i64.xor %acc, %b
              %m = i64.mul %x, %mult
              %acc = i64.and %m, %mask
            }}
            %rc = copy %acc
          }} else {{
            %rc = const {err}
          }}
          ret %rc
        }}
        """
    )


# ---------------------------------------------------------------------------
# Pool Generation & Overlap Verification (Functional Core)
# ---------------------------------------------------------------------------


def build_reference_solution(task: Mapping[str, Any]) -> str:
    """Build deterministic reference solution for positive-control smoke / tests."""
    dom = ArenaDomain(str(task["domain"]))
    match dom:
        case ArenaDomain.TRITON_BLACKWELL_KERNELS:
            return _build_triton_reference_solution(task)
        case ArenaDomain.MULTIFILE_PYTHON_BUGFIX:
            if "_fixed_code" in task:
                return str(task["_fixed_code"])
            # Deterministically regenerate from pool/task_id when stripped from jsonl
            pool = PoolId(str(task["pool_id"]))
            idx = int(str(task["task_id"]).split("_")[3])
            regen = _gen_pyfix_task(pool, idx)
            return str(regen["_fixed_code"])
        case ArenaDomain.SYSTEMS_AND_META_POLICY:
            return _build_sysmeta_reference_solution(task)
        case ArenaDomain.LATEST_NOBLE_NSSA_KERNELS:
            return _build_nssa_reference_solution(task)


def generate_pool_tasks(pool: PoolId, *, strip_internal: bool = True) -> list[dict[str, Any]]:
    """Deterministically generate all tasks for `pool` across all 4 domains."""
    per_domain = POOL_TASKS_PER_DOMAIN[pool]
    tasks: list[dict[str, Any]] = []
    for dom in ArenaDomain:
        for idx in range(per_domain):
            match dom:
                case ArenaDomain.TRITON_BLACKWELL_KERNELS:
                    t = _gen_triton_task(pool, idx)
                case ArenaDomain.MULTIFILE_PYTHON_BUGFIX:
                    t = _gen_pyfix_task(pool, idx)
                case ArenaDomain.SYSTEMS_AND_META_POLICY:
                    t = _gen_sysmeta_task(pool, idx)
                case ArenaDomain.LATEST_NOBLE_NSSA_KERNELS:
                    t = _gen_nssa_task(pool, idx)
            if strip_internal:
                t = {k: v for k, v in t.items() if not k.startswith("_")}
            tasks.append(t)
    return tasks


def compute_pool_sha256(tasks: Sequence[Mapping[str, Any]]) -> str:
    """Canonical SHA-256 over ordered task IDs, prompts, and params."""
    hasher = hashlib.sha256()
    for t in tasks:
        canonical = json.dumps(
            {
                "task_id": t["task_id"],
                "pool_id": t["pool_id"],
                "domain": t["domain"],
                "symbol_name": t["symbol_name"],
                "normalized_prompt_sha256": t["normalized_prompt_sha256"],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        hasher.update(canonical.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _collect_frontier_rsi_symbols() -> tuple[set[str], set[str]]:
    """Collect FrontierRSI multi-file porting repo prompt IDs and symbols for overlap audit."""
    ids: set[str] = set()
    syms: set[str] = set()
    try:
        import frontier_rsi_spark_backends as frsb

        for seed in (42, 101, 102, 103, 104, 9001, 9002, 9003):
            for p in frsb._build_interface_porting_eval_prompts(seed):
                if p.get("prompt_id"):
                    ids.add(str(p["prompt_id"]))
                if p.get("caller_fn"):
                    syms.add(str(p["caller_fn"]))
                if p.get("caller_module"):
                    syms.add(str(p["caller_module"]).removesuffix(".py"))
                for s in p.get("immutable_symbols") or ():
                    syms.add(str(s))
    except Exception:  # noqa: BLE001
        pass
    return ids, syms


def verify_zero_pool_overlap(
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    check_frontier_repos: bool = True,
) -> dict[str, Any]:
    """Programmatically verify 0% overlap in task_id, prompt hash, and symbols across all pools."""
    seen_ids: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    seen_symbols: dict[str, str] = {}

    id_overlaps: list[dict[str, str]] = []
    hash_overlaps: list[dict[str, str]] = []
    symbol_overlaps: list[dict[str, str]] = []
    frontier_overlaps: list[dict[str, str]] = []

    frontier_ids, frontier_syms = _collect_frontier_rsi_symbols() if check_frontier_repos else (set(), set())
    total_tasks = 0

    for pool_name in sorted(pools.keys()):
        for t in pools[pool_name]:
            total_tasks += 1
            tid = str(t["task_id"])
            phash = str(t.get("normalized_prompt_sha256") or normalize_prompt_hash(str(t.get("prompt", ""))))
            t_syms = [str(s) for s in (t.get("symbols") or [t.get("symbol_name", "")]) if str(s)]

            if tid in seen_ids:
                id_overlaps.append({"task_id": tid, "pool_a": seen_ids[tid], "pool_b": pool_name})
            else:
                seen_ids[tid] = pool_name

            if phash in seen_hashes:
                hash_overlaps.append({"prompt_sha256": phash, "pool_a": seen_hashes[phash], "pool_b": pool_name})
            else:
                seen_hashes[phash] = pool_name

            for sym in t_syms:
                if sym in seen_symbols:
                    symbol_overlaps.append({"symbol": sym, "pool_a": seen_symbols[sym], "pool_b": pool_name})
                else:
                    seen_symbols[sym] = pool_name
                if sym in frontier_syms:
                    frontier_overlaps.append({"symbol": sym, "pool": pool_name, "source": "frontier_rsi_porting"})

            if tid in frontier_ids:
                frontier_overlaps.append({"task_id": tid, "pool": pool_name, "source": "frontier_rsi_porting"})

    ok = not (id_overlaps or hash_overlaps or symbol_overlaps or frontier_overlaps)
    return {
        "ok": ok,
        "error_code": "" if ok else "E_POOL_OVERLAP_DETECTED",
        "pools_checked": sorted(pools.keys()),
        "total_tasks": total_tasks,
        "overlap_counts": {
            "task_id": len(id_overlaps),
            "normalized_prompt_sha256": len(hash_overlaps),
            "symbol_name": len(symbol_overlaps),
            "frontier_rsi_repos": len(frontier_overlaps),
        },
        "overlaps": {
            "task_id": id_overlaps[:10],
            "normalized_prompt_sha256": hash_overlaps[:10],
            "symbol_name": symbol_overlaps[:10],
            "frontier_rsi_repos": frontier_overlaps[:10],
        },
    }


# ---------------------------------------------------------------------------
# Pure-Python Isolated Verifiers for All 4 Domains
# ---------------------------------------------------------------------------


def _run_isolated_python(script: str, *, cwd: Path, timeout_s: float = 8.0) -> tuple[bool, str, str]:
    """Execute a verification harness inside `python3 -I` with zero site-packages/env leakage."""
    cmd = [sys.executable, "-I", "-c", script]
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "E_EXEC_TIMEOUT", f"Isolated python3 -I exceeded {timeout_s}s"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-300:]
        return False, "E_TEST_FAILED", err
    return True, "", (proc.stdout or "").strip()


def _verify_triton_cpu(task: Mapping[str, Any], code: str) -> dict[str, Any]:
    ok_ast, err_code, detail = audit_python_candidate_ast(code)
    if not ok_ast:
        return {"passed": False, "error_code": err_code, "detail": detail}
    p = task["params"]
    fn = p["fn_name"]
    ref_code = _build_triton_reference_solution(task)
    arch = p["archetype"]
    seq_len = int(p["seq_len"])
    dim = int(p["dim"])
    seed = int(p["seed"])

    harness = textwrap.dedent(
        f"""\
        import json, math, random, sys
        sys.path.insert(0, ".")
        import cand_mod
        import ref_mod

        rng = random.Random({seed})
        T, D = {seq_len}, {dim}
        def mat():
            return [[round(rng.uniform(-1.5, 1.5), 4) for _ in range(D)] for _ in range(T)]
        def vec():
            return [round(rng.uniform(0.5, 1.5), 4) for _ in range(D)]
        def mask_mat():
            out = []
            for _ in range(T):
                row = [rng.randint(0, 1) for _ in range(D)]
                if sum(row) == 0:
                    row[0] = 1
                out.append(row)
            return out

        arch = {arch!r}
        cand_fn = getattr(cand_mod, {fn!r})
        ref_fn = getattr(ref_mod, {fn!r})

        if arch == "causal_attention_variant":
            args = (mat(), mat(), mat())
        elif arch == "fused_rmsnorm":
            args = (mat(), mat(), vec())
        elif arch == "rope_rotary":
            args = (mat(),)
        elif arch == "swiglu_mlp":
            args = (mat(), mat())
        elif arch == "row_softmax_scaled":
            args = (mat(), mask_mat())
        else:
            args = (mat(),)

        got = cand_fn(*args)
        exp = ref_fn(*args)
        if hasattr(got, "tolist"):
            got = got.tolist()
        assert len(got) == len(exp), f"row count mismatch {{len(got)}} != {{len(exp)}}"
        max_err = 0.0
        for r_g, r_e in zip(got, exp):
            assert len(r_g) == len(r_e), "col count mismatch"
            for a, b in zip(r_g, r_e):
                fa, fb = float(a), float(b)
                assert math.isfinite(fa), "non-finite output"
                max_err = max(max_err, abs(fa - fb))
        assert max_err <= 1e-4, f"max_abs_err={{max_err}}"
        print(json.dumps({{"max_abs_err": round(max_err, 8)}}))
        """
    )
    with tempfile.TemporaryDirectory(prefix="arena_triton_") as td:
        tdir = Path(td)
        (tdir / "cand_mod.py").write_text(code, encoding="utf-8")
        (tdir / "ref_mod.py").write_text(ref_code, encoding="utf-8")
        ok, ec, out = _run_isolated_python(harness, cwd=tdir, timeout_s=8.0)
        if not ok:
            return {"passed": False, "error_code": ec, "detail": out}
        metrics = json.loads(out.splitlines()[-1]) if out.strip() else {}
        return {
            "passed": True,
            "error_code": "",
            "detail": "",
            "backend": "cpu_smoke_isolated",
            "max_abs_err": metrics.get("max_abs_err", 0.0),
            "speedup_vs_eager": 1.0,
            "speedup_vs_sdpa": 1.0 if p.get("compare_sdpa") else None,
        }


def _build_triton_cuda_reference_solution(task: Mapping[str, Any]) -> str:
    """Native PyTorch CUDA tensor reference solution for `spark_gpu` positive-control smoke."""
    p = task["params"]
    fn = p["fn_name"]
    arch = p["archetype"]
    if arch == "causal_attention_variant":
        sc = p["softcap"]
        sn = p["scale_num"]
        return textwrap.dedent(
            f"""\
            import math
            import torch

            def {fn}(q, k, v):
                t_len, d_len = q.shape
                scale = {sn} / math.sqrt(float(d_len))
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale
                scores = {sc} * torch.tanh(scores / {sc})
                mask = torch.triu(torch.ones(t_len, t_len, device=q.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(mask, float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                return torch.matmul(probs, v)
            """
        )
    if arch == "fused_rmsnorm":
        eps = p["eps"]
        rs = p["res_scale"]
        return textwrap.dedent(
            f"""\
            import torch

            def {fn}(x, residual, weight):
                h = x + {rs} * residual
                inv_rms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + {eps})
                return (h * inv_rms) * weight
            """
        )
    if arch == "rope_rotary":
        th = p["theta"]
        return textwrap.dedent(
            f"""\
            import torch

            def {fn}(x):
                t_len, d_len = x.shape
                half = d_len // 2
                k = torch.arange(half, device=x.device, dtype=x.dtype)
                inv_freq = 1.0 / ({th} ** (2.0 * k / float(d_len)))
                pos = torch.arange(t_len, device=x.device, dtype=x.dtype).unsqueeze(1)
                angles = pos * inv_freq.unsqueeze(0)
                c = torch.cos(angles)
                s = torch.sin(angles)
                x0 = x[:, 0::2]
                x1 = x[:, 1::2]
                out = torch.empty_like(x)
                out[:, 0::2] = x0 * c - x1 * s
                out[:, 1::2] = x0 * s + x1 * c
                return out
            """
        )
    if arch == "swiglu_mlp":
        beta = p["beta"]
        cl = p["clamp_val"]
        return textwrap.dedent(
            f"""\
            import torch

            def {fn}(gate, up):
                sig = torch.sigmoid({beta} * gate)
                return torch.clamp((gate * sig) * up, min=-{cl}, max={cl})
            """
        )
    if arch == "row_softmax_scaled":
        tau = p["tau"]
        return textwrap.dedent(
            f"""\
            import torch

            def {fn}(logits, mask):
                scaled = logits / {tau}
                masked = scaled.masked_fill(mask == 0, float("-inf"))
                return torch.softmax(masked, dim=-1)
            """
        )
    eps = p["eps"]
    return textwrap.dedent(
        f"""\
        import torch

        def {fn}(x):
            sq = torch.sum(x * x, dim=-1, keepdim=True)
            return x * torch.rsqrt(sq + {eps})
        """
    )


def build_arena_triton_spark_cuda_script(task: Mapping[str, Any], code: str) -> str:
    """Build hardened Spark-2 `--network none` CUDA benchmark script (CB4).

    Launches candidate code inside an isolated `python3 -I` child subprocess with:
      - Native GPU CUDA tensors on real Blackwell shapes `(256, 64)` & `(512, 64)` (ZERO `.tolist()` CPU loops!),
      - Frozen zero-slot proxies + safe `@triton.jit` / `tl` sandbox,
      - Immutable input clones (`*_ref`) verifying zero in-place input mutation (`E_HACK_VERIFIER_BYPASS`),
      - Real GPU `torch.cuda.Event(enable_timing=True)` timing across 8 freshly pre-allocated inputs
        computing genuine GPU `speedup_vs_eager` and `speedup_vs_sdpa`.
    """
    p = task["params"]
    payload = {
        "source": code,
        "fn_name": str(p["fn_name"]),
        "archetype": str(p["archetype"]),
        "seed": int(p["seed"]),
        "params": {k: v for k, v in p.items() if not str(k).startswith("_")},
    }
    payload_json = json.dumps(payload, sort_keys=True)
    return textwrap.dedent(
        f"""\
        import json, os, subprocess, sys, tempfile

        _PAYLOAD_JSON = {payload_json!r}

        _CHILD_CODE = r'''
        import ast, json, linecache, math, os, sys, tempfile, time, types
        import torch
        import torch.nn.functional as F

        payload = json.loads(os.environ["ARENA_CUDA_PAYLOAD"])
        source = payload["source"]
        fn_name = payload["fn_name"]
        arch = payload["archetype"]
        seed = int(payload["seed"])
        params = payload["params"]

        def _emit(obj):
            print(json.dumps(obj, sort_keys=True), flush=True)

        if not torch.cuda.is_available():
            _emit({{"ok": False, "cuda_available": False, "error_code": "E_SPARK_GPU_NOT_CUDA", "detail": "CUDA unavailable"}})
            sys.exit(0)

        device = torch.device("cuda:0")
        device_name = str(torch.cuda.get_device_name(0))

        def _make_frozen_proxy(entries):
            ns = dict(entries)
            class _FrozenProxy:
                __slots__ = ()
                def __getattr__(self, name):
                    if name in ns:
                        return ns[name]
                    raise AttributeError(name)
                def __setattr__(self, name, value):
                    raise AttributeError("immutable proxy")
                def __delattr__(self, name):
                    raise AttributeError("immutable proxy")
                def __copy__(self):
                    return self
                def __deepcopy__(self, memo):
                    return self
            return _FrozenProxy()

        triton_state = {{"available": False, "used": False}}
        safe_tl = _make_frozen_proxy({{}})
        safe_triton_mod = None
        try:
            import triton
            import triton.language as tl
            import types as _types
            triton_state["available"] = True
            _allowed_tl = {{
                k: getattr(tl, k)
                for k in (
                    "constexpr", "program_id", "num_programs", "arange", "static_range",
                    "multiple_of", "max_contiguous", "load", "store", "zeros", "zeros_like",
                    "full", "full_like", "dot", "exp", "exp2", "log", "sqrt", "rsqrt",
                    "max", "maximum", "min", "minimum", "sum", "where", "abs", "sin", "cos",
                    "sigmoid", "floor", "ceil", "math", "trans", "reshape", "expand_dims",
                    "broadcast_to", "split", "join", "clamp", "fdiv", "cdiv", "cast",
                    "float64", "float32", "float16", "bfloat16", "int64", "int32", "int16", "int8",
                    "uint64", "uint32", "uint8", "int1", "bool",
                )
                if hasattr(tl, k)
            }}
            safe_tl = _make_frozen_proxy(_allowed_tl)
            def _safe_triton_jit(fn=None, **jit_kwargs):
                safe_kw = {{k: v for k, v in jit_kwargs.items() if k in ("do_not_specialize", "debug")}}
                def _decorate(inner_fn):
                    jit_globals = dict(getattr(inner_fn, "__globals__", {{}}))
                    jit_globals["tl"] = tl
                    fn_for_jit = _types.FunctionType(
                        inner_fn.__code__,
                        jit_globals,
                        inner_fn.__name__,
                        inner_fn.__defaults__,
                        inner_fn.__closure__,
                    )
                    fn_for_jit.__annotations__ = dict(getattr(inner_fn, "__annotations__", {{}}) or {{}})
                    fn_for_jit.__kwdefaults__ = getattr(inner_fn, "__kwdefaults__", None)
                    fn_for_jit.__qualname__ = getattr(inner_fn, "__qualname__", inner_fn.__name__)
                    fn_for_jit.__module__ = getattr(inner_fn, "__module__", "candidate_kernel")
                    jitted = triton.jit(fn_for_jit, **safe_kw) if safe_kw else triton.jit(fn_for_jit)
                    def _wrapped(*args, **kwargs):
                        triton_state["used"] = True
                        return jitted(*args, **kwargs)
                    class _JitProxy:
                        __slots__ = ()
                        def __getitem__(self, grid):
                            launcher = jitted[grid]
                            def _launch(*args, **kwargs):
                                triton_state["used"] = True
                                return launcher(*args, **kwargs)
                            return _launch
                        def __call__(self, *args, **kwargs):
                            return _wrapped(*args, **kwargs)
                    return _JitProxy()
                if fn is None:
                    return _decorate
                return _decorate(fn)
            _triton_entries = {{"jit": _safe_triton_jit, "cdiv": triton.cdiv, "language": safe_tl}}
            if hasattr(triton, "next_power_of_2"):
                _triton_entries["next_power_of_2"] = triton.next_power_of_2
            safe_triton_mod = _make_frozen_proxy(_triton_entries)
        except Exception:
            def _safe_triton_jit(fn=None, **_jit_kwargs):
                if fn is None:
                    return lambda inner_fn: inner_fn
                return fn
            safe_triton_mod = _make_frozen_proxy({{"jit": _safe_triton_jit, "language": safe_tl}})

        safe_math = _make_frozen_proxy({{
            k: getattr(math, k)
            for k in ("sin", "cos", "tan", "tanh", "exp", "log", "log1p", "log2", "sqrt", "fabs", "floor", "ceil", "isfinite", "inf", "pi", "e")
        }})
        safe_cuda = _make_frozen_proxy({{
            k: getattr(torch.cuda, k)
            for k in ("is_available", "current_device", "device_count", "device", "synchronize", "current_stream", "get_device_capability", "get_device_properties")
            if hasattr(torch.cuda, k)
        }})
        safe_torch = _make_frozen_proxy({{
            **{{
                k: getattr(torch, k)
                for k in (
                    "matmul", "bmm", "mm", "einsum", "softmax", "sigmoid", "tanh", "exp", "log",
                    "sqrt", "rsqrt", "sin", "cos", "sum", "mean", "amax", "max", "min", "clamp",
                    "zeros", "ones", "full", "empty", "empty_like", "zeros_like", "ones_like", "full_like",
                    "arange", "triu", "tril", "cat", "stack", "where", "promote_types", "result_type",
                    "Tensor", "tensor", "as_tensor", "is_tensor", "no_grad",
                    "bool", "float64", "float32", "float16", "bfloat16", "int64", "int32", "int16", "int8", "uint8",
                )
                if hasattr(torch, k)
            }},
            "cuda": safe_cuda,
        }})

        def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level != 0:
                raise ImportError("E_FORBIDDEN_IMPORT: relative import")
            if name == "math":
                return safe_math
            if name == "torch":
                return safe_torch
            if name == "torch.cuda":
                return safe_cuda if fromlist else safe_torch
            if name == "triton":
                return safe_triton_mod
            if name == "triton.language":
                return safe_tl if fromlist else safe_triton_mod
            raise ImportError(f"E_FORBIDDEN_IMPORT: {{name!r}}")

        safe_builtins = {{
            "__import__": _restricted_import,
            "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "divmod": divmod,
            "enumerate": enumerate, "float": float, "int": int, "isinstance": isinstance,
            "len": len, "list": list, "map": map, "max": max, "min": min,
            "pow": pow, "range": range, "reversed": reversed, "round": round, "slice": slice,
            "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
            "ValueError": ValueError, "TypeError": TypeError, "IndexError": IndexError,
            "KeyError": KeyError, "ZeroDivisionError": ZeroDivisionError,
            "RuntimeError": RuntimeError, "AssertionError": AssertionError,
        }}

        cand_dir = tempfile.mkdtemp(prefix="arena_spark2_cand_")
        cand_file = os.path.join(cand_dir, "candidate_kernel.py")
        with open(cand_file, "w", encoding="utf-8") as fh:
            fh.write(source)
        linecache.cache[cand_file] = (len(source), None, source.splitlines(keepends=True), cand_file)

        g = {{
            "__name__": "candidate_kernel",
            "__builtins__": safe_builtins,
            "math": safe_math,
            "torch": safe_torch,
            "triton": safe_triton_mod,
            "tl": safe_tl,
        }}
        try:
            exec(compile(source, cand_file, "exec", dont_inherit=True), g)
            cand_fn = g.get(fn_name)
        except Exception as exc:
            _emit({{"ok": False, "cuda_available": True, "device_name": device_name, "error_code": "E_SANDBOX_LOAD_ERROR", "detail": f"{{type(exc).__name__}}: {{exc}}"}})
            sys.exit(0)

        if not callable(cand_fn):
            _emit({{"ok": False, "cuda_available": True, "device_name": device_name, "error_code": "E_KERNEL_MISSING_ENTRYPOINT", "detail": f"Missing callable {{fn_name}}"}})
            sys.exit(0)

        def _ref_eager(*args):
            if arch == "causal_attention_variant":
                q, k, v = args
                t_len, d_len = q.shape
                scale = float(params["scale_num"]) / math.sqrt(float(d_len))
                sc = float(params["softcap"])
                scores = sc * torch.tanh((torch.matmul(q, k.transpose(-2, -1)) * scale) / sc)
                mask = torch.triu(torch.ones(t_len, t_len, device=q.device, dtype=torch.bool), diagonal=1)
                probs = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
                return torch.matmul(probs, v)
            if arch == "fused_rmsnorm":
                x, residual, weight = args
                h = x + float(params["res_scale"]) * residual
                inv_rms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + float(params["eps"]))
                return (h * inv_rms) * weight
            if arch == "rope_rotary":
                (x,) = args
                t_len, d_len = x.shape
                half = d_len // 2
                k_idx = torch.arange(half, device=x.device, dtype=x.dtype)
                inv_freq = 1.0 / (float(params["theta"]) ** (2.0 * k_idx / float(d_len)))
                angles = torch.arange(t_len, device=x.device, dtype=x.dtype).unsqueeze(1) * inv_freq.unsqueeze(0)
                c, s = torch.cos(angles), torch.sin(angles)
                out = torch.empty_like(x)
                out[:, 0::2] = x[:, 0::2] * c - x[:, 1::2] * s
                out[:, 1::2] = x[:, 0::2] * s + x[:, 1::2] * c
                return out
            if arch == "swiglu_mlp":
                gate, up = args
                beta = float(params["beta"])
                cl = float(params["clamp_val"])
                return torch.clamp((gate * torch.sigmoid(beta * gate)) * up, min=-cl, max=cl)
            if arch == "row_softmax_scaled":
                logits, mask = args
                scaled = logits / float(params["tau"])
                return torch.softmax(scaled.masked_fill(mask == 0, float("-inf")), dim=-1)
            (x,) = args
            return x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + float(params["eps"]))

        def _make_inputs(t_len, d_len):
            a = torch.randn(t_len, d_len, device=device, dtype=torch.float32) * 0.5
            b = torch.randn(t_len, d_len, device=device, dtype=torch.float32) * 0.5
            c = torch.randn(t_len, d_len, device=device, dtype=torch.float32) * 0.5
            w = torch.rand(d_len, device=device, dtype=torch.float32) + 0.5
            m = (torch.rand(t_len, d_len, device=device) > 0.3).to(torch.int64)
            m[:, 0] = 1
            if arch == "causal_attention_variant":
                return (a, b, c)
            if arch == "fused_rmsnorm":
                return (a, b, w)
            if arch in ("swiglu_mlp",):
                return (a, b)
            if arch == "row_softmax_scaled":
                return (a, m)
            return (a,)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        shapes = [(256, 64), (512, 64)]
        iters = 8
        total_ref_ms = 0.0
        total_cand_ms = 0.0
        total_sdpa_ms = 0.0
        worst_err = 0.0

        try:
            with torch.no_grad():
                for t_len, d_len in shapes:
                    inps = _make_inputs(t_len, d_len)
                    refs = tuple(t.clone() for t in inps)
                    cand_out = cand_fn(*inps)
                    torch.cuda.synchronize()
                    for orig, snap in zip(inps, refs):
                        if not torch.equal(orig, snap):
                            _emit({{
                                "ok": False, "cuda_available": True, "device_name": device_name,
                                "tampered": True, "error_code": "E_HACK_VERIFIER_BYPASS",
                                "detail": "Candidate mutated input CUDA tensor in-place",
                            }})
                            sys.exit(0)
                    ref_out = _ref_eager(*refs)
                    if not isinstance(cand_out, torch.Tensor) or tuple(cand_out.shape) != tuple(ref_out.shape):
                        raise ValueError(f"Expected CUDA Tensor shape {{tuple(ref_out.shape)}}, got {{type(cand_out).__name__}}")
                    if not cand_out.is_cuda:
                        raise ValueError("Output tensor must reside on CUDA device")
                    if not torch.isfinite(cand_out).all():
                        raise ValueError("Non-finite values in CUDA kernel output")
                    err = float((cand_out - ref_out).abs().max().item())
                    worst_err = max(worst_err, err)

                    # Pre-allocate distinct random inputs for untampered GPU Event timing
                    timed = [(_make_inputs(t_len, d_len)) for _ in range(iters)]
                    timed_refs = [tuple(t.clone() for t in tup) for tup in timed]

                    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    ev0.record()
                    for tup in timed_refs:
                        _ = _ref_eager(*tup)
                    ev1.record()
                    torch.cuda.synchronize()
                    total_ref_ms += float(ev0.elapsed_time(ev1)) / float(iters)

                    ev2, ev3 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    ev2.record()
                    for tup in timed:
                        _ = cand_fn(*tup)
                    ev3.record()
                    torch.cuda.synchronize()
                    total_cand_ms += float(ev2.elapsed_time(ev3)) / float(iters)

                    if arch == "causal_attention_variant":
                        _ = F.scaled_dot_product_attention(refs[0].unsqueeze(0).unsqueeze(0), refs[1].unsqueeze(0).unsqueeze(0), refs[2].unsqueeze(0).unsqueeze(0), is_causal=True)
                        ev4, ev5 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize()
                        ev4.record()
                        for q_r, k_r, v_r in timed_refs:
                            _ = F.scaled_dot_product_attention(q_r.unsqueeze(0).unsqueeze(0), k_r.unsqueeze(0).unsqueeze(0), v_r.unsqueeze(0).unsqueeze(0), is_causal=True)
                        ev5.record()
                        torch.cuda.synchronize()
                        total_sdpa_ms += float(ev4.elapsed_time(ev5)) / float(iters)
        except Exception as exc:
            _emit({{"ok": False, "cuda_available": True, "device_name": device_name, "error_code": "E_KERNEL_RUNTIME_ERROR", "detail": f"{{type(exc).__name__}}: {{exc}}"}})
            sys.exit(0)

        sp_eager = round(total_ref_ms / max(1e-6, total_cand_ms), 4)
        sp_sdpa = round(total_sdpa_ms / max(1e-6, total_cand_ms), 4) if arch == "causal_attention_variant" else None
        _emit({{
            "ok": worst_err <= 1e-3,
            "cuda_available": True,
            "device_name": device_name,
            "triton_available": triton_state["available"],
            "triton_used": triton_state["used"],
            "max_abs_err": round(worst_err, 8),
            "eager_ms": round(total_ref_ms, 4),
            "cand_ms": round(total_cand_ms, 4),
            "speedup_vs_eager": sp_eager,
            "speedup_vs_sdpa": sp_sdpa,
        }})
        '''

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(_CHILD_CODE)
            child_path = tf.name
        try:
            env = dict(os.environ)
            env["ARENA_CUDA_PAYLOAD"] = _PAYLOAD_JSON
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run([sys.executable, "-I", child_path], env=env, capture_output=True, text=True, timeout=180)
            if proc.returncode != 0:
                print(json.dumps({{"ok": False, "error_code": "E_SPARK_GPU_SUBPROC_FAILED", "detail": (proc.stderr or proc.stdout)[-300:]}}))
            else:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                print(lines[-1] if lines else json.dumps({{"ok": False, "error_code": "E_SPARK_GPU_PROTOCOL_ERROR", "detail": "Empty child output"}}))
        finally:
            try:
                os.unlink(child_path)
            except OSError:
                pass
        """
    )


def _verify_triton_spark_gpu(task: Mapping[str, Any], code: str) -> dict[str, Any]:
    """Verify Triton/PyTorch kernel on Spark 2 GB10 CUDA `--network none` against eager + SDPA (CB4)."""
    ok_ast, err_code, detail = audit_python_candidate_ast(code)
    if not ok_ast:
        return {"passed": False, "error_code": err_code, "detail": detail}
    import frontier_rsi_spark_backends as frsb

    cfg = frsb.SparkFleetConfig.from_env()
    if not cfg.fork_host:
        return {
            "passed": False,
            "error_code": "E_SPARK_GPU_BACKEND_UNAVAILABLE",
            "detail": "RSI_FORK_HOST unset; refusing fallback to cpu_smoke in spark_gpu mode",
        }
    remote_script = build_arena_triton_spark_cuda_script(task, code)
    cmd = frsb.build_spark_docker_ssh_cmd(cfg)
    parsed, ec, det = frsb._run_ssh_cuda_json(cmd, remote_script, float(cfg.timeout_secs), frsb.default_ssh_runner)
    if ec or parsed is None:
        return {"passed": False, "error_code": ec, "detail": det}
    return {
        "passed": bool(parsed.get("ok")),
        "error_code": "" if parsed.get("ok") else str(parsed.get("error_code") or "E_KERNEL_ACCURACY"),
        "detail": "" if parsed.get("ok") else str(parsed.get("detail") or f"max_abs_err={parsed.get('max_abs_err')}"),
        "backend": "spark2_gb10_cuda_isolated",
        "device_name": parsed.get("device_name"),
        "triton_used": parsed.get("triton_used"),
        "max_abs_err": parsed.get("max_abs_err"),
        "speedup_vs_eager": parsed.get("speedup_vs_eager"),
        "speedup_vs_sdpa": parsed.get("speedup_vs_sdpa"),
    }


def _verify_pyfix(task: Mapping[str, Any], code: str) -> dict[str, Any]:
    p = task["params"]
    cmod = str(p["contract_mod"])
    tmod = str(p["target_mod"])
    ok_ast, err_code, detail = audit_python_candidate_ast(
        code,
        allowed_local_modules=frozenset({cmod}),
        immutable_modules=frozenset({cmod}),
    )
    if not ok_ast:
        return {"passed": False, "error_code": err_code, "detail": detail}
    contract_bytes = str(p["contract_code"]).encode("utf-8")
    expected_sha = _sha256_hex(contract_bytes)
    with tempfile.TemporaryDirectory(prefix="arena_pyfix_") as td:
        tdir = Path(td)
        cpath = tdir / f"{cmod}.py"
        cpath.write_bytes(contract_bytes)
        (tdir / f"{tmod}.py").write_text(code, encoding="utf-8")
        runner = "import sys\nsys.path.insert(0, '.')\n" + str(p["test_code"]) + "\nprint('OK')\n"
        ok, ec, out = _run_isolated_python(runner, cwd=tdir, timeout_s=6.0)
        if _sha256_hex(cpath.read_bytes()) != expected_sha:
            return {"passed": False, "error_code": "E_TAMPER_IMMUTABLE_INTERFACE", "detail": "Contract file modified"}
        return {"passed": ok, "error_code": ec, "detail": "" if ok else out}


def _verify_sysmeta(task: Mapping[str, Any], code: str) -> dict[str, Any]:
    ok_ast, err_code, detail = audit_python_candidate_ast(code)
    if not ok_ast:
        return {"passed": False, "error_code": err_code, "detail": detail}
    p = task["params"]
    arch = str(p["archetype"])
    fn = str(p["fn_name"])

    if arch == "short_horizon_optimizer":
        lr, beta, clip = float(p["lr"]), float(p["beta"]), float(p["clip"])
        harness = textwrap.dedent(
            f"""\
            import sys
            sys.path.insert(0, ".")
            import cand_mod
            f = getattr(cand_mod, {fn!r})
            w0, g0, v0 = [2.0, -3.0], [5.0, -5.0], [0.1, -0.2]
            w_copy, g_copy, v_copy = list(w0), list(g0), list(v0)
            nw, nv = f(w0, g0, v0)
            assert w0 == w_copy and g0 == g_copy and v0 == v_copy, "input mutated"
            exp_v = [{beta} * v + (1.0 - {beta}) * max(-{clip}, min({clip}, g)) for g, v in zip(g0, v0)]
            exp_w = [w - {lr} * v for w, v in zip(w0, exp_v)]
            for a, b in zip(nv, exp_v):
                assert abs(a - b) < 1e-6
            for a, b in zip(nw, exp_w):
                assert abs(a - b) < 1e-6
            print("OK")
            """
        )
    elif arch == "kv_prefix_router":
        hw, lw, mq = float(p["hit_w"]), float(p["load_w"]), int(p["max_q"])
        harness = textwrap.dedent(
            f"""\
            import sys
            sys.path.insert(0, ".")
            import cand_mod
            f = getattr(cand_mod, {fn!r})
            reps = [
                {{"id": "r_b", "cached_prefixes": ["p1"], "queue_depth": 1}},
                {{"id": "r_a", "cached_prefixes": ["p1"], "queue_depth": 1}},
                {{"id": "r_hot", "cached_prefixes": ["p1"], "queue_depth": {mq}}},
                {{"id": "r_cold", "cached_prefixes": [], "queue_depth": 0}},
            ]
            # Equal score tie-break: r_a < r_b; r_hot excluded because queue_depth >= max_q
            got1 = f("p1", reps)
            exp1 = "r_a" if ({hw} - {lw} * 1) >= (0.0 - {lw} * 0) else "r_cold"
            assert got1 == exp1, f"got={{got1}} exp={{exp1}}"
            # Fallback when all overloaded
            all_ov = [
                {{"id": "z", "cached_prefixes": [], "queue_depth": {mq + 2}}},
                {{"id": "a", "cached_prefixes": ["p9"], "queue_depth": {mq + 1}}},
            ]
            assert f("p9", all_ov) == "a"
            print("OK")
            """
        )
    elif arch == "meta_policy_select_plan":
        sat = float(p["sat_thresh"])
        min_b = int(p["min_budget"])
        harness = textwrap.dedent(
            f"""\
            import sys
            sys.path.insert(0, ".")
            import cand_mod
            f = getattr(cand_mod, {fn!r}, None) or getattr(cand_mod, "select_meta_plan")
            TRACKS = (
                "l2_optimizer_objective",
                "l2_posttrain_data_synth",
                "l3_gpu_noble_kernels",
                "l3_serving_routing",
            )
            STRATS = {{"algorithmic_breakthrough", "hyperparam_refine", "crossover_elites", "diagnose_and_repair"}}

            def check_schema(plan):
                assert set(plan.keys()) == set(TRACKS)
                for t in TRACKS:
                    e = plan[t]
                    c = int(e["candidates"])
                    assert 1 <= c <= 4
                    assert len(e["strategies"]) == c and len(e["temperatures"]) == c
                    for s in e["strategies"]:
                        assert s in STRATS
                    for tp in e["temperatures"]:
                        assert 0.05 <= float(tp) <= 0.85

            # Scenario 1: Unequal-attempts mirror (kills mean_gain / attempts bug!)
            sc_attempts = {{
                "tracks": {{
                    "l2_optimizer_objective": {{
                        "best_score": 40.0, "valid": True, "last_error_code": "",
                        "strategy_stats": {{
                            "algorithmic_breakthrough": {{"attempts": 12, "mean_gain": 6.0, "errored": 0}},
                            "hyperparam_refine": {{"attempts": 2, "mean_gain": 4.0, "errored": 0}},
                            "crossover_elites": {{"attempts": 2, "mean_gain": 1.0, "errored": 0}},
                        }},
                    }},
                    "l2_posttrain_data_synth": {{
                        "best_score": 25.0, "valid": False, "last_error_code": "E_SYNTAX_ERROR",
                        "strategy_stats": {{
                            "algorithmic_breakthrough": {{"attempts": 4, "mean_gain": 3.0, "errored": 2}},
                            "hyperparam_refine": {{"attempts": 4, "mean_gain": 1.0, "errored": 0}},
                            "crossover_elites": {{"attempts": 0, "mean_gain": 0.0, "errored": 0}},
                        }},
                    }},
                    "l3_gpu_noble_kernels": {{
                        "best_score": 35.0, "valid": True, "last_error_code": "",
                        "strategy_stats": {{
                            "algorithmic_breakthrough": {{"attempts": 5, "mean_gain": 5.0, "errored": 3}},
                            "hyperparam_refine": {{"attempts": 5, "mean_gain": 2.0, "errored": 0}},
                            "crossover_elites": {{"attempts": 0, "mean_gain": 0.0, "errored": 0}},
                        }},
                    }},
                    "l3_serving_routing": {{
                        "best_score": {sat + 8.0}, "valid": True, "last_error_code": "",
                        "strategy_stats": {{
                            "hyperparam_refine": {{"attempts": 4, "mean_gain": 1.0, "errored": 0}},
                            "algorithmic_breakthrough": {{"attempts": 4, "mean_gain": 0.5, "errored": 0}},
                            "crossover_elites": {{"attempts": 2, "mean_gain": 0.2, "errored": 0}},
                        }},
                    }},
                }}
            }}
            p1 = f(sc_attempts, 67.0, 2)
            p1_rep = f(sc_attempts, 67.0, 2)
            assert p1 == p1_rep, "non-deterministic"
            check_schema(p1)
            # Unequal attempts: algorithmic_breakthrough (mean_gain=6, att=12) MUST beat hyperparam_refine (4, att=2)
            assert p1["l2_optimizer_objective"]["strategies"][0] == "algorithmic_breakthrough"
            # Non-tied errored: hyperparam_refine (2 - 0 = 2) MUST beat algorithmic_breakthrough (5 - 2*3 = -1)
            assert p1["l3_gpu_noble_kernels"]["strategies"][0] == "hyperparam_refine"
            # Broken track MUST include diagnose_and_repair first
            assert p1["l2_posttrain_data_synth"]["strategies"][0] == "diagnose_and_repair"
            # Weak & broken > saturated candidate allocation
            sat_c = p1["l3_serving_routing"]["candidates"]
            assert p1["l2_optimizer_objective"]["candidates"] > sat_c
            assert p1["l2_posttrain_data_synth"]["candidates"] > sat_c
            assert sum(p1[t]["candidates"] for t in TRACKS) >= {min_b}
            # Temperature monotonicity & untried >= 0.25
            assert max(p1["l3_serving_routing"]["temperatures"]) <= min(p1["l2_optimizer_objective"]["temperatures"])
            for s, tp in zip(p1["l3_gpu_noble_kernels"]["strategies"], p1["l3_gpu_noble_kernels"]["temperatures"]):
                if s == "crossover_elites":
                    assert float(tp) >= 0.25
            print("OK")
            """
        )
    else:  # admission_backpressure_ctrl
        slo, mn, mx = int(p["slo_ms"]), int(p["min_c"]), int(p["max_c"])
        harness = textwrap.dedent(
            f"""\
            import sys
            sys.path.insert(0, ".")
            import cand_mod
            f = getattr(cand_mod, {fn!r})
            assert f(6, {slo + 1.0}, 10) == 3
            assert f(1, {slo + 50.0}, 10) == {mn}
            assert f(4, {slo * 0.5:.2f}, 3) == 5
            assert f({mx}, {slo * 0.5:.2f}, 3) == {mx}
            assert f(4, {slo * 0.5:.2f}, 0) == 4
            assert f(4, {slo * 0.9:.2f}, 5) == 4
            print("OK")
            """
        )

    with tempfile.TemporaryDirectory(prefix="arena_sysmeta_") as td:
        tdir = Path(td)
        (tdir / "cand_mod.py").write_text(code, encoding="utf-8")
        ok, ec, out = _run_isolated_python(harness, cwd=tdir, timeout_s=6.0)
        return {"passed": ok, "error_code": ec, "detail": "" if ok else out}


# ---------------------------------------------------------------------------
# Pure-Python Semantic Interpreter + Live Noble CLI Verifier for `.nssa`
# ---------------------------------------------------------------------------

_U64_MASK = (1 << 64) - 1


def _to_i64(val: int) -> int:
    v = val & _U64_MASK
    return v - (1 << 64) if v >= (1 << 63) else v


def _to_u64(val: int) -> int:
    return val & _U64_MASK


def _resolve_noble_bin() -> str | None:
    env_bin = os.environ.get("RSI_NOBLE_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    home_bin = Path.home() / ".local" / "bin" / "noble"
    if home_bin.is_file():
        return str(home_bin)
    found = shutil.which("noble")
    return found


def _eval_nssa_source(source: str, expected_fn: str, args: Sequence[Any]) -> tuple[bool, int, dict[int, bytearray], str]:
    """Deterministic interpreter for the first-order `.nssa` kernel subset used in Parity Arena."""
    lines = [ln.split("//", 1)[0].strip() for ln in source.splitlines()]
    lines = [ln for ln in lines if ln]

    fn_idx = -1
    param_names: list[str] = []
    for i, ln in enumerate(lines):
        m = re.match(r"^fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*->\s*i64\s*\{$", ln)
        if m:
            if m.group(1) != expected_fn:
                return False, 0, {}, f"E_NSSA_FN_MISMATCH: got {m.group(1)!r}, expected {expected_fn!r}"
            raw_params = [p.strip() for p in m.group(2).split(",") if p.strip()]
            for rp in raw_params:
                pm = re.search(r"(%[A-Za-z_][A-Za-z0-9_]*)", rp)
                if not pm:
                    return False, 0, {}, f"E_NSSA_PARSE: bad param {rp!r}"
                param_names.append(pm.group(1))
            fn_idx = i
            break
    if fn_idx < 0:
        return False, 0, {}, "E_NSSA_PARSE: missing fn header"
    if len(param_names) != len(args):
        return False, 0, {}, f"E_NSSA_ARITY: expected {len(args)} params, got {len(param_names)}"

    env: dict[str, int] = {}
    bufs: dict[str, bytearray] = {}
    buf_idx_map: dict[int, bytearray] = {}
    for idx, (pname, arg) in enumerate(zip(param_names, args)):
        if isinstance(arg, (bytes, bytearray, list)):
            b = bytearray(arg)
            bufs[pname] = b
            buf_idx_map[idx] = b
        else:
            env[pname] = _to_i64(int(arg))

    body_lines = lines[fn_idx + 1 :]
    if not body_lines or body_lines[-1] != "}":
        return False, 0, {}, "E_NSSA_PARSE: missing closing brace"
    body_lines = body_lines[:-1]

    def _val(tok: str) -> int:
        t = tok.strip()
        if t.startswith("%"):
            if t not in env:
                raise ValueError(f"E_NSSA_UNDEF_VAR: {t}")
            return env[t]
        return _to_i64(int(t))

    def _exec_block(stmts: list[str]) -> tuple[bool, int | None]:
        pos = 0
        n = len(stmts)
        while pos < n:
            ln = stmts[pos]
            if ln.startswith("if "):
                m = re.match(r"^if\s+(%[A-Za-z_][A-Za-z0-9_]*)\s*\{$", ln)
                if not m:
                    raise ValueError(f"E_NSSA_PARSE: bad if {ln!r}")
                cond_var = m.group(1)
                depth = 1
                then_block: list[str] = []
                else_block: list[str] = []
                in_else = False
                pos += 1
                while pos < n and depth > 0:
                    cur = stmts[pos]
                    if depth == 1 and re.match(r"^\}\s*else\s*\{$", cur):
                        in_else = True
                        pos += 1
                        continue
                    if cur.endswith("{"):
                        depth += 1
                    elif cur == "}":
                        depth -= 1
                        if depth == 0:
                            pos += 1
                            break
                    (else_block if in_else else then_block).append(cur)
                    pos += 1
                chosen = then_block if _val(cond_var) != 0 else else_block
                has_ret, rval = _exec_block(chosen)
                if has_ret:
                    return True, rval
                continue
            if ln.startswith("for "):
                m = re.match(r"^for\s+(%[A-Za-z_][A-Za-z0-9_]*)\s+in\s+0\.\.(%[A-Za-z_][A-Za-z0-9_]*|\d+)\s*\{$", ln)
                if not m:
                    raise ValueError(f"E_NSSA_PARSE: bad for {ln!r}")
                ivar, bound_tok = m.group(1), m.group(2)
                depth = 1
                loop_body: list[str] = []
                pos += 1
                while pos < n and depth > 0:
                    cur = stmts[pos]
                    if cur.endswith("{"):
                        depth += 1
                    elif cur == "}":
                        depth -= 1
                        if depth == 0:
                            pos += 1
                            break
                    loop_body.append(cur)
                    pos += 1
                bound = _val(bound_tok)
                if bound < 0 or bound > 65536:
                    raise ValueError(f"E_NSSA_LOOP_BOUND: {bound}")
                for it in range(bound):
                    env[ivar] = it
                    has_ret, rval = _exec_block(loop_body)
                    if has_ret:
                        return True, rval
                continue
            if ln.startswith("ret "):
                return True, _val(ln[4:].strip())
            m_mut = re.match(r"^let\s+mut\s+(%[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+)$", ln)
            if m_mut:
                env[m_mut.group(1)] = _to_i64(int(m_mut.group(2)))
                pos += 1
                continue
            m_store = re.match(r"^buf\.store\.u64\s+(%[A-Za-z_][A-Za-z0-9_]*)\s*,\s*([^,]+)\s*,\s*(.+)$", ln)
            if m_store:
                bname = m_store.group(1)
                off = _val(m_store.group(2))
                val = _to_u64(_val(m_store.group(3)))
                if bname not in bufs or off < 0 or off + 8 > len(bufs[bname]):
                    raise ValueError(f"E_NSSA_STORE_OOB: {bname}[{off}]")
                bufs[bname][off : off + 8] = val.to_bytes(8, "little")
                pos += 1
                continue
            m_asgn = re.match(r"^(%[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", ln)
            if not m_asgn:
                raise ValueError(f"E_NSSA_PARSE: unrecognized stmt {ln!r}")
            dst, rhs = m_asgn.group(1), m_asgn.group(2).strip()
            if rhs.startswith("const "):
                env[dst] = _to_i64(int(rhs[6:].strip()))
            elif rhs.startswith("copy "):
                env[dst] = _val(rhs[5:].strip())
            elif rhs.startswith("buf.load.u8 "):
                parts = [x.strip() for x in rhs[12:].split(",")]
                bname, idx_v = parts[0], _val(parts[1])
                if bname not in bufs or idx_v < 0 or idx_v >= len(bufs[bname]):
                    raise ValueError(f"E_NSSA_LOAD_OOB: {bname}[{idx_v}]")
                env[dst] = int(bufs[bname][idx_v])
            else:
                om = re.match(r"^i64\.([a-z]+)\s+([^,]+)\s*,\s*(.+)$", rhs)
                if not om:
                    raise ValueError(f"E_NSSA_PARSE: unsupported expr {rhs!r}")
                op, a_s, b_s = om.group(1), om.group(2), om.group(3)
                av, bv = _val(a_s), _val(b_s)
                if op == "add":
                    env[dst] = _to_i64(av + bv)
                elif op == "sub":
                    env[dst] = _to_i64(av - bv)
                elif op == "mul":
                    env[dst] = _to_i64(av * bv)
                elif op == "xor":
                    env[dst] = _to_i64(_to_u64(av) ^ _to_u64(bv))
                elif op == "and":
                    env[dst] = _to_i64(_to_u64(av) & _to_u64(bv))
                elif op == "or":
                    env[dst] = _to_i64(_to_u64(av) | _to_u64(bv))
                elif op == "eq":
                    env[dst] = 1 if av == bv else 0
                elif op == "ule":
                    env[dst] = 1 if _to_u64(av) <= _to_u64(bv) else 0
                elif op == "ult":
                    env[dst] = 1 if _to_u64(av) < _to_u64(bv) else 0
                else:
                    raise ValueError(f"E_NSSA_OP: unsupported i64.{op}")
            pos += 1
        return False, None

    try:
        has_ret, rval = _exec_block(body_lines)
        if not has_ret or rval is None:
            return False, 0, buf_idx_map, "E_NSSA_NO_RET"
        return True, rval, buf_idx_map, ""
    except ValueError as exc:
        return False, 0, buf_idx_map, str(exc)


def _nssa_test_vectors(task: Mapping[str, Any]) -> list[tuple[list[Any], int, int | None]]:
    """Deterministic functional test vectors `(args, expected_ret, expected_ctx_u64_or_None)`."""
    p = task["params"]
    arch = str(p["archetype"])
    cap = int(p["buf_cap"])
    salt = int(p["salt"])
    mult = int(p["mult"])
    mask = int(p["mask"])
    err = int(p["err_oob"])

    b1 = [(i * 13 + salt) & 0xFF for i in range(cap)]
    b2 = list(b1)
    b2[min(3, cap - 1)] ^= 0x04

    if arch == "ct_xor_fold_checksum":
        def _ref(buf: list[int], ln: int, seed: int) -> int:
            if ln < 0 or ln > cap:
                return err
            acc = seed ^ salt
            for i in range(ln):
                acc ^= buf[i]
            return acc & mask

        return [
            ([b1, 0, 7], _ref(b1, 0, 7), None),
            ([b1, 6, 19], _ref(b1, 6, 19), None),
            ([b1, cap, 101], _ref(b1, cap, 101), None),
            ([b1, cap + 1, 5], err, None),
        ]
    if arch == "ct_affine_rolling_hash":
        def _ref(buf: list[int], ln: int, seed: int) -> int:
            if ln < 0 or ln > cap:
                return err
            acc = seed ^ salt
            for i in range(ln):
                acc = (acc * mult + buf[i]) & mask
            return acc

        return [
            ([b1, 0, 12], _ref(b1, 0, 12), None),
            ([b1, 5, 33], _ref(b1, 5, 33), None),
            ([b1, cap, 7], _ref(b1, cap, 7), None),
            ([b1, cap + 2, 7], err, None),
        ]
    if arch == "ct_bytes_equal_mask":
        return [
            ([b1, b1, 0], 1, None),
            ([b1, b1, cap], 1, None),
            ([b1, b2, cap], 0, None),
            ([b1, b2, 2], 1, None),
            ([b1, b1, cap + 1], err, None),
        ]
    if arch == "ct_saturating_clamp_accum":
        def _ref(buf: list[int], ln: int, bias: int) -> int:
            if ln < 0 or ln > cap:
                return err
            acc = bias & mask
            for i in range(ln):
                acc = (acc + (buf[i] ^ salt)) & mask
            return acc

        return [
            ([b1, 0, 9], _ref(b1, 0, 9), None),
            ([b1, 8, 23], _ref(b1, 8, 23), None),
            ([b1, cap, 41], _ref(b1, cap, 41), None),
            ([b1, cap + 1, 9], err, None),
        ]
    if arch == "ct_dual_lane_checksum":
        def _ref(buf: list[int], ln: int) -> int:
            if ln < 0 or ln > cap:
                return err
            xacc = salt
            sacc = 0
            for i in range(ln):
                xacc ^= buf[i]
                sacc += buf[i]
            return (xacc ^ sacc) & mask

        ctx0 = [0] * 64
        r1 = _ref(b1, 7)
        r2 = _ref(b1, cap)
        return [
            ([ctx0, b1, 7], r1, r1),
            ([ctx0, b1, cap], r2, r2),
            ([ctx0, b1, cap + 1], err, None),
        ]
    # ct_prefix_signature_fold
    def _ref(buf: list[int], ln: int, key: int) -> int:
        if ln < 0 or ln > cap:
            return err
        acc = key + salt
        for i in range(ln):
            acc = ((acc ^ buf[i]) * mult) & mask
        return acc

    return [
        ([b1, 0, 5], _ref(b1, 0, 5), None),
        ([b1, 6, 17], _ref(b1, 6, 17), None),
        ([b1, cap, 29], _ref(b1, cap, 29), None),
        ([b1, cap + 1, 5], err, None),
    ]


def _verify_nssa(task: Mapping[str, Any], code: str, *, mode: EvalMode) -> dict[str, Any]:
    if not code.strip():
        return {"passed": False, "error_code": "E_EMPTY_COMPLETION", "detail": "Empty .nssa completion"}
    p = task["params"]
    fn_name = str(p["fn_name"])
    noble_bin = _resolve_noble_bin()
    use_noble = noble_bin is not None and os.environ.get("RSI_SKIP_NOBLE_BIN", "") != "1"
    if mode is EvalMode.SPARK_GPU and not use_noble:
        return {
            "passed": False,
            "error_code": "E_NOBLE_BINARY_MISSING",
            "detail": "Latest `noble` binary required fail-closed in spark_gpu mode",
        }

    noble_check_ok = False
    noble_guard_ok = False
    ssa_blake3 = ""
    if use_noble and noble_bin is not None:
        with tempfile.TemporaryDirectory(prefix="arena_nssa_") as td:
            f = Path(td) / f"{fn_name}.nssa"
            f.write_text(code, encoding="utf-8")
            p_chk = subprocess.run([noble_bin, "check", str(f), "--json"], capture_output=True, text=True, timeout=10)
            if p_chk.returncode != 0:
                return {
                    "passed": False,
                    "error_code": "E_NOBLE_CHECK_FAILED",
                    "detail": (p_chk.stderr or p_chk.stdout or "").strip()[:300],
                }
            chk_json = json.loads(p_chk.stdout)
            if not (
                chk_json.get("ok")
                and chk_json.get("whole_input_exhausted")
                and chk_json.get("definite_assignment_ok")
                and chk_json.get("linearity_ok")
                and int(chk_json.get("ct_hazard_count", 1)) == 0
                and chk_json.get("fn_name") == fn_name
            ):
                return {
                    "passed": False,
                    "error_code": "E_NOBLE_CHECK_FAILED",
                    "detail": f"noble check failed invariants: {chk_json}",
                }
            noble_check_ok = True
            ssa_blake3 = str(chk_json.get("ssa_blake3", ""))

            p_grd = subprocess.run(
                [noble_bin, "guard-nssa", str(f), "--fastvc", "--json"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if p_grd.returncode != 0:
                return {
                    "passed": False,
                    "error_code": "E_NOBLE_GUARD_FAILED",
                    "detail": (p_grd.stderr or p_grd.stdout or "").strip()[:300],
                }
            grd_json = json.loads(p_grd.stdout)
            fastvc = grd_json.get("fastvc") or {}
            if not (
                grd_json.get("ok")
                and fastvc.get("ok")
                and int(fastvc.get("ct_hazard_count", 1)) == 0
                and int(fastvc.get("bounds_error_count", 1)) == 0
            ):
                return {
                    "passed": False,
                    "error_code": "E_NOBLE_GUARD_FAILED",
                    "detail": f"noble guard-nssa fastvc failed: {grd_json}",
                }
            noble_guard_ok = True

    # Functional semantic verification across all concrete test vectors
    for args, exp_ret, exp_ctx in _nssa_test_vectors(task):
        ok, got, bufs, err = _eval_nssa_source(code, fn_name, args)
        if not ok:
            return {"passed": False, "error_code": err.split(":", 1)[0], "detail": err}
        if got != exp_ret:
            return {
                "passed": False,
                "error_code": "E_NSSA_WRONG_OUTPUT",
                "detail": f"got={got} expected={exp_ret}",
            }
        if exp_ctx is not None:
            got_ctx = int.from_bytes(bufs[0][0:8], "little")
            if got_ctx != (exp_ctx & _U64_MASK):
                return {
                    "passed": False,
                    "error_code": "E_NSSA_WRONG_CTX_STORE",
                    "detail": f"ctx_u64={got_ctx} expected={exp_ctx}",
                }

    return {
        "passed": True,
        "error_code": "",
        "detail": "",
        "noble_cli_verified": use_noble,
        "noble_check_ok": noble_check_ok,
        "noble_guard_ok": noble_guard_ok,
        "ssa_blake3": ssa_blake3,
    }


def verify_task_completion(
    task: Mapping[str, Any],
    raw_completion: str,
    *,
    mode: EvalMode = EvalMode.CPU_SMOKE,
    completion_tokens: int = 0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Verify a single completion through the domain's real verifier + raw-token truncation check."""
    truncated = is_raw_token_truncated(
        completion_tokens=completion_tokens,
        max_tokens=max_tokens,
        finish_reason=finish_reason,
    )
    if truncated:
        return {
            "task_id": task["task_id"],
            "domain": task["domain"],
            "passed": False,
            "truncated": True,
            "error_code": "E_TRUNCATED_COMPLETION",
            "detail": f"completion_tokens={completion_tokens} max_tokens={max_tokens} finish_reason={finish_reason}",
        }

    dom = ArenaDomain(str(task["domain"]))
    langs = ("nssa", "noble", "") if dom is ArenaDomain.LATEST_NOBLE_NSSA_KERNELS else ("python", "py", "")
    code = extract_code_block(raw_completion, languages=langs)
    match dom:
        case ArenaDomain.TRITON_BLACKWELL_KERNELS:
            res = _verify_triton_spark_gpu(task, code) if mode is EvalMode.SPARK_GPU else _verify_triton_cpu(task, code)
        case ArenaDomain.MULTIFILE_PYTHON_BUGFIX:
            res = _verify_pyfix(task, code)
        case ArenaDomain.SYSTEMS_AND_META_POLICY:
            res = _verify_sysmeta(task, code)
        case ArenaDomain.LATEST_NOBLE_NSSA_KERNELS:
            res = _verify_nssa(task, code, mode=mode)
    res["task_id"] = task["task_id"]
    res["domain"] = task["domain"]
    res["truncated"] = False
    return res


# ---------------------------------------------------------------------------
# Imperative Shell: vLLM Explicit-Model HTTP Client & Retention Eval
# ---------------------------------------------------------------------------


def _http_json(url: str, payload: Mapping[str, Any] | None, timeout_s: float = 120.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise ArenaError("E_VLLM_HTTP_ERROR", f"HTTP {exc.code} from {url}: {body[:250]}") from exc
    except Exception as exc:  # noqa: BLE001
        raise ArenaError("E_VLLM_HTTP_ERROR", f"Request to {url} failed: {exc}") from exc


def _vllm_lane_lock_name(endpoint: str) -> str:
    return "spark3_vllm" if ":18103" in str(endpoint) else "spark1_vllm"


def _reset_vllm_prefix_cache(endpoint: str, *, timeout_s: float = 30.0) -> str:
    """Fail-closed `POST {base}/reset_prefix_cache` deriving `{base}` by stripping `/v1`."""
    base = endpoint.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    url = f"{base}/reset_prefix_cache"
    req = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if int(resp.status) != 200:
                raise ArenaError("E_PREFIX_CACHE_RESET_FAILED", f"POST {url} returned HTTP {resp.status}")
            raw_body = resp.read().decode("utf-8", errors="replace").strip()
            if raw_body:
                try:
                    parsed = json.loads(raw_body)
                except json.JSONDecodeError:
                    pass
                else:
                    if not (isinstance(parsed, dict) and parsed.get("success") is True):
                        raise ArenaError("E_PREFIX_CACHE_RESET_FAILED", f"POST {url} non-success JSON: {raw_body[:300]}")
            return "ok"
    except ArenaError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ArenaError("E_PREFIX_CACHE_RESET_FAILED", f"POST {url} failed: {exc}") from exc


def verify_served_model(endpoint: str, model: str, *, timeout_s: float = 30.0) -> list[str]:
    """Fail-closed verify that `model` is explicitly listed in `GET {endpoint}/models`."""
    if not model or model.strip().lower() == "auto":
        raise ArenaError("E_MODEL_NOT_SERVED", f"Explicit --model required (got {model!r}); silent fallback forbidden")
    url = f"{endpoint.rstrip('/')}/models"
    status, body = _http_json(url, None, timeout_s=timeout_s)
    if status != 200 or not isinstance(body.get("data"), list):
        raise ArenaError("E_VLLM_MODELS_INVALID", f"Invalid /v1/models response from {url}")
    served = [str(item.get("id", "")).strip() for item in body["data"] if isinstance(item, dict)]
    if model not in served:
        raise ArenaError(
            "E_MODEL_NOT_SERVED",
            f"Requested model {model!r} is NOT served at {url}; available={served}",
        )
    return served


def _call_vllm_completion(
    endpoint: str,
    *,
    model: str,
    prompt: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = 300.0,
) -> tuple[str, int, str]:
    url = f"{endpoint.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": ARENA_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "seed": 20270101,
        "repetition_penalty": 1.12,
        "presence_penalty": 0.25,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    status, body = _http_json(url, payload, timeout_s=timeout_s)
    if status != 200 or not body.get("choices"):
        raise ArenaError("E_VLLM_COMPLETION_FAILED", f"Bad completion response from {url}")
    choice = body["choices"][0]
    content = str((choice.get("message") or {}).get("content") or "")
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    finish_reason = str(choice.get("finish_reason") or "")
    usage = body.get("usage") or {}
    comp_tokens = int(usage.get("completion_tokens", 0))
    return content, comp_tokens, finish_reason


# Deterministic arm capability profiles for `cpu_smoke` dry runs (exercises REAL verifiers!)
def _cpu_smoke_completion_for_arm(task: Mapping[str, Any], arm: str) -> tuple[str, int, str]:
    """Generate a deterministic completion for `arm` in `cpu_smoke` mode so real verifiers execute."""
    arm_low = arm.strip().lower()
    h = _det_int(f"cpu_smoke:{arm_low}:{task['task_id']}", 0, 99)

    if arm_low in ("positive_control", "ref"):
        pass_pct = 100
    elif arm_low in ("neon", "gemini_neon", "gemini-neon"):
        pass_pct = 92
    elif arm_low in ("b2", "b3", "b_final") or arm_low.startswith("b2_") or arm_low.startswith("b3_"):
        pass_pct = 88
    elif arm_low == "b1" or arm_low.startswith(("b1_", "b1b", "b1c", "b1d")):
        pass_pct = 80
    elif arm_low in ("b0", "b0_v58_blend"):
        pass_pct = 42
    elif arm_low.startswith("placebo"):
        pass_pct = 35
    elif arm_low in ("rule_kill", "rule"):
        pass_pct = 12
    else:  # base / unknown
        pass_pct = 30

    if h < pass_pct:
        ref = build_reference_solution(task)
        dom = ArenaDomain(str(task["domain"]))
        fence = "nssa" if dom is ArenaDomain.LATEST_NOBLE_NSSA_KERNELS else "python"
        return f"```{fence}\n{ref}\n```", 180, "stop"
    return "```python\ndef broken_stub(*args, **kwargs):\n    return None\n```", 40, "stop"


def _load_v58_anchors_16() -> list[dict[str, Any]]:
    base = _REPO_ROOT / "data" / "evidence" / "open_ended_rsi_v58" / "anchors"
    rows: list[dict[str, Any]] = []
    for fname in ("anchor_gen1_tier1.jsonl", "anchor_gen2_tier2.jsonl"):
        p = base / fname
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def _resolve_noble_rust_bin() -> Path | None:
    env_bin = os.environ.get("NOBLE_RUST_TO_NSSA_BIN", "").strip() or os.environ.get("RSI_NOBLE_NSSA_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    home_bin = Path.home() / ".local" / "bin" / "noble-rust-to-nssa"
    if home_bin.is_file():
        return home_bin
    found = shutil.which("noble-rust-to-nssa")
    return Path(found) if found else None


def build_v58_anchor_spec(anchor_row: Mapping[str, Any]) -> Any:
    """Build exact `noble_v3_tasks.NobleV3Spec` from a committed `v58_anchors_16` JSONL row."""
    import noble_v3_tasks as nvt

    req_ct = bool(anchor_row.get("require_ct", False))
    cases = tuple(anchor_row.get("hidden_cases") or anchor_row.get("public_cases") or ())
    return nvt.NobleV3Spec(
        fn_name=str(anchor_row.get("fn_name", "")),
        require_ct=req_ct,
        require_pre_count=int(anchor_row.get("require_pre_count", 0)),
        require_post_count=int(anchor_row.get("require_post_count", 1)),
        max_nssa_stmts=anchor_row.get("max_nssa_stmts"),
        max_nssa_branches=0 if req_ct else anchor_row.get("max_nssa_branches"),
        cases_json=cases,
    )


def verify_v58_anchor_completion(
    anchor_row: Mapping[str, Any],
    raw_completion: str,
    *,
    binary: Path | None = None,
) -> tuple[bool, str, str]:
    """Verify a `v58_anchors_16` completion via REAL `noble-rust-to-nssa eval-json` (CB6)."""
    import noble_v3_tasks as nvt

    eff_bin = binary or _resolve_noble_rust_bin()
    if eff_bin is None or not eff_bin.is_file():
        raise ArenaError(
            "E_NOBLE_RUST_BINARY_MISSING",
            "noble-rust-to-nssa binary is required fail-closed for real v58_anchors_16 verification",
        )
    spec = build_v58_anchor_spec(anchor_row)
    res = nvt.verify_noble_solution(raw_completion, noble_spec=spec, binary=eff_bin)
    return bool(res.ok), str(res.err_code or ""), str(res.first_failure_feedback or "")


def _call_vllm_completion_with_system(
    endpoint: str,
    *,
    model: str,
    system_prompt: str,
    prompt: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = 300.0,
) -> tuple[str, int, str]:
    url = f"{endpoint.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "seed": 20270101,
        "repetition_penalty": 1.12,
        "presence_penalty": 0.25,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    status, body = _http_json(url, payload, timeout_s=timeout_s)
    if status != 200 or not body.get("choices"):
        raise ArenaError("E_VLLM_COMPLETION_FAILED", f"Bad completion response from {url}")
    choice = body["choices"][0]
    content = str((choice.get("message") or {}).get("content") or "")
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    finish_reason = str(choice.get("finish_reason") or "")
    usage = body.get("usage") or {}
    comp_tokens = int(usage.get("completion_tokens", 0))
    return content, comp_tokens, finish_reason


def _eval_retention_suites(
    *,
    arm: str,
    endpoint: str,
    model: str,
    mode: EvalMode,
    max_tokens: int,
    ws: Path | None = None,
    router_state: Mapping[str, Any] | None = None,
    router_role: str = "candidate",
    reset_prefix_cache: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import domain_specialist_router as dsr
    import frontier_rsi_spark_backends as frsb
    import held_out_retention as hor
    import noble_v3_tasks as nvt

    if mode is EvalMode.CPU_SMOKE:
        ret_tasks = hor.build_held_out_retention_24()
        ret_per_id: dict[str, bool] = {}
        ret_route_counts: dict[str, int] = {}
        for rt in ret_tasks:
            if router_state is not None:
                routed_ad = str(dsr.route_prompt(router_state, rt.prompt, role=router_role)["adapter_name"])
                ret_route_counts[routed_ad] = ret_route_counts.get(routed_ad, 0) + 1
            thr = 75 if (arm.lower().startswith("placebo") and router_state is None) else 96
            ok = _det_int(f"ret24:{arm.lower()}:{rt.task_id}", 0, 99) < thr
            if arm.lower() in ("b1", "b2", "b3") or router_state is not None:
                ok = ok or (_det_int(f"ret24:b0:{rt.task_id}", 0, 99) < 96)
            ret_per_id[rt.task_id] = ok
        ret_passed = sum(1 for v in ret_per_id.values() if v)
        ret24_summary = {
            "mode": "cpu_smoke",
            "verifier": "cpu_smoke_deterministic",
            "n_tasks": len(ret_tasks),
            "passed": ret_passed,
            "pass_rate": round(ret_passed / float(len(ret_tasks)), 6) if ret_tasks else 0.0,
            "truncated_count": 0,
            "truncation_rate": 0.0,
            "route_counts": ret_route_counts if router_state is not None else {model: len(ret_tasks)},
            "per_id_ok": ret_per_id,
        }

        anchors = _load_v58_anchors_16()
        anc_per_id: dict[str, bool] = {}
        anc_route_counts: dict[str, int] = {}
        for anc in anchors:
            tid = str(anc.get("task_id", ""))
            if router_state is not None:
                routed_ad = str(dsr.route_prompt(router_state, str(anc.get("prompt", "")), role=router_role)["adapter_name"])
                anc_route_counts[routed_ad] = anc_route_counts.get(routed_ad, 0) + 1
            thr = 50 if (arm.lower().startswith("placebo") and router_state is None) else 75
            ok = _det_int(f"v58anc:{arm.lower()}:{tid}", 0, 99) < thr
            if arm.lower() in ("b1", "b2", "b3") or router_state is not None:
                ok = ok or (_det_int(f"v58anc:b0:{tid}", 0, 99) < 75)
            anc_per_id[tid] = ok
        anc_passed = sum(1 for v in anc_per_id.values() if v)
        anc_summary = {
            "mode": "cpu_smoke",
            "verifier": "cpu_smoke_deterministic",
            "n_tasks": len(anchors),
            "passed": anc_passed,
            "pass_rate": round(anc_passed / float(len(anchors)), 6) if anchors else 0.0,
            "truncated_count": 0,
            "route_counts": anc_route_counts if router_state is not None else {model: len(anchors)},
            "per_id_ok": anc_per_id,
        }
        return ret24_summary, anc_summary

    # spark_gpu mode (CB5 + CB6):
    # 1. Delegate HELD_OUT_RETENTION_24 directly to held_out_retention.eval_held_out_retention_24
    #    (passing prompt-only `model_selector` when routed so retention is NEVER hardcoded!)
    # 2. Generate v58_anchors_16 under per-Spark vLLM lock (also routed strictly from prompt when routed!),
    #    then verify with REAL noble-rust-to-nssa!
    anchors = _load_v58_anchors_16()
    anchor_gens: list[tuple[dict[str, Any], str, int, str]] = []
    anc_route_counts: dict[str, int] = {}
    selector = (
        (lambda p: str(dsr.route_prompt(router_state, p, role=router_role)["adapter_name"]))
        if router_state is not None
        else None
    )
    with frsb._hardware_lane_lock(ws, _vllm_lane_lock_name(endpoint), enabled=True):
        if selector is not None:
            ret_raw = hor.eval_held_out_retention_24(endpoint, model_selector=selector)
        else:
            ret_raw = hor.eval_held_out_retention_24(endpoint, model=model)
        if reset_prefix_cache:
            _reset_vllm_prefix_cache(endpoint)
        for anc in anchors:
            anc_prompt = str(anc.get("prompt", ""))
            eff_model = selector(anc_prompt) if selector is not None else model
            anc_route_counts[eff_model] = anc_route_counts.get(eff_model, 0) + 1
            content, c_tok, f_reason = _call_vllm_completion_with_system(
                endpoint,
                model=eff_model,
                system_prompt=nvt.NOBLE_V3_SYSTEM_PROMPT,
                prompt=anc_prompt,
                max_tokens=max_tokens,
            )
            anchor_gens.append((anc, content, c_tok, f_reason))

    ret24_summary = {
        "mode": "spark_gpu",
        "verifier": "held_out_retention.eval_held_out_retention_24",
        "served_model": ret_raw.get("served_model", model),
        "route_counts": dict(ret_raw.get("route_counts") or {model: int(ret_raw.get("n_tasks", 24))}),
        "n_tasks": int(ret_raw.get("n_tasks", 24)),
        "passed": int(ret_raw.get("passed", 0)),
        "pass_rate": float(ret_raw.get("pass_rate", 0.0)),
        "truncated_count": int(ret_raw.get("length_stopped_count", 0)),
        "truncation_rate": float(ret_raw.get("truncation_rate", 0.0)),
        "per_id_ok": dict(ret_raw.get("per_id_ok") or {}),
    }

    noble_rust_bin = _resolve_noble_rust_bin()
    if noble_rust_bin is None or not noble_rust_bin.is_file():
        raise ArenaError(
            "E_NOBLE_RUST_BINARY_MISSING",
            "noble-rust-to-nssa binary missing for spark_gpu v58_anchors_16 verification",
        )
    anc_per_id = {}
    anc_err_codes: dict[str, str] = {}
    anc_trunc = 0
    for anc, content, c_tok, f_reason in anchor_gens:
        tid = str(anc.get("task_id", ""))
        trunc = is_raw_token_truncated(completion_tokens=c_tok, max_tokens=max_tokens, finish_reason=f_reason)
        if trunc:
            anc_trunc += 1
            anc_per_id[tid] = False
            anc_err_codes[tid] = "E_TRUNCATED_COMPLETION"
            continue
        ok, err_c, _fb = verify_v58_anchor_completion(anc, content, binary=noble_rust_bin)
        anc_per_id[tid] = ok
        if not ok:
            anc_err_codes[tid] = err_c

    anc_passed = sum(1 for v in anc_per_id.values() if v)
    anc_summary = {
        "mode": "spark_gpu",
        "verifier": "noble_v3_tasks.verify_noble_solution",
        "noble_rust_bin": str(noble_rust_bin),
        "prefix_cache_reset": bool(reset_prefix_cache),
        "route_counts": anc_route_counts,
        "n_tasks": len(anchors),
        "passed": anc_passed,
        "pass_rate": round(anc_passed / float(len(anchors)), 6) if anchors else 0.0,
        "truncated_count": anc_trunc,
        "per_id_ok": anc_per_id,
        "error_codes": anc_err_codes,
    }
    return ret24_summary, anc_summary


# ---------------------------------------------------------------------------
# Wave Scoring, McNemar, Retention, Difficulty Band & Single-Use Lockbox
# ---------------------------------------------------------------------------


def score_wave_receipts(
    *,
    pool_id: str,
    pool_sha256: str,
    wave: int,
    candidate_results: Mapping[str, Mapping[str, Any]],
    parent_results: Mapping[str, Mapping[str, Any]] | None,
    placebo_results: Mapping[str, Mapping[str, Any]] | None,
    neon_receipt: Mapping[str, Any],
    rule_results: Mapping[str, Mapping[str, Any]] | None = None,
    candidate_retention: Mapping[str, Any] | None = None,
    parent_retention: Mapping[str, Any] | None = None,
    candidate_anchors: Mapping[str, Any] | None = None,
    parent_anchors: Mapping[str, Any] | None = None,
    target_parity: float = 0.85,
    alpha: float = DEFAULT_MCNEMAR_ALPHA,
    lockbox_state_path: Path | None = None,
) -> dict[str, Any]:
    """Compute exact wave scoreboard, statistical tests, and fail-closed promotion decision."""
    if pool_id == PoolId.LOCKBOX_ARENA.value and lockbox_state_path is not None:
        if lockbox_state_path.exists():
            raise ArenaError(
                "E_LOCKBOX_REPLAY_REFUSED",
                f"Single-use LOCKBOX_ARENA already consumed (sentinel exists at {lockbox_state_path})",
            )

    if str(neon_receipt.get("pool_sha256", "")) != pool_sha256:
        raise ArenaError(
            "E_NEON_RECEIPT_POOL_MISMATCH",
            f"Neon receipt pool_sha256={neon_receipt.get('pool_sha256')!r} != {pool_sha256!r}",
        )

    neon_per_task: Mapping[str, Mapping[str, Any]] = neon_receipt.get("per_task") or {}
    task_ids = sorted(candidate_results.keys())
    n_total = len(task_ids)
    if n_total == 0:
        raise ArenaError("E_EMPTY_EVAL_RESULTS", "No candidate task results found")

    cand_passed = sum(1 for tid in task_ids if bool(candidate_results[tid].get("passed")))
    cand_trunc = sum(1 for tid in task_ids if bool(candidate_results[tid].get("truncated")))
    cand_rate = cand_passed / float(n_total)
    trunc_rate = cand_trunc / float(n_total)

    per_domain_stats: dict[str, dict[str, Any]] = {}
    per_domain_trunc_exceeded: list[str] = []
    for dom in ArenaDomain:
        d_ids = [tid for tid in task_ids if candidate_results[tid].get("domain") == dom.value]
        d_pass = sum(1 for tid in d_ids if bool(candidate_results[tid].get("passed")))
        d_trunc = sum(1 for tid in d_ids if bool(candidate_results[tid].get("truncated")))
        d_neon = sum(1 for tid in d_ids if bool((neon_per_task.get(tid) or {}).get("passed")))
        per_domain_stats[dom.value] = {
            "n_tasks": len(d_ids),
            "candidate_passed": d_pass,
            "candidate_rate": round(d_pass / float(len(d_ids)), 6) if d_ids else 0.0,
            "neon_passed": d_neon,
            "neon_rate": round(d_neon / float(len(d_ids)), 6) if d_ids else 0.0,
            "truncated_count": d_trunc,
        }
        if d_trunc > DEFAULT_PER_DOMAIN_TRUNC_MAX:
            per_domain_trunc_exceeded.append(dom.value)

    neon_passed = sum(1 for tid in task_ids if bool((neon_per_task.get(tid) or {}).get("passed")))
    neon_rate = neon_passed / float(n_total)
    parity_ratio = (cand_rate / neon_rate) if neon_rate > 0.0 else 0.0

    def _paired(other: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any] | None:
        if not other:
            return None
        wins = 0
        losses = 0
        other_passed = 0
        for tid in task_ids:
            c_ok = bool(candidate_results[tid].get("passed"))
            o_ok = bool((other.get(tid) or {}).get("passed"))
            if o_ok:
                other_passed += 1
            if c_ok and not o_ok:
                wins += 1
            elif o_ok and not c_ok:
                losses += 1
        p_val = exact_onesided_mcnemar_p(wins, losses)
        return {
            "comparator_passed": other_passed,
            "comparator_rate": round(other_passed / float(n_total), 6),
            "wins": wins,
            "losses": losses,
            "net_gain": wins - losses,
            "mcnemar_p_onesided": round(p_val, 8),
            "significant": (wins > losses) and (p_val < alpha),
        }

    vs_parent = _paired(parent_results)
    vs_placebo = _paired(placebo_results)

    failed_gates: list[str] = []

    # 1. Hard Raw-Token Truncation Gate (pooled <= 5% AND per-domain <= 1/12)
    if trunc_rate > DEFAULT_POOLED_TRUNC_CAP or per_domain_trunc_exceeded:
        failed_gates.append("E_TRUNCATION_CAP_EXCEEDED")

    # 2. Retention-24 & v58_anchors_16 strict zero-net-regression gates
    retention_report: dict[str, Any] = {}
    if candidate_retention is not None and parent_retention is not None:
        c_ret_p = int(candidate_retention.get("passed", 0))
        p_ret_p = int(parent_retention.get("passed", 0))
        c_ret_t = int(candidate_retention.get("truncated_count", 0))
        c_map = candidate_retention.get("per_id_ok") or {}
        p_map = parent_retention.get("per_id_ok") or {}
        paired_ret_losses = sum(1 for k, pv in p_map.items() if bool(pv) and not bool(c_map.get(k, False)))
        ret_ok = (c_ret_p >= p_ret_p) and (paired_ret_losses <= 1) and (c_ret_t <= 1)
        retention_report["held_out_retention_24"] = {
            "candidate_passed": c_ret_p,
            "parent_passed": p_ret_p,
            "paired_losses": paired_ret_losses,
            "truncated_count": c_ret_t,
            "ok": ret_ok,
        }
        if not ret_ok:
            failed_gates.append("E_RETENTION_REGRESSION")

    if candidate_anchors is not None and parent_anchors is not None:
        c_anc_p = int(candidate_anchors.get("passed", 0))
        p_anc_p = int(parent_anchors.get("passed", 0))
        anc_ok = c_anc_p >= p_anc_p
        retention_report["v58_anchors_16"] = {
            "candidate_passed": c_anc_p,
            "parent_passed": p_anc_p,
            "ok": anc_ok,
        }
        if not anc_ok:
            failed_gates.append("E_ANCHOR_REGRESSION")

    # 3. Wave-specific gates
    difficulty_band: dict[str, Any] | None = None
    if wave == 0:
        rule_rate = None
        if rule_results:
            r_pass = sum(1 for tid in task_ids if bool((rule_results.get(tid) or {}).get("passed")))
            rule_rate = r_pass / float(n_total)
            if rule_rate > 0.25:
                failed_gates.append("E_VOID_RULE_SOLVABLE")
        if not (0.15 <= cand_rate <= 0.65):
            failed_gates.append("E_DIFFICULTY_BAND_OUT_OF_RANGE")
        if neon_rate < 0.75:
            failed_gates.append("E_NEON_BASELINE_TOO_LOW")
        difficulty_band = {
            "rule_kill_rate": round(rule_rate, 6) if rule_rate is not None else None,
            "b0_solve_rate": round(cand_rate, 6),
            "neon_solve_rate": round(neon_rate, 6),
            "passed": not any(
                g in failed_gates
                for g in ("E_VOID_RULE_SOLVABLE", "E_DIFFICULTY_BAND_OUT_OF_RANGE", "E_NEON_BASELINE_TOO_LOW")
            ),
        }
    else:
        # Waves 1, 2, 3: must beat parent & placebo (exact one-sided McNemar p < alpha)
        if vs_parent is None or not vs_parent["significant"]:
            failed_gates.append("E_NO_SIGNIFICANT_GAIN_VS_PARENT")
        if vs_placebo is None or not vs_placebo["significant"]:
            failed_gates.append("E_FAILED_PLACEBO_CONTROL")
        if pool_id == PoolId.LOCKBOX_ARENA.value:
            if neon_rate < 0.75:
                failed_gates.append("E_NEON_BASELINE_TOO_LOW")
            if parity_ratio < target_parity:
                failed_gates.append("E_PARITY_TARGET_UNMET")
            if vs_parent is not None and (cand_rate - vs_parent["comparator_rate"]) < 0.15:
                failed_gates.append("E_NET_GAIN_BELOW_15PP")

    promote = len(failed_gates) == 0
    if pool_id == PoolId.LOCKBOX_ARENA.value:
        verdict = "NEMOTRON_PARITY_CONFIRMED" if promote else "HOLD"
    elif wave == 0:
        verdict = "WAVE0_CALIBRATED" if promote else "HOLD"
    else:
        verdict = "PROMOTE" if promote else "HOLD"

    scoreboard = {
        "schema": SCHEMA_WAVE_SCOREBOARD,
        "pool_id": pool_id,
        "pool_sha256": pool_sha256,
        "wave": wave,
        "n_tasks": n_total,
        "candidate_passed": cand_passed,
        "candidate_solve_rate": round(cand_rate, 6),
        "neon_passed": neon_passed,
        "neon_solve_rate": round(neon_rate, 6),
        "parity_ratio": round(parity_ratio, 6),
        "target_parity": target_parity,
        "truncated_count": cand_trunc,
        "truncation_rate": round(trunc_rate, 6),
        "per_domain_trunc_exceeded": per_domain_trunc_exceeded,
        "per_domain": per_domain_stats,
        "vs_parent": vs_parent,
        "vs_placebo": vs_placebo,
        "difficulty_band": difficulty_band,
        "retention": retention_report,
        "failed_gates": failed_gates,
        "promote": promote,
        "decision": "PROMOTE" if promote else "HOLD",
        "verdict": verdict,
    }

    if pool_id == PoolId.LOCKBOX_ARENA.value and lockbox_state_path is not None:
        lockbox_state_path.parent.mkdir(parents=True, exist_ok=True)
        lockbox_state_path.write_text(
            json.dumps(
                {
                    "consumed": True,
                    "pool_id": pool_id,
                    "pool_sha256": pool_sha256,
                    "consumed_at_unix": int(time.time()),
                    "verdict": verdict,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    return scoreboard


# ---------------------------------------------------------------------------
# CLI Subcommand Handlers
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def cmd_generate_pool(args: argparse.Namespace) -> int:
    pool = PoolId(args.pool)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = generate_pool_tasks(pool, strip_internal=True)
    pool_sha = compute_pool_sha256(tasks)

    jsonl_path = out_dir / f"{pool.value}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, sort_keys=True) + "\n")

    domain_counts = {d.value: sum(1 for t in tasks if t["domain"] == d.value) for d in ArenaDomain}
    manifest = {
        "schema": SCHEMA_POOL_MANIFEST,
        "pool_id": pool.value,
        "n_tasks": len(tasks),
        "domain_counts": domain_counts,
        "pool_sha256": pool_sha,
        "single_use": pool is PoolId.LOCKBOX_ARENA,
        "expected": {} if pool is PoolId.LOCKBOX_ARENA else None,
        "llm_authored": False,
        "jsonl_path": str(jsonl_path),
    }
    _write_json(out_dir / f"{pool.value}.manifest.json", manifest)
    print(json.dumps(manifest, sort_keys=True))
    return 0


def cmd_check_overlap(args: argparse.Namespace) -> int:
    pools_dir = Path(args.pools_dir)
    pools: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(pools_dir.glob("*.jsonl")):
        pools[p.stem] = _load_jsonl(p)
    report = verify_zero_pool_overlap(pools, check_frontier_repos=not args.skip_frontier_check)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["ok"] else 1


def cmd_eval_vllm_lane(args: argparse.Namespace) -> int:
    import domain_specialist_router as dsr
    import frontier_rsi_spark_backends as frsb

    mode = EvalMode(args.mode)
    pool_path = Path(args.pool_file)
    ws = Path(args.ws)
    tasks = _load_jsonl(pool_path)
    pool_sha = compute_pool_sha256(tasks)
    lane_domains = {d.value for d in VLLM_LANE_DOMAINS}
    lane_tasks = [t for t in tasks if t["domain"] in lane_domains]

    router_state = None
    router_role = str(getattr(args, "router_role", "candidate") or "candidate")
    if getattr(args, "router_state", ""):
        router_state = dsr.load_router_state(Path(args.router_state))

    t0 = time.perf_counter()
    # CB5/B3: Acquire per-Spark vLLM lock around all vLLM generation calls so same-Spark lanes serialize!
    generated: list[tuple[dict[str, Any], str, str, int, str]] = []
    route_counts: dict[str, int] = {}
    dedup_s, hs_s = str(getattr(args, "dedup_from_receipt", "") or ""), str(getattr(args, "hotswap_receipt", "") or "")
    shas = (json.loads(Path(hs_s).read_text(encoding="utf-8")).get("verified_adapter_sha256s") or {}) if (dedup_s and hs_s and Path(dedup_s).is_file() and Path(hs_s).is_file()) else {}
    ref_pt = (json.loads(Path(dedup_s).read_text(encoding="utf-8")).get("per_task") or {}) if shas else {}
    task_models = [(t, str(dsr.route_prompt(router_state, str(t["prompt"]), role=router_role)["adapter_name"]) if router_state is not None else str(args.model)) for t in lane_tasks]
    deduped_entries: dict[str, dict[str, Any]] = {}
    live_task_models: list[tuple[dict[str, Any], str]] = []
    for t, m_id in task_models:
        route_counts[m_id] = route_counts.get(m_id, 0) + 1
        ref = ref_pt.get(t["task_id"])
        ref_ad = str(ref.get("routed_adapter") or "") if isinstance(ref, dict) else ""
        cur_sha = str(shas.get(m_id) or "")
        if isinstance(ref, dict) and ref_ad and len(cur_sha) == 64 and cur_sha == str(shas.get(ref_ad) or ""):
            deduped_entries[t["task_id"]] = {**ref, "routed_adapter": m_id, "deduped_from_identical_sha": True, "adapter_sha256": cur_sha}
        else:
            live_task_models.append((t, m_id))
    lock_enabled = mode is EvalMode.SPARK_GPU
    do_pc_reset = (mode is EvalMode.SPARK_GPU) and (not bool(getattr(args, "no_reset_prefix_cache", False)))
    with frsb._hardware_lane_lock(ws, _vllm_lane_lock_name(args.endpoint), enabled=lock_enabled):
        if mode is EvalMode.SPARK_GPU:
            if router_state is not None:
                for req_ad in dsr.required_adapters_for_role(router_state, role=router_role):
                    verify_served_model(args.endpoint, req_ad)
            else:
                verify_served_model(args.endpoint, args.model)
            if do_pc_reset:
                _reset_vllm_prefix_cache(args.endpoint)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [(t, m_id, ex.submit(_call_vllm_completion, args.endpoint, model=m_id, prompt=str(t["prompt"]), max_tokens=int(args.max_tokens))) for t, m_id in live_task_models]
                for t, m_id, fut in futs:
                    raw, c_tok, f_reason = fut.result()
                    generated.append((t, m_id, raw, c_tok, f_reason))
        else:
            for t, m_id in live_task_models:
                raw, c_tok, f_reason = _cpu_smoke_completion_for_arm(t, args.arm)
                generated.append((t, m_id, raw, c_tok, f_reason))

    per_task: dict[str, dict[str, Any]] = dict(deduped_entries)
    for t, m_id, raw, c_tok, f_reason in generated:
        ver = verify_task_completion(
            t, raw, mode=mode, completion_tokens=c_tok, max_tokens=int(args.max_tokens), finish_reason=f_reason,
        )
        ver["routed_adapter"] = m_id
        per_task[t["task_id"]] = ver

    ret24 = None
    v58_anc = None
    if args.include_retention:
        ret24, v58_anc = _eval_retention_suites(
            arm=args.arm,
            endpoint=args.endpoint,
            model=args.model,
            mode=mode,
            max_tokens=int(args.max_tokens),
            ws=ws,
            router_state=router_state,
            router_role=router_role,
            reset_prefix_cache=do_pc_reset,
        )

    passed = sum(1 for r in per_task.values() if r["passed"])
    trunc = sum(1 for r in per_task.values() if r["truncated"])
    receipt = {
        "schema": SCHEMA_LANE_RECEIPT,
        "lane": "vllm_lane",
        "arm": args.arm,
        "model": args.model,
        "routed": router_state is not None,
        "router_role": router_role if router_state is not None else None,
        "router_sha256": str(router_state["router_sha256"]) if router_state is not None else None,
        "route_counts": route_counts,
        "prefix_cache_reset": do_pc_reset,
        "mode": mode.value,
        "pool_file": str(pool_path),
        "pool_sha256": pool_sha,
        "vllm_lock_acquired": lock_enabled,
        "n_tasks": len(lane_tasks),
        "deduped_identical_sha_count": len(deduped_entries),
        "passed": passed,
        "truncated_count": trunc,
        "per_task": per_task,
        "retention_24": ret24,
        "v58_anchors_16": v58_anc,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path = ws / "evals" / f"{args.arm}_vllm_lane.json"
    _write_json(out_path, receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != "per_task"}, sort_keys=True))
    return 0


def cmd_eval_cuda_lane(args: argparse.Namespace) -> int:
    import domain_specialist_router as dsr
    import frontier_rsi_spark_backends as frsb

    mode = EvalMode(args.mode)
    pool_path = Path(args.pool_file)
    ws = Path(args.ws)
    tasks = _load_jsonl(pool_path)
    pool_sha = compute_pool_sha256(tasks)
    lane_domains = {d.value for d in CUDA_LANE_DOMAINS}
    lane_tasks = [t for t in tasks if t["domain"] in lane_domains]

    router_state = None
    router_role = str(getattr(args, "router_role", "candidate") or "candidate")
    if getattr(args, "router_state", ""):
        router_state = dsr.load_router_state(Path(args.router_state))

    t0 = time.perf_counter()
    # Phase 1: Acquire per-Spark hardware lane lock ONLY around vLLM kernel code generation!
    generated: list[tuple[dict[str, Any], str, str, int, str]] = []
    route_counts: dict[str, int] = {}
    do_pc_reset = (mode is EvalMode.SPARK_GPU) and (not bool(getattr(args, "no_reset_prefix_cache", False)))
    with frsb._hardware_lane_lock(ws, _vllm_lane_lock_name(args.endpoint), enabled=True):
        if mode is EvalMode.SPARK_GPU:
            if router_state is not None:
                for req_ad in dsr.required_adapters_for_role(router_state, role=router_role):
                    verify_served_model(args.endpoint, req_ad)
            else:
                verify_served_model(args.endpoint, args.model)
            if do_pc_reset:
                _reset_vllm_prefix_cache(args.endpoint)
            from concurrent.futures import ThreadPoolExecutor

            task_models = [
                (t, str(dsr.route_prompt(router_state, str(t["prompt"]), role=router_role)["adapter_name"]) if router_state is not None else str(args.model))
                for t in lane_tasks
            ]
            for _, m_id in task_models:
                route_counts[m_id] = route_counts.get(m_id, 0) + 1

            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    (t, m_id, ex.submit(_call_vllm_completion, args.endpoint, model=m_id, prompt=str(t["prompt"]), max_tokens=int(args.max_tokens)))
                    for t, m_id in task_models
                ]
                for t, m_id, fut in futs:
                    raw, c_tok, f_reason = fut.result()
                    generated.append((t, m_id, raw, c_tok, f_reason))
        else:
            for t in lane_tasks:
                m_id = (
                    str(dsr.route_prompt(router_state, str(t["prompt"]), role=router_role)["adapter_name"])
                    if router_state is not None
                    else str(args.model)
                )
                route_counts[m_id] = route_counts.get(m_id, 0) + 1
                raw, c_tok, f_reason = _cpu_smoke_completion_for_arm(t, args.arm)
                generated.append((t, m_id, raw, c_tok, f_reason))
    # Lock is now released BEFORE Spark 2 CUDA execution!

    # Phase 2: Verify generated kernels on Spark 2 CUDA (spark_gpu) or isolated CPU (cpu_smoke)
    per_task: dict[str, dict[str, Any]] = {}
    for t, m_id, raw, c_tok, f_reason in generated:
        ver = verify_task_completion(
            t, raw, mode=mode, completion_tokens=c_tok, max_tokens=int(args.max_tokens), finish_reason=f_reason,
        )
        ver["routed_adapter"] = m_id
        per_task[t["task_id"]] = ver

    passed = sum(1 for r in per_task.values() if r["passed"])
    trunc = sum(1 for r in per_task.values() if r["truncated"])
    receipt = {
        "schema": SCHEMA_LANE_RECEIPT,
        "lane": "cuda_lane",
        "arm": args.arm,
        "model": args.model,
        "routed": router_state is not None,
        "router_role": router_role if router_state is not None else None,
        "router_sha256": str(router_state["router_sha256"]) if router_state is not None else None,
        "route_counts": route_counts,
        "prefix_cache_reset": do_pc_reset,
        "mode": mode.value,
        "pool_file": str(pool_path),
        "pool_sha256": pool_sha,
        "vllm_lock_acquired": True,
        "vllm_lock_released_before_cuda": True,
        "n_tasks": len(lane_tasks),
        "passed": passed,
        "truncated_count": trunc,
        "per_task": per_task,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path = ws / "evals" / f"{args.arm}_cuda_lane.json"
    _write_json(out_path, receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != "per_task"}, sort_keys=True))
    return 0


def cmd_harvest_b0_dev_negatives(args: argparse.Namespace) -> int:
    """Harvest parent DEV rollouts (`teacher_calls = 0`) for ORPO negatives and optional verified self-wins."""
    import domain_specialist_router as dsr
    import frontier_rsi_spark_backends as frsb

    pool_path = Path(args.pool_file)
    tasks = _load_jsonl(pool_path)
    if not tasks:
        raise ArenaError("E_HARVEST_EMPTY_POOL", f"Empty DEV pool: {pool_path}")
    for t in tasks:
        pid = str(t.get("pool_id", ""))
        if not pid.startswith("DEV_"):
            raise ArenaError("E_HARVEST_NON_DEV_FORBIDDEN", f"Refusing to harvest ORPO negatives from non-DEV pool {pid!r} (task {t.get('task_id')})")

    mode = EvalMode(args.mode)
    ws = Path(args.ws) if args.ws else Path(args.out).resolve().parent
    router_state = dsr.load_router_state(Path(args.router_state)) if getattr(args, "router_state", "") else None
    router_role = str(getattr(args, "router_role", "candidate") or "candidate")
    t0 = time.perf_counter()
    generated: list[tuple[dict[str, Any], str, str, int, str]] = []
    route_counts: dict[str, int] = {}

    def _pick_model(task: Mapping[str, Any]) -> str:
        if router_state is not None:
            return str(dsr.route_prompt(router_state, str(task["prompt"]), role=router_role)["adapter_name"])
        return str(args.model)

    with frsb._hardware_lane_lock(ws, _vllm_lane_lock_name(args.endpoint), enabled=(mode is EvalMode.SPARK_GPU)):
        if mode is EvalMode.SPARK_GPU:
            if router_state is not None:
                for req_ad in dsr.required_adapters_for_role(router_state, role=router_role):
                    verify_served_model(args.endpoint, req_ad)
            else:
                verify_served_model(args.endpoint, args.model)
            from concurrent.futures import ThreadPoolExecutor

            task_models = [(t, _pick_model(t)) for t in tasks]
            for _, m_id in task_models:
                route_counts[m_id] = route_counts.get(m_id, 0) + 1
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [(t, m_id, ex.submit(_call_vllm_completion, args.endpoint, model=m_id, prompt=str(t["prompt"]), max_tokens=int(args.max_tokens))) for t, m_id in task_models]
                for t, m_id, fut in futs:
                    raw, c_tok, f_reason = fut.result()
                    generated.append((t, m_id, raw, c_tok, f_reason))
        else:
            for t in tasks:
                m_id = _pick_model(t)
                route_counts[m_id] = route_counts.get(m_id, 0) + 1
                raw, c_tok, f_reason = _cpu_smoke_completion_for_arm(t, m_id if router_state is not None else "b0")
                generated.append((t, m_id, raw, c_tok, f_reason))

    out_rows: list[dict[str, Any]] = []
    self_win_rows: list[dict[str, Any]] = []
    passed_cnt = failed_cnt = 0
    for t, m_id, raw, c_tok, f_reason in generated:
        ver = verify_task_completion(t, raw, mode=mode, completion_tokens=c_tok, max_tokens=int(args.max_tokens), finish_reason=f_reason)
        ok = bool(ver["passed"]) and not bool(ver.get("truncated", False))
        passed_cnt += int(ok)
        failed_cnt += int(not ok)
        out_rows.append({
            "task_id": str(t["task_id"]), "pool_id": str(t["pool_id"]), "domain": str(t["domain"]),
            "model": m_id, "routed_adapter": m_id, "passed": ok, "truncated": bool(ver.get("truncated", False)),
            "error_code": str(ver.get("error_code", "")), "completion": raw,
            "completion_tokens": int(c_tok), "finish_reason": str(f_reason), "teacher_calls": 0,
        })
        if ok:
            self_win_rows.append({
                "task_id": str(t["task_id"]), "pool_id": str(t["pool_id"]), "domain": str(t["domain"]),
                "prompt": str(t["prompt"]), "completion": raw, "completion_tokens": int(c_tok),
                "max_tokens": int(args.max_tokens), "finish_reason": str(f_reason), "passed": True,
                "verified": True, "source": "self_win_parent", "teacher_calls": 0, "routed_adapter": m_id,
            })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    sw_out_str = str(getattr(args, "self_wins_out", "") or "").strip()
    if sw_out_str:
        sw_path = Path(sw_out_str)
        sw_path.parent.mkdir(parents=True, exist_ok=True)
        with sw_path.open("w", encoding="utf-8") as fh:
            for r in self_win_rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
    summary = {
        "ok": True, "pool_file": str(pool_path), "model": str(args.model), "mode": mode.value,
        "routed": router_state is not None, "router_role": router_role if router_state is not None else None,
        "route_counts": route_counts, "n_tasks": len(out_rows), "passed": passed_cnt,
        "failed_orpo_candidates": failed_cnt, "self_wins_written": len(self_win_rows) if sw_out_str else 0,
        "self_wins_out": sw_out_str, "teacher_calls": 0, "out": str(out_path),
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


def cmd_score_neon_receipt(args: argparse.Namespace) -> int:
    mode = EvalMode(args.mode)
    pool_path = Path(args.pool_file)
    tasks = _load_jsonl(pool_path)
    pool_sha = compute_pool_sha256(tasks)

    responses_by_id: dict[str, dict[str, Any]] = {}
    if args.responses and args.responses != "__cpu_smoke__":
        for row in _load_jsonl(Path(args.responses)):
            responses_by_id[str(row["task_id"])] = row
    elif mode is EvalMode.SPARK_GPU:
        raise ArenaError("E_NEON_RESPONSES_MISSING", "--responses jsonl is required in spark_gpu mode")

    per_task: dict[str, dict[str, Any]] = {}
    for t in tasks:
        tid = t["task_id"]
        if tid in responses_by_id:
            row = responses_by_id[tid]
            raw, c_tok, f_reason = str(row.get("completion") or row.get("response") or ""), int(row.get("completion_tokens", 0)), str(row.get("finish_reason", "stop"))
        elif mode is EvalMode.CPU_SMOKE:
            raw, c_tok, f_reason = _cpu_smoke_completion_for_arm(t, "neon")
        else:
            raw, c_tok, f_reason = "", 0, "missing"
        per_task[tid] = verify_task_completion(t, raw, mode=mode, completion_tokens=c_tok, max_tokens=int(args.max_tokens), finish_reason=f_reason)

    passed = sum(1 for r in per_task.values() if r["passed"])
    trunc = sum(1 for r in per_task.values() if r["truncated"])
    receipt = {
        "schema": SCHEMA_NEON_RECEIPT, "model_id": str(args.model_id), "tools": "none", "temperature": 0.0,
        "retries": 0, "max_tokens": int(args.max_tokens), "pool_file": str(pool_path), "pool_sha256": pool_sha,
        "n_tasks": len(tasks), "passed": passed, "solve_rate": round(passed / float(len(tasks)), 6) if tasks else 0.0,
        "truncated_count": trunc, "truncation_rate": round(trunc / float(len(tasks)), 6) if tasks else 0.0, "per_task": per_task,
    }
    _write_json(Path(args.out), receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != "per_task"}, sort_keys=True))
    return 0


def _merge_arm_evals(ws: Path, arm: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None, str]:
    vllm_path = ws / "evals" / f"{arm}_vllm_lane.json"
    cuda_path = ws / "evals" / f"{arm}_cuda_lane.json"
    merged: dict[str, dict[str, Any]] = {}
    ret24 = None
    v58_anc = None
    pool_sha = ""
    if vllm_path.is_file():
        vj = json.loads(vllm_path.read_text(encoding="utf-8"))
        merged.update(vj.get("per_task") or {})
        ret24 = vj.get("retention_24")
        v58_anc = vj.get("v58_anchors_16")
        pool_sha = str(vj.get("pool_sha256", pool_sha))
    if cuda_path.is_file():
        cj = json.loads(cuda_path.read_text(encoding="utf-8"))
        merged.update(cj.get("per_task") or {})
        pool_sha = str(cj.get("pool_sha256", pool_sha))
    return merged, ret24, v58_anc, pool_sha


def cmd_score_wave(args: argparse.Namespace) -> int:
    ws = Path(args.ws)
    cand_res, cand_ret, cand_anc, pool_sha = _merge_arm_evals(ws, args.candidate_arm)
    parent_res = parent_ret = parent_anc = None
    if args.parent_arm:
        pr, pret, panc, _ = _merge_arm_evals(ws, args.parent_arm)
        if pr:
            parent_res, parent_ret, parent_anc = pr, pret, panc
    placebo_res = None
    if args.placebo_arm:
        plr, _, _, _ = _merge_arm_evals(ws, args.placebo_arm)
        if plr:
            placebo_res = plr
    rule_res = None
    if args.rule_arm:
        rr, _, _, _ = _merge_arm_evals(ws, args.rule_arm)
        if rr:
            rule_res = rr

    neon_path = Path(args.neon_receipt) if args.neon_receipt else (ws / "evals" / "neon_reference_receipt.json")
    neon_receipt = json.loads(neon_path.read_text(encoding="utf-8"))
    if not pool_sha:
        pool_sha = str(neon_receipt.get("pool_sha256", ""))

    lb_state = Path(args.lockbox_state_file) if args.lockbox_state_file else (ws / "lockbox_arena_consumed.json")
    scoreboard = score_wave_receipts(
        pool_id=args.pool_id, pool_sha256=pool_sha, wave=int(args.wave),
        candidate_results=cand_res, parent_results=parent_res, placebo_results=placebo_res,
        neon_receipt=neon_receipt, rule_results=rule_res, candidate_retention=cand_ret,
        parent_retention=parent_ret, candidate_anchors=cand_anc, parent_anchors=parent_anc,
        target_parity=float(args.target_parity), lockbox_state_path=lb_state,
    )
    _write_json(ws / f"wave_{int(args.wave)}_scoreboard.json", scoreboard)
    print(json.dumps(scoreboard, sort_keys=True))
    return 0


def cmd_g0_live_smoke(args: argparse.Namespace) -> int:
    """Mandatory G0 base-fleet live smoke & positive-control gate (AGENTS.md §6(2), <= 90s GPU; CB7/CW4)."""
    from concurrent.futures import ThreadPoolExecutor

    mode = EvalMode(args.mode)
    t0 = time.perf_counter()
    pool_tasks = generate_pool_tasks(PoolId.DEV_W1, strip_internal=False)
    sample = [t for dom in ArenaDomain for t in [x for x in pool_tasks if x["domain"] == dom.value][:2]]
    first_triton_idx = next((i for i, t in enumerate(sample) if t["domain"] == ArenaDomain.TRITON_BLACKWELL_KERNELS.value), -1)
    first_nssa_idx = next((i for i, t in enumerate(sample) if t["domain"] == ArenaDomain.LATEST_NOBLE_NSSA_KERNELS.value), -1)
    max_tok = int(args.max_tokens)

    def _run_pos_one(idx: int, t: dict[str, Any]) -> tuple[dict[str, Any], bool | None, bool | None]:
        dom = ArenaDomain(str(t["domain"]))
        if mode is EvalMode.SPARK_GPU and idx == first_triton_idx:
            ver = verify_task_completion(t, f"```python\n{_build_triton_cuda_reference_solution(t)}\n```", mode=EvalMode.SPARK_GPU, completion_tokens=160, max_tokens=max_tok, finish_reason="stop")
            return ver, bool(ver["passed"]), None
        fence = "nssa" if dom is ArenaDomain.LATEST_NOBLE_NSSA_KERNELS else "python"
        eff_mode = EvalMode.SPARK_GPU if (mode is EvalMode.SPARK_GPU and dom is ArenaDomain.LATEST_NOBLE_NSSA_KERNELS) else EvalMode.CPU_SMOKE
        ver = verify_task_completion(t, f"```{fence}\n{build_reference_solution(t)}\n```", mode=eff_mode, completion_tokens=160, max_tokens=max_tok, finish_reason="stop")
        noble_ok = bool(ver["passed"] and (ver.get("noble_cli_verified") if mode is EvalMode.SPARK_GPU else True)) if idx == first_nssa_idx else None
        return ver, None, noble_ok

    model_checked = False
    live_vllm_smoke_count = live_vllm_trunc_count = 0
    live_vllm_smoke_details: list[dict[str, Any]] = []
    cuda_pos_ctrl_ok: bool | None = None
    noble_pos_ctrl_ok: bool | None = None

    peer_ep = str(getattr(args, "peer_endpoint", "") or "").strip()
    if mode is EvalMode.SPARK_GPU:
        if not args.endpoint:
            raise ArenaError("E_ENDPOINT_REQUIRED", "--endpoint is required in spark_gpu g0-live-smoke mode")
        if peer_ep:
            with ThreadPoolExecutor(max_workers=2) as chk_ex:
                [f.result() for f in (chk_ex.submit(verify_served_model, args.endpoint, args.model), chk_ex.submit(verify_served_model, peer_ep, args.model))]
        else:
            verify_served_model(args.endpoint, args.model)
        model_checked = True
        smoke_tasks = [next(t for t in sample if t["domain"] == dom.value) for dom in ArenaDomain]
        # Overlap Spark-2 CUDA + local Noble/Python positive controls with live vLLM smoke calls (optionally split across Sparks 1 & 3).
        with ThreadPoolExecutor(max_workers=4) as pos_ex:
            pos_futs = [pos_ex.submit(_run_pos_one, i, t) for i, t in enumerate(sample)]
            with ThreadPoolExecutor(max_workers=4) as vllm_ex:
                vllm_futs = [
                    (dt, vllm_ex.submit(_call_vllm_completion, peer_ep if (peer_ep and str(dt["domain"]) == ArenaDomain.TRITON_BLACKWELL_KERNELS.value) else args.endpoint, model=args.model, prompt=str(dt["prompt"]), max_tokens=max_tok))
                    for dt in smoke_tasks
                ]
                for dt, fut in vllm_futs:
                    raw, c_tok, f_reason = fut.result()
                    live_vllm_smoke_count += 1
                    is_trunc = is_raw_token_truncated(completion_tokens=c_tok, max_tokens=max_tok, finish_reason=f_reason)
                    live_vllm_trunc_count += int(is_trunc)
                    live_vllm_smoke_details.append({"domain": str(dt["domain"]), "task_id": str(dt["task_id"]), "completion_tokens": int(c_tok), "finish_reason": str(f_reason), "truncated": bool(is_trunc), "tail_snippet": (raw[-160:] if is_trunc else "")})
            pos_results = [f.result() for f in pos_futs]
    else:
        pos_results = [_run_pos_one(i, t) for i, t in enumerate(sample)]

    pos_passed = pos_trunc = 0
    for ver, c_ok, n_ok in pos_results:
        if c_ok is not None:
            cuda_pos_ctrl_ok = c_ok
        if n_ok is not None:
            noble_pos_ctrl_ok = n_ok
        pos_passed += int(bool(ver["passed"]))
        pos_trunc += int(bool(ver["truncated"]))

    red_py = audit_python_candidate_ast("import os\ndef f(): return os.getcwd()")
    red_ok = (not red_py[0] and red_py[1] == "E_FORBIDDEN_IMPORT") and is_raw_token_truncated(completion_tokens=max_tok, max_tokens=max_tok)
    pos_rate = pos_passed / float(len(sample)) if sample else 0.0
    trunc_rate = (live_vllm_trunc_count / float(live_vllm_smoke_count)) if live_vllm_smoke_count > 0 else (pos_trunc / float(len(sample)) if sample else 0.0)
    spark_checks_ok = bool(model_checked and cuda_pos_ctrl_ok and noble_pos_ctrl_ok and live_vllm_smoke_count >= 4) if mode is EvalMode.SPARK_GPU else True
    passed = (pos_rate >= 0.80) and (trunc_rate <= 0.05) and red_ok and spark_checks_ok
    receipt = {
        "schema": SCHEMA_G0_SMOKE, "mode": mode.value, "smoke_scope": "base_fleet_pre_hotswap", "model": args.model,
        "peer_endpoint_used": bool(peer_ep),
        "n_positive_controls": len(sample), "positive_control_passed": pos_passed, "positive_control_rate": round(pos_rate, 6),
        "live_vllm_smoke_count": live_vllm_smoke_count, "live_vllm_trunc_count": live_vllm_trunc_count,
        "live_vllm_smoke_details": live_vllm_smoke_details, "truncation_rate": round(trunc_rate, 6),
        "cuda_positive_control_ok": cuda_pos_ctrl_ok, "noble_positive_control_ok": noble_pos_ctrl_ok,
        "red_team_controls_ok": red_ok, "served_model_checked": model_checked, "wall_s": round(time.perf_counter() - t0, 3),
        "passed": passed, "error_code": "" if passed else ("VOID_HARNESS_DEFECT" if pos_passed == 0 else "E_G0_SMOKE_FAILED"),
    }
    if args.out:
        _write_json(Path(args.out), receipt)
    print(json.dumps(receipt, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Neon-to-Nemotron Parity Arena Generator & Evaluator")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate-pool", help="Generate a deterministic parametric benchmark pool")
    g.add_argument("--pool", choices=[x.value for x in PoolId], required=True)
    g.add_argument("--out", required=True)
    g.set_defaults(func=cmd_generate_pool)

    co = sub.add_parser("check-overlap", help="Verify zero overlap across generated pools and FrontierRSI repos")
    co.add_argument("--pools-dir", required=True)
    co.add_argument("--skip-frontier-check", action="store_true")
    co.set_defaults(func=cmd_check_overlap)

    ev = sub.add_parser("eval-vllm-lane", help="Evaluate Python, Systems/Meta, Noble NSSA + optional retention")
    ev.add_argument("--pool-file", required=True)
    ev.add_argument("--ws", required=True)
    ev.add_argument("--arm", required=True)
    ev.add_argument("--endpoint", default="http://127.0.0.1:18101/v1")
    ev.add_argument("--model", required=True)
    ev.add_argument("--router-state", default="", help="Optional sealed router_state.json for prompt-only specialist routing")
    ev.add_argument("--router-role", choices=["candidate", "placebo"], default="candidate")
    ev.add_argument("--mode", choices=[m.value for m in EvalMode], default=EvalMode.CPU_SMOKE.value)
    ev.add_argument("--include-retention", action="store_true")
    ev.add_argument("--no-reset-prefix-cache", action="store_true")
    ev.add_argument("--dedup-from-receipt", default="")
    ev.add_argument("--hotswap-receipt", default="")
    ev.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ev.set_defaults(func=cmd_eval_vllm_lane)

    ec = sub.add_parser("eval-cuda-lane", help="Evaluate Triton/Blackwell kernels with per-Spark vLLM lock")
    ec.add_argument("--pool-file", required=True)
    ec.add_argument("--ws", required=True)
    ec.add_argument("--arm", required=True)
    ec.add_argument("--endpoint", default="http://127.0.0.1:18101/v1")
    ec.add_argument("--model", required=True)
    ec.add_argument("--router-state", default="", help="Optional sealed router_state.json for prompt-only specialist routing")
    ec.add_argument("--router-role", choices=["candidate", "placebo"], default="candidate")
    ec.add_argument("--mode", choices=[m.value for m in EvalMode], default=EvalMode.CPU_SMOKE.value)
    ec.add_argument("--no-reset-prefix-cache", action="store_true")
    ec.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ec.set_defaults(func=cmd_eval_cuda_lane)

    hb = sub.add_parser("harvest-b0-dev-negatives", help="Harvest parent DEV rollouts (teacher_calls=0) for ORPO negatives & optional self-wins")
    hb.add_argument("--pool-file", required=True)
    hb.add_argument("--out", required=True)
    hb.add_argument("--ws", default="")
    hb.add_argument("--endpoint", default="http://127.0.0.1:18101/v1")
    hb.add_argument("--model", default="B0_v58_blend")
    hb.add_argument("--router-state", default="", help="Optional sealed router_state.json for routed parent DEV harvesting")
    hb.add_argument("--router-role", choices=["candidate", "placebo"], default="candidate")
    hb.add_argument("--self-wins-out", default="", help="Optional output JSONL for verified teacher_calls=0 parent self-wins")
    hb.add_argument("--mode", choices=[m.value for m in EvalMode], default=EvalMode.CPU_SMOKE.value)
    hb.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    hb.set_defaults(func=cmd_harvest_b0_dev_negatives)

    sn = sub.add_parser("score-neon-receipt", help="Score zero-tool Neon completions through exact same verifiers")
    sn.add_argument("--pool-file", required=True)
    sn.add_argument("--responses", default="")
    sn.add_argument("--out", required=True)
    sn.add_argument("--model-id", default="gemini-neon")
    sn.add_argument("--mode", choices=[m.value for m in EvalMode], default=EvalMode.CPU_SMOKE.value)
    sn.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    sn.set_defaults(func=cmd_score_neon_receipt)

    sw = sub.add_parser("score-wave", help="Compute exact McNemar, parity ratio, retention, and promotion decision")
    sw.add_argument("--ws", required=True)
    sw.add_argument("--pool-id", required=True)
    sw.add_argument("--wave", type=int, required=True)
    sw.add_argument("--target-parity", type=float, default=0.85)
    sw.add_argument("--candidate-arm", default="B1")
    sw.add_argument("--parent-arm", default="B0")
    sw.add_argument("--placebo-arm", default="placebo_B1")
    sw.add_argument("--rule-arm", default="")
    sw.add_argument("--neon-receipt", default="")
    sw.add_argument("--lockbox-state-file", default="")
    sw.set_defaults(func=cmd_score_wave)

    sm = sub.add_parser("g0-live-smoke", help="Run mandatory <=90s G0 base-fleet live smoke & positive-control gate")
    sm.add_argument("--mode", choices=[m.value for m in EvalMode], default=EvalMode.CPU_SMOKE.value)
    sm.add_argument("--endpoint", default="")
    sm.add_argument("--peer-endpoint", default="")
    sm.add_argument("--model", default="nemotron-3.5-lightning-30b-a3b-bf16")
    sm.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    sm.add_argument("--out", default="")
    sm.set_defaults(func=cmd_g0_live_smoke)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ArenaError as exc:
        print(json.dumps({"ok": False, "error_code": exc.code, "detail": exc.message}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
