"""Zero-dependency exact 64-bit BitVec (`noble-ssa/0`) parser, checker & verifier.

Matches the `noble-ssa/0` scalar `i64` SSA surface syntax from
`OnixResearch/noble` (`crates/noble-ssa/src/ssa_surface.rs`, strictly read-only,
`noble_repo_writes = 0`) and `crates/rsi-runner/src/{noble_rwkv1b5_qualify_s6,
ssa_rewrite_rsi_k2}.rs`:

    fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {
      %t0 = i64.mul %a, 5
      %t1 = i64.add %t0, %b
      %out = i64.sub %t1, %c
      ret %out
    }

Provides:
- Exact fail-closed error codes:
  `E_SSA_PARSE`, `E_SSA_REDEF`, `E_SSA_UNDEF_VAR`, `E_SSA_BAD_OP`,
  `E_SSA_MISSING_RET`, `E_SSA_PUBLIC_FAIL`, `E_SSA_HIDDEN_FAIL`.
- Exact 64-bit wrapping (`BitVec 64`) semantics with `& 63` shift-count masking.
- 128-vector BV64 spec-oracle verifier strictly partitioning `public_vectors`
  (default 3, visible for counterexample repair) vs `hidden_vectors` (default
  125, strictly sealed outside the repair loop).
- Optional read-only hook (`verify_with_noble_cli`) to invoke a live `noble` or
  `noble-stepper` binary when available (`noble_repo_writes = 0`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import re
import subprocess
import tempfile
from typing import Callable, Sequence

from .runtime import SwarmTask, VerifyOutcome

# Exact noble-ssa/0 verifier error codes.
E_SSA_NONE = "E_NONE"
E_SSA_PARSE = "E_SSA_PARSE"
E_SSA_REDEF = "E_SSA_REDEF"
E_SSA_UNDEF_VAR = "E_SSA_UNDEF_VAR"
E_SSA_BAD_OP = "E_SSA_BAD_OP"
E_SSA_MISSING_RET = "E_SSA_MISSING_RET"
E_SSA_PUBLIC_FAIL = "E_SSA_PUBLIC_FAIL"
E_SSA_HIDDEN_FAIL = "E_SSA_HIDDEN_FAIL"

SSA_ERROR_CODES = frozenset(
    {
        E_SSA_PARSE,
        E_SSA_REDEF,
        E_SSA_UNDEF_VAR,
        E_SSA_BAD_OP,
        E_SSA_MISSING_RET,
        E_SSA_PUBLIC_FAIL,
        E_SSA_HIDDEN_FAIL,
    }
)

MASK64 = (1 << 64) - 1
SIGN_BIT64 = 1 << 63
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1

# Exact supported BitVec 64 opcodes and their required operand arities.
NOBLE_SSA_OP_ARITY: dict[str, int] = {
    # Binary arithmetic & bitwise (2 operands)
    "i64.add": 2,
    "i64.sub": 2,
    "i64.mul": 2,
    "i64.and": 2,
    "i64.or": 2,
    "i64.xor": 2,
    "i64.shl": 2,
    "i64.shr": 2,   # noble-ssa/0 surface logical shift right (lshr)
    "i64.lshr": 2,  # explicit logical shift right alias
    "i64.ashr": 2,  # arithmetic signed shift right
    # Binary comparisons returning 0 or 1 (2 operands)
    "i64.eq": 2,
    "i64.lt": 2,    # signed <
    "i64.gt": 2,    # signed >
    "i64.ult": 2,   # unsigned <
    # Unary (1 operand)
    "i64.neg": 1,
    "i64.not": 1,
    # Ternary select (cond != 0 ? then_val : else_val)
    "i64.select": 3,
}

_RE_FN_HEADER = re.compile(
    r"^fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*->\s*i64\s*\{$"
)
_RE_PARAM = re.compile(r"^(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*i64$")
_RE_VAR = re.compile(r"^%[A-Za-z_][A-Za-z0-9_]*$")
_RE_ASSIGN = re.compile(
    r"^(%[A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z0-9_.]+)(?:\s+(.*))?$"
)
_RE_RET = re.compile(r"^ret\s+(.+)$")


def to_u64(val: int) -> int:
    """Wrap any Python integer into unsigned 64-bit [0, 2^64 - 1]."""
    return val & MASK64


def to_i64(val: int) -> int:
    """Wrap any Python integer into signed two's-complement 64-bit i64."""
    u = val & MASK64
    return u - (1 << 64) if (u & SIGN_BIT64) else u


def bv64_add(a: int, b: int) -> int:
    return to_i64(to_u64(a) + to_u64(b))


def bv64_sub(a: int, b: int) -> int:
    return to_i64(to_u64(a) - to_u64(b))


def bv64_mul(a: int, b: int) -> int:
    return to_i64(to_u64(a) * to_u64(b))


def bv64_and(a: int, b: int) -> int:
    return to_i64(to_u64(a) & to_u64(b))


def bv64_or(a: int, b: int) -> int:
    return to_i64(to_u64(a) | to_u64(b))


def bv64_xor(a: int, b: int) -> int:
    return to_i64(to_u64(a) ^ to_u64(b))


def bv64_shl(a: int, b: int) -> int:
    return to_i64((to_u64(a) << (to_u64(b) & 63)) & MASK64)


def bv64_lshr(a: int, b: int) -> int:
    return to_i64(to_u64(a) >> (to_u64(b) & 63))


def bv64_ashr(a: int, b: int) -> int:
    return to_i64(to_i64(a) >> (to_u64(b) & 63))


def bv64_neg(a: int) -> int:
    return to_i64(-to_u64(a))


def bv64_not(a: int) -> int:
    return to_i64(to_u64(a) ^ MASK64)


def bv64_eq(a: int, b: int) -> int:
    return 1 if to_u64(a) == to_u64(b) else 0


def bv64_lt(a: int, b: int) -> int:
    return 1 if to_i64(a) < to_i64(b) else 0


def bv64_gt(a: int, b: int) -> int:
    return 1 if to_i64(a) > to_i64(b) else 0


def bv64_ult(a: int, b: int) -> int:
    return 1 if to_u64(a) < to_u64(b) else 0


def bv64_select(cond: int, then_val: int, else_val: int) -> int:
    return to_i64(then_val) if to_u64(cond) != 0 else to_i64(else_val)


class SsaError(ValueError):
    """Raised when a noble-ssa/0 program fails parsing or static SSA checks."""

    def __init__(self, code: str, detail: str, line_no: int = 0) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.line_no = line_no


@dataclass(frozen=True)
class SsaOperand:
    """Operand in a noble-ssa/0 instruction: SSA register or i64 constant."""

    kind: str  # "var" or "int"
    var: str = ""
    imm: int = 0


@dataclass(frozen=True)
class SsaInstr:
    """Single SSA assignment `%dst = op arg0, ...`."""

    dst: str
    op: str
    args: tuple[SsaOperand, ...]
    line_no: int


@dataclass(frozen=True)
class SsaFunction:
    """Parsed, statically validated noble-ssa/0 scalar i64 function."""

    name: str
    params: tuple[str, ...]
    instrs: tuple[SsaInstr, ...]
    ret_operand: SsaOperand

    def alpha_normalized_source(self) -> str:
        """Canonical alpha-renamed SSA source (surface names erased)."""
        rename: dict[str, str] = {}
        param_parts: list[str] = []
        for idx, p in enumerate(self.params):
            canon = f"%p{idx}"
            rename[p] = canon
            param_parts.append(f"{canon}: i64")

        def _fmt_op(opnd: SsaOperand) -> str:
            if opnd.kind == "var":
                return rename[opnd.var]
            return str(opnd.imm)

        lines = [f"fn _({', '.join(param_parts)}) -> i64 {{"]
        for idx, ins in enumerate(self.instrs):
            canon_dst = f"%v{idx}"
            args_s = ", ".join(_fmt_op(a) for a in ins.args)
            lines.append(f"  {canon_dst} = {ins.op} {args_s}")
            rename[ins.dst] = canon_dst
        lines.append(f"  ret {_fmt_op(self.ret_operand)}")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def alpha_normalized_sha256(self) -> str:
        return hashlib.sha256(
            self.alpha_normalized_source().encode("utf-8")
        ).hexdigest()


def _strip_comment(line: str) -> str:
    for marker in ("//", "#"):
        idx = line.find(marker)
        if idx != -1:
            line = line[:idx]
    return line.strip()


def _parse_operand(raw: str, line_no: int) -> SsaOperand:
    tok = raw.strip()
    if not tok:
        raise SsaError(E_SSA_PARSE, "empty operand", line_no)
    if tok.startswith("%"):
        if not _RE_VAR.match(tok):
            raise SsaError(E_SSA_PARSE, f"invalid SSA register {tok!r}", line_no)
        return SsaOperand(kind="var", var=tok)
    try:
        val = int(tok, 0)
    except ValueError as exc:
        raise SsaError(
            E_SSA_PARSE, f"invalid operand {tok!r} (expected %var or i64 int)", line_no
        ) from exc
    if val < I64_MIN or val > MASK64:
        raise SsaError(
            E_SSA_PARSE, f"integer literal {tok!r} outside 64-bit range", line_no
        )
    return SsaOperand(kind="int", imm=to_i64(val))


def _split_operands(raw_args: str) -> list[str]:
    if not raw_args or not raw_args.strip():
        return []
    if "," in raw_args:
        return [part.strip() for part in raw_args.split(",")]
    return raw_args.strip().split()


def parse_noble_ssa(src: str) -> SsaFunction:
    """Parse and statically type/SSA-check a `noble-ssa/0` scalar i64 function.

    Enforces:
    - Single function header `fn <name>(%a: i64, ...) -> i64 {` and closing `}`.
    - Strict single-assignment SSA (`E_SSA_REDEF` on duplicate param or register).
    - Strict define-before-use (`E_SSA_UNDEF_VAR` on undefined register).
    - Exact `noble-ssa/0` opcode & arity check (`E_SSA_BAD_OP`).
    - Explicit terminal `ret <operand>` (`E_SSA_MISSING_RET`).
    """
    if not isinstance(src, str) or not src.strip():
        raise SsaError(E_SSA_PARSE, "empty noble-ssa/0 source", 0)

    cleaned: list[tuple[int, str]] = []
    for idx, raw_line in enumerate(src.splitlines(), start=1):
        code = _strip_comment(raw_line)
        if code:
            cleaned.append((idx, code))

    if len(cleaned) < 2:
        raise SsaError(E_SSA_PARSE, "incomplete function block", 1)

    hdr_line_no, hdr = cleaned[0]
    m_hdr = _RE_FN_HEADER.match(hdr)
    if not m_hdr:
        raise SsaError(
            E_SSA_PARSE,
            f"invalid function header: {hdr!r}",
            hdr_line_no,
        )
    fn_name = m_hdr.group(1)
    raw_params = m_hdr.group(2).strip()

    close_line_no, close_tok = cleaned[-1]
    if close_tok != "}":
        raise SsaError(
            E_SSA_PARSE,
            f"function must terminate with '}}', found {close_tok!r}",
            close_line_no,
        )

    params: list[str] = []
    defined: set[str] = set()
    if raw_params:
        for p_raw in raw_params.split(","):
            pm = _RE_PARAM.match(p_raw.strip())
            if not pm:
                raise SsaError(
                    E_SSA_PARSE,
                    f"invalid parameter declaration {p_raw.strip()!r}",
                    hdr_line_no,
                )
            pname = pm.group(1)
            if pname in defined:
                raise SsaError(
                    E_SSA_REDEF,
                    f"duplicate parameter register {pname}",
                    hdr_line_no,
                )
            defined.add(pname)
            params.append(pname)

    instrs: list[SsaInstr] = []
    ret_operand: SsaOperand | None = None

    for line_no, stmt in cleaned[1:-1]:
        if ret_operand is not None:
            raise SsaError(
                E_SSA_PARSE,
                "unreachable statement after 'ret'",
                line_no,
            )
        m_ret = _RE_RET.match(stmt)
        if m_ret:
            opnd = _parse_operand(m_ret.group(1), line_no)
            if opnd.kind == "var" and opnd.var not in defined:
                raise SsaError(
                    E_SSA_UNDEF_VAR,
                    f"undefined register {opnd.var} in ret",
                    line_no,
                )
            ret_operand = opnd
            continue

        m_assign = _RE_ASSIGN.match(stmt)
        if not m_assign:
            raise SsaError(
                E_SSA_PARSE,
                f"invalid SSA statement: {stmt!r}",
                line_no,
            )
        dst, op_name, raw_args = m_assign.group(1), m_assign.group(2), m_assign.group(3) or ""
        if dst in defined:
            raise SsaError(
                E_SSA_REDEF,
                f"SSA register {dst} redefined",
                line_no,
            )
        if op_name not in NOBLE_SSA_OP_ARITY:
            raise SsaError(
                E_SSA_BAD_OP,
                f"unsupported noble-ssa/0 opcode {op_name!r}",
                line_no,
            )
        expected_arity = NOBLE_SSA_OP_ARITY[op_name]
        arg_tokens = _split_operands(raw_args)
        if len(arg_tokens) != expected_arity:
            raise SsaError(
                E_SSA_BAD_OP,
                f"opcode {op_name} expects {expected_arity} operands, got {len(arg_tokens)}",
                line_no,
            )
        parsed_args: list[SsaOperand] = []
        for tok in arg_tokens:
            opnd = _parse_operand(tok, line_no)
            if opnd.kind == "var" and opnd.var not in defined:
                raise SsaError(
                    E_SSA_UNDEF_VAR,
                    f"undefined register {opnd.var} in {op_name}",
                    line_no,
                )
            parsed_args.append(opnd)

        defined.add(dst)
        instrs.append(
            SsaInstr(dst=dst, op=op_name, args=tuple(parsed_args), line_no=line_no)
        )

    if ret_operand is None:
        raise SsaError(E_SSA_MISSING_RET, "missing 'ret <operand>' statement", close_line_no)

    return SsaFunction(
        name=fn_name,
        params=tuple(params),
        instrs=tuple(instrs),
        ret_operand=ret_operand,
    )


def eval_noble_ssa(fn: SsaFunction, args: Sequence[int]) -> int:
    """Execute a parsed `noble-ssa/0` function under exact 64-bit BitVec semantics."""
    if len(args) != len(fn.params):
        raise ValueError(
            f"expected {len(fn.params)} i64 arguments for {fn.name}, got {len(args)}"
        )
    env: dict[str, int] = {
        p: to_i64(v) for p, v in zip(fn.params, args)
    }

    def _val(opnd: SsaOperand) -> int:
        return env[opnd.var] if opnd.kind == "var" else opnd.imm

    for ins in fn.instrs:
        op = ins.op
        if op == "i64.add":
            res = bv64_add(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.sub":
            res = bv64_sub(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.mul":
            res = bv64_mul(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.and":
            res = bv64_and(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.or":
            res = bv64_or(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.xor":
            res = bv64_xor(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.shl":
            res = bv64_shl(_val(ins.args[0]), _val(ins.args[1]))
        elif op in ("i64.shr", "i64.lshr"):
            res = bv64_lshr(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.ashr":
            res = bv64_ashr(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.eq":
            res = bv64_eq(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.lt":
            res = bv64_lt(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.gt":
            res = bv64_gt(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.ult":
            res = bv64_ult(_val(ins.args[0]), _val(ins.args[1]))
        elif op == "i64.neg":
            res = bv64_neg(_val(ins.args[0]))
        elif op == "i64.not":
            res = bv64_not(_val(ins.args[0]))
        elif op == "i64.select":
            res = bv64_select(_val(ins.args[0]), _val(ins.args[1]), _val(ins.args[2]))
        else:
            raise SsaError(E_SSA_BAD_OP, f"unsupported opcode {op!r}", ins.line_no)
        env[ins.dst] = res

    return _val(fn.ret_operand)


class _SplitMix64:
    """Deterministic SplitMix64 PRNG matching crates/rsi-runner."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_i64(self) -> int:
        return to_i64(self.next_u64())


def generate_bv64_vectors(
    num_params: int,
    *,
    seed: int = 0x5531_7950_ED01_2026,
    n_public: int = 3,
    n_hidden: int = 125,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Generate deterministic `n_public + n_hidden = 128` BV64 input tuples.

    Includes small readable public vectors (for compact counterexample wire
    frames) and boundary/adversarial hidden vectors (`0`, `-1`, `I64_MIN`,
    `I64_MAX`, shift edge cases `63`/`64`, plus SplitMix64 full-width 64-bit
    values).
    """
    if num_params <= 0:
        raise ValueError("num_params must be >= 1")
    rng = _SplitMix64(seed)

    # Small clean public cases (so counterexamples stay ultra-compact on wire!).
    public_seeds = [
        (1, 2, 3, 4),
        (5, -3, 7, 2),
        (0, 11, -4, 9),
        (-7, 6, 2, -5),
        (13, 4, -9, 1),
    ]
    public: list[tuple[int, ...]] = []
    for idx in range(n_public):
        if idx < len(public_seeds):
            base = public_seeds[idx]
            public.append(tuple(base[j % len(base)] for j in range(num_params)))
        else:
            public.append(tuple(to_i64((rng.next_u64() % 31) - 15) for _ in range(num_params)))

    # Rich hidden edge cases + full-width 64-bit pseudorandom vectors.
    edge_vals = [
        0,
        1,
        -1,
        2,
        -2,
        63,
        64,
        127,
        -128,
        I64_MAX,
        I64_MIN,
        0x5555555555555555,
        to_i64(0xAAAAAAAAAAAAAAAA),
    ]
    hidden: list[tuple[int, ...]] = []
    for i in range(n_hidden):
        if i < len(edge_vals):
            v0 = edge_vals[i]
            tup = tuple(
                edge_vals[(i + j * 3) % len(edge_vals)] if j > 0 else v0
                for j in range(num_params)
            )
            hidden.append(tup)
        else:
            hidden.append(tuple(rng.next_i64() for _ in range(num_params)))

    return tuple(public), tuple(hidden)


@dataclass(frozen=True)
class SsaVerifyReport:
    """Complete deterministic verification receipt for a `noble-ssa/0` candidate."""

    ok: bool
    public_passed: bool
    hidden_passed: bool
    err_code: str
    cause: str
    detail: str
    failing_public_idx: int | None
    counterexample_input: str
    expected: str
    actual: str
    public_passed_count: int
    public_total: int
    hidden_passed_count: int
    hidden_total: int
    artifact_sha256: str
    alpha_normalized_sha256: str


def _format_vec(vec: Sequence[int]) -> str:
    return "(" + ",".join(str(x) for x in vec) + ")"


def verify_noble_ssa(
    src: str,
    spec_fn: Callable[..., int],
    *,
    expected_params: int | None = None,
    public_vectors: Sequence[Sequence[int]] | None = None,
    hidden_vectors: Sequence[Sequence[int]] | None = None,
    seed: int = 0x5531_7950_ED01_2026,
    n_public: int = 3,
    n_hidden: int = 125,
) -> SsaVerifyReport:
    """Parse, SSA-check, and run 128-vector BV64 spec-oracle verification.

    Strictly honors Wave U1-Typed's public-vs-hidden firewall:
    - If parsing or SSA checks fail -> `E_SSA_PARSE` / `E_SSA_REDEF` /
      `E_SSA_UNDEF_VAR` / `E_SSA_BAD_OP` / `E_SSA_MISSING_RET`.
    - If a public vector fails -> `E_SSA_PUBLIC_FAIL` with exact failing
      `counterexample_input`, `expected`, `actual` (safe to expose on wire!).
    - If all public vectors pass but a hidden vector fails -> `E_SSA_HIDDEN_FAIL`
      with EMPTY counterexample fields so hidden tests are NEVER leaked!
    """
    artifact_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    try:
        fn = parse_noble_ssa(src)
    except SsaError as exc:
        return SsaVerifyReport(
            ok=False,
            public_passed=False,
            hidden_passed=False,
            err_code=exc.code,
            cause=exc.code.lower().replace("e_ssa_", "ssa_"),
            detail=exc.detail[:120],
            failing_public_idx=0,
            counterexample_input="parse",
            expected="valid_ssa",
            actual=exc.code,
            public_passed_count=0,
            public_total=len(public_vectors) if public_vectors is not None else n_public,
            hidden_passed_count=0,
            hidden_total=len(hidden_vectors) if hidden_vectors is not None else n_hidden,
            artifact_sha256=artifact_sha,
            alpha_normalized_sha256="",
        )

    if expected_params is not None and len(fn.params) != expected_params:
        return SsaVerifyReport(
            ok=False,
            public_passed=False,
            hidden_passed=False,
            err_code=E_SSA_PARSE,
            cause="param_arity",
            detail=f"expected {expected_params} params, got {len(fn.params)}",
            failing_public_idx=0,
            counterexample_input="sig",
            expected=f"{expected_params}_params",
            actual=f"{len(fn.params)}_params",
            public_passed_count=0,
            public_total=len(public_vectors) if public_vectors is not None else n_public,
            hidden_passed_count=0,
            hidden_total=len(hidden_vectors) if hidden_vectors is not None else n_hidden,
            artifact_sha256=artifact_sha,
            alpha_normalized_sha256=fn.alpha_normalized_sha256(),
        )

    if public_vectors is None or hidden_vectors is None:
        gen_pub, gen_hid = generate_bv64_vectors(
            len(fn.params), seed=seed, n_public=n_public, n_hidden=n_hidden
        )
        pub_vecs = public_vectors if public_vectors is not None else gen_pub
        hid_vecs = hidden_vectors if hidden_vectors is not None else gen_hid
    else:
        pub_vecs = public_vectors
        hid_vecs = hidden_vectors

    alpha_sha = fn.alpha_normalized_sha256()

    # Phase 1: Evaluate public vectors (counterexample safe for Scout/Patcher).
    pub_pass_cnt = 0
    for idx, vec in enumerate(pub_vecs):
        exp_val = to_i64(spec_fn(*vec))
        act_val = eval_noble_ssa(fn, vec)
        if act_val != exp_val:
            return SsaVerifyReport(
                ok=False,
                public_passed=False,
                hidden_passed=False,
                err_code=E_SSA_PUBLIC_FAIL,
                cause="bv64_mismatch",
                detail=f"pub[{idx}] got {act_val} expected {exp_val}",
                failing_public_idx=idx,
                counterexample_input=_format_vec(vec),
                expected=str(exp_val),
                actual=str(act_val),
                public_passed_count=pub_pass_cnt,
                public_total=len(pub_vecs),
                hidden_passed_count=0,
                hidden_total=len(hid_vecs),
                artifact_sha256=artifact_sha,
                alpha_normalized_sha256=alpha_sha,
            )
        pub_pass_cnt += 1

    # Phase 2: Evaluate hidden vectors (NEVER leak hidden inputs/outputs!).
    hid_pass_cnt = 0
    for vec in hid_vecs:
        exp_val = to_i64(spec_fn(*vec))
        act_val = eval_noble_ssa(fn, vec)
        if act_val == exp_val:
            hid_pass_cnt += 1

    hidden_ok = hid_pass_cnt == len(hid_vecs)
    if not hidden_ok:
        return SsaVerifyReport(
            ok=False,
            public_passed=True,
            hidden_passed=False,
            err_code=E_SSA_HIDDEN_FAIL,
            cause="hidden_spec_overfit",
            detail=f"passed public {pub_pass_cnt}/{len(pub_vecs)} failed hidden {hid_pass_cnt}/{len(hid_vecs)}",
            failing_public_idx=None,
            counterexample_input="",
            expected="",
            actual="",
            public_passed_count=pub_pass_cnt,
            public_total=len(pub_vecs),
            hidden_passed_count=hid_pass_cnt,
            hidden_total=len(hid_vecs),
            artifact_sha256=artifact_sha,
            alpha_normalized_sha256=alpha_sha,
        )

    return SsaVerifyReport(
        ok=True,
        public_passed=True,
        hidden_passed=True,
        err_code=E_SSA_NONE,
        cause="none",
        detail=f"verified {pub_pass_cnt}+{hid_pass_cnt} bv64 vectors",
        failing_public_idx=None,
        counterexample_input="",
        expected="",
        actual="",
        public_passed_count=pub_pass_cnt,
        public_total=len(pub_vecs),
        hidden_passed_count=hid_pass_cnt,
        hidden_total=len(hid_vecs),
        artifact_sha256=artifact_sha,
        alpha_normalized_sha256=alpha_sha,
    )


def make_noble_ssa_verifier(
    spec_fn: Callable[..., int],
    *,
    expected_params: int | None = None,
    public_vectors: Sequence[Sequence[int]] | None = None,
    hidden_vectors: Sequence[Sequence[int]] | None = None,
    seed: int = 0x5531_7950_ED01_2026,
    n_public: int = 3,
    n_hidden: int = 125,
) -> Callable[[SwarmTask, str], VerifyOutcome]:
    """Build a `VerifierFn` callback compatible with `NemotronSwarmOrchestrator`."""

    def _verifier(task: SwarmTask, candidate_code: str) -> VerifyOutcome:
        del task
        rep = verify_noble_ssa(
            candidate_code,
            spec_fn,
            expected_params=expected_params,
            public_vectors=public_vectors,
            hidden_vectors=hidden_vectors,
            seed=seed,
            n_public=n_public,
            n_hidden=n_hidden,
        )
        return VerifyOutcome(
            public_passed=rep.public_passed,
            hidden_passed=rep.hidden_passed,
            failing_test_idx=rep.failing_public_idx or 0,
            err_code=rep.err_code,
            cause=rep.cause,
            summary=rep.detail,
            counterexample_input=rep.counterexample_input or "none",
            expected=rep.expected or "ok",
            actual=rep.actual or "fail",
            artifact_sha256=rep.artifact_sha256,
        )

    return _verifier


def verify_with_noble_cli(
    src: str,
    *,
    binary_path: str | None = None,
    subcommand: Sequence[str] = ("ssa-check",),
    timeout_s: float = 15.0,
) -> dict[str, object]:
    """Optional read-only hook to invoke a live `noble` / `noble-stepper` binary.

    Strictly `noble_repo_writes = 0`: writes only to an ephemeral temporary
    file outside the repo and removes it unconditionally.
    """
    if not binary_path or not os.path.isfile(binary_path) or not os.access(binary_path, os.X_OK):
        return {
            "invoked": False,
            "ok": False,
            "reason": "noble_binary_unavailable",
            "noble_repo_writes": 0,
        }

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".nssa", delete=False, encoding="utf-8"
        ) as fh:
            fh.write(src)
            tmp_path = fh.name
        proc = subprocess.run(
            [binary_path, *subcommand, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "invoked": True,
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout_preview": proc.stdout[:256],
            "stderr_preview": proc.stderr[:256],
            "noble_repo_writes": 0,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "invoked": True,
            "ok": False,
            "reason": f"subprocess_error: {type(exc).__name__}",
            "noble_repo_writes": 0,
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
