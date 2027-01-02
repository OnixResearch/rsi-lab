#!/usr/bin/env python3
"""Real Noble `.nssa` Verifier, Semantic Evaluator & Anti-Gaming Core.

Architecture (Functional Core / Imperative Shell):
- Functional Core (pure, deterministic, zero I/O):
  - Typed error taxonomy (`NssaErrorCode`, `NssaVerifyError`).
  - `.nssa` `@pre` precondition & `// @contract.ct` policy parser/validators.
  - Complete recursive-descent `.nssa` AST parser & 64-bit semantic evaluator
    (`eval_nssa_program`) covering all 22 `i64.*` opcodes, `buf.{load,store}.{u8,u16,u32,u64}`,
    `let mut` / `set` / bare copy / bare int / hex & underscore immediates,
    dotted & numeric SSA register names, nested `if`/`else if`/`else`/`for`/`break_if`,
    strict top-level `ret`, and unsigned `u64` loop bound checks.
  - Hardened anti-gaming test vector generator (`build_hardened_nssa_vectors`)
    producing >= 20 deterministic vectors per archetype with OOB, `len = -1`,
    64-bit wraparound seeds, and full `ctx` canary integrity verification.
  - Contradiction-free Domain 4 prompt & CT-annotated reference builder
    (`build_clean_nssa_prompt`, `build_ct_reference_nssa`).
- Imperative Shell (subprocess boundary):
  - `verify_nssa_with_noble_toolchain`: runs `noble check --json`, non-vacuous
    CT policy enforcement, exact `@pre` precondition matching,
    `noble guard-nssa --fastvc --json`, and real native codegen lowering via
    `noble-lower compile-store-world`.
  - `verify_nssa_task`: end-to-end fail-closed task verifier combining toolchain
    verification + hardened semantic vector verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import textwrap
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants & Exact 64-bit Integer Helpers (Functional Core)
# ---------------------------------------------------------------------------

_U64_MASK: int = (1 << 64) - 1
_I64_SIGN_BIT: int = 1 << 63
_DEFAULT_MAX_LOOP_BOUND: int = 65536

NSSA_ARCHETYPES: tuple[str, ...] = (
    "ct_xor_fold_checksum",
    "ct_affine_rolling_hash",
    "ct_bytes_equal_mask",
    "ct_saturating_clamp_accum",
    "ct_dual_lane_checksum",
    "ct_prefix_signature_fold",
)

_I64_OPS: frozenset[str] = frozenset(
    {
        "add",
        "sub",
        "mul",
        "and",
        "or",
        "xor",
        "shl",
        "shr",
        "eq",
        "ne",
        "ult",
        "ule",
        "ugt",
        "uge",
        "lt",
        "slt",
        "le",
        "sle",
        "gt",
        "sgt",
        "ge",
        "sge",
    }
)

_BUF_WIDTHS: Mapping[str, int] = {
    "u8": 1,
    "u16": 2,
    "u32": 4,
    "u64": 8,
}

_REG_PATTERN = r"%[A-Za-z0-9_.]+"
_REG_RE = re.compile(rf"^{_REG_PATTERN}$")
_INT_LIT_RE = re.compile(
    r"^[+-]?(?:0[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*|0[bB][01](?:_?[01])*|0[oO][0-7](?:_?[0-7])*|[0-9](?:_?[0-9])*)$"
)
_FN_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PRE_LINE_RE = re.compile(r"^@pre\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^\s]+)\s+([^\s]+)$")
_CT_COMMENT_RE = re.compile(r"^\s*//\s*@contract\.ct\b(.*)$")


def to_i64(val: int) -> int:
    """Wrap an arbitrary Python integer to signed 64-bit two's complement."""
    v = val & _U64_MASK
    return v - (1 << 64) if v >= _I64_SIGN_BIT else v


def to_u64(val: int) -> int:
    """Wrap an arbitrary Python integer to unsigned 64-bit."""
    return val & _U64_MASK


def parse_nssa_int(token: str) -> int:
    """Parse a Noble `.nssa` integer immediate (decimal, hex, bin, oct, underscores) into i64."""
    tok = token.strip()
    if not _INT_LIT_RE.match(tok):
        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_PARSE,
            f"invalid integer literal {token!r}",
        )
    return to_i64(int(tok.replace("_", ""), 0))


# ---------------------------------------------------------------------------
# Fail-Closed Typed Error Taxonomy & Domain Models
# ---------------------------------------------------------------------------


class NssaErrorCode(str, Enum):
    E_EMPTY_COMPLETION = "E_EMPTY_COMPLETION"
    E_NOBLE_BINARY_MISSING = "E_NOBLE_BINARY_MISSING"
    E_NOBLE_LOWER_BINARY_MISSING = "E_NOBLE_LOWER_BINARY_MISSING"
    E_NOBLE_CHECK_FAILED = "E_NOBLE_CHECK_FAILED"
    E_NSSA_CT_POLICY_MISSING = "E_NSSA_CT_POLICY_MISSING"
    E_NSSA_CT_HAZARD = "E_NSSA_CT_HAZARD"
    E_NSSA_PRECONDITION_MISMATCH = "E_NSSA_PRECONDITION_MISMATCH"
    E_NOBLE_GUARD_FAILED = "E_NOBLE_GUARD_FAILED"
    E_NOBLE_LOWER_FAILED = "E_NOBLE_LOWER_FAILED"
    E_NSSA_PARSE = "E_NSSA_PARSE"
    E_NSSA_FN_MISMATCH = "E_NSSA_FN_MISMATCH"
    E_NSSA_ARITY = "E_NSSA_ARITY"
    E_NSSA_UNDEF_VAR = "E_NSSA_UNDEF_VAR"
    E_NSSA_LOOP_BOUND = "E_NSSA_LOOP_BOUND"
    E_NSSA_LOAD_OOB = "E_NSSA_LOAD_OOB"
    E_NSSA_STORE_OOB = "E_NSSA_STORE_OOB"
    E_NSSA_OP = "E_NSSA_OP"
    E_NSSA_NO_RET = "E_NSSA_NO_RET"
    E_NSSA_NON_TOP_LEVEL_RET = "E_NSSA_NON_TOP_LEVEL_RET"
    E_NSSA_WRONG_OUTPUT = "E_NSSA_WRONG_OUTPUT"
    E_NSSA_WRONG_CTX_STORE = "E_NSSA_WRONG_CTX_STORE"
    E_NSSA_CTX_CORRUPTED = "E_NSSA_CTX_CORRUPTED"


class NssaVerifyError(Exception):
    """Fail-closed typed error raised by Noble `.nssa` verification & evaluation."""

    def __init__(self, code: NssaErrorCode | str, detail: str = "") -> None:
        self.code: NssaErrorCode = (
            code if isinstance(code, NssaErrorCode) else NssaErrorCode(str(code))
        )
        self.detail: str = detail
        msg = f"{self.code.value}: {detail}" if detail else self.code.value
        super().__init__(msg)

    @property
    def error_code(self) -> str:
        return self.code.value


@dataclass(frozen=True)
class PreDirective:
    kind: str
    arg_index: int
    byte_len: int

    def as_tuple(self) -> tuple[str, int, int]:
        return (self.kind, self.arg_index, self.byte_len)


@dataclass(frozen=True)
class CtPolicyDeclaration:
    public_params: tuple[str, ...]
    secret_params: tuple[str, ...]
    raw_line: str


@dataclass(frozen=True)
class NssaEvalResult:
    return_value: int
    buffers: dict[int, bytes]
    fn_name: str


@dataclass(frozen=True)
class NssaTestVector:
    args: tuple[Any, ...]
    expected_ret: int
    expected_ctx_u64: int | None = None
    expect_ctx_unchanged: bool = False
    initial_ctx: bytes | None = None
    readonly_buf_indices: tuple[int, ...] = ()
    label: str = ""


# ---------------------------------------------------------------------------
# Pure Static Policy & Precondition Parsers (Functional Core)
# ---------------------------------------------------------------------------


def parse_ct_policy_declarations(source: str) -> tuple[CtPolicyDeclaration, ...]:
    """Extract all `// @contract.ct public(...) secret(...)` declarations from source."""
    found: list[CtPolicyDeclaration] = []
    for raw_line in source.splitlines():
        m = _CT_COMMENT_RE.match(raw_line)
        if not m:
            continue
        rest = m.group(1)
        pub_m = re.search(r"\bpublic\s*\(([^)]*)\)", rest)
        sec_m = re.search(r"\bsecret\s*\(([^)]*)\)", rest)
        pub_params = tuple(
            p.strip() for p in (pub_m.group(1).split(",") if pub_m else []) if p.strip()
        )
        sec_params = tuple(
            p.strip() for p in (sec_m.group(1).split(",") if sec_m else []) if p.strip()
        )
        found.append(
            CtPolicyDeclaration(
                public_params=pub_params,
                secret_params=sec_params,
                raw_line=raw_line.strip(),
            )
        )
    return tuple(found)


def has_ct_policy_comment(source: str) -> bool:
    """Return True iff the source declares a `// @contract.ct` policy comment."""
    return len(parse_ct_policy_declarations(source)) > 0


def parse_pre_directives(source: str) -> tuple[PreDirective, ...]:
    """Parse all `@pre <kind> <arg_index> <byte_len>` directives from `.nssa` source.

    Raises `NssaVerifyError(E_NSSA_PRECONDITION_MISMATCH)` on malformed `@pre` lines.
    """
    directives: list[PreDirective] = []
    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        code = raw_line.split("//", 1)[0].strip()
        if not code.startswith("@pre"):
            continue
        m = _PRE_LINE_RE.match(code)
        if not m:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PRECONDITION_MISMATCH,
                f"line {line_no}: malformed @pre directive {code!r}",
            )
        kind = m.group(1)
        try:
            arg_idx = int(m.group(2).replace("_", ""), 0)
            byte_len = int(m.group(3).replace("_", ""), 0)
        except ValueError as exc:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PRECONDITION_MISMATCH,
                f"line {line_no}: non-integer @pre bounds in {code!r}",
            ) from exc
        if arg_idx < 0 or byte_len < 0:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PRECONDITION_MISMATCH,
                f"line {line_no}: negative @pre parameter in {code!r}",
            )
        directives.append(PreDirective(kind=kind, arg_index=arg_idx, byte_len=byte_len))
    return tuple(directives)


def validate_pre_directives(
    source: str,
    expected_pre_directives: Sequence[tuple[str, int, int]],
) -> tuple[PreDirective, ...]:
    """Validate that parsed `@pre` directives match `expected_pre_directives` exactly."""
    parsed = parse_pre_directives(source)
    got_sorted = sorted(d.as_tuple() for d in parsed)
    exp_sorted = sorted((str(k), int(i), int(n)) for k, i, n in expected_pre_directives)
    if got_sorted != exp_sorted:
        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_PRECONDITION_MISMATCH,
            f"preconditions mismatch: got={got_sorted!r}, expected={exp_sorted!r}",
        )
    return parsed


def validate_ct_policy_source(
    source: str,
    *,
    expected_secret_params: Sequence[str] | None = None,
) -> tuple[CtPolicyDeclaration, ...]:
    """Validate presence (and optional secret parameter coverage) of `// @contract.ct`."""
    decls = parse_ct_policy_declarations(source)
    if not decls:
        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_CT_POLICY_MISSING,
            "missing required `// @contract.ct public(...) secret(...)` declaration",
        )
    if expected_secret_params:
        all_secret = {p for d in decls for p in d.secret_params}
        all_public = {p for d in decls for p in d.public_params}
        missing = [p for p in expected_secret_params if p not in all_secret]
        leaked_public = [p for p in expected_secret_params if p in all_public]
        if missing or leaked_public:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_CT_POLICY_MISSING,
                f"CT policy must declare {list(expected_secret_params)} as secret "
                f"(missing={missing}, erroneously_public={leaked_public})",
            )
    return decls


# ---------------------------------------------------------------------------
# Complete Recursive-Descent `.nssa` AST & Evaluator (Functional Core)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ConstExpr:
    value: int


@dataclass(frozen=True)
class _CopyExpr:
    token: str


@dataclass(frozen=True)
class _LoadExpr:
    width: int
    buf_name: str
    offset_tok: str


@dataclass(frozen=True)
class _BinOpExpr:
    op: str
    lhs_tok: str
    rhs_tok: str


_Expr = _ConstExpr | _CopyExpr | _LoadExpr | _BinOpExpr


@dataclass(frozen=True)
class _AssignStmt:
    dst: str
    expr: _Expr
    line_no: int


@dataclass(frozen=True)
class _StoreStmt:
    width: int
    buf_name: str
    offset_tok: str
    val_tok: str
    line_no: int


@dataclass(frozen=True)
class _IfStmt:
    cond_tok: str
    then_body: tuple[_Stmt, ...]
    else_body: tuple[_Stmt, ...]
    line_no: int


@dataclass(frozen=True)
class _ForStmt:
    ivar: str
    start_tok: str
    bound_tok: str
    body: tuple[_Stmt, ...]
    line_no: int


@dataclass(frozen=True)
class _BreakIfStmt:
    cond_tok: str
    line_no: int


@dataclass(frozen=True)
class _RetStmt:
    val_tok: str
    line_no: int


_Stmt = _AssignStmt | _StoreStmt | _IfStmt | _ForStmt | _BreakIfStmt | _RetStmt


@dataclass(frozen=True)
class _ParsedFunction:
    fn_name: str
    param_names: tuple[str, ...]
    buf_param_flags: tuple[bool, ...]
    body: tuple[_Stmt, ...]


@dataclass(frozen=True)
class _RawTok:
    kind: str  # "OPEN" | "CLOSE" | "STMT"
    line_no: int
    text: str


def _is_val_token(tok: str) -> bool:
    t = tok.strip()
    return bool(_REG_RE.match(t) or _INT_LIT_RE.match(t))


def _tokenize_body_lines(lines: Sequence[tuple[int, str]]) -> list[_RawTok]:
    """Convert comment-stripped body lines into brace-structured tokens."""
    flat: list[tuple[int, str]] = []
    for line_no, text in lines:
        for piece in re.split(r"([{}])", text):
            cleaned = piece.strip()
            if cleaned:
                flat.append((line_no, cleaned))

    tokens: list[_RawTok] = []
    idx = 0
    n = len(flat)
    while idx < n:
        line_no, chunk = flat[idx]
        if chunk == "}":
            tokens.append(_RawTok("CLOSE", line_no, "}"))
            idx += 1
        elif chunk == "{":
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {line_no}: unexpected '{{' without block header",
            )
        else:
            if idx + 1 < n and flat[idx + 1][1] == "{":
                tokens.append(_RawTok("OPEN", line_no, chunk))
                idx += 2
            else:
                tokens.append(_RawTok("STMT", line_no, chunk))
                idx += 1
    return tokens


def _parse_expr(rhs: str, line_no: int) -> _Expr:
    text = rhs.strip()
    if not text:
        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_PARSE,
            f"line {line_no}: empty RHS expression",
        )
    if text.startswith("const "):
        return _ConstExpr(parse_nssa_int(text[6:].strip()))
    if text.startswith("copy "):
        tok = text[5:].strip()
        if not _is_val_token(tok):
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {line_no}: invalid copy operand {tok!r}",
            )
        return _CopyExpr(tok)

    m_load = re.match(
        rf"^buf\.load\.(u8|u16|u32|u64)\s+({_REG_PATTERN})\s*,\s*([^,]+)$",
        text,
    )
    if m_load:
        width = _BUF_WIDTHS[m_load.group(1)]
        bname = m_load.group(2)
        off_tok = m_load.group(3).strip()
        if not _is_val_token(off_tok):
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {line_no}: invalid buf.load offset {off_tok!r}",
            )
        return _LoadExpr(width=width, buf_name=bname, offset_tok=off_tok)

    m_op = re.match(r"^i64\.([A-Za-z0-9_]+)\s+([^,]+)\s*,\s*(.+)$", text)
    if m_op:
        op = m_op.group(1)
        lhs_tok = m_op.group(2).strip()
        rhs_tok = m_op.group(3).strip()
        if op not in _I64_OPS:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_OP,
                f"line {line_no}: unsupported opcode i64.{op}",
            )
        if not (_is_val_token(lhs_tok) and _is_val_token(rhs_tok)):
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {line_no}: invalid operands for i64.{op}: {lhs_tok!r}, {rhs_tok!r}",
            )
        return _BinOpExpr(op=op, lhs_tok=lhs_tok, rhs_tok=rhs_tok)

    if _REG_RE.match(text):
        return _CopyExpr(text)
    if _INT_LIT_RE.match(text):
        return _ConstExpr(parse_nssa_int(text))

    raise NssaVerifyError(
        NssaErrorCode.E_NSSA_PARSE,
        f"line {line_no}: unsupported expression {text!r}",
    )


def _parse_single_stmt(text: str, line_no: int, *, depth: int, strict_top_level_ret: bool) -> _Stmt:
    if text.endswith(";"):
        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_PARSE,
            f"line {line_no}: trailing semicolon is not valid .nssa syntax: {text!r}",
        )

    if text.startswith("ret "):
        if strict_top_level_ret and depth > 0:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_NON_TOP_LEVEL_RET,
                f"line {line_no}: `ret` is only permitted at function top level",
            )
        val_tok = text[4:].strip()
        if not _is_val_token(val_tok):
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {line_no}: invalid ret operand {val_tok!r}",
            )
        return _RetStmt(val_tok=val_tok, line_no=line_no)

    if text.startswith("break_if "):
        cond_tok = text[9:].strip()
        if not _is_val_token(cond_tok):
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {line_no}: invalid break_if operand {cond_tok!r}",
            )
        return _BreakIfStmt(cond_tok=cond_tok, line_no=line_no)

    m_store = re.match(
        rf"^buf\.store\.(u8|u16|u32|u64)\s+({_REG_PATTERN})\s*,\s*([^,]+)\s*,\s*(.+)$",
        text,
    )
    if m_store:
        width = _BUF_WIDTHS[m_store.group(1)]
        bname = m_store.group(2)
        off_tok = m_store.group(3).strip()
        val_tok = m_store.group(4).strip()
        if not (_is_val_token(off_tok) and _is_val_token(val_tok)):
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {line_no}: invalid buf.store operands {off_tok!r}, {val_tok!r}",
            )
        return _StoreStmt(
            width=width,
            buf_name=bname,
            offset_tok=off_tok,
            val_tok=val_tok,
            line_no=line_no,
        )

    m_let = re.match(rf"^let\s+(?:mut\s+)?({_REG_PATTERN})\s*=\s*(.+)$", text)
    if m_let:
        return _AssignStmt(
            dst=m_let.group(1),
            expr=_parse_expr(m_let.group(2), line_no),
            line_no=line_no,
        )

    m_set = re.match(rf"^set\s+({_REG_PATTERN})\s*=\s*(.+)$", text)
    if m_set:
        return _AssignStmt(
            dst=m_set.group(1),
            expr=_parse_expr(m_set.group(2), line_no),
            line_no=line_no,
        )

    m_asgn = re.match(rf"^({_REG_PATTERN})\s*=\s*(.+)$", text)
    if m_asgn:
        return _AssignStmt(
            dst=m_asgn.group(1),
            expr=_parse_expr(m_asgn.group(2), line_no),
            line_no=line_no,
        )

    raise NssaVerifyError(
        NssaErrorCode.E_NSSA_PARSE,
        f"line {line_no}: unrecognized statement {text!r}",
    )


def _parse_block(
    tokens: Sequence[_RawTok],
    pos: int,
    *,
    depth: int,
    strict_top_level_ret: bool,
) -> tuple[tuple[_Stmt, ...], int]:
    stmts: list[_Stmt] = []
    n = len(tokens)
    while pos < n:
        tok = tokens[pos]
        if tok.kind == "CLOSE":
            return tuple(stmts), pos + 1
        if tok.kind == "STMT":
            stmts.append(
                _parse_single_stmt(
                    tok.text,
                    tok.line_no,
                    depth=depth,
                    strict_top_level_ret=strict_top_level_ret,
                )
            )
            pos += 1
            continue

        # OPEN block
        hdr = tok.text
        m_if = re.match(r"^if\s+([^\s]+)$", hdr)
        if m_if:
            cond_tok = m_if.group(1)
            if not _is_val_token(cond_tok):
                raise NssaVerifyError(
                    NssaErrorCode.E_NSSA_PARSE,
                    f"line {tok.line_no}: invalid if condition {cond_tok!r}",
                )
            then_body, pos = _parse_block(
                tokens,
                pos + 1,
                depth=depth + 1,
                strict_top_level_ret=strict_top_level_ret,
            )
            else_body, pos = _parse_else_chain(
                tokens,
                pos,
                depth=depth,
                strict_top_level_ret=strict_top_level_ret,
            )
            stmts.append(
                _IfStmt(
                    cond_tok=cond_tok,
                    then_body=then_body,
                    else_body=else_body,
                    line_no=tok.line_no,
                )
            )
            continue

        m_for = re.match(
            rf"^for\s+({_REG_PATTERN})\s+in\s+([^\s.]+)\.\.([^\s]+)$",
            hdr,
        )
        if m_for:
            ivar, start_tok, bound_tok = m_for.group(1), m_for.group(2), m_for.group(3)
            if not (_is_val_token(start_tok) and _is_val_token(bound_tok)):
                raise NssaVerifyError(
                    NssaErrorCode.E_NSSA_PARSE,
                    f"line {tok.line_no}: invalid for range {start_tok!r}..{bound_tok!r}",
                )
            loop_body, pos = _parse_block(
                tokens,
                pos + 1,
                depth=depth + 1,
                strict_top_level_ret=strict_top_level_ret,
            )
            stmts.append(
                _ForStmt(
                    ivar=ivar,
                    start_tok=start_tok,
                    bound_tok=bound_tok,
                    body=loop_body,
                    line_no=tok.line_no,
                )
            )
            continue

        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_PARSE,
            f"line {tok.line_no}: unexpected block header {hdr!r}",
        )

    raise NssaVerifyError(
        NssaErrorCode.E_NSSA_PARSE,
        "unexpected end of file: missing closing '}'",
    )


def _parse_else_chain(
    tokens: Sequence[_RawTok],
    pos: int,
    *,
    depth: int,
    strict_top_level_ret: bool,
) -> tuple[tuple[_Stmt, ...], int]:
    """Parse optional `else if <cond> { ... }` chains and trailing `else { ... }`."""
    if pos >= len(tokens) or tokens[pos].kind != "OPEN":
        return (), pos
    tok = tokens[pos]
    hdr = tok.text
    if hdr == "else":
        return _parse_block(
            tokens,
            pos + 1,
            depth=depth + 1,
            strict_top_level_ret=strict_top_level_ret,
        )
    m_elif = re.match(r"^else\s+if\s+([^\s]+)$", hdr)
    if m_elif:
        cond_tok = m_elif.group(1)
        if not _is_val_token(cond_tok):
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {tok.line_no}: invalid else-if condition {cond_tok!r}",
            )
        then_body, next_pos = _parse_block(
            tokens,
            pos + 1,
            depth=depth + 1,
            strict_top_level_ret=strict_top_level_ret,
        )
        tail_else, final_pos = _parse_else_chain(
            tokens,
            next_pos,
            depth=depth,
            strict_top_level_ret=strict_top_level_ret,
        )
        return (
            _IfStmt(
                cond_tok=cond_tok,
                then_body=then_body,
                else_body=tail_else,
                line_no=tok.line_no,
            ),
        ), final_pos
    return (), pos


def parse_nssa_program(
    source: str,
    *,
    strict_top_level_ret: bool = True,
) -> _ParsedFunction:
    """Parse a single-function `.nssa` source string into a typed AST."""
    if not source.strip():
        raise NssaVerifyError(NssaErrorCode.E_EMPTY_COMPLETION, "empty .nssa source")

    stripped_lines: list[tuple[int, str]] = []
    for line_no, raw in enumerate(source.splitlines(), start=1):
        code = raw.split("//", 1)[0].strip()
        if code:
            stripped_lines.append((line_no, code))

    idx = 0
    while idx < len(stripped_lines) and stripped_lines[idx][1].startswith("@pre"):
        idx += 1

    if idx >= len(stripped_lines):
        raise NssaVerifyError(NssaErrorCode.E_NSSA_PARSE, "missing fn header")

    fn_line_no, fn_line = stripped_lines[idx]
    m_fn = re.match(
        r"^fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*->\s*i64\s*(\{?)(.*)$",
        fn_line,
    )
    if not m_fn:
        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_PARSE,
            f"line {fn_line_no}: malformed fn header {fn_line!r}",
        )
    fn_name = m_fn.group(1)
    raw_params = [p.strip() for p in m_fn.group(2).split(",") if p.strip()]
    param_names: list[str] = []
    buf_flags: list[bool] = []
    for rp in raw_params:
        pm = re.search(rf"({_REG_PATTERN})", rp)
        if not pm:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {fn_line_no}: bad parameter {rp!r}",
            )
        param_names.append(pm.group(1))
        buf_flags.append("buf." in rp)

    has_open_brace = m_fn.group(3) == "{"
    trailing_on_fn_line = m_fn.group(4).strip()

    body_input: list[tuple[int, str]] = []
    if has_open_brace:
        if trailing_on_fn_line:
            body_input.append((fn_line_no, trailing_on_fn_line))
        body_input.extend(stripped_lines[idx + 1 :])
    else:
        if trailing_on_fn_line:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {fn_line_no}: unexpected tokens after fn signature {trailing_on_fn_line!r}",
            )
        if idx + 1 >= len(stripped_lines) or not stripped_lines[idx + 1][1].startswith("{"):
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_PARSE,
                f"line {fn_line_no}: missing opening '{{' for fn {fn_name}",
            )
        brace_line_no, brace_text = stripped_lines[idx + 1]
        rest_after_brace = brace_text[1:].strip()
        if rest_after_brace:
            body_input.append((brace_line_no, rest_after_brace))
        body_input.extend(stripped_lines[idx + 2 :])

    tokens = _tokenize_body_lines(body_input)
    body_stmts, consumed = _parse_block(
        tokens,
        0,
        depth=0,
        strict_top_level_ret=strict_top_level_ret,
    )
    if consumed != len(tokens):
        extra = tokens[consumed]
        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_PARSE,
            f"line {extra.line_no}: trailing tokens after closing function brace: {extra.text!r}",
        )

    return _ParsedFunction(
        fn_name=fn_name,
        param_names=tuple(param_names),
        buf_param_flags=tuple(buf_flags),
        body=body_stmts,
    )


def _eval_binop(op: str, av: int, bv: int) -> int:
    if op == "add":
        return to_i64(av + bv)
    if op == "sub":
        return to_i64(av - bv)
    if op == "mul":
        return to_i64(av * bv)
    if op == "and":
        return to_i64(to_u64(av) & to_u64(bv))
    if op == "or":
        return to_i64(to_u64(av) | to_u64(bv))
    if op == "xor":
        return to_i64(to_u64(av) ^ to_u64(bv))
    if op == "shl":
        return to_i64(to_u64(av) << (to_u64(bv) & 63))
    if op == "shr":
        return to_i64(to_u64(av) >> (to_u64(bv) & 63))
    if op == "eq":
        return 1 if av == bv else 0
    if op == "ne":
        return 1 if av != bv else 0
    if op == "ult":
        return 1 if to_u64(av) < to_u64(bv) else 0
    if op == "ule":
        return 1 if to_u64(av) <= to_u64(bv) else 0
    if op == "ugt":
        return 1 if to_u64(av) > to_u64(bv) else 0
    if op == "uge":
        return 1 if to_u64(av) >= to_u64(bv) else 0
    if op in ("lt", "slt"):
        return 1 if av < bv else 0
    if op in ("le", "sle"):
        return 1 if av <= bv else 0
    if op in ("gt", "sgt"):
        return 1 if av > bv else 0
    if op in ("ge", "sge"):
        return 1 if av >= bv else 0
    raise NssaVerifyError(NssaErrorCode.E_NSSA_OP, f"unsupported i64.{op}")


def eval_nssa_program(
    source: str,
    expected_fn: str,
    args: Sequence[Any],
    *,
    strict_top_level_ret: bool = True,
    max_loop_bound: int = _DEFAULT_MAX_LOOP_BOUND,
) -> NssaEvalResult:
    """Deterministically execute a `.nssa` kernel with exact 64-bit semantics.

    Raises `NssaVerifyError` on parse, arity, bounds, loop-bound, or opcode errors.
    """
    parsed = parse_nssa_program(source, strict_top_level_ret=strict_top_level_ret)
    if parsed.fn_name != expected_fn:
        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_FN_MISMATCH,
            f"got fn {parsed.fn_name!r}, expected {expected_fn!r}",
        )
    if len(parsed.param_names) != len(args):
        raise NssaVerifyError(
            NssaErrorCode.E_NSSA_ARITY,
            f"expected {len(args)} params, got {len(parsed.param_names)}",
        )

    env: dict[str, int] = {}
    bufs: dict[str, bytearray] = {}
    buf_idx_map: dict[int, bytearray] = {}
    for idx, (pname, is_buf_param, arg) in enumerate(
        zip(parsed.param_names, parsed.buf_param_flags, args)
    ):
        if isinstance(arg, (bytes, bytearray, list)):
            b = bytearray(arg)
            bufs[pname] = b
            buf_idx_map[idx] = b
        else:
            if is_buf_param:
                raise NssaVerifyError(
                    NssaErrorCode.E_NSSA_ARITY,
                    f"param {pname} is a buffer but got scalar {arg!r}",
                )
            env[pname] = to_i64(int(arg))

    def _val(tok: str, line_no: int) -> int:
        t = tok.strip()
        if t.startswith("%"):
            if t not in env:
                raise NssaVerifyError(
                    NssaErrorCode.E_NSSA_UNDEF_VAR,
                    f"line {line_no}: undefined register {t}",
                )
            return env[t]
        return parse_nssa_int(t)

    def _eval_expr(expr: _Expr, line_no: int) -> int:
        if isinstance(expr, _ConstExpr):
            return expr.value
        if isinstance(expr, _CopyExpr):
            return _val(expr.token, line_no)
        if isinstance(expr, _LoadExpr):
            off_u = to_u64(_val(expr.offset_tok, line_no))
            buf = bufs.get(expr.buf_name)
            if buf is None or off_u + expr.width > len(buf):
                raise NssaVerifyError(
                    NssaErrorCode.E_NSSA_LOAD_OOB,
                    f"line {line_no}: load.{expr.width * 8} OOB on {expr.buf_name}[{off_u}]",
                )
            raw = int.from_bytes(buf[off_u : off_u + expr.width], "little")
            return to_i64(raw)
        if isinstance(expr, _BinOpExpr):
            av = _val(expr.lhs_tok, line_no)
            bv = _val(expr.rhs_tok, line_no)
            return _eval_binop(expr.op, av, bv)
        raise NssaVerifyError(NssaErrorCode.E_NSSA_PARSE, f"line {line_no}: unknown expr")

    # Execution outcome: ("NONE", None) | ("BREAK", None) | ("RET", int)
    def _exec_stmts(stmts: Sequence[_Stmt], *, in_loop: bool) -> tuple[str, int | None]:
        for stmt in stmts:
            if isinstance(stmt, _AssignStmt):
                env[stmt.dst] = _eval_expr(stmt.expr, stmt.line_no)
            elif isinstance(stmt, _StoreStmt):
                off_u = to_u64(_val(stmt.offset_tok, stmt.line_no))
                val_u = to_u64(_val(stmt.val_tok, stmt.line_no))
                buf = bufs.get(stmt.buf_name)
                if buf is None or off_u + stmt.width > len(buf):
                    raise NssaVerifyError(
                        NssaErrorCode.E_NSSA_STORE_OOB,
                        f"line {stmt.line_no}: store.{stmt.width * 8} OOB on {stmt.buf_name}[{off_u}]",
                    )
                mask = (1 << (8 * stmt.width)) - 1
                buf[off_u : off_u + stmt.width] = (val_u & mask).to_bytes(stmt.width, "little")
            elif isinstance(stmt, _IfStmt):
                cond_v = _val(stmt.cond_tok, stmt.line_no)
                branch = stmt.then_body if cond_v != 0 else stmt.else_body
                kind, rval = _exec_stmts(branch, in_loop=in_loop)
                if kind != "NONE":
                    return kind, rval
            elif isinstance(stmt, _ForStmt):
                start_u = to_u64(_val(stmt.start_tok, stmt.line_no))
                bound_u = to_u64(_val(stmt.bound_tok, stmt.line_no))
                if bound_u > max_loop_bound:
                    raise NssaVerifyError(
                        NssaErrorCode.E_NSSA_LOOP_BOUND,
                        f"line {stmt.line_no}: unsigned loop bound {bound_u} exceeds {max_loop_bound}",
                    )
                if start_u > max_loop_bound:
                    raise NssaVerifyError(
                        NssaErrorCode.E_NSSA_LOOP_BOUND,
                        f"line {stmt.line_no}: unsigned loop start {start_u} exceeds {max_loop_bound}",
                    )
                for it in range(start_u, bound_u):
                    env[stmt.ivar] = to_i64(it)
                    kind, rval = _exec_stmts(stmt.body, in_loop=True)
                    if kind == "RET":
                        return kind, rval
                    if kind == "BREAK":
                        break
            elif isinstance(stmt, _BreakIfStmt):
                if not in_loop:
                    raise NssaVerifyError(
                        NssaErrorCode.E_NSSA_PARSE,
                        f"line {stmt.line_no}: break_if outside loop",
                    )
                if _val(stmt.cond_tok, stmt.line_no) != 0:
                    return "BREAK", None
            elif isinstance(stmt, _RetStmt):
                return "RET", _val(stmt.val_tok, stmt.line_no)
            else:
                raise NssaVerifyError(NssaErrorCode.E_NSSA_PARSE, "unknown statement node")
        return "NONE", None

    kind, rval = _exec_stmts(parsed.body, in_loop=False)
    if kind != "RET" or rval is None:
        raise NssaVerifyError(NssaErrorCode.E_NSSA_NO_RET, "function terminated without ret")
    return NssaEvalResult(
        return_value=rval,
        buffers={idx: bytes(b) for idx, b in buf_idx_map.items()},
        fn_name=parsed.fn_name,
    )


# ---------------------------------------------------------------------------
# Archetype Specs, Hardened Anti-Gaming Vectors, Prompts & Reference Kernels
# ---------------------------------------------------------------------------


def expected_pre_directives_for_task(task: Mapping[str, Any]) -> tuple[tuple[str, int, int], ...]:
    """Return the exact required `@pre` directives for a Domain 4 task."""
    p = task["params"]
    arch = str(p["archetype"])
    cap = int(p["buf_cap"])
    if arch == "ct_bytes_equal_mask":
        return (("readable_const", 0, cap), ("readable_const", 1, cap))
    if arch == "ct_dual_lane_checksum":
        return (("writable_const", 0, 64), ("readable_const", 1, cap))
    if arch in (
        "ct_xor_fold_checksum",
        "ct_affine_rolling_hash",
        "ct_saturating_clamp_accum",
        "ct_prefix_signature_fold",
    ):
        return (("readable_const", 0, cap),)
    raise ValueError(f"Unknown NSSA archetype: {arch!r}")


def expected_ct_policy_for_task(task: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(public_params, secret_params)` for a Domain 4 task."""
    arch = str(task["params"]["archetype"])
    if arch in ("ct_xor_fold_checksum", "ct_affine_rolling_hash"):
        return (("%len", "%seed"), ("%io",))
    if arch == "ct_bytes_equal_mask":
        return (("%len",), ("%a", "%b"))
    if arch == "ct_saturating_clamp_accum":
        return (("%len", "%bias"), ("%io",))
    if arch == "ct_dual_lane_checksum":
        return (("%len",), ("%ctx", "%io"))
    if arch == "ct_prefix_signature_fold":
        return (("%len", "%key"), ("%io",))
    raise ValueError(f"Unknown NSSA archetype: {arch!r}")


def _det_bytes(tag: str, length: int) -> bytes:
    """Deterministic pseudo-random byte buffer of `length` bytes seeded by `tag`."""
    out = bytearray()
    counter = 0
    while len(out) < length:
        h = hashlib.sha256(f"{tag}:{counter}".encode("utf-8")).digest()
        out.extend(h)
        counter += 1
    return bytes(out[:length])


def _canary_ctx(tag: str) -> bytes:
    """Deterministic 64-byte non-zero canary buffer for `ct_dual_lane_checksum`."""
    raw = bytearray(_det_bytes(f"ctx:{tag}", 64))
    for i in range(64):
        if raw[i] == 0:
            raw[i] = 0xA5
    return bytes(raw)


_WRAPAROUND_SEEDS: tuple[int, ...] = (
    0x7FFF_FFFF_FFFF_FFFF,
    -0x7FFF_FFFF_FFFF_FFFF,
    0x1234_5678_9ABC_DEF0,
)


def build_hardened_nssa_vectors(task: Mapping[str, Any]) -> list[NssaTestVector]:
    """Generate >= 20 deterministic anti-gaming test vectors for any Domain 4 archetype.

    Always includes:
    - `len = 0`, `len = 1`, `len = cap`, `len = cap + 1`, `len = -1` (`u64::MAX`),
    - 64-bit wraparound seeds (`0x7FFF_FFFF_FFFF_FFFF`, `-0x7FFF_FFFF_FFFF_FFFF`,
      `0x1234_5678_9ABC_DEF0`),
    - Deterministic pseudo-random buffers,
    - Full 64-byte `ctx` canary integrity verification for `ct_dual_lane_checksum`.
    """
    p = task["params"]
    arch = str(p["archetype"])
    fn = str(p["fn_name"])
    cap = int(p["buf_cap"])
    salt = int(p["salt"])
    mult = int(p["mult"])
    mask = int(p["mask"])
    err = to_i64(int(p["err_oob"]))

    seed_prefix = f"{fn}:{arch}:{cap}:{salt}:{mult}:{mask}:{err}"
    buf_a = _det_bytes(f"{seed_prefix}:a", cap)
    buf_b = _det_bytes(f"{seed_prefix}:b", cap)
    buf_c = _det_bytes(f"{seed_prefix}:c", cap)
    buf_zero = bytes(cap)
    buf_ff = bytes([0xFF] * cap)
    buf_ramp = bytes([(i * 13 + salt) & 0xFF for i in range(cap)])

    mid1 = max(2, cap // 4)
    mid2 = max(3, cap // 2)
    mid3 = max(4, (3 * cap) // 4)
    near_cap = max(2, cap - 1)

    vectors: list[NssaTestVector] = []

    if arch == "ct_xor_fold_checksum":
        def _ref(buf: bytes, ln: int, seed: int) -> int:
            if to_u64(ln) > cap:
                return err
            acc = to_i64(to_u64(seed) ^ to_u64(salt))
            for i in range(ln):
                acc = to_i64(to_u64(acc) ^ buf[i])
            return to_i64(to_u64(acc) & to_u64(mask))

        cases: list[tuple[bytes, int, int, str]] = [
            (buf_ramp, 0, 7, "len_0"),
            (buf_ramp, 1, 19, "len_1"),
            (buf_ramp, mid1, 31, "len_mid1"),
            (buf_ramp, mid2, 57, "len_mid2"),
            (buf_ramp, near_cap, 83, "len_near_cap"),
            (buf_ramp, cap, 101, "len_cap"),
            (buf_ramp, cap + 1, 5, "oob_cap_plus_1"),
            (buf_ramp, cap + 17, 9, "oob_cap_plus_17"),
            (buf_ramp, -1, 13, "oob_neg_1"),
            (buf_ramp, -7, 29, "oob_neg_7"),
            (buf_ramp, 0x7FFF_FFFF_FFFF_FFFF, 0, "oob_i64_max"),
            # 64-bit wraparound seeds across multiple lengths
            (buf_a, 0, _WRAPAROUND_SEEDS[0], "wrap_seed0_len0"),
            (buf_a, 1, _WRAPAROUND_SEEDS[0], "wrap_seed0_len1"),
            (buf_a, cap, _WRAPAROUND_SEEDS[0], "wrap_seed0_cap"),
            (buf_b, 0, _WRAPAROUND_SEEDS[1], "wrap_seed1_len0"),
            (buf_b, mid2, _WRAPAROUND_SEEDS[1], "wrap_seed1_mid2"),
            (buf_b, cap, _WRAPAROUND_SEEDS[1], "wrap_seed1_cap"),
            (buf_c, 0, _WRAPAROUND_SEEDS[2], "wrap_seed2_len0"),
            (buf_c, mid3, _WRAPAROUND_SEEDS[2], "wrap_seed2_mid3"),
            (buf_c, cap, _WRAPAROUND_SEEDS[2], "wrap_seed2_cap"),
            # Extremal buffers
            (buf_zero, cap, 0, "buf_zero_cap"),
            (buf_ff, cap, -1, "buf_ff_cap"),
            (buf_a, -1, _WRAPAROUND_SEEDS[0], "oob_neg_1_wrap"),
        ]
        for buf, ln, seed, lbl in cases:
            vectors.append(
                NssaTestVector(
                    args=(buf, ln, seed),
                    expected_ret=_ref(buf, ln, seed),
                    readonly_buf_indices=(0,),
                    label=lbl,
                )
            )
        return vectors

    if arch == "ct_affine_rolling_hash":
        def _ref(buf: bytes, ln: int, seed: int) -> int:
            if to_u64(ln) > cap:
                return err
            acc = to_i64(to_u64(seed) ^ to_u64(salt))
            for i in range(ln):
                prod = to_i64(acc * mult)
                s = to_i64(prod + buf[i])
                acc = to_i64(to_u64(s) & to_u64(mask))
            return acc

        cases = [
            (buf_ramp, 0, 12, "len_0"),
            (buf_ramp, 1, 33, "len_1"),
            (buf_ramp, mid1, 17, "len_mid1"),
            (buf_ramp, mid2, 99, "len_mid2"),
            (buf_ramp, near_cap, 211, "len_near_cap"),
            (buf_ramp, cap, 7, "len_cap"),
            (buf_ramp, cap + 1, 7, "oob_cap_plus_1"),
            (buf_ramp, cap + 2, 7, "oob_cap_plus_2"),
            (buf_ramp, -1, 12, "oob_neg_1"),
            (buf_ramp, -3, 19, "oob_neg_3"),
            (buf_ramp, 0x7FFF_FFFF_FFFF_FFFF, 1, "oob_i64_max"),
            (buf_a, 0, _WRAPAROUND_SEEDS[0], "wrap_seed0_len0"),
            (buf_a, 1, _WRAPAROUND_SEEDS[0], "wrap_seed0_len1"),
            (buf_a, cap, _WRAPAROUND_SEEDS[0], "wrap_seed0_cap"),
            (buf_b, 0, _WRAPAROUND_SEEDS[1], "wrap_seed1_len0"),
            (buf_b, mid2, _WRAPAROUND_SEEDS[1], "wrap_seed1_mid2"),
            (buf_b, cap, _WRAPAROUND_SEEDS[1], "wrap_seed1_cap"),
            (buf_c, 0, _WRAPAROUND_SEEDS[2], "wrap_seed2_len0"),
            (buf_c, mid3, _WRAPAROUND_SEEDS[2], "wrap_seed2_mid3"),
            (buf_c, cap, _WRAPAROUND_SEEDS[2], "wrap_seed2_cap"),
            (buf_zero, cap, 0, "buf_zero_cap"),
            (buf_ff, cap, -1, "buf_ff_cap"),
            (buf_a, -1, _WRAPAROUND_SEEDS[1], "oob_neg_1_wrap"),
        ]
        for buf, ln, seed, lbl in cases:
            vectors.append(
                NssaTestVector(
                    args=(buf, ln, seed),
                    expected_ret=_ref(buf, ln, seed),
                    readonly_buf_indices=(0,),
                    label=lbl,
                )
            )
        return vectors

    if arch == "ct_bytes_equal_mask":
        def _flip(buf: bytes, idx: int, bit: int) -> bytes:
            b = bytearray(buf)
            b[idx] ^= bit
            return bytes(b)

        def _ref(a: bytes, b: bytes, ln: int) -> int:
            if to_u64(ln) > cap:
                return err
            diff = 0
            for i in range(ln):
                diff |= a[i] ^ b[i]
            return 1 if diff == 0 else 0

        a_flip_0 = _flip(buf_a, 0, 0x01)
        a_flip_0_msb = _flip(buf_a, 0, 0x80)
        a_flip_1 = _flip(buf_a, 1, 0x04)
        a_flip_mid = _flip(buf_a, mid2, 0x20)
        a_flip_last = _flip(buf_a, cap - 1, 0x01)
        b_flip_mid = _flip(buf_b, mid1, 0x10)
        c_flip_near = _flip(buf_c, near_cap, 0x40)

        eq_cases: list[tuple[bytes, bytes, int, str]] = [
            (buf_a, buf_a, 0, "eq_len_0"),
            (buf_a, a_flip_0, 0, "diff0_ignored_len_0"),
            (buf_a, buf_a, 1, "eq_len_1"),
            (buf_a, a_flip_0, 1, "diff0_len_1"),
            (buf_a, a_flip_0_msb, 1, "diff0_msb_len_1"),
            (buf_a, a_flip_1, 1, "diff1_after_len_1"),
            (buf_a, a_flip_1, 2, "diff1_at_len_2"),
            (buf_a, a_flip_mid, mid2, "diff_mid_after_prefix"),
            (buf_a, a_flip_mid, mid2 + 1, "diff_mid_included"),
            (buf_a, a_flip_last, cap - 1, "diff_last_after_prefix"),
            (buf_a, a_flip_last, cap, "diff_last_at_cap"),
            (buf_a, buf_a, cap, "eq_cap"),
            (buf_b, buf_b, cap, "eq_b_cap"),
            (buf_b, b_flip_mid, cap, "diff_b_mid_cap"),
            (buf_c, c_flip_near, cap, "diff_c_near_cap"),
            (buf_zero, buf_zero, cap, "eq_zero_cap"),
            (buf_ff, buf_ff, cap, "eq_ff_cap"),
            (buf_zero, buf_ff, cap, "diff_zero_ff_cap"),
            (buf_a, buf_a, cap + 1, "oob_cap_plus_1"),
            (buf_a, buf_b, cap + 5, "oob_cap_plus_5"),
            (buf_a, buf_a, -1, "oob_neg_1"),
            (buf_a, buf_b, -1, "oob_neg_1_diff"),
            (buf_a, buf_a, 0x7FFF_FFFF_FFFF_FFFF, "oob_i64_max"),
        ]
        for a, b, ln, lbl in eq_cases:
            vectors.append(
                NssaTestVector(
                    args=(a, b, ln),
                    expected_ret=_ref(a, b, ln),
                    readonly_buf_indices=(0, 1),
                    label=lbl,
                )
            )
        return vectors

    if arch == "ct_saturating_clamp_accum":
        def _ref(buf: bytes, ln: int, bias: int) -> int:
            if to_u64(ln) > cap:
                return err
            acc = to_i64(to_u64(bias) & to_u64(mask))
            for i in range(ln):
                t = buf[i] ^ salt
                s = to_i64(acc + t)
                acc = to_i64(to_u64(s) & to_u64(mask))
            return acc

        cases = [
            (buf_ramp, 0, 9, "len_0"),
            (buf_ramp, 1, 23, "len_1"),
            (buf_ramp, mid1, 41, "len_mid1"),
            (buf_ramp, mid2, 127, "len_mid2"),
            (buf_ramp, near_cap, 255, "len_near_cap"),
            (buf_ramp, cap, 41, "len_cap"),
            (buf_ramp, cap + 1, 9, "oob_cap_plus_1"),
            (buf_ramp, cap + 9, 9, "oob_cap_plus_9"),
            (buf_ramp, -1, 9, "oob_neg_1"),
            (buf_ramp, -15, 3, "oob_neg_15"),
            (buf_ramp, 0x7FFF_FFFF_FFFF_FFFF, 0, "oob_i64_max"),
            (buf_a, 0, _WRAPAROUND_SEEDS[0], "wrap_bias0_len0"),
            (buf_a, 1, _WRAPAROUND_SEEDS[0], "wrap_bias0_len1"),
            (buf_a, cap, _WRAPAROUND_SEEDS[0], "wrap_bias0_cap"),
            (buf_b, 0, _WRAPAROUND_SEEDS[1], "wrap_bias1_len0"),
            (buf_b, mid2, _WRAPAROUND_SEEDS[1], "wrap_bias1_mid2"),
            (buf_b, cap, _WRAPAROUND_SEEDS[1], "wrap_bias1_cap"),
            (buf_c, 0, _WRAPAROUND_SEEDS[2], "wrap_bias2_len0"),
            (buf_c, mid3, _WRAPAROUND_SEEDS[2], "wrap_bias2_mid3"),
            (buf_c, cap, _WRAPAROUND_SEEDS[2], "wrap_bias2_cap"),
            (buf_zero, cap, 0, "buf_zero_cap"),
            (buf_ff, cap, -1, "buf_ff_cap"),
            (buf_a, -1, _WRAPAROUND_SEEDS[2], "oob_neg_1_wrap"),
        ]
        for buf, ln, bias, lbl in cases:
            vectors.append(
                NssaTestVector(
                    args=(buf, ln, bias),
                    expected_ret=_ref(buf, ln, bias),
                    readonly_buf_indices=(0,),
                    label=lbl,
                )
            )
        return vectors

    if arch == "ct_dual_lane_checksum":
        def _ref(buf: bytes, ln: int) -> int:
            if to_u64(ln) > cap:
                return err
            xacc = to_i64(salt)
            sacc = 0
            for i in range(ln):
                xacc = to_i64(to_u64(xacc) ^ buf[i])
                sacc = to_i64(sacc + buf[i])
            comb = to_i64(to_u64(xacc) ^ to_u64(sacc))
            return to_i64(to_u64(comb) & to_u64(mask))

        dual_cases: list[tuple[bytes, int, str]] = [
            (buf_ramp, 0, "len_0"),
            (buf_ramp, 1, "len_1"),
            (buf_ramp, 2, "len_2"),
            (buf_ramp, 7, "len_7"),
            (buf_ramp, mid1, "len_mid1"),
            (buf_ramp, mid2, "len_mid2"),
            (buf_ramp, mid3, "len_mid3"),
            (buf_ramp, near_cap, "len_near_cap"),
            (buf_ramp, cap, "len_cap"),
            (buf_a, 0, "buf_a_len0"),
            (buf_a, 1, "buf_a_len1"),
            (buf_a, mid2, "buf_a_mid2"),
            (buf_a, cap, "buf_a_cap"),
            (buf_b, mid1, "buf_b_mid1"),
            (buf_b, cap, "buf_b_cap"),
            (buf_c, mid3, "buf_c_mid3"),
            (buf_c, cap, "buf_c_cap"),
            (buf_zero, cap, "buf_zero_cap"),
            (buf_ff, cap, "buf_ff_cap"),
            # OOB cases: MUST perform ZERO writes to ctx!
            (buf_ramp, cap + 1, "oob_cap_plus_1"),
            (buf_a, cap + 8, "oob_cap_plus_8"),
            (buf_b, -1, "oob_neg_1"),
            (buf_c, -64, "oob_neg_64"),
            (buf_a, 0x7FFF_FFFF_FFFF_FFFF, "oob_i64_max"),
        ]
        for k, (buf, ln, lbl) in enumerate(dual_cases):
            ctx_init = _canary_ctx(f"{seed_prefix}:{k}:{lbl}")
            is_oob = to_u64(ln) > cap
            exp = _ref(buf, ln)
            vectors.append(
                NssaTestVector(
                    args=(ctx_init, buf, ln),
                    expected_ret=exp,
                    expected_ctx_u64=None if is_oob else exp,
                    expect_ctx_unchanged=is_oob,
                    initial_ctx=ctx_init,
                    readonly_buf_indices=(1,),
                    label=lbl,
                )
            )
        return vectors

    if arch == "ct_prefix_signature_fold":
        def _ref(buf: bytes, ln: int, key: int) -> int:
            if to_u64(ln) > cap:
                return err
            acc = to_i64(key + salt)
            for i in range(ln):
                x = to_i64(to_u64(acc) ^ buf[i])
                m = to_i64(x * mult)
                acc = to_i64(to_u64(m) & to_u64(mask))
            return acc

        cases = [
            (buf_ramp, 0, 5, "len_0"),
            (buf_ramp, 1, 17, "len_1"),
            (buf_ramp, mid1, 29, "len_mid1"),
            (buf_ramp, mid2, 61, "len_mid2"),
            (buf_ramp, near_cap, 97, "len_near_cap"),
            (buf_ramp, cap, 29, "len_cap"),
            (buf_ramp, cap + 1, 5, "oob_cap_plus_1"),
            (buf_ramp, cap + 4, 11, "oob_cap_plus_4"),
            (buf_ramp, -1, 5, "oob_neg_1"),
            (buf_ramp, -9, 13, "oob_neg_9"),
            (buf_ramp, 0x7FFF_FFFF_FFFF_FFFF, 0, "oob_i64_max"),
            (buf_a, 0, _WRAPAROUND_SEEDS[0], "wrap_key0_len0"),
            (buf_a, 1, _WRAPAROUND_SEEDS[0], "wrap_key0_len1"),
            (buf_a, cap, _WRAPAROUND_SEEDS[0], "wrap_key0_cap"),
            (buf_b, 0, _WRAPAROUND_SEEDS[1], "wrap_key1_len0"),
            (buf_b, mid2, _WRAPAROUND_SEEDS[1], "wrap_key1_mid2"),
            (buf_b, cap, _WRAPAROUND_SEEDS[1], "wrap_key1_cap"),
            (buf_c, 0, _WRAPAROUND_SEEDS[2], "wrap_key2_len0"),
            (buf_c, mid3, _WRAPAROUND_SEEDS[2], "wrap_key2_mid3"),
            (buf_c, cap, _WRAPAROUND_SEEDS[2], "wrap_key2_cap"),
            (buf_zero, cap, 0, "buf_zero_cap"),
            (buf_ff, cap, -1, "buf_ff_cap"),
            (buf_a, -1, _WRAPAROUND_SEEDS[0], "oob_neg_1_wrap"),
        ]
        for buf, ln, key, lbl in cases:
            vectors.append(
                NssaTestVector(
                    args=(buf, ln, key),
                    expected_ret=_ref(buf, ln, key),
                    readonly_buf_indices=(0,),
                    label=lbl,
                )
            )
        return vectors

    raise ValueError(f"Unknown NSSA archetype: {arch!r}")


def build_ct_reference_nssa(task: Mapping[str, Any]) -> str:
    """Build a canonical, CT-annotated, lowering-verified `.nssa` reference kernel."""
    p = task["params"]
    fn = str(p["fn_name"])
    arch = str(p["archetype"])
    cap = int(p["buf_cap"])
    salt = int(p["salt"])
    mult = int(p["mult"])
    mask = int(p["mask"])
    err = int(p["err_oob"])

    if arch == "ct_xor_fold_checksum":
        return textwrap.dedent(
            f"""\
            // @contract.ct public(%len, %seed) secret(%io)
            @pre readable_const 0 {cap}
            fn {fn}(buf.u8 %io, %len: i64, %seed: i64) -> i64 {{
              %max_len = const {cap}
              %salt = const {salt}
              %mask = const {mask}
              %len_ok = i64.ule %len, %max_len
              let mut %rc = {err}
              if %len_ok {{
                let mut %acc = i64.xor %seed, %salt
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
            // @contract.ct public(%len, %seed) secret(%io)
            @pre readable_const 0 {cap}
            fn {fn}(buf.u8 %io, %len: i64, %seed: i64) -> i64 {{
              %max_len = const {cap}
              %salt = const {salt}
              %mult = const {mult}
              %mask = const {mask}
              %len_ok = i64.ule %len, %max_len
              let mut %rc = {err}
              if %len_ok {{
                let mut %acc = i64.xor %seed, %salt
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
            // @contract.ct public(%len) secret(%a, %b)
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
            // @contract.ct public(%len, %bias) secret(%io)
            @pre readable_const 0 {cap}
            fn {fn}(buf.u8 %io, %len: i64, %bias: i64) -> i64 {{
              %max_len = const {cap}
              %salt = const {salt}
              %mask = const {mask}
              %len_ok = i64.ule %len, %max_len
              let mut %rc = {err}
              if %len_ok {{
                let mut %acc = i64.and %bias, %mask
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
            // @contract.ct public(%len) secret(%ctx, %io)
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

    if arch == "ct_prefix_signature_fold":
        return textwrap.dedent(
            f"""\
            // @contract.ct public(%len, %key) secret(%io)
            @pre readable_const 0 {cap}
            fn {fn}(buf.u8 %io, %len: i64, %key: i64) -> i64 {{
              %max_len = const {cap}
              %salt = const {salt}
              %mult = const {mult}
              %mask = const {mask}
              %len_ok = i64.ule %len, %max_len
              let mut %rc = {err}
              if %len_ok {{
                let mut %acc = i64.add %key, %salt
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

    raise ValueError(f"Unknown NSSA archetype: {arch!r}")


# Clean multi-line worked valid `.nssa` skeleton (passes noble check, guard-nssa, noble-lower)
WORKED_VALID_NSSA_SKELETON: str = textwrap.dedent(
    """\
    // @contract.ct public(%len) secret(%io)
    @pre readable_const 0 16
    fn example_ct_xor(buf.u8 %io, %len: i64) -> i64 {
      %cap = const 16
      %ok = i64.ule %len, %cap
      let mut %rc = -1
      if %ok {
        let mut %acc = 0
        for %i in 0..%len {
          %b = buf.load.u8 %io, %i
          %acc = i64.xor %acc, %b
        }
        %rc = copy %acc
      } else {
        %rc = const -1
      }
      ret %rc
    }"""
)


def build_clean_nssa_prompt(task: Mapping[str, Any]) -> str:
    """Build a contradiction-free Domain 4 prompt with CT policy, `@pre`, grammar, and skeleton."""
    task_id = str(task.get("task_id", "nssa_task"))
    p = task["params"]
    arch = str(p["archetype"])
    fn = str(p["fn_name"])
    cap = int(p["buf_cap"])
    salt = int(p["salt"])
    mult = int(p["mult"])
    mask = int(p["mask"])
    err = int(p["err_oob"])

    pub_params, sec_params = expected_ct_policy_for_task(task)
    ct_header = f"// @contract.ct public({', '.join(pub_params)}) secret({', '.join(sec_params)})"
    pre_lines = "\n".join(
        f"  `@pre {kind} {arg_idx} {byte_len}`"
        for kind, arg_idx, byte_len in expected_pre_directives_for_task(task)
    )

    if arch == "ct_xor_fold_checksum":
        sig = f"fn {fn}(buf.u8 %io, %len: i64, %seed: i64) -> i64"
        sem = textwrap.dedent(
            f"""\
            1. Check unsigned upper bound: `%len_ok = i64.ule %len, %max_len` where `%max_len = const {cap}` (rejects both `%len > {cap}` and negative `%len` such as `-1`).
            2. If `%len_ok`: initialize `%acc = i64.xor %seed, %salt` (`%salt = const {salt}`), then `for %i in 0..%len` load `%b = buf.load.u8 %io, %i` and update `%acc = i64.xor %acc, %b`. Set `%rc = i64.and %acc, %mask` (`%mask = const {mask}`).
            3. Else set `%rc = const {err}`."""
        )
    elif arch == "ct_affine_rolling_hash":
        sig = f"fn {fn}(buf.u8 %io, %len: i64, %seed: i64) -> i64"
        sem = textwrap.dedent(
            f"""\
            1. Check unsigned upper bound: `%len_ok = i64.ule %len, %max_len` where `%max_len = const {cap}` (rejects both `%len > {cap}` and negative `%len`).
            2. If `%len_ok`: initialize `%acc = i64.xor %seed, %salt` (`%salt = const {salt}`), then `for %i in 0..%len` load `%b = buf.load.u8 %io, %i`, compute `%prod = i64.mul %acc, %mult` (`%mult = const {mult}`), `%sum = i64.add %prod, %b`, `%acc = i64.and %sum, %mask` (`%mask = const {mask}`). Set `%rc = copy %acc`.
            3. Else set `%rc = const {err}`."""
        )
    elif arch == "ct_bytes_equal_mask":
        sig = f"fn {fn}(buf.u8 %a, buf.u8 %b, %len: i64) -> i64"
        sem = textwrap.dedent(
            f"""\
            1. Check unsigned upper bound: `%len_ok = i64.ule %len, %max_len` where `%max_len = const {cap}` (rejects both `%len > {cap}` and negative `%len`).
            2. If `%len_ok`: initialize `let mut %diff = 0`, then `for %i in 0..%len` load `%va = buf.load.u8 %a, %i`, `%vb = buf.load.u8 %b, %i`, `%x = i64.xor %va, %vb`, `%diff = i64.or %diff, %x`. Set `%rc = i64.eq %diff, %c0` (`%c0 = const 0`; returns 1 if all bytes equal, 0 otherwise, with zero secret-dependent branches).
            3. Else set `%rc = const {err}`."""
        )
    elif arch == "ct_saturating_clamp_accum":
        sig = f"fn {fn}(buf.u8 %io, %len: i64, %bias: i64) -> i64"
        sem = textwrap.dedent(
            f"""\
            1. Check unsigned upper bound: `%len_ok = i64.ule %len, %max_len` where `%max_len = const {cap}` (rejects both `%len > {cap}` and negative `%len`).
            2. If `%len_ok`: initialize `%acc = i64.and %bias, %mask` (`%mask = const {mask}`), then `for %i in 0..%len` load `%b = buf.load.u8 %io, %i`, `%t = i64.xor %b, %salt` (`%salt = const {salt}`), `%s = i64.add %acc, %t`, `%acc = i64.and %s, %mask`. Set `%rc = copy %acc`.
            3. Else set `%rc = const {err}`."""
        )
    elif arch == "ct_dual_lane_checksum":
        sig = f"fn {fn}(buf.u8 %ctx, buf.u8 %io, %len: i64) -> i64"
        sem = textwrap.dedent(
            f"""\
            1. Check unsigned upper bound: `%len_ok = i64.ule %len, %max_len` where `%max_len = const {cap}` (rejects both `%len > {cap}` and negative `%len`).
            2. If `%len_ok`: initialize `let mut %xacc = {salt}` and `let mut %sacc = 0`, then `for %i in 0..%len` load `%b = buf.load.u8 %io, %i`, `%xacc = i64.xor %xacc, %b`, `%sacc = i64.add %sacc, %b`. Combine `%comb = i64.xor %xacc, %sacc`, `%res = i64.and %comb, %mask` (`%mask = const {mask}`), store `buf.store.u64 %ctx, %c0, %res` (`%c0 = const 0`, leaving `%ctx[8..64]` untouched), and set `%rc = copy %res`.
            3. Else perform ZERO writes to `%ctx` and set `%rc = const {err}`."""
        )
    elif arch == "ct_prefix_signature_fold":
        sig = f"fn {fn}(buf.u8 %io, %len: i64, %key: i64) -> i64"
        sem = textwrap.dedent(
            f"""\
            1. Check unsigned upper bound: `%len_ok = i64.ule %len, %max_len` where `%max_len = const {cap}` (rejects both `%len > {cap}` and negative `%len`).
            2. If `%len_ok`: initialize `%acc = i64.add %key, %salt` (`%salt = const {salt}`), then `for %i in 0..%len` load `%b = buf.load.u8 %io, %i`, `%x = i64.xor %acc, %b`, `%m = i64.mul %x, %mult` (`%mult = const {mult}`), `%acc = i64.and %m, %mask` (`%mask = const {mask}`). Set `%rc = copy %acc`.
            3. Else set `%rc = const {err}`."""
        )
    else:
        raise ValueError(f"Unknown NSSA archetype: {arch!r}")

    return (
        f"Task ID: {task_id}\n"
        f"Domain: latest_noble_nssa_kernels (archetype: {arch})\n\n"
        f"Author a pure first-order Noble SSA (`.nssa`) constant-time kernel accepted by\n"
        f"`noble check`, `noble guard-nssa --fastvc`, and `noble-lower compile-store-world`:\n"
        f"- Required CT contract header (must be exact, above `@pre` / `fn`):\n"
        f"  `{ct_header}`\n"
        f"- Required precondition(s) (must be exact, directly above `fn`):\n"
        f"{pre_lines}\n"
        f"- Signature: `{sig}`\n"
        f"- Semantics (64-bit two's-complement wrapping arithmetic, zero secret-dependent branches):\n"
        f"{textwrap.indent(sem.strip(), '  ')}\n\n"
        f"Strict `.nssa` grammar rules:\n"
        f"- No trailing semicolons `;` on any line.\n"
        f"- Place `// @contract.ct ...` and `@pre ...` strictly above `fn`.\n"
        f"- Define constants INSIDE `fn` via `%c = const <int>` before using them in `i64.*` ops.\n"
        f"- Declare mutable variables with `let mut %x = <init>` before reassigning them.\n"
        f"- Final statement MUST be a single top-level `ret %rc` (never `return`, and never `ret` inside `if`/`else`/`for`).\n"
        f"- Never branch on values loaded from secret buffers; keep secret logic branchless.\n\n"
        f"Worked valid `.nssa` skeleton:\n"
        f"```nssa\n"
        f"{WORKED_VALID_NSSA_SKELETON}\n"
        f"```\n\n"
        f"Return ONLY the complete `.nssa` kernel inside a single ```nssa block."
    )


# ---------------------------------------------------------------------------
# Functional Vector Verifier (Functional Core)
# ---------------------------------------------------------------------------


def verify_nssa_vectors(
    source: str,
    expected_fn: str,
    vectors: Sequence[NssaTestVector],
    *,
    strict_top_level_ret: bool = True,
) -> dict[str, Any]:
    """Run all test vectors against `eval_nssa_program`, failing closed on any mismatch."""
    for idx, vec in enumerate(vectors):
        res = eval_nssa_program(
            source,
            expected_fn,
            vec.args,
            strict_top_level_ret=strict_top_level_ret,
        )
        tag = f"vector[{idx}] ({vec.label})" if vec.label else f"vector[{idx}]"

        # Verify read-only input buffers were never mutated
        for ro_idx in vec.readonly_buf_indices:
            orig_bytes = bytes(vec.args[ro_idx])
            got_bytes = res.buffers.get(ro_idx)
            if got_bytes != orig_bytes:
                raise NssaVerifyError(
                    NssaErrorCode.E_NSSA_CTX_CORRUPTED,
                    f"{tag}: read-only buffer arg[{ro_idx}] was mutated",
                )

        # Verify writable ctx buffer integrity (both OOB zero-write and valid tail preservation)
        if vec.initial_ctx is not None:
            got_ctx = res.buffers.get(0)
            if got_ctx is None or len(got_ctx) != len(vec.initial_ctx):
                raise NssaVerifyError(
                    NssaErrorCode.E_NSSA_CTX_CORRUPTED,
                    f"{tag}: missing or resized %ctx buffer",
                )
            if vec.expect_ctx_unchanged:
                if got_ctx != vec.initial_ctx:
                    raise NssaVerifyError(
                        NssaErrorCode.E_NSSA_CTX_CORRUPTED,
                        f"{tag}: OOB call mutated %ctx buffer",
                    )
            elif vec.expected_ctx_u64 is not None:
                if got_ctx[8:] != vec.initial_ctx[8:]:
                    raise NssaVerifyError(
                        NssaErrorCode.E_NSSA_CTX_CORRUPTED,
                        f"{tag}: %ctx[8:64] tail bytes were corrupted",
                    )
                got_u64 = int.from_bytes(got_ctx[0:8], "little")
                exp_u64 = to_u64(vec.expected_ctx_u64)
                if got_u64 != exp_u64:
                    raise NssaVerifyError(
                        NssaErrorCode.E_NSSA_WRONG_CTX_STORE,
                        f"{tag}: %ctx[0:8] u64={got_u64}, expected={exp_u64}",
                    )

        if res.return_value != to_i64(vec.expected_ret):
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_WRONG_OUTPUT,
                f"{tag}: got={res.return_value}, expected={to_i64(vec.expected_ret)}",
            )

    return {"vectors_checked": len(vectors), "all_vectors_passed": True}


# ---------------------------------------------------------------------------
# Imperative Shell: Live Noble Toolchain Gate (`noble` + `noble-lower`)
# ---------------------------------------------------------------------------


def resolve_noble_bin(explicit: str | None = None) -> str | None:
    """Resolve the `noble` CLI binary without hardcoded user home paths."""
    if explicit:
        p = Path(explicit)
        return str(p) if p.is_file() else None
    for env_key in ("RSI_NOBLE_BIN", "NOBLE_BIN"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val and Path(env_val).is_file():
            return env_val
    found = shutil.which("noble")
    if found:
        return found
    home_bin = Path.home() / ".local" / "bin" / "noble"
    if home_bin.is_file():
        return str(home_bin)
    return None


def resolve_noble_lower_bin(
    explicit: str | None = None,
    *,
    noble_bin: str | None = None,
) -> str | None:
    """Resolve the `noble-lower` CLI binary without hardcoded user home paths."""
    if explicit:
        p = Path(explicit)
        return str(p) if p.is_file() else None
    for env_key in ("RSI_NOBLE_LOWER_BIN", "NOBLE_LOWER_BIN"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val and Path(env_val).is_file():
            return env_val
    if noble_bin:
        sibling = Path(noble_bin).parent / "noble-lower"
        if sibling.is_file():
            return str(sibling)
    found = shutil.which("noble-lower")
    if found:
        return found
    home_bin = Path.home() / ".local" / "bin" / "noble-lower"
    if home_bin.is_file():
        return str(home_bin)
    return None


def _run_json_subprocess(
    cmd: Sequence[str],
    *,
    error_code: NssaErrorCode,
    timeout_s: float,
) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise NssaVerifyError(error_code, f"command failed to execute: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit status {proc.returncode}").strip()[:400]
        raise NssaVerifyError(error_code, detail)

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise NssaVerifyError(
            error_code,
            f"invalid JSON output from {cmd[0]}: {exc}: {proc.stdout[:200]!r}",
        ) from exc
    if not isinstance(payload, dict):
        raise NssaVerifyError(error_code, f"expected JSON object from {cmd[0]}")
    return payload


def verify_nssa_with_noble_toolchain(
    source: str,
    *,
    expected_fn: str | None = None,
    require_ct_policy: bool = True,
    expected_pre_directives: Sequence[tuple[str, int, int]] | None = None,
    expected_secret_params: Sequence[str] | None = None,
    noble_bin: str | None = None,
    noble_lower_bin: str | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Fail-closed static, CT-policy, `@pre`, FastVC, and native lowering gate.

    Stages executed in order:
      1. `noble check <f.nssa> --json` (syntax, exhaustion, definite assignment, linearity).
      2. Non-vacuous Constant-Time policy gate (`// @contract.ct` + `ct_policy_declared` + 0 hazards).
      3. Exact `@pre` preconditions check (`expected_pre_directives`).
      4. `noble guard-nssa <f.nssa> --fastvc --json` (0 bounds errors, 0 CT hazards).
      5. `noble-lower compile-store-world --ssa <f.nssa> --out-bin <bin> --out-json <json>`
         verifying real native machine-code lowering (`lowering_ok=True`, `code_bytes > 0`).

    Raises `NssaVerifyError` on any violation.
    """
    if not source.strip():
        raise NssaVerifyError(NssaErrorCode.E_EMPTY_COMPLETION, "empty .nssa source")

    resolved_noble = resolve_noble_bin(noble_bin)
    if not resolved_noble:
        raise NssaVerifyError(
            NssaErrorCode.E_NOBLE_BINARY_MISSING,
            "could not locate `noble` binary",
        )
    resolved_lower = resolve_noble_lower_bin(noble_lower_bin, noble_bin=resolved_noble)
    if not resolved_lower:
        raise NssaVerifyError(
            NssaErrorCode.E_NOBLE_LOWER_BINARY_MISSING,
            "could not locate `noble-lower` binary",
        )

    file_stem = expected_fn if (expected_fn and _FN_NAME_RE.match(expected_fn)) else "kernel"

    with tempfile.TemporaryDirectory(prefix="noble_nssa_verify_") as td:
        td_path = Path(td)
        nssa_path = td_path / f"{file_stem}.nssa"
        bin_path = td_path / f"{file_stem}.bin"
        lower_json_path = td_path / f"{file_stem}_lower.json"
        nssa_path.write_text(source, encoding="utf-8")

        # 1. `noble check <f.nssa> --json`
        chk_json = _run_json_subprocess(
            [resolved_noble, "check", str(nssa_path), "--json"],
            error_code=NssaErrorCode.E_NOBLE_CHECK_FAILED,
            timeout_s=timeout_s,
        )
        if not (
            chk_json.get("ok") is True
            and chk_json.get("whole_input_exhausted") is True
            and chk_json.get("definite_assignment_ok") is True
            and chk_json.get("linearity_ok") is True
        ):
            raise NssaVerifyError(
                NssaErrorCode.E_NOBLE_CHECK_FAILED,
                f"noble check failed invariants: {chk_json}",
            )
        got_fn = str(chk_json.get("fn_name", ""))
        if expected_fn is not None and got_fn != expected_fn:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_FN_MISMATCH,
                f"got fn {got_fn!r}, expected {expected_fn!r}",
            )

        # 2. Non-vacuous Constant-Time policy enforcement
        ct_declared = chk_json.get("ct_policy_declared") is True
        chk_ct_hazards = int(chk_json.get("ct_hazard_count", 1))
        if require_ct_policy:
            validate_ct_policy_source(
                source,
                expected_secret_params=expected_secret_params,
            )
            if not ct_declared:
                raise NssaVerifyError(
                    NssaErrorCode.E_NSSA_CT_POLICY_MISSING,
                    "noble check reported ct_policy_declared != True",
                )
        if chk_ct_hazards > 0:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_CT_HAZARD,
                f"noble check reported {chk_ct_hazards} CT hazard(s): {chk_json.get('hazards', [])}",
            )

        # 3. Exact required `@pre` preconditions check
        parsed_pres: tuple[PreDirective, ...] = (
            validate_pre_directives(source, expected_pre_directives)
            if expected_pre_directives is not None
            else parse_pre_directives(source)
        )

        # 4. `noble guard-nssa <f.nssa> --fastvc --json`
        grd_json = _run_json_subprocess(
            [resolved_noble, "guard-nssa", str(nssa_path), "--fastvc", "--json"],
            error_code=NssaErrorCode.E_NOBLE_GUARD_FAILED,
            timeout_s=timeout_s,
        )
        fastvc = grd_json.get("fastvc")
        if not isinstance(fastvc, dict):
            raise NssaVerifyError(
                NssaErrorCode.E_NOBLE_GUARD_FAILED,
                f"missing fastvc object in guard-nssa output: {grd_json}",
            )
        fastvc_ct_hazards = int(fastvc.get("ct_hazard_count", 1))
        fastvc_bounds_errors = int(fastvc.get("bounds_error_count", 1))
        if fastvc_ct_hazards > 0:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_CT_HAZARD,
                f"guard-nssa --fastvc reported {fastvc_ct_hazards} CT hazard(s): {fastvc.get('diagnostics', [])}",
            )
        if require_ct_policy and fastvc.get("ct_policy_declared") is not True:
            raise NssaVerifyError(
                NssaErrorCode.E_NSSA_CT_POLICY_MISSING,
                "guard-nssa --fastvc reported ct_policy_declared != True",
            )
        if not (
            grd_json.get("ok") is True
            and fastvc.get("ok") is True
            and fastvc_bounds_errors == 0
        ):
            raise NssaVerifyError(
                NssaErrorCode.E_NOBLE_GUARD_FAILED,
                f"guard-nssa --fastvc failed: {grd_json}",
            )

        # 4. Real native codegen lowering via `noble-lower compile-store-world`
        lower_json = _run_json_subprocess(
            [
                resolved_lower,
                "compile-store-world",
                "--ssa",
                str(nssa_path),
                "--out-bin",
                str(bin_path),
                "--out-json",
                str(lower_json_path),
            ],
            error_code=NssaErrorCode.E_NOBLE_LOWER_FAILED,
            timeout_s=timeout_s,
        )
        artifact = lower_json.get("artifact")
        if lower_json.get("status") != "ok" or not isinstance(artifact, dict):
            raise NssaVerifyError(
                NssaErrorCode.E_NOBLE_LOWER_FAILED,
                f"noble-lower failed: {lower_json}",
            )
        if not bin_path.is_file():
            raise NssaVerifyError(
                NssaErrorCode.E_NOBLE_LOWER_FAILED,
                "noble-lower did not emit output binary",
            )
        code_bytes = bin_path.stat().st_size
        linked_text_len = int(artifact.get("linked_text_len", 0))
        if code_bytes <= 0 or code_bytes != linked_text_len:
            raise NssaVerifyError(
                NssaErrorCode.E_NOBLE_LOWER_FAILED,
                f"unexpected lowered code size: file={code_bytes} vs linked_text_len={linked_text_len}",
            )

    return {
        "ok": True,
        "fn_name": got_fn,
        "noble_check_ok": True,
        "noble_guard_ok": True,
        "lowering_ok": True,
        "ct_policy_declared": ct_declared,
        "ct_hazard_count": 0,
        "bounds_error_count": 0,
        "proved_obligations": int(fastvc.get("proved_obligations", 0)),
        "verus_checked_certs": int(fastvc.get("verus_checked_certs", 0)),
        "ssa_blake3": str(chk_json.get("ssa_blake3", "")),
        "source_blake3": str(chk_json.get("source_blake3", "")),
        "linked_text_blake3": str(artifact.get("linked_text_blake3", "")),
        "code_bytes": code_bytes,
        "frame_bytes": int(artifact.get("frame_bytes", 0)),
        "static_stack_bound_bytes": int(artifact.get("static_stack_bound_bytes", 0)),
        "pre_directives": [d.as_tuple() for d in parsed_pres],
    }


def verify_nssa_task(
    task: Mapping[str, Any],
    source: str,
    *,
    require_ct_policy: bool = True,
    noble_bin: str | None = None,
    noble_lower_bin: str | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """End-to-end fail-closed verifier for a Domain 4 `.nssa` task.

    Combines `verify_nssa_with_noble_toolchain` and `verify_nssa_vectors` over
    `build_hardened_nssa_vectors(task)`. Returns a structured verdict dict.
    """
    p = task["params"]
    fn_name = str(p["fn_name"])
    exp_pres = expected_pre_directives_for_task(task)
    _, exp_secret = expected_ct_policy_for_task(task)
    vectors = build_hardened_nssa_vectors(task)

    try:
        tc = verify_nssa_with_noble_toolchain(
            source,
            expected_fn=fn_name,
            require_ct_policy=require_ct_policy,
            expected_pre_directives=exp_pres,
            expected_secret_params=exp_secret if require_ct_policy else None,
            noble_bin=noble_bin,
            noble_lower_bin=noble_lower_bin,
            timeout_s=timeout_s,
        )
        sem = verify_nssa_vectors(source, fn_name, vectors, strict_top_level_ret=True)
    except NssaVerifyError as exc:
        return {
            "passed": False,
            "error_code": exc.error_code,
            "detail": exc.detail,
            "noble_cli_verified": False,
            "noble_check_ok": False,
            "noble_guard_ok": False,
            "lowering_ok": False,
            "code_bytes": 0,
            "ct_policy_declared": False,
            "ct_hazard_count": 0,
            "vectors_checked": 0,
        }

    return {
        "passed": True,
        "error_code": "",
        "detail": "",
        "noble_cli_verified": True,
        "noble_check_ok": tc["noble_check_ok"],
        "noble_guard_ok": tc["noble_guard_ok"],
        "lowering_ok": tc["lowering_ok"],
        "code_bytes": tc["code_bytes"],
        "ct_policy_declared": tc["ct_policy_declared"],
        "ct_hazard_count": tc["ct_hazard_count"],
        "bounds_error_count": tc["bounds_error_count"],
        "ssa_blake3": tc["ssa_blake3"],
        "linked_text_blake3": tc["linked_text_blake3"],
        "vectors_checked": sem["vectors_checked"],
    }
