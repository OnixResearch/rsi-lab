#!/usr/bin/env python3
"""Lattice `.ncl` Shell/SSH Linter & Corpus Row-Content Invariant Auditor.

Clean-room MIT OR Apache-2.0 Shift-Left static verifier organized as Functional Core /
Imperative Shell:
  - Functional Core:
      * Typed error-code enums (`LintErrorCode`, `CorpusErrorCode`) and frozen result dataclasses.
      * Pure static analyzers on extracted shell node commands & env bindings:
          1. `E_SHELL_SYNTAX`                 — `bash -n` syntax verification (with safe Lattice
                                                `{{node.output}}` / `{{ node:0:port:1|trim }}`
                                                token substitution + bash/sh heredoc verification).
          2. `E_SSH_UNGUARDED_EMPTY_ARG`      — Detects `ssh ... bash -s -- ... "$VAR"` positional
                                                args where an optional/unsettable var is passed
                                                without a non-empty `${VAR:-_}` default guard.
          3. `E_EXIT_CODE_MASKED_TAIL`        — Detects unsafe `; printf` / `; echo` immediately
                                                after a fallible `ssh`/`scp`/`docker`/`python`
                                                command without `&&` when not protected by `set -e`
                                                (including remote `ssh '...'` shells and POSIX
                                                `||`-guarded subshells where `set -e` is disabled).
          4. `E_HARDCODED_HOST_HOME`          — Detects literal `/home/<username>` paths in `.ncl`
                                                workflows (`CB9`).
          5. `E_LATTICE_GO_TEMPLATE_COLLISION`— Detects unescaped Go-template `{{...}}` strings
                                                (e.g. `{{json .Args}}`, `{{.Names}}`) colliding
                                                with Lattice template syntax.
      * Pure row-content invariant auditor (`audit_corpus_rows`) checking non-empty `prompt`,
        non-empty `completion`, valid `system_prompt` type, zero `VAL_`/`LOCKBOX_` pool leakage,
        and `teacher_calls == 0` when `require_zero_teacher=True`.
  - Imperative Shell:
      * Deterministic `.ncl` extraction via `nickel export --format json`.
      * Subprocess `bash -n` invocation.
      * JSONL file reading (`audit_corpus_jsonl_invariants`).
      * Thin CLI (`lint-workflows <ncl...>`, `audit-corpus <jsonl...>`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence


SCHEMA_WORKFLOW_LINT = "rsi-lab.workflow-shell-lint.v1"
SCHEMA_CORPUS_AUDIT = "rsi-lab.corpus-invariant-audit.v1"


class LintErrorCode(str, Enum):
    """Typed error codes for Lattice `.ncl` shell/SSH static checks."""

    E_SHELL_SYNTAX = "E_SHELL_SYNTAX"
    E_SSH_UNGUARDED_EMPTY_ARG = "E_SSH_UNGUARDED_EMPTY_ARG"
    E_EXIT_CODE_MASKED_TAIL = "E_EXIT_CODE_MASKED_TAIL"
    E_HARDCODED_HOST_HOME = "E_HARDCODED_HOST_HOME"
    E_LATTICE_GO_TEMPLATE_COLLISION = "E_LATTICE_GO_TEMPLATE_COLLISION"


class CorpusErrorCode(str, Enum):
    """Typed error codes for SFT/replay/placebo corpus JSONL invariant checks."""

    E_CORPUS_FILE_MISSING = "E_CORPUS_FILE_MISSING"
    E_CORPUS_EMPTY_FILE = "E_CORPUS_EMPTY_FILE"
    E_CORPUS_INVALID_JSON = "E_CORPUS_INVALID_JSON"
    E_CORPUS_ROW_NOT_OBJECT = "E_CORPUS_ROW_NOT_OBJECT"
    E_CORPUS_EMPTY_PROMPT = "E_CORPUS_EMPTY_PROMPT"
    E_CORPUS_EMPTY_COMPLETION = "E_CORPUS_EMPTY_COMPLETION"
    E_CORPUS_INVALID_SYSTEM_PROMPT = "E_CORPUS_INVALID_SYSTEM_PROMPT"
    E_CORPUS_POOL_LEAKAGE = "E_CORPUS_POOL_LEAKAGE"
    E_CORPUS_NONZERO_TEACHER_CALLS = "E_CORPUS_NONZERO_TEACHER_CALLS"


class WorkflowExtractionError(RuntimeError):
    """Raised when a Lattice `.ncl` workflow cannot be deterministically exported to JSON."""


@dataclass(frozen=True)
class ExtractedShellNode:
    """Single shell node materialized from a Lattice `.ncl` workflow."""

    workflow_path: str
    node_id: int
    node_label: str
    command: str
    env: tuple[tuple[str, str], ...] = ()
    timeout_secs: int = 0


@dataclass(frozen=True)
class LintFinding:
    """Structured workflow shell lint violation."""

    code: LintErrorCode
    workflow_path: str
    node_id: int | None
    node_label: str
    message: str
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "workflow_path": self.workflow_path,
            "node_id": self.node_id,
            "node_label": self.node_label,
            "message": self.message,
            "snippet": self.snippet,
        }


@dataclass(frozen=True)
class WorkflowLintReport:
    """Aggregate lint verdict for one Lattice `.ncl` workflow."""

    workflow_path: str
    workflow_name: str
    shell_nodes_checked: int
    findings: tuple[LintFinding, ...]

    @property
    def passed(self) -> bool:
        return len(self.findings) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_WORKFLOW_LINT,
            "workflow_path": self.workflow_path,
            "workflow_name": self.workflow_name,
            "shell_nodes_checked": self.shell_nodes_checked,
            "passed": self.passed,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class CorpusFinding:
    """Structured corpus row-content invariant violation."""

    code: CorpusErrorCode
    jsonl_path: str
    line_number: int
    task_id: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "jsonl_path": self.jsonl_path,
            "line_number": self.line_number,
            "task_id": self.task_id,
            "message": self.message,
        }


@dataclass(frozen=True)
class CorpusAuditReport:
    """Aggregate audit verdict across one or more corpus JSONL files or row collections."""

    files_checked: tuple[str, ...]
    rows_checked: int
    findings: tuple[CorpusFinding, ...]

    @property
    def passed(self) -> bool:
        return len(self.findings) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_CORPUS_AUDIT,
            "files_checked": list(self.files_checked),
            "rows_checked": self.rows_checked,
            "passed": self.passed,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


# ---------------------------------------------------------------------------
# Functional Core: Lattice Template & Regex Constants
# ---------------------------------------------------------------------------

# Valid Lattice template expressions (e.g. `{{ node:0:port:1|trim }}`, `{{node.output}}`,
# `{{ input }}`, `{{ env.FOO }}`).
_RE_VALID_LATTICE_TEMPLATE_INNER = re.compile(
    r"^\s*(?:"
    r"node:[0-9]+(?::[A-Za-z0-9_]+)*"
    r"|node\.[A-Za-z0-9_.-]+"
    r"|input"
    r"|stdin"
    r"|env\.[A-Za-z_][A-Za-z0-9_]*"
    r"|vars\.[A-Za-z_][A-Za-z0-9_]*"
    r"|param\.[A-Za-z_][A-Za-z0-9_]*"
    r")(?:\s*\|\s*[A-Za-z0-9_:-]+)*\s*$"
)

# Any unescaped `{{ ... }}` (not preceded by a literal backslash `\{{`).
_RE_UNESCAPED_DOUBLE_BRACES = re.compile(r"(?<!\\)\{\{(.*?)\}\}", re.DOTALL)

# Hardcoded `/home/<username>` path (CB9). Excludes variable paths like `/home/$USER`.
_RE_HARDCODED_HOME = re.compile(r"(?<![A-Za-z0-9_])/home/[A-Za-z_][A-Za-z0-9._-]*")

# Heredoc start marker on a shell line.
_RE_HEREDOC_START = re.compile(
    r"<<(-?)\s*(?:'([A-Za-z_][A-Za-z0-9_]*)'|\"([A-Za-z_][A-Za-z0-9_]*)\"|\\?([A-Za-z_][A-Za-z0-9_]*))"
)

# Shell variable assignment: `NAME=VALUE` at start of statement or after `;`/`&&`/`||`/control kw.
_RE_VAR_ASSIGN = re.compile(
    r"(?:^|[;\n&|({]\s*|\b(?:then|do|else|export|local|readonly)\s+)"
    r"([A-Za-z_][A-Za-z0-9_]*)="
    r"(\"(?:\\.|[^\"\\])*\"|'(?:[^'])*'|\$\([^)]*\)|[^\s;&|)]*)"
)

# Pure single-variable expansion token (optional surrounding double quotes).
_RE_PURE_SIMPLE_VAR = re.compile(r'^(?:"\$([A-Za-z_][A-Za-z0-9_]*)"|\$([A-Za-z_][A-Za-z0-9_]*)|"\$\{([A-Za-z_][A-Za-z0-9_]*)\}"|\$\{([A-Za-z_][A-Za-z0-9_]*)\})$')
_RE_PURE_PARAM_EXP = re.compile(r'^"?\$\{([A-Za-z_][A-Za-z0-9_]*)(:-|:=|:\?|-|=|\?)([^}]*)\}"?$')

# Fallible command names for Rule 3 (`E_EXIT_CODE_MASKED_TAIL`).
_RE_FALLIBLE_CMD = re.compile(
    r'^(?:ssh|scp|docker|python|python3(?:\.[0-9]+)?|"?\$PY"?|"?\$\{PY(?::-[^}]*)?\}"?|"?\$\{RSI_PYTHON(?::-[^}]*)?\}"?)$'
)
_RE_TAIL_OUTPUT_CMD = re.compile(r"^(?:printf|echo)$")
_RE_SHELL_ASSIGN_WORD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_RE_SET_E_ON = re.compile(r"\bset\s+(?:-[a-zA-Z]*e[a-zA-Z]*|-o\s+errexit)\b")
_RE_SET_E_OFF = re.compile(r"\bset\s+(?:\+[a-zA-Z]*e[a-zA-Z]*|\+o\s+errexit)\b")


# ---------------------------------------------------------------------------
# Functional Core: Workflow Extraction & Sanitization
# ---------------------------------------------------------------------------


def extract_shell_nodes_from_export_dict(
    workflow_data: Mapping[str, Any],
    workflow_path: str = "<memory>",
) -> tuple[str, list[ExtractedShellNode]]:
    """Extract all `kind == "shell"` nodes from a `nickel export --format json` dictionary."""
    if not isinstance(workflow_data, Mapping):
        raise WorkflowExtractionError(f"{workflow_path}: exported workflow root is not a JSON object")

    meta = workflow_data.get("meta")
    workflow_name = str(meta.get("name") or "") if isinstance(meta, Mapping) else ""

    labels_by_id: dict[int, str] = {}
    nodes = workflow_data.get("nodes")
    if isinstance(nodes, Sequence) and not isinstance(nodes, (str, bytes)):
        for node in nodes:
            if isinstance(node, Mapping) and "id" in node:
                try:
                    nid = int(node["id"])
                except (TypeError, ValueError):
                    continue
                labels_by_id[nid] = str(node.get("label") or f"node-{nid}")

    configs = workflow_data.get("configs")
    if not isinstance(configs, Sequence) or isinstance(configs, (str, bytes)):
        raise WorkflowExtractionError(f"{workflow_path}: exported workflow missing `configs` list")

    shell_nodes: list[ExtractedShellNode] = []
    for cfg in configs:
        if not isinstance(cfg, Mapping):
            continue
        if str(cfg.get("kind") or "") != "shell":
            continue
        nid = int(cfg["node_id"])
        raw_env = cfg.get("env") or ()
        env_pairs: list[tuple[str, str]] = []
        if isinstance(raw_env, Sequence) and not isinstance(raw_env, (str, bytes)):
            for item in raw_env:
                if isinstance(item, Mapping) and "key" in item:
                    env_pairs.append((str(item["key"]), str(item.get("value", ""))))
        shell_nodes.append(
            ExtractedShellNode(
                workflow_path=str(workflow_path),
                node_id=nid,
                node_label=labels_by_id.get(nid, f"node-{nid}"),
                command=str(cfg.get("command") or ""),
                env=tuple(env_pairs),
                timeout_secs=int(cfg.get("timeout_secs") or 0),
            )
        )
    return workflow_name, shell_nodes


def sanitize_lattice_templates_for_bash(command: str) -> str:
    """Replace valid Lattice `{{...}}` template expressions with a bash-safe placeholder token."""

    def _repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        if _RE_VALID_LATTICE_TEMPLATE_INNER.match(inner):
            return "__LATTICE_TEMPLATE_TOKEN__"
        return match.group(0)

    return _RE_UNESCAPED_DOUBLE_BRACES.sub(_repl, command)


@dataclass(frozen=True)
class _ExtractedHeredoc:
    delimiter: str
    is_shell_script: bool
    body: str


def _split_heredocs(script: str) -> tuple[str, list[_ExtractedHeredoc]]:
    """Strip heredoc bodies from `script` (preserving outer syntax) and return extracted heredocs."""
    lines = script.splitlines(keepends=True)
    outer_lines: list[str] = []
    heredocs: list[_ExtractedHeredoc] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _RE_HEREDOC_START.search(line)
        outer_lines.append(line)
        if not m:
            i += 1
            continue

        strip_tabs = m.group(1) == "-"
        delim = m.group(2) or m.group(3) or m.group(4) or ""
        header_before = line[: m.start()]
        # Detect whether the heredoc feeds a shell interpreter (`bash -s`, `sh -s`, `bash <<`, `sh <<`).
        is_shell = bool(re.search(r"\b(?:ba)?sh(?:\s+-[a-zA-Z]+)*\s*(?:--.*)?$", header_before))
        # Exclude `docker exec ... python3 - <<'EOF'` or `"$PY" - <<'EOF'`
        if re.search(r"\bpython3?\b|\"?\$PY\"?", header_before):
            is_shell = False

        body_lines: list[str] = []
        i += 1
        found_end = False
        while i < len(lines):
            candidate = lines[i]
            trimmed = candidate.rstrip("\r\n")
            if strip_tabs:
                trimmed = trimmed.lstrip("\t")
            if trimmed == delim:
                outer_lines.append(candidate)
                found_end = True
                i += 1
                break
            body_lines.append(candidate)
            i += 1

        if found_end:
            heredocs.append(
                _ExtractedHeredoc(
                    delimiter=delim,
                    is_shell_script=is_shell,
                    body="".join(body_lines),
                )
            )
    return "".join(outer_lines), heredocs


# ---------------------------------------------------------------------------
# Functional Core: Individual Static Rules (Rules 2, 3, 4, 5)
# ---------------------------------------------------------------------------


def check_hardcoded_host_home(
    text: str,
    *,
    workflow_path: str,
    node_id: int | None,
    node_label: str,
    skip_comment_lines: bool = False,
) -> list[LintFinding]:
    """Rule 4 (`E_HARDCODED_HOST_HOME`): Detect any literal `/home/<username>` path."""
    findings: list[LintFinding] = []
    seen_matches: set[str] = set()
    lines = text.splitlines()
    for line_no, line in enumerate(lines, start=1):
        if skip_comment_lines and line.lstrip().startswith("#"):
            continue
        for match in _RE_HARDCODED_HOME.finditer(line):
            hit = match.group(0)
            key = f"{hit}@{line_no}"
            if key in seen_matches:
                continue
            seen_matches.add(key)
            findings.append(
                LintFinding(
                    code=LintErrorCode.E_HARDCODED_HOST_HOME,
                    workflow_path=workflow_path,
                    node_id=node_id,
                    node_label=node_label,
                    message=(
                        f"Hardcoded host home path `{hit}` found (CB9 violation); "
                        "use `$RSI_REMOTE_HOME`, `$HOME`, or relative repo paths instead."
                    ),
                    snippet=line.strip()[:180],
                )
            )
    return findings


def check_lattice_go_template_collision(
    command: str,
    *,
    workflow_path: str,
    node_id: int | None,
    node_label: str,
) -> list[LintFinding]:
    """Rule 5 (`E_LATTICE_GO_TEMPLATE_COLLISION`): Detect unescaped non-Lattice `{{...}}` strings."""
    findings: list[LintFinding] = []
    for match in _RE_UNESCAPED_DOUBLE_BRACES.finditer(command):
        inner = match.group(1)
        if _RE_VALID_LATTICE_TEMPLATE_INNER.match(inner):
            continue
        full = match.group(0)
        start = max(0, match.start() - 40)
        end = min(len(command), match.end() + 40)
        snippet = command[start:end].replace("\n", " ").strip()
        findings.append(
            LintFinding(
                code=LintErrorCode.E_LATTICE_GO_TEMPLATE_COLLISION,
                workflow_path=workflow_path,
                node_id=node_id,
                node_label=node_label,
                message=(
                    f"Unescaped template `{full}` collides with Lattice `{{{{...}}}}` template syntax; "
                    "escape literal braces as `\\{{...\\}}` or avoid Go `--format` templates."
                ),
                snippet=snippet[:180],
            )
        )
    return findings


def _classify_var_non_emptiness(script: str) -> tuple[set[str], set[str]]:
    """Return `(guaranteed_non_empty, potentially_empty)` variable names from static assignments."""
    potentially_empty: set[str] = set()
    assigned_non_empty: set[str] = set()

    for m in _RE_VAR_ASSIGN.finditer(script):
        name = m.group(1)
        raw_val = m.group(2)

        # Empty assignment: `X=`, `X=""`, `X=''`
        if raw_val in ("", '""', "''"):
            potentially_empty.add(name)
            continue

        # Strip single outer quote layer for analysis.
        if (raw_val.startswith('"') and raw_val.endswith('"')) or (
            raw_val.startswith("'") and raw_val.endswith("'")
        ):
            inner = raw_val[1:-1]
            is_single_quoted = raw_val.startswith("'")
        else:
            inner = raw_val
            is_single_quoted = False

        if not inner:
            potentially_empty.add(name)
            continue

        if is_single_quoted:
            assigned_non_empty.add(name)
            continue

        # Command substitution `$()` can return empty string.
        if inner.startswith("$(") and inner.endswith(")"):
            potentially_empty.add(name)
            continue

        # `${OTHER:-}` or `${OTHER-}` (empty default!)
        pm = _RE_PURE_PARAM_EXP.match(raw_val)
        if pm:
            op = pm.group(2)
            default_val = pm.group(3)
            if op in (":?", "?"):
                assigned_non_empty.add(name)
            elif op in (":-", "-", ":=", "=") and default_val != "":
                assigned_non_empty.add(name)
            else:
                potentially_empty.add(name)
            continue

        # Function positional param alias like `_C="$2"` or `_P="$3"`
        if re.fullmatch(r"\$[1-9]", inner):
            assigned_non_empty.add(name)
            continue

        # Arithmetic expansion `$((...))` is always a non-empty integer
        if inner.startswith("$((") and inner.endswith("))"):
            assigned_non_empty.add(name)
            continue

        # Pure reference to another variable `$OTHER` or `${OTHER}`: defer check until fixpoint
        sm = _RE_PURE_SIMPLE_VAR.match(raw_val)
        if sm:
            ref = sm.group(1) or sm.group(2) or sm.group(3) or sm.group(4) or ""
            if ref in potentially_empty:
                potentially_empty.add(name)
            else:
                assigned_non_empty.add(name)
            continue

        # Non-empty literal or compound string containing literal chars (e.g. `"$RH/models/$B"`):
        assigned_non_empty.add(name)

    guaranteed_non_empty = assigned_non_empty - potentially_empty
    return guaranteed_non_empty, potentially_empty


def _tokenize_shell(script: str) -> list[tuple[str, str]]:
    """Tokenize a shell script into `(kind, value)` pairs where `kind` is `'OP'` or `'WORD'`.

    Preserves quotes inside `'WORD'` tokens so downstream analyzers can distinguish `'...'`,
    `"..."`, `$VAR`, and `${VAR:-_}`. Comments starting with `#` outside quotes are skipped.
    """
    tokens: list[tuple[str, str]] = []
    n = len(script)
    i = 0

    while i < n:
        ch = script[i]
        # Skip horizontal whitespace
        if ch in (" ", "\t", "\r"):
            i += 1
            continue

        # Line continuation `\<newline>`
        if ch == "\\" and i + 1 < n and script[i + 1] == "\n":
            i += 2
            continue

        # Newline acts as statement separator
        if ch == "\n":
            tokens.append(("OP", "\n"))
            i += 1
            continue

        # Comment until end of line
        if ch == "#":
            while i < n and script[i] != "\n":
                i += 1
            continue

        # Two-character operators
        two = script[i : i + 2]
        if two in ("&&", "||", ";;", "<<", ">>", ">&", "<&"):
            if two == "<<" and i + 2 < n and script[i + 2] == "-":
                tokens.append(("OP", "<<-"))
                i += 3
            else:
                tokens.append(("OP", two))
                i += 2
            continue

        # Single-character operators / grouping
        if ch in (";", "|", "&", "(", ")", "<", ">"):
            tokens.append(("OP", ch))
            i += 1
            continue

        # Otherwise scan a shell word (may include quoted spans and `$(...)` / `${...}`)
        start = i
        while i < n:
            c = script[i]
            if c in (" ", "\t", "\r", "\n", ";", "|", "&", "(", ")", "<", ">"):
                break
            if c == "\\":
                i += 2 if i + 1 < n else 1
                continue
            if c == "'":
                i += 1
                while i < n and script[i] != "'":
                    i += 1
                if i < n:
                    i += 1
                continue
            if c == '"':
                i += 1
                while i < n and script[i] != '"':
                    if script[i] == "\\" and i + 1 < n:
                        i += 2
                    else:
                        i += 1
                if i < n:
                    i += 1
                continue
            if c == "$" and i + 1 < n and script[i + 1] in ("(", "{"):
                opener = script[i + 1]
                closer = ")" if opener == "(" else "}"
                depth = 1
                i += 2
                while i < n and depth > 0:
                    if script[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if script[i] == "'":
                        i += 1
                        while i < n and script[i] != "'":
                            i += 1
                        if i < n:
                            i += 1
                        continue
                    if script[i] == '"':
                        i += 1
                        while i < n and script[i] != '"':
                            if script[i] == "\\" and i + 1 < n:
                                i += 2
                            else:
                                i += 1
                        if i < n:
                            i += 1
                        continue
                    if script[i] == opener:
                        depth += 1
                    elif script[i] == closer:
                        depth -= 1
                    i += 1
                continue
            i += 1

        word = script[start:i]
        if word:
            tokens.append(("WORD", word))

    return tokens


def _strip_outer_quotes(word: str) -> tuple[str, str]:
    """Return `(quote_char, inner_text)` for a shell word."""
    if len(word) >= 2 and word[0] == "'" and word[-1] == "'":
        return "'", word[1:-1]
    if len(word) >= 2 and word[0] == '"' and word[-1] == '"':
        inner = word[1:-1]
        # Unescape shell double-quote escapes `\"`, `\\`, `\$`
        inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return '"', inner
    return "", word


def _split_commands_from_tokens(
    tokens: Sequence[tuple[str, str]],
) -> list[tuple[list[str], str]]:
    """Split token stream into `(words, trailing_op)` simple-command segments."""
    segments: list[tuple[list[str], str]] = []
    cur: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        kind, val = tokens[i]
        if kind == "OP":
            if val in ("<", ">", ">>", "<<", "<<-", ">&", "<&"):
                # Skip redirection target word as well so it doesn't pollute argv words.
                i += 1
                if i < n and tokens[i][0] == "WORD":
                    i += 1
                continue
            if cur:
                segments.append((cur, val))
                cur = []
            else:
                segments.append(([], val))
            i += 1
            continue

        # Handle fd-prefixed redirection like `2>` or `2>>` (WORD ending in digits before `>`/`>>`).
        if val.isdigit() and i + 1 < n and tokens[i + 1][0] == "OP" and tokens[i + 1][1] in (">", ">>", ">&", "<&"):
            i += 2
            if i < n and tokens[i][0] == "WORD":
                i += 1
            continue

        cur.append(val)
        i += 1

    if cur:
        segments.append((cur, ""))
    return segments


_SSH_OPTIONS_WITH_ARG = frozenset(
    {"-B", "-b", "-c", "-D", "-E", "-e", "-F", "-I", "-i", "-J", "-L", "-l", "-m", "-O", "-o", "-P", "-p", "-Q", "-R", "-S", "-W", "-w"}
)


def _extract_ssh_remote_argv(words: Sequence[str]) -> list[str]:
    """Given an `ssh ...` command's words, return the remote command argv after `[user@]host`."""
    idx = 0
    # Skip leading env assignments or control keywords (`then`, `do`, `else`, `!`).
    while idx < len(words) and (
        _RE_SHELL_ASSIGN_WORD.match(words[idx])
        or words[idx] in ("then", "do", "else", "elif", "if", "!")
    ):
        idx += 1
    if idx >= len(words) or words[idx] != "ssh":
        return []
    idx += 1

    # Walk ssh options until destination host.
    while idx < len(words):
        w = words[idx]
        if w == "--":
            idx += 1
            break
        if w in _SSH_OPTIONS_WITH_ARG:
            idx += 2
            continue
        if w.startswith("-"):
            idx += 1
            continue
        # Variable like `$JOPT` expanding to `-J host` — skip before host when followed by another host word.
        if re.fullmatch(r'"?\$(?:JOPT|\{JOPT[^}]*\})"?', w):
            idx += 1
            continue
        break

    # Skip destination host token.
    if idx >= len(words):
        return []
    idx += 1
    return list(words[idx:])


def check_ssh_unguarded_empty_args(
    script: str,
    *,
    workflow_path: str,
    node_id: int | None,
    node_label: str,
) -> list[LintFinding]:
    """Rule 2 (`E_SSH_UNGUARDED_EMPTY_ARG`): Detect unguarded optional positional args to `ssh ... bash -s`."""
    findings: list[LintFinding] = []
    outer_script, heredocs = _split_heredocs(script)
    guaranteed_non_empty, potentially_empty = _classify_var_non_emptiness(outer_script)
    tokens = _tokenize_shell(outer_script)
    segments = _split_commands_from_tokens(tokens)

    for words, _op in segments:
        remote_argv = _extract_ssh_remote_argv(words)
        if len(remote_argv) < 2:
            continue

        # Locate `bash -s` or `sh -s` (with optional `--` separator).
        shell_cmd = _strip_outer_quotes(remote_argv[0])[1]
        if shell_cmd not in ("bash", "sh", "/bin/bash", "/bin/sh", "/usr/bin/env"):
            continue

        pos_start: int | None = None
        if shell_cmd == "/usr/bin/env" and len(remote_argv) >= 3:
            sub = _strip_outer_quotes(remote_argv[1])[1]
            if sub in ("bash", "sh"):
                j = 2
            else:
                continue
        else:
            j = 1

        saw_s_flag = False
        while j < len(remote_argv):
            flag = _strip_outer_quotes(remote_argv[j])[1]
            if flag == "--":
                pos_start = j + 1
                break
            if flag.startswith("-") and "s" in flag[1:]:
                saw_s_flag = True
                j += 1
                continue
            if flag.startswith("-"):
                j += 1
                continue
            if saw_s_flag:
                pos_start = j
            break

        if not saw_s_flag or pos_start is None:
            continue

        pos_args = remote_argv[pos_start:]
        cmd_snippet = " ".join(words)[:180]
        for arg_idx, tok in enumerate(pos_args, start=1):
            # Case 1: Literal empty string `""` or `''`
            if tok in ('""', "''"):
                findings.append(
                    LintFinding(
                        code=LintErrorCode.E_SSH_UNGUARDED_EMPTY_ARG,
                        workflow_path=workflow_path,
                        node_id=node_id,
                        node_label=node_label,
                        message=(
                            f"SSH `bash -s` positional arg #{arg_idx} is an empty string ({tok}), "
                            "which vanishes under SSH remote word-splitting and shifts later `$N` args; "
                            "pass a non-empty sentinel like `_` instead."
                        ),
                        snippet=cmd_snippet,
                    )
                )
                continue

            # Case 2: Parameter expansion with operator `${VAR:-...}` / `${VAR:?...}`
            pm = _RE_PURE_PARAM_EXP.match(tok)
            if pm:
                var_name, op, default_val = pm.group(1), pm.group(2), pm.group(3)
                if op in (":?", "?"):
                    continue
                if op in (":-", "-", ":=", "=") and default_val != "":
                    continue
                findings.append(
                    LintFinding(
                        code=LintErrorCode.E_SSH_UNGUARDED_EMPTY_ARG,
                        workflow_path=workflow_path,
                        node_id=node_id,
                        node_label=node_label,
                        message=(
                            f"SSH `bash -s` positional arg #{arg_idx} (`{tok}`) uses an empty default "
                            f"for `{var_name}`; guard with a non-empty sentinel like `\"${{{var_name}:-_}}\"`."
                        ),
                        snippet=cmd_snippet,
                    )
                )
                continue

            # Case 3: Unguarded single variable expansion `"$VAR"` / `$VAR` / `"${VAR}"`
            sm = _RE_PURE_SIMPLE_VAR.match(tok)
            if sm:
                var_name = sm.group(1) or sm.group(2) or sm.group(3) or sm.group(4) or ""
                if var_name in guaranteed_non_empty and var_name not in potentially_empty:
                    continue
                reason = (
                    f"`{var_name}` can be empty in this script"
                    if var_name in potentially_empty
                    else f"`{var_name}` is not proven non-empty in this script"
                )
                findings.append(
                    LintFinding(
                        code=LintErrorCode.E_SSH_UNGUARDED_EMPTY_ARG,
                        workflow_path=workflow_path,
                        node_id=node_id,
                        node_label=node_label,
                        message=(
                            f"SSH `bash -s` positional arg #{arg_idx} (`{tok}`) is unguarded and {reason}; "
                            f"empty strings collapse across SSH word-splitting and cause `$N: unbound variable`. "
                            f"Guard with `\"${{{var_name}:-_}}\"`."
                        ),
                        snippet=cmd_snippet,
                    )
                )

    for hd in heredocs:
        if hd.is_shell_script:
            findings.extend(
                check_ssh_unguarded_empty_args(
                    hd.body,
                    workflow_path=workflow_path,
                    node_id=node_id,
                    node_label=node_label,
                )
            )
    return findings


def _strip_control_prefix(words: Sequence[str]) -> list[str]:
    """Strip leading shell control keywords and env assignments to expose the active command word."""
    idx = 0
    while idx < len(words):
        w = words[idx]
        if w in ("if", "then", "elif", "else", "do", "while", "until", "!", "{"):
            idx += 1
            continue
        if _RE_SHELL_ASSIGN_WORD.match(w):
            idx += 1
            continue
        break
    return list(words[idx:])


def _extract_inline_subshell_strings(words: Sequence[str]) -> list[str]:
    """Extract inline remote/subshell command strings from `ssh host '...'` or `sh -c '...'`."""
    extracted: list[str] = []
    cmd_words = _strip_control_prefix(words)
    if not cmd_words:
        return extracted

    head = cmd_words[0]
    if head == "ssh":
        remote_argv = _extract_ssh_remote_argv(cmd_words)
        if len(remote_argv) == 1:
            q, inner = _strip_outer_quotes(remote_argv[0])
            if q in ("'", '"') and inner.strip():
                extracted.append(inner)
        elif len(remote_argv) >= 2:
            # Handle `ssh host docker run ... sh -c "..."`
            for idx, w in enumerate(remote_argv):
                q, inner = _strip_outer_quotes(w)
                if q in ("'", '"') and (";" in inner or "\n" in inner):
                    extracted.append(inner)
                    break
    elif head in ("sh", "bash", "/bin/sh", "/bin/bash"):
        for idx, w in enumerate(cmd_words[1:], start=1):
            if w == "-c" and idx + 1 < len(cmd_words):
                _q, inner = _strip_outer_quotes(cmd_words[idx + 1])
                if inner.strip():
                    extracted.append(inner)
                break
    elif head == "docker":
        for idx, w in enumerate(cmd_words):
            if w == "-c" and idx + 1 < len(cmd_words):
                _q, inner = _strip_outer_quotes(cmd_words[idx + 1])
                if inner.strip():
                    extracted.append(inner)
                break

    return extracted


def _find_or_guarded_subshell_indices(segments: Sequence[tuple[list[str], str]]) -> set[int]:
    """Identify segment indices inside `( ... ) || ...` or `if ( ... )` where POSIX `set -e` is disabled."""
    stack: list[int] = []
    disabled_indices: set[int] = set()
    for idx, (_words, op) in enumerate(segments):
        if op == "(":
            stack.append(idx)
        elif op == ")" and stack:
            start_idx = stack.pop()
            # Look ahead to the operator immediately following `)`
            next_op = segments[idx + 1][1] if idx + 1 < len(segments) and not segments[idx + 1][0] else ""
            # Also check if `(` was immediately preceded by `if`/`elif`/`while`/`!`
            prev_words = segments[start_idx][0]
            cond_prefix = bool(prev_words and prev_words[-1] in ("if", "elif", "while", "until", "!"))
            if next_op in ("||", "&&") or cond_prefix:
                for k in range(start_idx, idx + 1):
                    disabled_indices.add(k)
    return disabled_indices


def check_exit_code_masked_tail(
    script: str,
    *,
    workflow_path: str,
    node_id: int | None,
    node_label: str,
    initial_set_e: bool = False,
) -> list[LintFinding]:
    """Rule 3 (`E_EXIT_CODE_MASKED_TAIL`): Detect unsafe `; printf` / `; echo` after fallible commands.

    Respects `set -e` protection at top-level, compound `if ...; fi; printf` / `for ...; done; printf`
    statements, and explicit `|| true` handlers, while catching:
      - Unprotected top-level `ssh`/`scp`/`docker`/`python` followed by `; printf` or `; echo`
        when `set -e` is not active (or disabled via `set +e`).
      - Remote `ssh host '...'` / `sh -c '...'` inline strings (which start without `set -e`).
      - Subshells on the left-hand side of `||` (`( ssh ...; printf ... ) || ...`), where POSIX
        disables `set -e` even if `set -eu` was set at top-level.
    """
    findings: list[LintFinding] = []
    outer_script, heredocs = _split_heredocs(script)
    tokens = _tokenize_shell(outer_script)
    segments = _split_commands_from_tokens(tokens)
    or_guarded = _find_or_guarded_subshell_indices(segments)

    set_e_active = initial_set_e
    prev_cmd_words: list[str] = []
    prev_op = ""
    prev_idx = -1
    prev_was_or_handled = False

    for idx, (words, op) in enumerate(segments):
        if words:
            joined = " ".join(words)
            if _RE_SET_E_ON.search(joined):
                set_e_active = True
            if _RE_SET_E_OFF.search(joined):
                set_e_active = False

            cmd_words = _strip_control_prefix(words)
            cur_head = cmd_words[0] if cmd_words else ""

            # Check if previous segment ended with `;` and current segment starts with `printf`/`echo`.
            if prev_op == ";" and _RE_TAIL_OUTPUT_CMD.match(cur_head):
                prev_head = prev_cmd_words[0] if prev_cmd_words else ""
                if (
                    _RE_FALLIBLE_CMD.match(prev_head)
                    and not prev_was_or_handled
                    and (not set_e_active or prev_idx in or_guarded)
                ):
                    reason = (
                        "inside a `||`-guarded subshell where POSIX disables `set -e`"
                        if prev_idx in or_guarded and set_e_active
                        else "without active `set -e`"
                    )
                    snippet = f"{' '.join(prev_cmd_words)}; {' '.join(cmd_words)}"[:180]
                    findings.append(
                        LintFinding(
                            code=LintErrorCode.E_EXIT_CODE_MASKED_TAIL,
                            workflow_path=workflow_path,
                            node_id=node_id,
                            node_label=node_label,
                            message=(
                                f"Exit code of fallible `{prev_head}` command is masked by `; {cur_head}` "
                                f"{reason}; chain with `&&` or enable `set -e` in this shell scope."
                            ),
                            snippet=snippet,
                        )
                    )

            # Recursively audit inline remote/subshell strings (`ssh host '...'`, `sh -c '...'`).
            for inline_str in _extract_inline_subshell_strings(words):
                findings.extend(
                    check_exit_code_masked_tail(
                        inline_str,
                        workflow_path=workflow_path,
                        node_id=node_id,
                        node_label=node_label,
                        initial_set_e=False,
                    )
                )

            # Update previous-statement tracking.
            if prev_op == "||":
                prev_was_or_handled = True
                prev_cmd_words = cmd_words
            else:
                prev_was_or_handled = False
                prev_cmd_words = cmd_words
            prev_op = op
            prev_idx = idx
        else:
            # Pure operator/grouping token like `)` or `(`
            if op in (")", "("):
                prev_cmd_words = []
                prev_was_or_handled = False
            prev_op = op

    # Recursively check bash/sh heredoc bodies (they start a fresh remote shell with `set -e` off!).
    for hd in heredocs:
        if hd.is_shell_script:
            findings.extend(
                check_exit_code_masked_tail(
                    hd.body,
                    workflow_path=workflow_path,
                    node_id=node_id,
                    node_label=node_label,
                    initial_set_e=False,
                )
            )
    return findings


# ---------------------------------------------------------------------------
# Functional Core: Corpus Row-Content Invariant Auditor
# ---------------------------------------------------------------------------


def audit_corpus_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_name: str = "<memory>",
    require_non_empty_completion: bool = True,
    require_zero_teacher: bool = False,
    forbidden_pool_prefixes: Sequence[str] = ("VAL_", "LOCKBOX_"),
) -> CorpusAuditReport:
    """Audit in-memory corpus rows for prompt/completion/type/pool-leakage/teacher invariants."""
    findings: list[CorpusFinding] = []
    norm_prefixes = tuple(str(p).upper() for p in forbidden_pool_prefixes if str(p))

    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            findings.append(
                CorpusFinding(
                    code=CorpusErrorCode.E_CORPUS_ROW_NOT_OBJECT,
                    jsonl_path=source_name,
                    line_number=idx,
                    task_id="",
                    message=f"Row #{idx} is {type(row).__name__}, expected JSON object/mapping.",
                )
            )
            continue

        task_id = str(row.get("task_id") or "")

        # 1. Non-empty `prompt`
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            findings.append(
                CorpusFinding(
                    code=CorpusErrorCode.E_CORPUS_EMPTY_PROMPT,
                    jsonl_path=source_name,
                    line_number=idx,
                    task_id=task_id,
                    message=f"Row #{idx} (task_id={task_id!r}) has missing, non-string, or empty `prompt`.",
                )
            )

        # 2. Non-empty `completion`
        if require_non_empty_completion:
            completion = row.get("completion")
            domain = str(row.get("domain") or "")
            source = str(row.get("source") or "")
            is_oof = domain == "oof_36_chat_replay" or source == "oof_36_chat_replay"
            bad_completion = (
                not isinstance(completion, str)
                or not completion.strip()
                or (is_oof and completion.strip() in ("[]", "None"))
            )
            if bad_completion:
                findings.append(
                    CorpusFinding(
                        code=CorpusErrorCode.E_CORPUS_EMPTY_COMPLETION,
                        jsonl_path=source_name,
                        line_number=idx,
                        task_id=task_id,
                        message=(
                            f"Row #{idx} (task_id={task_id!r}) has empty or invalid `completion` "
                            f"({completion!r})."
                        ),
                    )
                )

        # 3. Valid `system_prompt` type (when present, must be `str`)
        if "system_prompt" in row and not isinstance(row["system_prompt"], str):
            findings.append(
                CorpusFinding(
                    code=CorpusErrorCode.E_CORPUS_INVALID_SYSTEM_PROMPT,
                    jsonl_path=source_name,
                    line_number=idx,
                    task_id=task_id,
                    message=(
                        f"Row #{idx} (task_id={task_id!r}) has invalid `system_prompt` type "
                        f"`{type(row['system_prompt']).__name__}` (expected `str`)."
                    ),
                )
            )

        # 4. Zero `VAL_` / `LOCKBOX_` pool leakage
        if norm_prefixes:
            leak_fields = ("pool_id", "source_pool", "split", "task_id")
            for field in leak_fields:
                raw_val = row.get(field)
                if raw_val is None:
                    continue
                val_str = str(raw_val).strip()
                val_upper = val_str.upper()
                matched_prefix = next((p for p in norm_prefixes if val_upper.startswith(p)), None)
                if matched_prefix is not None:
                    findings.append(
                        CorpusFinding(
                            code=CorpusErrorCode.E_CORPUS_POOL_LEAKAGE,
                            jsonl_path=source_name,
                            line_number=idx,
                            task_id=task_id,
                            message=(
                                f"Row #{idx} (task_id={task_id!r}) leaks forbidden pool prefix "
                                f"`{matched_prefix}` in `{field}={val_str!r}`."
                            ),
                        )
                    )
                    break

        # 5. Zero teacher calls (`teacher_calls == 0`) when required
        if require_zero_teacher:
            t_calls = row.get("teacher_calls")
            is_zero_int = isinstance(t_calls, int) and not isinstance(t_calls, bool) and t_calls == 0
            if not is_zero_int:
                findings.append(
                    CorpusFinding(
                        code=CorpusErrorCode.E_CORPUS_NONZERO_TEACHER_CALLS,
                        jsonl_path=source_name,
                        line_number=idx,
                        task_id=task_id,
                        message=(
                            f"Row #{idx} (task_id={task_id!r}) violates zero-teacher invariant: "
                            f"`teacher_calls={t_calls!r}` (expected integer `0`)."
                        ),
                    )
                )

    return CorpusAuditReport(
        files_checked=(source_name,),
        rows_checked=len(rows),
        findings=tuple(findings),
    )


# ---------------------------------------------------------------------------
# Imperative Shell: Subprocess Runners & File I/O
# ---------------------------------------------------------------------------


def _resolve_binary(name: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    found = shutil.which(name)
    if found:
        return found
    for candidate in (f"/run/current-system/sw/bin/{name}", f"/usr/bin/{name}", f"/bin/{name}"):
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(f"Required executable `{name}` not found on PATH")


def extract_workflow_shell_nodes(
    ncl_path: str | Path,
    *,
    nickel_bin: str | None = None,
) -> tuple[str, list[ExtractedShellNode]]:
    """Deterministically evaluate a Lattice `.ncl` file with `nickel export --format json`."""
    path = Path(ncl_path)
    if not path.is_file():
        raise WorkflowExtractionError(f"Workflow file does not exist: {path}")

    nickel = _resolve_binary("nickel", nickel_bin)
    proc = subprocess.run(
        [nickel, "export", "--format", "json", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise WorkflowExtractionError(f"`nickel export` failed for {path} (rc={proc.returncode}): {err}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise WorkflowExtractionError(f"Invalid JSON from `nickel export` for {path}: {exc}") from exc

    return extract_shell_nodes_from_export_dict(data, workflow_path=str(path))


def check_bash_syntax(
    command: str,
    *,
    workflow_path: str,
    node_id: int | None,
    node_label: str,
    bash_bin: str | None = None,
) -> list[LintFinding]:
    """Rule 1 (`E_SHELL_SYNTAX`): Run `bash -n` on sanitized command and any bash/sh heredoc bodies."""
    bash = _resolve_binary("bash", bash_bin)
    findings: list[LintFinding] = []

    sanitized = sanitize_lattice_templates_for_bash(command)
    proc = subprocess.run(
        [bash, "-n"],
        input=sanitized,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "bash -n syntax error").strip()
        findings.append(
            LintFinding(
                code=LintErrorCode.E_SHELL_SYNTAX,
                workflow_path=workflow_path,
                node_id=node_id,
                node_label=node_label,
                message=f"`bash -n` syntax check failed: {err_msg}",
                snippet=err_msg[:180],
            )
        )
        return findings

    # Also verify any bash/sh heredoc bodies (outer `bash -n` treats heredocs as opaque strings).
    _outer, heredocs = _split_heredocs(sanitized)
    for hd in heredocs:
        if not hd.is_shell_script:
            continue
        hd_proc = subprocess.run(
            [bash, "-n"],
            input=hd.body,
            capture_output=True,
            text=True,
            check=False,
        )
        if hd_proc.returncode != 0:
            err_msg = (hd_proc.stderr or hd_proc.stdout or "bash -n heredoc syntax error").strip()
            findings.append(
                LintFinding(
                    code=LintErrorCode.E_SHELL_SYNTAX,
                    workflow_path=workflow_path,
                    node_id=node_id,
                    node_label=node_label,
                    message=f"`bash -n` syntax check failed inside `{hd.delimiter}` heredoc: {err_msg}",
                    snippet=err_msg[:180],
                )
            )
    return findings


def lint_shell_command(
    command: str,
    *,
    workflow_path: str = "<memory>",
    node_id: int | None = None,
    node_label: str = "",
    env: Sequence[tuple[str, str]] = (),
    run_bash_syntax: bool = True,
    bash_bin: str | None = None,
) -> list[LintFinding]:
    """Run all 5 static & syntax lint rules on a single shell node command + env bindings."""
    findings: list[LintFinding] = []
    if run_bash_syntax:
        findings.extend(
            check_bash_syntax(
                command,
                workflow_path=workflow_path,
                node_id=node_id,
                node_label=node_label,
                bash_bin=bash_bin,
            )
        )
    findings.extend(
        check_ssh_unguarded_empty_args(
            command,
            workflow_path=workflow_path,
            node_id=node_id,
            node_label=node_label,
        )
    )
    findings.extend(
        check_exit_code_masked_tail(
            command,
            workflow_path=workflow_path,
            node_id=node_id,
            node_label=node_label,
            initial_set_e=False,
        )
    )
    findings.extend(
        check_hardcoded_host_home(
            command,
            workflow_path=workflow_path,
            node_id=node_id,
            node_label=node_label,
        )
    )
    for k, v in env:
        findings.extend(
            check_hardcoded_host_home(
                v,
                workflow_path=workflow_path,
                node_id=node_id,
                node_label=f"{node_label}[env:{k}]",
            )
        )
        findings.extend(
            check_lattice_go_template_collision(
                v,
                workflow_path=workflow_path,
                node_id=node_id,
                node_label=f"{node_label}[env:{k}]",
            )
        )
    findings.extend(
        check_lattice_go_template_collision(
            command,
            workflow_path=workflow_path,
            node_id=node_id,
            node_label=node_label,
        )
    )
    return findings


def lint_workflow_file(
    ncl_path: str | Path,
    *,
    nickel_bin: str | None = None,
    bash_bin: str | None = None,
) -> WorkflowLintReport:
    """Extract and lint every shell node in a Lattice `.ncl` workflow file."""
    path = Path(ncl_path)
    workflow_name, shell_nodes = extract_workflow_shell_nodes(path, nickel_bin=nickel_bin)

    findings: list[LintFinding] = []
    node_home_hits: set[str] = set()
    for node in shell_nodes:
        node_findings = lint_shell_command(
            node.command,
            workflow_path=node.workflow_path,
            node_id=node.node_id,
            node_label=node.node_label,
            env=node.env,
            run_bash_syntax=True,
            bash_bin=bash_bin,
        )
        for f in node_findings:
            if f.code is LintErrorCode.E_HARDCODED_HOST_HOME:
                for m in _RE_HARDCODED_HOME.finditer(f.message):
                    node_home_hits.add(m.group(0))
        findings.extend(node_findings)

    # Also scan raw `.ncl` non-comment source for hardcoded `/home/<user>` outside shell nodes.
    raw_text = path.read_text(encoding="utf-8")
    raw_home_findings = check_hardcoded_host_home(
        raw_text,
        workflow_path=str(path),
        node_id=None,
        node_label="<workflow-source>",
        skip_comment_lines=True,
    )
    for f in raw_home_findings:
        m = _RE_HARDCODED_HOME.search(f.message)
        if m and m.group(0) in node_home_hits:
            continue
        findings.append(f)

    return WorkflowLintReport(
        workflow_path=str(path),
        workflow_name=workflow_name,
        shell_nodes_checked=len(shell_nodes),
        findings=tuple(findings),
    )


def lint_workflows(
    ncl_paths: Sequence[str | Path],
    *,
    nickel_bin: str | None = None,
    bash_bin: str | None = None,
) -> list[WorkflowLintReport]:
    """Lint multiple Lattice `.ncl` workflows and return per-workflow reports."""
    return [lint_workflow_file(p, nickel_bin=nickel_bin, bash_bin=bash_bin) for p in ncl_paths]


def audit_corpus_jsonl_invariants(
    jsonl_paths: Sequence[str | Path] | str | Path,
    *,
    require_non_empty_completion: bool = True,
    require_zero_teacher: bool = False,
    forbidden_pool_prefixes: Sequence[str] = ("VAL_", "LOCKBOX_"),
) -> CorpusAuditReport:
    """Audit every row across one or more SFT/replay/placebo JSONL files."""
    if isinstance(jsonl_paths, (str, Path)):
        paths: list[Path] = [Path(jsonl_paths)]
    else:
        paths = [Path(p) for p in jsonl_paths]

    all_findings: list[CorpusFinding] = []
    files_checked: list[str] = []
    total_rows = 0

    for path in paths:
        path_str = str(path)
        files_checked.append(path_str)
        if not path.is_file():
            all_findings.append(
                CorpusFinding(
                    code=CorpusErrorCode.E_CORPUS_FILE_MISSING,
                    jsonl_path=path_str,
                    line_number=0,
                    task_id="",
                    message=f"Corpus JSONL file does not exist: {path_str}",
                )
            )
            continue

        raw_lines = path.read_text(encoding="utf-8").splitlines()
        parsed_rows: list[tuple[int, Any]] = []
        for line_no, raw in enumerate(raw_lines, start=1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                all_findings.append(
                    CorpusFinding(
                        code=CorpusErrorCode.E_CORPUS_INVALID_JSON,
                        jsonl_path=path_str,
                        line_number=line_no,
                        task_id="",
                        message=f"Malformed JSON on line {line_no}: {exc}",
                    )
                )
                continue
            parsed_rows.append((line_no, obj))

        if not parsed_rows and not any(f.jsonl_path == path_str for f in all_findings):
            all_findings.append(
                CorpusFinding(
                    code=CorpusErrorCode.E_CORPUS_EMPTY_FILE,
                    jsonl_path=path_str,
                    line_number=0,
                    task_id="",
                    message=f"Corpus JSONL file contains zero rows: {path_str}",
                )
            )
            continue

        total_rows += len(parsed_rows)
        # Preserve original 1-based JSONL line numbers by auditing each parsed row via core helper.
        for orig_line_no, obj in parsed_rows:
            sub_report = audit_corpus_rows(
                [obj],
                source_name=path_str,
                require_non_empty_completion=require_non_empty_completion,
                require_zero_teacher=require_zero_teacher,
                forbidden_pool_prefixes=forbidden_pool_prefixes,
            )
            for f in sub_report.findings:
                all_findings.append(
                    CorpusFinding(
                        code=f.code,
                        jsonl_path=path_str,
                        line_number=orig_line_no,
                        task_id=f.task_id,
                        message=f.message.replace("Row #1", f"Line {orig_line_no}", 1),
                    )
                )

    return CorpusAuditReport(
        files_checked=tuple(files_checked),
        rows_checked=total_rows,
        findings=tuple(all_findings),
    )


# ---------------------------------------------------------------------------
# Thin CLI
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="workflow_shell_linter.py",
        description="Shift-Left Lattice `.ncl` shell/SSH linter and corpus JSONL invariant auditor.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_wf = sub.add_parser("lint-workflows", help="Lint one or more Lattice `.ncl` workflow files.")
    p_wf.add_argument("ncl_files", nargs="+", help="Paths to `.ncl` workflow files.")
    p_wf.add_argument("--nickel-bin", default=None, help="Optional explicit path to `nickel` binary.")
    p_wf.add_argument("--bash-bin", default=None, help="Optional explicit path to `bash` binary.")

    p_corp = sub.add_parser("audit-corpus", help="Audit one or more SFT/replay/placebo JSONL files.")
    p_corp.add_argument("jsonl_files", nargs="+", help="Paths to corpus `.jsonl` files.")
    p_corp.add_argument(
        "--allow-empty-completion",
        action="store_true",
        help="Disable non-empty `completion` requirement (for prompt-only pools).",
    )
    p_corp.add_argument(
        "--require-zero-teacher",
        action="store_true",
        help="Require `teacher_calls == 0` on every row.",
    )
    p_corp.add_argument(
        "--forbidden-pool-prefix",
        action="append",
        dest="forbidden_pool_prefixes",
        default=None,
        help="Repeatable forbidden pool prefix (default: VAL_, LOCKBOX_).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "lint-workflows":
        reports = lint_workflows(
            args.ncl_files,
            nickel_bin=args.nickel_bin,
            bash_bin=args.bash_bin,
        )
        all_passed = all(r.passed for r in reports)
        payload = {
            "schema": SCHEMA_WORKFLOW_LINT,
            "passed": all_passed,
            "workflows_checked": len(reports),
            "total_findings": sum(len(r.findings) for r in reports),
            "reports": [r.to_dict() for r in reports],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if all_passed else 1

    if args.subcommand == "audit-corpus":
        prefixes = (
            tuple(args.forbidden_pool_prefixes)
            if args.forbidden_pool_prefixes is not None
            else ("VAL_", "LOCKBOX_")
        )
        report = audit_corpus_jsonl_invariants(
            args.jsonl_files,
            require_non_empty_completion=not bool(args.allow_empty_completion),
            require_zero_teacher=bool(args.require_zero_teacher),
            forbidden_pool_prefixes=prefixes,
        )
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0 if report.passed else 1

    parser.error(f"Unknown subcommand: {args.subcommand}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
