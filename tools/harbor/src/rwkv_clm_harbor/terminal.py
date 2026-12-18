"""The task environment process: proposes candidate shell commands and runs the chosen one.

The Rust runtime owns every decision; this process owns the sandbox. One Unix domain socket,
one JSON object per line — the contract in ``crates/swarm-core/src/environment.rs``:

```text
-> {"op":"propose","task":"t1","question":"…","observations":[{"command":"ls",…}],"max":8}
<- {"proposals":[{"id":"p1","command":"ls -la","rationale":"…"}]}
-> {"op":"run","task":"t1","step":1,"command":"ls -la"}
<- {"stdout":"…","stderr":"","exit_code":0,"timed_out":false,"truncated":false}
-> {"op":"db","task":"t1","agent":"a0","step":1,"sql":"SELECT key, value FROM notes"}
<- {"columns":["key","value"],"rows":[…],"rows_returned":2,"changes":0,"truncated":false,…}
```

A `run` executes only a command this server offered for that task in its latest `propose`
(issue #110): the runtime never invents a command (`RUN_COMMAND` in `agent.rs`), so an unoffered
command is refused without reaching the container. The capability gatekeeper (`Capabilities`)
is also handed to the proposer (`bind_gatekeeper`), so a candidate a wrapper would *trial* is
refused before it executes anywhere.

At-most-once: a `run` for a `(task, step)` already served returns the recorded answer without
executing again. That covers the window where the runtime crashes after sending `run` and
asks again after its restart (the runtime itself never re-issues a command).

Proposers are pluggable. ``SolutionProposer`` offers the task's own solution script as one
command and then nothing: a plumbing smoke that must make the task's verifier pass, not a
capability measurement.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import posixpath
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment

from .deliverable import Requirement
from .counterexamples import Scenario, minimal_failure
from .knowledge import Knowledge, observations_for as knowledge_observations
from .modes import Mode, missing as missing_modes, observations_for as observations_for_modes, was_run as was_run_mode
from .probes import Probe, probe_excerpt
from .shared_db_rpc import MAX_REQUEST_BYTES, DbRejected, DbTimeout, SharedDbProxy

#: Bound on one command's stdout and stderr as sent over the socket (the runtime bounds what
#: it keeps; this bounds the wire).
MAX_OUTPUT_BYTES = 64 * 1024
#: The run's shared database never crosses into the task container (issue #111): there is no
#: container copy. Shared state is reached through the runtime's own `sql` proposals or the
#: host-mediated `{"op":"db"}` request on this socket (`shared_db_rpc.py`). Kept as a symbol
#: so legacy callers/prompts importing `CONTAINER_DB` continue to import cleanly.
CONTAINER_DB = "/tmp/swarm-shared.sqlite"


@dataclass(frozen=True)
class Proposal:
    id: str
    command: str = ""
    rationale: str = ""
    #: A statement against the run's shared SQLite database instead of a container command (exactly
    #: one of `command` and `sql` is set; docs/ARCHITECTURE.md, "Shared database").
    sql: str = ""
    #: Optional local author and content lineage, retained in receipts but never sent to the runtime.
    author: str | None = None
    lineage: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if bool(self.command) == bool(self.sql):
            raise ValueError("a proposal is exactly one of a command and a statement")


class Proposer(Protocol):
    """Candidate commands for one step of one task."""

    async def propose(self, request: dict[str, Any]) -> list[Proposal]: ...


@dataclass
class ScriptedProposer:
    """Fixed candidate lists per task, one list per proposal request.

    The n-th request (n = observations so far) gets the n-th list; an exhausted script proposes
    nothing, which is how the environment says the task is over as far as it is concerned.
    """

    by_task: dict[str, list[list[Proposal]]] = field(default_factory=dict)

    async def propose(self, request: dict[str, Any]) -> list[Proposal]:
        steps = self.by_task.get(request["task"], [])
        index = len(request.get("observations") or [])
        return list(steps[index]) if index < len(steps) else []

    @classmethod
    def from_json(cls, path: Path) -> "ScriptedProposer":
        """Load a runbook: one JSON object, `{task: [[command, ...], [command, ...]]}`.

        Step `n` is the candidate list offered at the n-th proposal request for that task, so a
        runbook replays one measured trajectory command for command and can offer alternatives per
        step. Fail-closed: a malformed runbook (not an object, a step that is not a list, an empty or
        non-string command) raises instead of silently proposing nothing.
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not raw:
            raise ValueError("a runbook is a JSON object of task id -> list of steps")
        by_task: dict[str, list[list[Proposal]]] = {}
        for task, steps in raw.items():
            if not isinstance(task, str) or not task:
                raise ValueError("a runbook task id is a non-empty string")
            if not isinstance(steps, list) or not steps:
                raise ValueError(f"runbook task {task}: steps must be a non-empty list")
            out: list[list[Proposal]] = []
            for i, step in enumerate(steps):
                if not isinstance(step, list) or not step:
                    raise ValueError(f"runbook task {task} step {i}: a non-empty list of commands")
                candidates: list[Proposal] = []
                for j, command in enumerate(step):
                    if not isinstance(command, str) or not command.strip():
                        raise ValueError(f"runbook task {task} step {i} item {j}: a non-empty command string")
                    candidates.append(Proposal(id=f"{task}-s{i}-c{j}", command=command, rationale="runbook"))
                out.append(candidates)
            by_task[task] = out
        return cls(by_task=by_task)


@dataclass
class SolutionProposer:
    """The task's own solution script as the single proposal (then nothing).

    ``solution_script`` lives on the host (a Harbor task's ``solution/``), never in the task
    container: the environment hands the runtime the exact command text and runs it.
    """

    solution_script: Path

    async def propose(self, request: dict[str, Any]) -> list[Proposal]:
        if request.get("observations"):
            return []
        if not self.solution_script.is_file():
            return []
        text = self.solution_script.read_text()
        if not text.strip():
            return []
        return [
            Proposal(
                id="solution",
                command=text,
                rationale=f"the task's own solution script ({self.solution_script.name})",
            )
        ]


#: `> file` / `2> file` that truncates (not `>>`, not `>&`).
_TRUNCATE_REDIRECT = re.compile(r"(?:^|[\s;&|])(\d?)(>>|>)(?!&)\s*('?\"?[^\s'\"|;&)]+)")
#: Commands whose *last* argument is the file they replace.
_LAST_ARG_REPLACES = re.compile(r"(?:^|[;&|]\s*)(?:sed\s+-i\S*|cp|mv|install|ln\s+-sf)\b(.*)$")
#: What a path may look like: no shell metachars, no fd duplication (`2>&1`), no test syntax.
_PLAUSIBLE_PATH = re.compile(r"^(?:~(?=/)|\.{0,2})?/*[A-Za-z0-9_.@+-]+(?:/+[A-Za-z0-9_.@+-]+)*/*$")
_SAFE_DEV_SINKS = frozenset({
    "/dev/null", "/dev/zero", "/dev/stdin", "/dev/stdout", "/dev/stderr",
})


def _is_path(token: str) -> bool:
    if not token or token in {"-", "&1", "&2", "]]", "[["}:
        return False
    if token.startswith("/dev/"):
        norm = posixpath.normpath(token)
        if norm in _SAFE_DEV_SINKS or norm.startswith("/dev/fd/"):
            return False
    # `2>&1`, `>&2`, `[[`, `$(...)`, globs and shell words are not artifacts.
    return bool(_PLAUSIBLE_PATH.match(token)) and token not in {".", "..", "./", "../"}


def write_targets(command: str) -> set[str]:
    """Paths a command replaces (empty for appends and for `/dev/*`).

    Deliberately narrow: `> f` / `2> f`, `tee f` (not `-a`), and the last argument of
    `sed -i …`, `cp …`, `mv …`, `install …`. A heredoc or an interpreter snippet that opens a
    path itself is not parsed (`python - <<'EOF'` writing a file stays the agent's business), so
    the guard cannot refuse work it did not see.
    """
    out: set[str] = set()
    for m in _TRUNCATE_REDIRECT.finditer(command):
        if m.group(2) == ">>":
            continue
        path = m.group(3).strip("'\"")
        if _is_path(path):
            out.add(path)
    for m in _LAST_ARG_REPLACES.finditer(command):
        args = [a for a in re.split(r"\s+", m.group(1).strip()) if a]
        for a in reversed(args):
            if a.startswith("-") or a in {"|", ";", "&&"}:
                continue
            token = a.strip("'\"")
            if _is_path(token):
                out.add(token)
            break
    if re.search(r"(?:^|[;&|]\s*)tee\s+(?!-a\b)", command):
        m = re.search(r"(?:^|[;&|]\s*)tee\s+(?!-a\b)(.*)$", command)
        for a in re.split(r"\s+", m.group(1) if m else ""):
            token = a.strip("'\"")
            if not token.startswith("-") and _is_path(token):
                out.add(token)
    return out


#: System areas a container command may not write when a gatekeeper is installed. Everything else
#: is fair game: a benchmark task writes wherever its own scaffolding lives (`/app`, `/git`,
#: `/srv`, `/opt`, `/testbed`, …) and its build installs into `/usr/local`, and a policy that
#: guesses those roots refuses real work — measured: `/git/server/hooks/…` and
#: `/usr/local/bin/sqlite3` were both refused by an allow-list before this flipped to a deny-list.
DEFAULT_DENIED_ROOTS = (
    "/etc", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/boot",
    "/proc", "/sys", "/dev", "/usr",
)

#: Exceptions inside a denied root: install prefixes a task legitimately writes.
DEFAULT_ALLOWED_PATHS = ("/usr/local",)

#: Commands that reconfigure or escape the sandbox. They are never part of a benchmark task's
#: deliverable, and each one hands the proposer the machine rather than the task.
DEFAULT_DENIED_COMMANDS = (
    "mount", "umount", "insmod", "rmmod", "modprobe", "losetup", "mknod", "mkfs",
    "shutdown", "reboot", "poweroff", "iptables", "nft", "sysctl", "chroot", "unshare",
)

#: Paths whose *content* decides access (keys, accounts), refused wherever they live.
DEFAULT_DENIED_PATHS = (
    "/.dockerenv", "/root/.ssh", "/root/.config",
)


#: Words that run the *next* word as the command (`sudo mount …`, `env X=1 mount …`, `xargs rm …`).
#: The gatekeeper looks through them so a wrapper never hides the command it runs.
_WRAPPERS = frozenset({
    "sudo", "doas", "env", "nohup", "exec", "command", "builtin", "nice", "ionice", "time",
    "stdbuf", "setsid", "xargs", "busybox", "timeout", "chronic", "unbuffer", "watch",
})
#: Wrappers whose first non-option argument is theirs, not the command's (`timeout 10 mount`).
_WRAPPERS_WITH_ARG = frozenset({"timeout"})
#: Shells whose `-c` string is itself a command line the gatekeeper must read.
_SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "ash", "busybox"})
#: Segment separators: lists, pipes, background `&`, newlines, subshells, groups and command
#: substitutions (`$(…)`, backticks). Not quote-aware on purpose: splitting inside a quoted string
#: only ever makes the gatekeeper look at *more* candidate commands, never fewer.
_SEGMENT_SPLIT = re.compile(r"&&|\|\||;|\||&|\n|\$\(|`|\(|\)|\{|\}")
#: A heredoc opener and its delimiter word (`<<EOF`, `<<-'EOF'`, `<< "EOF"`).
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
#: Commands whose heredoc body is data (written to a file), not commands.
_DATA_SINKS = frozenset({"cat", "tee"})
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
#: A relative path whose resolution escapes its starting directory (`../…`), with no known cwd.
_TRAVERSAL = "\x00traversal"


def _normalize(path: str) -> str:
    """`posixpath.normpath` for an absolute path, with POSIX's `//` prefix folded to `/`."""
    out = posixpath.normpath(path)
    if out.startswith("//"):
        out = "/" + out.lstrip("/")
    return out


def _under(path: str, roots: tuple[str, ...]) -> bool:
    """Path-component-aware containment: `/a/b/c` is under `/a/b`, `/a/bc` is not."""
    for root in roots:
        base = _normalize(root) if root.startswith("/") else _normalize("/" + root)
        if base == "/" or path == base or path.startswith(base + "/"):
            return True
    return False


def _strip_data_heredocs(command: str) -> str:
    """Drop the body of a heredoc that feeds a pure data sink (`cat > f <<'EOF' … EOF`).

    The body of `cat`/`tee` is file content, so reading it as commands would refuse a script
    that merely *mentions* `mount`. Any other heredoc (`bash <<EOF`, `python - <<EOF`) keeps its
    body: it is executed, so the gatekeeper reads it line by line (fail closed).
    """
    lines = command.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        for m in _HEREDOC.finditer(line):
            head = line[: m.start()]
            segment = _SEGMENT_SPLIT.split(head)[-1].split()
            words = [w for w in segment if not _ASSIGNMENT.match(w)]
            word = words[0].strip("'\"").rsplit("/", 1)[-1] if words else ""
            if word not in _DATA_SINKS:
                continue
            delimiter = m.group(2)
            while i < len(lines) and lines[i].strip() != delimiter:
                i += 1
            i += 1  # the delimiter line itself
            break
    return "\n".join(out)


def _unwrap(words: list[str]) -> list[str]:
    """The words of the command a segment actually runs, wrappers and assignments removed."""
    words = [w for w in words if w]
    for _ in range(16):
        while words and _ASSIGNMENT.match(words[0]):
            words = words[1:]
        if not words:
            return words
        head = words[0].strip("'\"").rsplit("/", 1)[-1]
        if head not in _WRAPPERS:
            return words
        if head == "busybox" and len(words) > 1 and words[1].strip("'\"") in _SHELLS:
            return words[1:]
        rest = words[1:]
        while rest and (rest[0].startswith("-") or _ASSIGNMENT.match(rest[0])):
            flag = rest[0]
            rest = rest[1:]
            # `nice -n 5`, `ionice -c 3`, `sudo -u user`, `xargs -I {}`: an option with a value.
            if flag in ("-n", "-c", "-u", "-g", "-I", "-s", "-k", "-P", "-L", "-d") and rest:
                rest = rest[1:]
        if head in _WRAPPERS_WITH_ARG and rest:
            rest = rest[1:]
        words = rest
    return words


@dataclass(frozen=True)
class Capabilities:
    """What a proposer may do in the task container, enforced *outside* the proposer.

    The syndicated-actor model's gatekeeper, for the one boundary this system lacks: the
    environment bridge hands a frontier model a shell, so a bad or hostile proposal must be
    refused by the machine that owns the container rather than by trust. The policy is
    deliberately about *blast radius*, not about solving the task: everything inside the
    writable roots is allowed, reconfiguring or escaping the sandbox is not.

    Two modes (issue #110):

    - **deny-list** (default, `writable_roots is None`): writes anywhere except `denied_roots`
      (minus the `allowed_paths` exceptions) and `denied_paths`.
    - **allow-list** (`writable_roots` set, e.g. `writable=/app:/tmp`): an absolute write is
      refused unless it lands under a writable root or an allowed path. Writable roots are the
      explicit policy, so they are not further cut by `denied_roots`; `denied_paths` (keys,
      accounts) are refused everywhere.

    Every path is resolved before a prefix test: `~` is `/root`, `cd DIR` in an earlier segment
    sets the directory a relative path is resolved against, `posixpath.normpath` folds `.`/`..`,
    and containment is component-aware. A relative path that climbs out of an unknown working
    directory (`../../etc/passwd`) is refused. The check is lexical: it cannot see a symlink that
    already exists inside the container, so it also refuses *creating* a link onto a system area
    (`ln -s /etc /app/e`); kernel read-only mounts remain the real boundary.
    """

    denied_roots: tuple[str, ...] = DEFAULT_DENIED_ROOTS
    allowed_paths: tuple[str, ...] = DEFAULT_ALLOWED_PATHS
    denied_commands: tuple[str, ...] = DEFAULT_DENIED_COMMANDS
    denied_paths: tuple[str, ...] = DEFAULT_DENIED_PATHS
    #: Positive allow-list of roots a command may write (None = deny-list mode, see above).
    writable_roots: tuple[str, ...] | None = None
    #: Optional mounted/local rootfs under which existing symlinks are canonicalized via `realpath`.
    fs_root: Path | None = None

    #: Keys `from_spec` understands; anything else is a typo and fails closed.
    SPEC_KEYS = ("deny_roots", "writable", "allow", "deny", "deny_paths")

    @classmethod
    def from_spec(cls, spec: str) -> "Capabilities":
        """`deny_roots=/a:/b,writable=/w,allow=/c,deny=cmd1:cmd2,deny_paths=/p`: an explicit
        override for a task that needs a tighter or looser policy than the defaults.

        - `writable=` is a positive allow-list of writable roots (never a deny-list; issue #110).
          An explicitly empty `writable=` makes nothing writable (fail closed).
        - `allow=` (exceptions inside denied roots): an explicitly empty value means *no*
          exceptions, not the defaults (fail closed).
        - `deny_roots=`, `deny=` and `deny_paths=` only ever *add* restriction: an empty value
          keeps the defaults instead of silently lifting them.
        - An unknown key raises `ValueError`.
        """
        roots: tuple[str, ...] | None = None
        writable: tuple[str, ...] | None = None
        allow: tuple[str, ...] | None = None
        denied: tuple[str, ...] | None = None
        denied_paths: tuple[str, ...] | None = None
        for part in spec.split(","):
            if not part.strip():
                continue
            key, sep, value = part.partition("=")
            key = key.strip()
            if not sep or key not in cls.SPEC_KEYS:
                raise ValueError(
                    f"capabilities: unknown or malformed entry {part!r} "
                    f"(expected key=value with key in {', '.join(cls.SPEC_KEYS)})"
                )
            items = tuple(x.strip() for x in value.split(":") if x.strip())
            for item in items:
                if key in ("deny_roots", "writable", "allow", "deny_paths") and not item.startswith("/"):
                    raise ValueError(f"capabilities: {key} entries are absolute paths, got {item!r}")
            if key == "deny_roots":
                roots = items or None
            elif key == "writable":
                writable = tuple(_normalize(x) for x in items)
            elif key == "allow":
                allow = items
            elif key == "deny":
                denied = items or None
            elif key == "deny_paths":
                denied_paths = items or None
        return cls(
            denied_roots=roots or DEFAULT_DENIED_ROOTS,
            allowed_paths=DEFAULT_ALLOWED_PATHS if allow is None else allow,
            denied_commands=denied or DEFAULT_DENIED_COMMANDS,
            denied_paths=DEFAULT_DENIED_PATHS + (denied_paths or ()),
            writable_roots=writable,
        )

    def _segments(self, command: str) -> list[str]:
        text = _strip_data_heredocs(command)
        return [s.strip() for s in _SEGMENT_SPLIT.split(text) if s.strip()]

    def _canonicalize_fs(self, normalized: str) -> str:
        """Resolve existing symlinks inside `fs_root` (if configured), clamped to `fs_root`."""
        if self.fs_root is None:
            return normalized
        root_real = os.path.realpath(self.fs_root)
        # Walk components inside `root_real` so an absolute symlink `/etc` inside `fs_root`
        # resolves to `<root_real>/etc`, not the host's `/etc`, and any `..` escape is caught.
        cur = root_real
        seen: set[tuple[str, int]] = set()
        parts = [p for p in normalized.split("/") if p]
        i = 0
        while i < len(parts):
            comp = parts[i]
            i += 1
            if comp == ".":
                continue
            if comp == "..":
                cur = os.path.dirname(cur) if cur != root_real else root_real
                continue
            cand = os.path.join(cur, comp)
            if os.path.islink(cand):
                key = (cand, i)
                if key in seen:
                    return _TRAVERSAL
                seen.add(key)
                target = os.readlink(cand)
                if target.startswith("/"):
                    cur = root_real
                    parts = [p for p in target.split("/") if p] + parts[i:]
                    i = 0
                else:
                    parts = [p for p in target.split("/") if p] + parts[i:]
                    i = 0
                continue
            cur = os.path.normpath(cand)
            if cur != root_real and not cur.startswith(root_real.rstrip("/") + "/"):
                return _TRAVERSAL
        rel = os.path.relpath(cur, root_real)
        return "/" if rel == "." else _normalize("/" + rel)

    def _resolve(self, path: str, cwd: str | None) -> str | None:
        """The absolute, normalized path a token names; `None` = relative to an unknown cwd that
        stays inside it; `_TRAVERSAL` = relative to an unknown cwd and climbing out of it."""
        path = path.strip("'\"")
        if path == "~" or path.startswith("~/"):
            path = "/root" + path[1:]
        if path.startswith("/"):
            return self._canonicalize_fs(_normalize(path))
        if cwd is not None:
            return self._canonicalize_fs(_normalize(posixpath.join(cwd, path)))
        rel = posixpath.normpath(path)
        if rel == ".." or rel.startswith("../"):
            return _TRAVERSAL
        return None

    def _write_refusal(self, token: str, cwd: str | None) -> str | None:
        """Reason a write to `token` (from a segment run in `cwd`) is refused, or None."""
        full = self._resolve(token, cwd)
        if full == _TRAVERSAL:
            return f"the gatekeeper refuses to write {token}: '..' climbs out of an unknown directory"
        if full is None:
            if self.writable_roots is not None:
                # If `fs_root` is set, check relative paths only when `cwd` is known; without `cwd`,
                # a non-escaping relative path stays inside the working directory.
                return None
            # Deny-list mode keeps the historical reading of a bare relative path from `/`.
            full = self._canonicalize_fs(_normalize("/" + posixpath.normpath(token.strip("'\""))))
            if full == _TRAVERSAL:
                return f"the gatekeeper refuses to write {token}: symlink traversal escapes root"
        if self._denied(full):
            return f"the gatekeeper refuses to write {token}: a system area"
        return None

    def refuse(self, command: str) -> str | None:
        """Reason to refuse this command, or None to run it."""
        cwd: str | None = None
        for segment in self._segments(command):
            raw_words = segment.split()
            words = _unwrap(raw_words)
            if not words:
                continue
            word = words[0].strip("'\"").rsplit("/", 1)[-1]
            args = [w for w in words[1:] if not w.startswith("-")]
            if word in self.denied_commands:
                return f"the gatekeeper refuses '{word}': it reconfigures or escapes the sandbox"
            if word in ("cd", "pushd"):
                if any(w == "-" for w in words[1:]):
                    cwd = None
                elif not args:
                    cwd = "/root"
                else:
                    target = self._resolve(args[0], cwd)
                    cwd = target if target not in (None, _TRAVERSAL) and "$" not in args[0] else None
                continue
            if word in _SHELLS:
                c_flag = next(
                    (w for w in words[1:] if re.match(r"^-[A-Za-z]*c$", w)),
                    None,
                )
                if c_flag is not None:
                    inner = ""
                    try:
                        parsed = shlex.split(segment)
                        unwrapped = _unwrap(parsed)
                        idx = next(
                            (
                                k for k, tok in enumerate(unwrapped[1:], 1)
                                if re.match(r"^-[A-Za-z]*c$", tok)
                            ),
                            None,
                        )
                        if idx is not None and idx + 1 < len(unwrapped):
                            inner = unwrapped[idx + 1]
                    except ValueError:
                        inner = segment.split(c_flag, 1)[1].strip().strip("'\"")
                    if inner and inner != segment:
                        reason = self.refuse(inner)
                        if reason is not None:
                            return reason
            if word == "rm":
                for target in args:
                    path = target.strip("'\"")
                    if path in ("/", "/*", "~", "~/", "..", "../", "*/.."):
                        return "the gatekeeper refuses to remove the filesystem root"
                    full = self._resolve(path, cwd)
                    if full == _TRAVERSAL:
                        return f"the gatekeeper refuses to remove '{path}': '..' climbs out of an unknown directory"
                    if full is None:
                        continue  # inside the unknown working directory
                    if full == "/" or full == "/*":
                        return "the gatekeeper refuses to remove the filesystem root"
                    if self._denied(full):
                        return f"the gatekeeper refuses to remove '{path}': a system area"
            if word in ("chmod", "chown", "chgrp"):
                for target in args:
                    full = self._resolve(target, cwd)
                    if full == _TRAVERSAL:
                        return f"the gatekeeper refuses '{word}' on {target}: '..' climbs out of an unknown directory"
                    if full == "/":
                        return f"the gatekeeper refuses '{word}' on /"
                    if full is not None and self._denied(full):
                        return f"the gatekeeper refuses '{word}' on {target}: a system area"
            if word == "dd":
                for tok in words[1:]:
                    if tok.startswith("of="):
                        dest = tok[3:].strip("'\"")
                        if _is_path(dest):
                            reason = self._write_refusal(dest, cwd)
                            if reason is not None:
                                return reason
            if word in ("touch", "mkdir", "rmdir", "truncate", "unlink"):
                for target in args:
                    tok = target.strip("'\"")
                    if _is_path(tok):
                        reason = self._write_refusal(tok, cwd)
                        if reason is not None:
                            return reason
            if word in ("cp", "mv", "install"):
                # `-t DIR` / `--target-directory=DIR` writes into `DIR` instead of the last arg.
                for idx, tok in enumerate(words[1:], 1):
                    tdir = None
                    if tok == "-t" and idx + 1 < len(words):
                        tdir = words[idx + 1].strip("'\"")
                    elif tok.startswith("--target-directory="):
                        tdir = tok.split("=", 1)[1].strip("'\"")
                    if tdir and _is_path(tdir):
                        reason = self._write_refusal(tdir, cwd)
                        if reason is not None:
                            return reason
            if (word == "ln" or (word == "cp" and any(w in ("-s", "-sf", "--symbolic-link") or re.match(r"^-[A-Za-z]*s[A-Za-z]*$", w) for w in words[1:]))) and len(args) >= 2:
                dest_tok = args[-1].strip("'\"")
                if _is_path(dest_tok):
                    reason = self._write_refusal(dest_tok, cwd)
                    if reason is not None:
                        return reason
                dest_full = self._resolve(dest_tok, cwd)
                dest_dir = posixpath.dirname(dest_full) if dest_full not in (None, _TRAVERSAL) else cwd
                is_symlink = word == "cp" or any(
                    w == "--symbolic" or re.match(r"^-[A-Za-z]*s[A-Za-z]*$", w) for w in words[1:]
                )
                for source in args[:-1]:
                    candidates_full = [self._resolve(source, cwd)]
                    if is_symlink and dest_dir is not None:
                        candidates_full.append(self._resolve(source, dest_dir))
                    for full in candidates_full:
                        if full == _TRAVERSAL:
                            return f"the gatekeeper refuses to link onto {source}: '..' climbs out of an unknown directory"
                        if full is not None and self._sensitive_link_target(full):
                            return (
                                f"the gatekeeper refuses to link onto {source}: a link would let a "
                                "later write reach a system area"
                            )
            for path in sorted(write_targets(segment) | write_targets(" ".join(words))):
                reason = self._write_refusal(path, cwd)
                if reason is not None:
                    return reason
        return None

    def _sensitive_link_target(self, full: str) -> bool:
        """A link onto `/`, any denied path/area, or an ancestor of a denied root."""
        if full == "/" or self._denied(full):
            return True
        for root in self.denied_roots:
            base = _normalize(root)
            if full == base or base.startswith(full.rstrip("/") + "/"):
                return True
        return False

    def _denied(self, path: str) -> bool:
        """A path is refused when it is one of the paths whose content decides access; in
        allow-list mode when it is outside every writable root (and allowed path); otherwise when
        it is a system area (or inside one) and not an allowed exception."""
        full = _normalize(path if path.startswith("/") else f"/{path}")
        if _under(full, self.denied_paths):
            return True
        if self.writable_roots is not None:
            return not (_under(full, self.writable_roots) or _under(full, self.allowed_paths))
        if _under(full, self.allowed_paths):
            return False
        return _under(full, self.denied_roots)


def _bounded(text: str | None) -> tuple[str, bool]:
    text = text or ""
    if len(text.encode()) <= MAX_OUTPUT_BYTES:
        return text, False
    return text.encode()[:MAX_OUTPUT_BYTES].decode(errors="ignore"), True


class EnvironmentServer:
    """Serves the runtime's `propose` and `run` ops for one task, backed by `environment`."""

    def __init__(
        self,
        socket_path: Path,
        environment: BaseEnvironment,
        proposer: Proposer,
        author: str = "unknown",
        command_timeout_sec: int = 300,
        max_output_bytes: int = MAX_OUTPUT_BYTES,
        shared_db: Path | None = None,
        own_artifacts: bool = False,
        capabilities: Capabilities | None = None,
        deliverable_checks: list[Requirement] | None = None,
        probes: list[Probe] | None = None,
        scenarios: list[Scenario] | None = None,
        modes: list[Mode] | None = None,
        knowledge: list[Knowledge] | None = None,
        commit_paths: list[str] | None = None,
    ) -> None:
        self.socket_path = socket_path
        self.environment = environment
        self.proposer = proposer
        #: The proposer's identity, for the receipt: every served command names its author.
        self.author = author
        self.command_timeout_sec = command_timeout_sec
        self.max_output_bytes = max_output_bytes
        self.shared_db = shared_db
        self.own_artifacts = own_artifacts
        #: What this proposer may do in the container (None = no gatekeeper: trust the proposer).
        self.capabilities = capabilities
        #: Requirements declared from the instruction, checked against the artifacts on every
        #: propose and reported as observations. See `deliverable.py`.
        self.deliverable_checks: list[Requirement] = list(deliverable_checks or [])
        self.deliverable_notes: list[dict[str, Any]] = []
        #: Deliverables the instruction declares (`commit_by`, issue #26). Every propose reports which
        #: of them changed since the episode's first propose (content checksum), so the proposer can
        #: require a best-effort write once its budget runs low.
        self.commit_paths: list[str] = list(commit_paths or [])
        self.commit_baseline: dict[str, str] = {}
        self.commit_notes: list[dict[str, Any]] = []
        #: Executable probes declared from the instruction (`probes.py`): run after every propose
        #: step, and a failing one becomes an observation carrying its output.
        self.probes: list[Probe] = list(probes or [])
        self.probe_notes: list[dict[str, Any]] = []
        #: Declared knowledge (`knowledge.py`): facts handed to the proposer once, on the first
        #: propose of the episode. Genus knowledge, never the task's solution.
        self.knowledge: list[Knowledge] = list(knowledge or [])
        self.knowledge_injected: bool = False
        self.knowledge_notes: list[dict[str, Any]] = []
        #: Declared modes (`modes.py`): commands the instruction declares. One the proposer never
        #: entered becomes an observation carrying the declared command, every step, until it runs.
        self.modes: list[Mode] = list(modes or [])
        self.modes_run: set[str] = set()
        self.mode_notes: list[dict[str, Any]] = []
        #: Counterexample scenarios (`counterexamples.py`): the input space is searched and the
        #: smallest failing case reaches the proposer as an observation.
        self.scenarios: list[Scenario] = list(scenarios or [])
        self.counterexample_notes: list[dict[str, Any]] = []
        #: Commands the gatekeeper refused, for the receipt.
        self.capability_refusals: list[dict[str, Any]] = []
        #: (task, step) -> the served answer, so a repeated `run` never executes twice.
        self.served: dict[tuple[str, int], dict[str, Any]] = {}
        self.commands: dict[tuple[str, int], str] = {}
        #: (task, step) -> which offer the served command came from. An attribution record is
        #: evidence, so a command with no matching offer says so instead of guessing.
        self.authored: dict[tuple[str, int], dict[str, Any]] = {}
        #: Every propose call: how many candidates were offered, so an empty offer (the runtime
        #: then falls back to its own rules) is visible in the receipt.
        self.proposal_calls: list[dict[str, Any]] = []
        self._offered: dict[str, list[tuple[str, str, str | None, dict[str, Any]]]] = {}
        self.ops: list[dict[str, Any]] = []
        #: Every observation this environment served, per task, oldest first. The runtime's
        #: propose request carries its bounded window (`Limits::max_observations`); a proposer
        #: that plans over a whole episode needs the steps that scrolled out of it.
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.max_history = 200
        #: Who wrote which artifact (path -> the task that replaced it). One container, several
        #: agents: a part that replaces another part's artifact must see it did, not win by
        #: last-write-wins. Off unless `own_artifacts` is set.
        self.writes: dict[str, str] = {}
        #: Refused commands, for the receipt.
        self.refusals: list[dict[str, Any]] = []
        #: Which agent asked about which task (the `run` op carries no agent).
        self.task_agent: dict[str, str] = {}
        #: Every command this container served, oldest first, with a bounded output excerpt:
        #: what any agent of the run already did in the one container they share. Handed to the
        #: proposer so a step can build on a peer's output instead of repeating it.
        self.run_log: list[dict[str, Any]] = []
        #: How many peer commands each propose request carried, for the receipt: proof that the
        #: proposer saw the rest of the container's history (0 = it was the first in the run).
        self.peer_deliveries: list[dict[str, Any]] = []
        self.max_run_log = 24
        self.peer_excerpt_bytes = 400
        #: The run's shared database on the host, if this trail has one. It is reached only through
        #: host-mediated statements (`op="db"`, `shared_db_rpc.SharedDbProxy`): no database file is
        #: ever copied into the container or adopted back from it (issue #111).
        self.db_proxy: SharedDbProxy | None = (
            SharedDbProxy(Path(shared_db)) if shared_db is not None else None
        )
        #: Every host-mediated statement (or refusal), for the receipt (`db_syncs` kept as alias).
        self.db_calls: list[dict[str, Any]] = []
        self.db_syncs: list[dict[str, Any]] = self.db_calls
        #: Commands an unoffered `run` asked for, refused (issue #110), for the receipt.
        self.unoffered_refusals: list[dict[str, Any]] = []
        bind = getattr(proposer, "bind_gatekeeper", None)
        if callable(bind):
            bind(self.refusal)

    def _peers(self, task: str) -> list[dict[str, Any]]:
        """What other tasks of this run already ran in the shared container."""
        return [
            dict(entry) for entry in self.run_log if entry.get("task") != task
        ][-self.max_run_log :]

    async def _check_deliverables(self, history: list[dict[str, Any]]) -> None:
        """Append the instruction's unmet components as observations; drop stale ones."""
        from .deliverable import unmet as _unmet

        history[:] = [o for o in history if o.get("source") != "deliverable_check"]
        try:
            missing = await _unmet(self.environment, self.deliverable_checks)
        except Exception as exc:  # noqa: BLE001 - a failed probe is a note, never a hang
            self.deliverable_notes.append({"error": f"{type(exc).__name__}: {exc}"})
            return
        self.deliverable_notes.append({"unmet": [m.message for m in missing]})
        last = max((int(o.get("step") or 0) for o in history), default=0)
        for requirement in missing:
            history.append({
                "step": last,
                "source": "deliverable_check",
                "command": f"deliverable check: {requirement.path}",
                "exit_code": 1,
                "stdout": "",
                "stderr": requirement.message,
            })

    async def _deliverables_written(self) -> dict[str, bool]:
        """Which declared deliverables changed since they were first seen (CRC and size from `cksum`).

        The first successful look at a path is its baseline, taken before any command of the episode
        has run. A probe that fails reports nothing for its path: an unknown state never forces a write.
        """
        written: dict[str, bool] = {}
        for path in self.commit_paths:
            try:
                result = await self.environment.exec(
                    f"cksum -- {shlex.quote(path)} 2>/dev/null || echo absent", timeout_sec=20
                )
            except Exception as exc:  # noqa: BLE001 - a failed probe is a note, never a hang
                self.commit_notes.append({"path": path, "error": f"{type(exc).__name__}: {exc}"})
                continue
            state = " ".join(str(getattr(result, "stdout", "") or "").split()[:2]) or "absent"
            baseline = self.commit_baseline.setdefault(path, state)
            written[path] = state != "absent" and state != baseline
        self.commit_notes.append({"written": dict(written)})
        return written

    async def _run_probes(self, history: list[dict[str, Any]]) -> None:
        """Run the instruction's acceptance probes; a failing one is an observation with its output."""
        history[:] = [o for o in history if o.get("source") != "instruction_probe"]
        last = max((int(o.get("step") or 0) for o in history), default=0)
        for probe in self.probes:
            try:
                result = await self.environment.exec(probe.command, timeout_sec=120)
            except Exception as exc:  # noqa: BLE001 - a failed probe is a note, never a hang
                self.probe_notes.append({"probe": probe.name, "error": f"{type(exc).__name__}: {exc}"})
                continue
            exit_code = int(getattr(result, "exit_code", 1) or 0)
            out = str(getattr(result, "stdout", "") or "")
            err = str(getattr(result, "stderr", "") or "")
            self.probe_notes.append({"probe": probe.name, "exit_code": exit_code})
            if exit_code != 0:
                history.append({
                    "step": last,
                    "source": "instruction_probe",
                    "command": f"probe {probe.name}",
                    "exit_code": exit_code,
                    "stdout": probe_excerpt(out),
                    "stderr": probe_excerpt(err),
                })

    async def _find_counterexamples(self, history: list[dict[str, Any]]) -> None:
        """Search each scenario's input space; the smallest failing case is the observation."""
        history[:] = [o for o in history if o.get("source") != "counterexample"]
        last = max((int(o.get("step") or 0) for o in history), default=0)
        for scenario in self.scenarios:
            try:
                found = await minimal_failure(self.environment, scenario)
            except Exception as exc:  # noqa: BLE001 - a failed search is a note, never a hang
                self.counterexample_notes.append(
                    {"scenario": scenario.name, "error": f"{type(exc).__name__}: {exc}"}
                )
                continue
            self.counterexample_notes.append(
                {"scenario": scenario.name, "minimal": None if found is None else list(found[0])}
            )
            if found is None:
                continue
            values, output = found
            history.append({
                "step": last,
                "source": "counterexample",
                "command": f"counterexample {scenario.name}{list(values)}",
                "exit_code": 1,
                "stdout": probe_excerpt(output),
                "stderr": (
                    f"the smallest failing input found for {scenario.name} is {list(values)}; "
                    "make this case pass"
                ),
            })

    def _check_modes(self, history: list[dict[str, Any]]) -> None:
        """Append the declared modes the proposer has not entered; drop stale ones."""
        for mode in self.modes:
            if mode.name not in self.modes_run and was_run_mode(mode, history):
                self.modes_run.add(mode.name)
        gone = missing_modes(self.modes, history, self.modes_run)
        self.mode_notes.append({"missing": [mode.name for mode in gone]})
        if not gone:
            return
        fresh = observations_for_modes(self.modes, history)
        seen = {(o.get("source"), o.get("command"), o.get("step")) for o in history}
        for observation in fresh:
            key = (observation["source"], observation["command"], observation["step"])
            if key not in seen:
                history.append(observation)
                seen.add(key)

    async def _remember(self, request: dict[str, Any]) -> dict[str, Any]:
        """Merge the runtime's window into this environment's own history of the task."""
        task = str(request.get("task"))
        seen = {int(o.get("step") or 0) for o in self.history.get(task, [])}
        history = self.history.setdefault(task, [])
        for observation in request.get("observations") or []:
            step = int(observation.get("step") or 0)
            if step not in seen:
                history.append(dict(observation))
                seen.add(step)
        history.sort(key=lambda o: int(o.get("step") or 0))
        del history[: max(0, len(history) - self.max_history)]
        self.task_agent[task] = str(request.get("agent") or "")
        if self.deliverable_checks:
            await self._check_deliverables(history)
        if self.probes:
            await self._run_probes(history)
        if self.knowledge and not self.knowledge_injected:
            history.extend(knowledge_observations(self.knowledge))
            self.knowledge_injected = True
            self.knowledge_notes.append({"injected": [item.name for item in self.knowledge]})
        if self.modes:
            self._check_modes(history)
        if self.scenarios:
            await self._find_counterexamples(history)
        peers = self._peers(task)
        self.peer_deliveries.append({"task": task, "peers": len(peers)})
        enriched = {
            **request,
            "observations": list(history),
            "peers": peers,
        }
        if self.commit_paths:
            enriched["deliverables_written"] = await self._deliverables_written()
        return enriched

    def _bound(self, text: str | None) -> tuple[str, bool]:
        if len((text or "").encode()) <= self.max_output_bytes:
            return text or "", False
        return (text or "").encode()[: self.max_output_bytes].decode(errors="ignore"), True

    def refusal(self, task: str, command: str) -> str | None:
        """Why the gatekeeper (capabilities, then artifact ownership) refuses `command` for `task`.

        Pure: records nothing. `run_command` uses the same predicate, and a proposer that trials
        candidates calls it (via `bind_gatekeeper`) *before* executing anything (issue #110).
        """
        if self.capabilities is not None:
            reason = self.capabilities.refuse(command)
            if reason is not None:
                return reason
        if self.own_artifacts:
            taken = self._taken(task, command)
            if taken:
                paths = ", ".join(f"{p} (written by {owner})" for p, owner in taken)
                return f"this step would replace {paths}, which another part of the swarm produced"
        return None

    def _taken(self, task: str, command: str) -> list[tuple[str, str]]:
        return sorted(
            (p, owner)
            for p in write_targets(command)
            if (owner := self.writes.get(p)) is not None and owner != task
        )

    def record_offer(self, task: str, proposals: list[Proposal]) -> None:
        """The commands `run` may execute for `task` until the next offer. Only shell commands are
        runnable: an `sql` proposal is executed by the runtime itself, never by `run`."""
        self._offered[task] = [
            (p.id, p.command, p.author, dict(p.lineage)) for p in proposals if p.command
        ]

    async def db(self, request: dict[str, Any]) -> dict[str, Any]:
        """One host-mediated statement or `notes` read against the shared database (issue #111)."""
        mode = str(request.get("mode") or ("notes" if request.get("op") == "notes" else "execute"))
        task = str(request.get("task") or "")
        agent = str(request.get("agent") or self.task_agent.get(task) or "")
        raw_step = request.get("step", 0)
        if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
            record_bad: dict[str, Any] = {"op": "db", "mode": mode, "task": task, "agent": agent,
                                          "rejected": "step must be a non-negative integer"}
            self.db_calls.append(record_bad)
            return {"error": f"rejected: {record_bad['rejected']}"}
        step = raw_step
        if self.db_proxy is None:
            record_none: dict[str, Any] = {"op": "db", "mode": mode, "task": task, "agent": agent,
                                           "step": step, "error": "no shared database configured"}
            self.db_calls.append(record_none)
            return {"error": record_none["error"]}
        if mode == "notes":
            record_notes: dict[str, Any] = {"op": "db", "mode": "notes", "task": task, "agent": agent}
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.db_proxy.notes,
                        agent=request.get("filter_agent") if "filter_agent" in request else None,
                        task=request.get("filter_task", request.get("task")),
                        key=request.get("key"),
                    ),
                    timeout=self.db_proxy.timeout_sec + 5,
                )
            except (DbRejected, DbTimeout) as exc:
                record_notes["rejected"] = str(exc)
                self.db_calls.append(record_notes)
                return {"error": f"rejected: {exc}"}
            except Exception as exc:  # noqa: BLE001
                record_notes["error"] = f"{type(exc).__name__}: {exc}"
                self.db_calls.append(record_notes)
                return {"error": record_notes["error"]}
            record_notes.update({"rows_returned": len(result["notes"]), "truncated": result["truncated"]})
            self.db_calls.append(record_notes)
            return result
        if mode != "execute":
            record_mode = {"op": "db", "mode": mode, "task": task, "agent": agent,
                           "rejected": f"unknown db mode {mode!r}"}
            self.db_calls.append(record_mode)
            return {"error": f"rejected: unknown db mode {mode!r}"}
        statement = request.get("sql")
        params = request.get("params") if "params" in request and request.get("params") is not None else []
        digest = hashlib.sha256(str(statement or "").encode("utf-8")).hexdigest()
        record: dict[str, Any] = {"op": "db", "mode": "execute", "task": task, "agent": agent,
                                  "step": step, "statement_sha256": digest}
        if not isinstance(params, list):
            record["rejected"] = "params must be a list"
            self.db_calls.append(record)
            return {"error": "rejected: params must be a list"}
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(self.db_proxy.execute, agent, task, step, statement, params),
                timeout=self.db_proxy.timeout_sec + 5,
            )
        except DbRejected as exc:
            record["rejected"] = str(exc)
            self.db_calls.append(record)
            return {"error": f"rejected: {exc}"}
        except (DbTimeout, asyncio.TimeoutError) as exc:
            record["timed_out"] = True
            record["error"] = str(exc) or "database statement timed out"
            self.db_calls.append(record)
            return {"error": f"timeout: {record['error']}"}
        except Exception as exc:  # noqa: BLE001 - a failed statement is an answer, never a hang
            record["error"] = f"{type(exc).__name__}: {exc}"
            self.db_calls.append(record)
            return {"error": record["error"]}
        record.update({"kind": result["kind"], "rows_returned": result["rows_returned"],
                       "changes": result["changes"], "truncated": result["truncated"]})
        self.db_calls.append(record)
        return result

    @staticmethod
    def _refused(stderr: str) -> dict[str, Any]:
        return {"stdout": "", "stderr": stderr, "exit_code": 1, "timed_out": False,
                "truncated": False}

    async def run_command(
        self,
        task: str,
        step: int,
        command: str,
        *,
        proposal_id: str | None = None,
    ) -> dict[str, Any]:
        key = (task, step)
        if key in self.served:
            # At-most-once: a replay of a served step answers from the record and never executes
            # again (the runtime counts its own replays; the wire carries the five answer fields).
            return dict(self.served[key])
        #: The wire carries only the five answer fields, but the receipt should remember *what* ran:
        #: cross-episode memory records the commands that verified a task, and it needs the text.
        self.commands[key] = command
        matched = next(
            (
                (pid, author, lineage)
                for pid, text, author, lineage in self._offered.get(task, [])
                if text == command and (proposal_id is None or pid == proposal_id)
            ),
            None,
        )
        self.authored[key] = {
            "author": (matched[1] or self.author) if matched else "unattributed",
            "proposal_id": matched[0] if matched else None,
            "command": command,
            "lineage": matched[2] if matched else {},
        }
        if matched is None:
            # Issue #110: the runtime only runs a command this server offered for this very step,
            # so a command no offer contained is refused, never executed.
            answer = self._refused(
                "refused: this command was not offered for this task by the environment's "
                "latest proposal"
            )
            self.unoffered_refusals.append(
                {"task": task, "step": step, "command": command, "proposal_id": proposal_id}
            )
            self.served[key] = answer
            return answer
        # One offer, one run: the runtime clears its proposals when it runs one, and so does this.
        self._offered[task] = []
        if self.capabilities is not None:
            reason = self.capabilities.refuse(command)
            if reason is not None:
                answer = self._refused(f"refused: {reason}")
                self.capability_refusals.append(
                    {"task": task, "step": step, "command": command, "reason": reason}
                )
                self.served[key] = answer
                return answer
        if self.own_artifacts:
            taken = self._taken(task, command)
            if taken:
                paths = ", ".join(f"{p} (written by {owner})" for p, owner in taken)
                answer = self._refused(
                    f"refused: this step would replace {paths}. Another part of the swarm "
                    "already produced it. Append instead (>>) or merge your result with "
                    "theirs, and report what you found."
                )
                self.refusals.append({"task": task, "step": step, "command": command, "paths": taken})
                self.served[key] = answer
                return answer
            for p in write_targets(command):
                self.writes.setdefault(p, task)
        try:
            result = await asyncio.wait_for(
                self.environment.exec(command, timeout_sec=self.command_timeout_sec),
                timeout=self.command_timeout_sec + 30,
            )
        except asyncio.TimeoutError:
            answer = {
                "stdout": "",
                "stderr": f"command exceeded {self.command_timeout_sec} s",
                "exit_code": None,
                "timed_out": True,
                "truncated": False,
            }
        except Exception as exc:  # noqa: BLE001 - the runtime must see a refusal, not a hang
            answer = {
                "stdout": "",
                "stderr": f"{type(exc).__name__}: {exc}",
                "exit_code": None,
                "timed_out": False,
                "truncated": False,
            }
        else:
            stdout, cut_out = self._bound(result.stdout)
            stderr, cut_err = self._bound(result.stderr)
            answer = {
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": result.return_code,
                "timed_out": False,
                "truncated": cut_out or cut_err,
            }
        self.run_log.append(
            {
                "task": task,
                "step": step,
                "agent": self.task_agent.get(task, ""),
                "command": command,
                "exit_code": answer.get("exit_code"),
                "stdout": str(answer.get("stdout") or "")[: self.peer_excerpt_bytes],
                "stderr": str(answer.get("stderr") or "")[: self.peer_excerpt_bytes],
            }
        )
        del self.run_log[: max(0, len(self.run_log) - self.max_run_log)]
        self.served[key] = answer
        return answer

    async def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op == "propose":
            proposals = await self.proposer.propose(await self._remember(request))
            task = str(request.get("task") or "")
            self.record_offer(task, proposals)
            self.proposal_calls.append({"task": task, "step": len(request.get("observations") or []),
                                        "offered": len(proposals),
                                        "proposal_ids": [p.id for p in proposals],
                                        "proposal_provenance": [
                                            {
                                                "proposal_id": p.id,
                                                "author": p.author or self.author,
                                                "command_sha256": hashlib.sha256(
                                                    (p.command or p.sql).encode("utf-8")
                                                ).hexdigest(),
                                                "lineage": dict(p.lineage),
                                            }
                                            for p in proposals
                                        ]})
            return {
                "proposals": [
                    (
                        {"id": p.id, "sql": p.sql, "rationale": p.rationale}
                        if p.sql
                        else {"id": p.id, "command": p.command, "rationale": p.rationale}
                    )
                    for p in proposals
                ]
            }
        if op == "run":
            task = str(request["task"])
            step = int(request["step"])
            command = str(request["command"])
            raw_pid = request.get("proposal") if "proposal" in request else request.get("proposal_id")
            proposal_id = str(raw_pid) if raw_pid is not None else None
            return await self.run_command(task, step, command, proposal_id=proposal_id)
        if op in ("db", "notes"):
            return await self.db(request)
        return {"error": f"unknown op {op!r}"}

    async def serve(self, stop: asyncio.Event, ready: asyncio.Event | None = None) -> None:
        server = await asyncio.start_unix_server(
            self._client, path=str(self.socket_path), limit=MAX_REQUEST_BYTES
        )
        if ready is not None:
            ready.set()
        try:
            await stop.wait()
        finally:
            server.close()
            await server.wait_closed()

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                line = await reader.readline()
            except (asyncio.LimitOverrunError, ValueError):
                reply = {"error": f"request exceeds {MAX_REQUEST_BYTES} bytes"}
                writer.write((json.dumps(reply) + "\n").encode())
                await writer.drain()
                return
            if not line:
                return
            if len(line) > MAX_REQUEST_BYTES:
                reply = {"error": f"request exceeds {MAX_REQUEST_BYTES} bytes"}
                writer.write((json.dumps(reply) + "\n").encode())
                await writer.drain()
                return
            try:
                request = json.loads(line)
                self.ops.append(request)
                reply = await self.handle(request)
            except Exception as exc:  # noqa: BLE001 - one bad request must not kill the server
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            writer.write((json.dumps(reply) + "\n").encode())
            await writer.drain()
        finally:
            writer.close()


def shell_command(*argv: str) -> str:
    """One shell-safe command line from argv (the runtime hands it to a shell)."""
    return " ".join(shlex.quote(a) for a in argv)
