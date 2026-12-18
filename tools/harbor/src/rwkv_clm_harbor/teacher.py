"""Teacher proposer: a frontier model (subscription OAuth, never API keys) proposes the next
shell command from the task instruction and what has been observed so far.

This is the honest way to ask "can this pipeline score on a real benchmark?" while the
swarm has no proposal competence of its own: a competent proposer supplies candidates, the
Rust runtime and the swarm's selection chain decide which one runs. The teacher **never
reads the task's solution**: its prompt is the instruction plus the observation history.

Calls go through the repository's one guarded bridge
(``python -m rwkv_clm_adapter.teach.omp_bridge``; ``python/src/rwkv_clm_adapter/teach/omp.py``
holds the subscription guard), so quotas, credential checks and the JSON contract live in
exactly one implementation (skill ``omp-subscription-teacher-calls``).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .proposal_prompt import render_proposal_prompt
from .terminal import CONTAINER_DB, Proposal

#: Rust-side bound on one command (`Limits::max_command_bytes`).
MAX_COMMAND_BYTES = 2048
#: Rust-side bound on one statement (`shared_db::DEFAULT_MAX_DB_STATEMENT_BYTES`, 4096); a
#: proposal that long would be refused, so the proposer itself stays well under it.
MAX_STATEMENT_BYTES = 2048
#: The runtime offers at most `Limits::max_proposals` (8); a teacher needs far fewer.
MAX_CANDIDATES = 3
SYSTEM = """You drive one Linux container through exactly one shell command per step and \
nothing else. You cannot open files interactively, you cannot ask questions, and every \
answer is checked by the task's own hidden tests. Work from what the shell prints.

Environment facts you may rely on: it is a Linux container with bash; a repository task's \
checkout is usually /testbed (some tasks use /app); the hidden tests are the repository's \
own test suite, so find the relevant tests with grep, run them to see the failure, then \
fix the code and run them again. A step may take minutes (installs, builds, test runs).

Answer with ONE strict JSON object and no prose:
{"commands": [{"command": "<one shell command line>", "rationale": "<why, one sentence>"}],
 "done": false}

Rules:
- At most 3 commands, best first. Each is one shell command line (no heredocs spanning
  interactive prompts, no editors); keep it under %d bytes.
- Any file you must change, you write with a single command (`printf`, `cat > file <<'EOF'`,
  `python - <<'EOF'`, `sed -i`, `git apply`).
- Build on the observations: do not repeat a command that already succeeded the same way.
- Set "done": true (with an empty "commands" list) only when the task's deliverable is
  complete and verified by a command you ran.
- If the task asks for *all* (or every) matching value, enumerate all of them and write them
  all to the deliverable: stopping at the first one is a failed task. Check the wording: "all",
  "every", "each", "list", "the moves" are plural demands.
- No commentary outside the JSON.""" % (MAX_COMMAND_BYTES - 64)


INSTALL_GUIDANCE = """

Dependencies: when a tool, library or language package is missing, reach for the \
distribution's own package first (on Debian/Ubuntu: `apt-get install -y` with names like \
`r-cran-<pkg>`, `python3-<pkg>`, `lib<pkg>-dev`) and only then build from source. Source \
installs of R/CRAN packages, Python wheels from source and Rust crates routinely fail on a \
missing compiler or a native dependency; the distro package is the same library without the \
build. Try the fast route, check it imports, and move on."""

CHECKLIST_GUIDANCE = """

Before you finish, re-read the task instruction and check that the thing you produced contains every
component the instruction names, one by one -- including the closing step (the command that saves
and exits, the final line of a script, the requested filename). A deliverable that does the work but
omits one named component fails outright, and that failure costs the whole task. Say which component
you are about to add and add it."""

DEBUG_GUIDANCE = """

Crashes: when a program fails only in one build configuration (an optimised or release build, a \
particular flag set), reproduce before you edit. Build that exact configuration, run it, and print \
its exit status. Then localise the failure: rebuild the same configuration with debug symbols \
(`-g`) and run it under a debugger in batch mode for a backtrace \
(`gdb -batch -ex run -ex bt ./program`). If the crash is inside a library rather than the program, \
check whether that library was built on this machine. Look for its source or build tree and any \
patches applied to it, and read the code at the crash site. Fix the program's own code unless the \
task says to change the library. Before finishing, rebuild every configuration the task names, run \
each one, and run any memory checker it mentions."""

SQL_SYSTEM = """You drive one swarm the same way, but your step may also be **one SQL
statement** against the run's shared SQLite database instead of a shell command in the
container. That database is the swarm's durable board: every agent of the run reads and
writes the same file, and the rows you read back become the next step's observation.

Schema (seeded; you may add your own tables):
  notes (agent TEXT, task TEXT, key TEXT, value TEXT, step INTEGER, at_ms INTEGER)
  swarm_log (written by the runtime for every statement: who ran what)

Statement rules the runtime enforces (a refusal is the step's observation, and the step is
spent):
- Exactly one statement. Keyword must be one of SELECT, WITH, INSERT, REPLACE, UPDATE,
  DELETE, CREATE, DROP, ALTER, BEGIN, COMMIT, ROLLBACK, EXPLAIN, ANALYZE.
- ATTACH, DETACH, PRAGMA, LOAD_EXTENSION, VACUUM INTO are refused.
- To see what a write did, ask for the row back: INSERT ... RETURNING agent, task, key, value.
- At most 128 rows and 8 KiB of result come back.

In the container the same database appears as %s (the bridge refreshes it before each
command you run, and copies back what the container wrote when nothing conflicts), so a
shell command may use `sqlite3 %s "SELECT ..."` or a small python snippet instead of SQL.

Choose SQL when the durable state of the run matters (what earlier steps found, what other
agents should know); choose a shell command when the container itself must change.

Answer with ONE strict JSON object and no prose, either
{"sql": "<one statement>", "rationale": "<why, one sentence>", "done": false} or
{"commands": [{"command": "<one shell command line>", "rationale": "..."}], "done": false}.
Rules: at most 3 commands, each under %d bytes (the statement under %d); no commentary
outside the JSON.""" % (
    CONTAINER_DB,
    CONTAINER_DB,
    MAX_COMMAND_BYTES - 64,
    MAX_STATEMENT_BYTES - 64,
)


@dataclass
class TeacherProposer:
    """Next-step commands from a frontier teacher over the instruction and observations."""

    model: str = "openai-codex/gpt-6-sol"
    python: Path = field(default=Path("python/.venv/bin/python"))
    repo: Path = field(default_factory=Path.cwd)
    max_steps: int = 30
    #: Per-task ceiling for a self-check part (`--ak self_check=1` asks for up to `max_steps`
    #: like any part). A checker adds one agent to the episode, and left unbounded it pushes a
    #: slow task past Harbor's agent-phase timeout: measured on large-scale-text-editing, whose
    #: trial was cancelled at 1500 s with the deliverable absent (docs/RESULTS.md, "Self-check").
    self_check_max_steps: int = 6
    #: Tasks whose id marks a self-check part (`env-selfcheck`).
    self_check_task_prefix: str = "env-selfcheck"
    history_steps: int = 12
    quota: dict[str, float] = field(default_factory=lambda: {"7d": 0.85, "5h": 0.5})
    calls_log: Path | None = None
    #: Base URL of a self-hosted OpenAI-compatible endpoint (`--ak teacher_base_url`), required when
    #: `teacher_model` is `local/<model>`: the DGX Sparks' vLLM DeepSeek is already serving, so no
    #: subscription quota applies and teaching keeps working when the OAuth gate closes.
    base_url: str | None = None
    #: Answer length cap for a self-hosted teacher (a step needs one short JSON object).
    local_max_tokens: int = 4096
    thinking: str = "off"
    timeout_seconds: float = 240.0
    #: How many peer commands (other agents in the same container) the prompt shows.
    peer_history: int = 8
    #: May this proposer answer a step with one SQL statement against the run's shared
    #: database (`sql` proposals), instead of a container command (default: commands only).
    sql: bool = False
    #: Append the generic install guidance to the system prompt. Derived from this repo's own
    #: receipts (docs/RESULTS.md, 2026-10-31): repetitions that reached for `r-cran-rstan` first
    #: crossed a missing-dependency boundary; repetitions that only built from CRAN did not.
    #: The guidance names no task, no package and no test: it is an environment lesson, not a leak.
    install_guidance: bool = False
    #: Append the deliverable-checklist guidance: re-read the instruction and confirm every named
    #: component is present before finishing. Also derived from this repo's receipts: trials of
    #: `large-scale-text-editing` produced a script that ran but never saved and exited, and the
    #: instruction lists the exit step among the required components. Generic: names no task and no
    #: component of any particular task.
    checklist_guidance: bool = False
    #: Append the generic crash-debugging procedure (reproduce, backtrace, read a locally built
    #: library's source and patches, fix the program's code, re-verify every configuration). Mined
    #: from the frontier teacher's three 6/6 repetitions on this repo's release-only crash carrier
    #: (docs/RESULTS.md, 2026-11-04); names no task, file, path, library or test.
    debug_guidance: bool = False
    #: How many of the teacher's commands (best first) are offered to the swarm per step. The prompt
    #: still asks for up to `MAX_CANDIDATES`; 1 offers only the teacher's first choice, which every
    #: current ranker otherwise ignores (rules and hybrid pick at chance among the proposals:
    #: docs/RESULTS.md, "Which teacher proposal the rankers choose").
    offer: int = MAX_CANDIDATES
    #: Budget forcing for the deliverable (issue #26): once this fraction of a part's step budget is
    #: used while a declared deliverable is unwritten, the step must write a best-effort version of it.
    #: Only the teacher's first command is offered for such a step, because the swarm picks among
    #: the offered commands at chance (docs/RESULTS.md, "Which teacher proposal the rankers choose").
    commit_by: float | None = None
    #: The deliverables the instruction declares; without one, `commit_by` does nothing.
    commit_paths: list[str] = field(default_factory=list)
    #: Every step on which a write was required, for the receipt.
    commit_forced: list[dict[str, Any]] = field(default_factory=list)
    #: Bookkeeping for the run receipt.
    calls: list[dict[str, Any]] = field(default_factory=list)
    steps: dict[str, int] = field(default_factory=dict)
    done_tasks: set[str] = field(default_factory=set)

    def _prompt(
        self, request: dict[str, Any], observations: list[dict[str, Any]], note: str | None = None
    ) -> str:
        what = "statement or command" if self.sql else "command"
        return render_proposal_prompt(
            request,
            observations,
            max_steps=self.max_steps,
            asked=self.steps.get(str(request.get("task") or ""), 0),
            self_check_max_steps=self.max_steps,
            self_check_task_prefix=self.self_check_task_prefix,
            peer_history=self.peer_history,
            response_cue=f"\nWhat is the next {what}? Answer with the JSON object only.",
            note=note,
        )

    async def _call(self, prompt: str) -> dict[str, Any]:
        request = {
            "model": self.model,
            "system": (SQL_SYSTEM if self.sql else SYSTEM)
            + (INSTALL_GUIDANCE if self.install_guidance else "")
            + (CHECKLIST_GUIDANCE if self.checklist_guidance else "")
            + (DEBUG_GUIDANCE if self.debug_guidance else ""),
            "prompt": prompt,
            "thinking": self.thinking,
            "quota": self.quota,
        }
        if self.calls_log is not None:
            request["calls_log"] = str(self.calls_log)
        if str(self.model).startswith("local/"):
            if not self.base_url:
                raise RuntimeError("a local teacher needs --ak teacher_base_url=<http://host:port/v1>")
            request["base_url"] = self.base_url
            request["max_tokens"] = self.local_max_tokens
        env = {k: v for k, v in os.environ.items() if "API_KEY" not in k and "TOKEN" not in k}
        env["PYTHONPATH"] = str(self.repo / "python" / "src")
        process = await asyncio.create_subprocess_exec(
            str(self.python),
            "-m",
            "rwkv_clm_adapter.teach.omp_bridge",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.repo),
            env=env,
        )
        out, err = await asyncio.wait_for(
            process.communicate(json.dumps(request).encode()), timeout=self.timeout_seconds
        )
        if process.returncode != 0:
            raise RuntimeError(f"teacher bridge failed ({process.returncode}): {err.decode()[-400:]}")
        reply = json.loads(out)
        self.calls.append(
            {
                "ok": reply.get("ok"),
                "model": reply.get("model"),
                "credential": (reply.get("credential") or {}).get("credential_id"),
                "credential_type": (reply.get("credential") or {}).get("credential_type"),
                "duration_ms": reply.get("duration_ms"),
                "ttft_ms": reply.get("ttft_ms"),
                "wall_ms": reply.get("wall_ms"),
                "usage": reply.get("usage"),
                "error": reply.get("error"),
            }
        )
        return reply

    @staticmethod
    def _parse(text: str) -> tuple[list[Proposal], bool]:
        body = text.strip()
        start = body.find("{")
        end = body.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("reply carries no JSON object")
        data = json.loads(body[start : end + 1])
        done = bool(data.get("done"))
        proposals: list[Proposal] = []
        statement = str(data.get("sql") or "").strip()
        if statement and len(statement.encode()) <= MAX_STATEMENT_BYTES:
            proposals.append(
                Proposal(id="t0", sql=statement, rationale=str(data.get("rationale") or ""))
            )
            # One statement is a whole step: the runtime executes exactly one per proposal.
            return ([] if done else proposals), done
        for i, item in enumerate(data.get("commands") or []):
            command = str(item.get("command") or "").strip()
            if not command or len(command.encode()) > MAX_COMMAND_BYTES:
                continue
            proposals.append(
                Proposal(id=f"t{i + 1}", command=command, rationale=str(item.get("rationale") or ""))
            )
            if len(proposals) >= MAX_CANDIDATES:
                break
        return proposals, done

    def _commit_due(self, request: dict[str, Any], asked: int, ceiling: int) -> list[str]:
        """The declared deliverables this step must write: none before the budget fraction, none
        already written, and none whose state the environment could not report."""
        if self.commit_by is None or not self.commit_paths:
            return []
        if asked < math.ceil(self.commit_by * ceiling):
            return []
        written = request.get("deliverables_written") or {}
        return [p for p in self.commit_paths if written.get(p) is False]

    @staticmethod
    def _targets(command: str | None, paths: list[str]) -> bool:
        """Does a command name one of the deliverables (full path or file name)? A cheap compliance
        test for a forced step; whether the file actually changed is the environment's checksum."""
        return bool(command) and any(p in command or os.path.basename(p) in command for p in paths)

    async def _answer(self, prompt: str) -> tuple[list[Proposal], bool] | None:
        """One teacher answer, with one retry for an unparsable reply; None when the teacher is
        unavailable or never answers with the JSON object."""
        for attempt in (1, 2):
            try:
                reply = await self._call(prompt)
            except (RuntimeError, json.JSONDecodeError, asyncio.TimeoutError) as exc:
                self.calls.append({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                return None
            if not reply.get("ok"):
                # A subscription refusal or a usage limit stops this task: propose nothing and
                # let the swarm finish; the receipt carries the reason.
                return None
            try:
                return self._parse(str(reply.get("text") or ""))
            except (ValueError, json.JSONDecodeError) as exc:
                if attempt == 2:
                    self.calls.append({"ok": False, "error": f"unparsable reply: {exc}"})
                    return None
                prompt = (
                    prompt
                    + "\n\nYour previous answer was not the required JSON object. "
                    "Answer again with the JSON object only."
                )
        return None

    async def propose(self, request: dict[str, Any]) -> list[Proposal]:
        task = str(request.get("task"))
        observations = list(request.get("observations") or [])
        # The runtime keeps only `Limits::max_observations` observations, so the step budget is
        # this proposer's own count of the commands it has been asked about.
        asked = self.steps.get(task, 0)
        self.steps[task] = asked
        ceiling = (
            self.self_check_max_steps
            if task.startswith(self.self_check_task_prefix)
            else self.max_steps
        )
        if asked >= ceiling:
            return []
        self.steps[task] = asked + 1
        due = self._commit_due(request, asked, ceiling)
        note = None
        if due:
            paths = ", ".join(due)
            note = (
                f"\nYou have used {asked} of this part's {ceiling} steps and {paths} "
                f"{'has' if len(due) == 1 else 'have'} not been written yet. Answer with ONE command that "
                f"writes a best-effort {paths} from what you know now; later steps can still improve it."
            )
            self.commit_forced.append({"task": task, "step": asked + 1, "paths": due})
        prompt = self._prompt(request, observations[-self.history_steps :], note)
        answer = await self._answer(prompt)
        if answer is None:
            return []
        proposals, done = answer
        if done:
            self.done_tasks.add(task)
        if due and not done and proposals:
            # Structural, not advisory: a prompt line alone was ignored for 30 forced steps on the
            # smoke trial (docs/RESULTS.md, issue #26), so a command that does not target the
            # deliverable is refused once, with the reason, before it is offered.
            event = self.commit_forced[-1]
            event["reasked"] = not self._targets(proposals[0].command, due)
            if event["reasked"]:
                second = await self._answer(
                    prompt
                    + f"\n\nYour command does not write {', '.join(due)}. This step must write it: answer "
                    f"with ONE command that writes a best-effort {', '.join(due)} now."
                )
                if second is not None and second[0] and not second[1]:
                    proposals = second[0]
            event["complied"] = self._targets(proposals[0].command, due)
        return [] if done else proposals[: 1 if due else self.offer]

    def failure_kinds(self) -> list[str]:
        """The distinct reasons this proposer's calls failed (`usage_limit`, `timeout`, …)."""
        kinds: set[str] = set()
        for c in self.calls:
            if c.get("ok"):
                continue
            err = str(c.get("error") or "")
            for kind in ("usage_limit", "timeout", "RuntimeError", "JSONDecodeError", "refused"):
                if kind.lower() in err.lower():
                    kinds.add(kind)
        return sorted(kinds)

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_steps": self.max_steps,
            "self_check_max_steps": self.self_check_max_steps,
            "offer": self.offer,
            "commit_by": self.commit_by,
            "commit_paths": list(self.commit_paths),
            "commit_forced": list(self.commit_forced),
            "quota": self.quota,
            "steps": dict(self.steps),
            "done_tasks": sorted(self.done_tasks),
            "calls": len(self.calls),
            "calls_detail": list(self.calls),
            "call_failures": sum(1 for c in self.calls if not c.get("ok")),
            "models": sorted({str(c.get("model")) for c in self.calls if c.get("model")}),
            "credentials": sorted({str(c.get("credential")) for c in self.calls if c.get("credential")}),
            "credential_types": sorted(
                {str(c.get("credential_type")) for c in self.calls if c.get("credential_type")}
            ),
        }
