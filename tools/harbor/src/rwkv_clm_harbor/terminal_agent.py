"""Harbor agent: one Rust swarm whose task environment is the Harbor task container.

Shape of a trial:

1. The agent writes a scenario with **one root task and no facts**: the question is the
   task's instruction and the environment (not the swarm) decides when the task is over.
2. It starts :mod:`.terminal` on a Unix socket: that process proposes candidate shell
   commands and executes the chosen one inside the task container.
3. It runs ``swarm demo local --environment-socket`` on the host. The swarm ranks the
   proposed commands against its whole candidate catalog, the runtime validates the choice,
   runs it, and ingests the output as the task's observation; when the environment proposes
   nothing, the swarm completes.
4. The task's own verifier then judges the container, exactly as for any other agent.

A run's receipt records the proposer, the binary, the scenario, every environment op and the
runtime summary, so a pass can never be attributed to the wrong component.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from . import __version__
from .process import host_deadline_seconds, receipt_dict, run_child
from .teacher import MAX_CANDIDATES, TeacherProposer
from . import terminal
from .terminal import Capabilities, EnvironmentServer, ScriptedProposer, SolutionProposer

#: Receipt schema. ``/2`` adds the ``attribution`` block (issue #15's follow-up: who wrote each
#: command, what scored it, what was loaded but never called) and separates offline ``replay``
#: diagnostics from closed-loop outcomes. Readers of ``/1`` receipts keep working; every key that
#: existed there is unchanged.
RECEIPT_FORMAT = "rwkv-clm-harbor-receipt/2"


def _accept_command(declared: str) -> str:
    """`name|shell command` from the instruction -> the shell command; a bare command is used as is."""
    _, separator, command = declared.partition("|")
    return (command if separator else declared).strip()


def proposer_author(proposer: object) -> str:
    """The name a served command is attributed to; wrappers are named, not flattened away."""
    from .candidates import AcceptingProposer

    if isinstance(proposer, AcceptingProposer):
        return f"accepting:{proposer_author(proposer.inner)}"
    if isinstance(proposer, TeacherProposer):
        return "teacher"
    if isinstance(proposer, ScriptedProposer):
        #: An empty runbook is how the factory spells "no candidates": the runtime's own rules run.
        return "scripted" if proposer.by_task else "rules"
    if isinstance(proposer, SolutionProposer):
        return "solution"
    if (type(proposer).__name__ == "StudentProposer"
            and type(proposer).__module__.endswith(".student")):
        return "student"
    from .retrieval import RetrievalProposer

    if isinstance(proposer, RetrievalProposer):
        return "retrieval"
    return type(proposer).__name__


def proposer_identity(proposer: object, settings: dict[str, object]) -> dict[str, object]:
    """Content identity of the proposer itself, not just its kind."""
    identity: dict[str, object] = {"author": proposer_author(proposer),
                                   "kind": type(proposer).__name__}
    from .candidates import AcceptingProposer

    if isinstance(proposer, AcceptingProposer):
        identity["inner"] = proposer_identity(proposer.inner, settings)
        identity["candidates"] = proposer.candidates
        identity["isolation"] = "wired" if proposer.isolation is not None else "none"
    if isinstance(proposer, TeacherProposer):
        identity["model"] = settings.get("teacher_model")
        identity["base_url"] = settings.get("teacher_base_url")
    if isinstance(proposer, ScriptedProposer):
        identity["tasks"] = len(proposer.by_task)
        identity["steps"] = sum(len(steps) for steps in proposer.by_task.values())
    if isinstance(proposer, SolutionProposer):
        identity["solution_script"] = settings.get("solution_script")
    if proposer_author(proposer) == "student":
        identity["student"] = proposer.summary()
    return identity


def attribution_receipt(server: EnvironmentServer, proposer: object, settings: dict[str, object],
                        swarm_binary_sha256: str) -> dict[str, object]:
    """Who wrote each served command and what selected it (issue #15's follow-up receipts).

    ``scorer`` names the selector that actually ran: the runtime ranks the offered candidates
    against its catalog and picks one, so the receipt never claims the proposer decided.
    """
    summary: dict[str, object] = {}
    if isinstance(proposer, TeacherProposer):
        summary = proposer.summary()
    elif proposer_author(proposer) == "student":
        summary = proposer.summary()
    calls = server.proposal_calls
    commands = []
    for (task, step) in sorted(server.served):
        authored = server.authored.get((task, step)) or {"author": "unattributed", "proposal_id": None}
        commands.append({"task": task, "step": step, "author": authored["author"],
                         "proposal_id": authored["proposal_id"],
                         "lineage": authored.get("lineage", {}),
                         "command": server.commands.get((task, step))})
    inactive = []
    if settings.get("teacher_model") and proposer_author(proposer) != "teacher":
        inactive.append({"component": "teacher", "configured": settings.get("teacher_model"),
                         "calls": 0, "reason": "configured but this trial's proposer is not the teacher"})
    return {
        "schema": 1,
        "author": proposer_author(proposer),
        "proposer": proposer_identity(proposer, settings),
        "scorer": {"kind": "runtime-catalog-ranking", "swarm_binary_sha256": swarm_binary_sha256},
        "commands": commands,
        "proposal_calls": calls,
        "proposals_offered": sum(c["offered"] for c in calls),
        "teacher_calls": int(summary.get("calls", 0)) if isinstance(proposer, TeacherProposer) else 0,
        "teacher_failure_kinds": sorted(proposer.failure_kinds()) if isinstance(proposer, TeacherProposer) else [],
        "inactive": inactive,
        "isolation": proposer.isolation_summary() if hasattr(proposer, "isolation_summary") else None,
    }


class TerminalSwarmOptions(AgentOptions):
    swarm_binary: Path
    backend: Literal["reference", "hybrid", "deterministic-test"] = "deterministic-test"
    adapter_socket: Path | None = None
    budget: int = Field(default=256, gt=0)
    episode_timeout_ms: int = Field(default=600_000, gt=0)
    request_timeout_ms: int = Field(default=5_000, gt=0)
    #: Deadline of one command in the task container.
    command_timeout_sec: int = Field(default=300, gt=0)
    #: Defer-margin rule; None leaves the binary's shipped default.
    actionable_margin: float | None = None
    #: Allow shard-less coordinators to propose and run environment commands (default: False, issue #141).
    commands_for_coordinators: bool = False
    #: Proposer: the task's own solution script, a frontier teacher, a revision-bound local student,
    #: a frozen runbook, retrieval, or no authored commands.
    proposer: Literal["solution", "none", "teacher", "retrieval", "scripted", "student"] = "solution"
    #: Runbook for `proposer=scripted`: JSON `{task: [[command, ...], ...]}`; step n is offered at
    #: the n-th proposal request (see `ScriptedProposer.from_json`).
    scripted_runbook: Path | None = None
    #: Student actor checkpoint and its exact sidecar revision (`proposer=student` only).
    student_checkpoint: Path | None = None
    student_revision: str | None = None
    #: Python environment containing PyTorch for the isolated, persistent student model worker.
    student_python: Path | None = None
    solution_script: Path | None = None
    #: Corpus for `proposer=retrieval` (one JSONL of reconstructed pairs); no model, no network.
    retrieval_corpus: list[Path] = Field(default_factory=list)
    retrieval_k: int = Field(default=3, gt=0)
    #: Refuse to propose rather than propose something irrelevant below this BM25 score.
    retrieval_min_score: float = 0.0
    teacher_model: str = "openai-codex/gpt-6-sol"
    teacher_max_steps: int = Field(default=30, gt=0)
    #: How many of the teacher's commands, best first, are offered per step (`TeacherProposer.offer`).
    #: Not `teacher_candidates`, which is the harness-side candidate search below.
    teacher_offer: int = Field(default=MAX_CANDIDATES, ge=1, le=MAX_CANDIDATES)
    #: Budget forcing for the deliverable (issue #26): once this fraction of a part's step budget is used
    #: while a declared `commit_paths` deliverable is unwritten, the teacher must answer with one command
    #: that writes a best-effort version; exploration continues afterwards. Off by default; without a
    #: declared path it does nothing.
    commit_by: float | None = Field(default=None, gt=0, le=1)
    #: Deliverables the instruction declares (`/app/move.txt`), compared by content checksum.
    commit_paths: list[str] = []
    #: Per-task ceiling for the self-check part's own commands. A checker is an extra agent in
    #: the episode; unbounded, it can push a slow task past Harbor's agent-phase timeout.
    self_check_max_steps: int = Field(default=6, gt=0)
    teacher_python: Path = Path("python/.venv/bin/python")
    teacher_calls_log: Path | None = None
    #: Self-hosted teacher endpoint (`teacher_model=local/<model>`): nothing bills, and teaching
    #: keeps working when the subscription quota gate closes.
    teacher_base_url: str | None = None
    #: A 1024-token answer truncated the recovery answer on db-wal-recovery (5/7 with 24 steps) where
    #: 4096 with 16 steps solved it 7/7; the cap, not the step budget, was the limiter.
    teacher_local_max_tokens: int = Field(default=4096, gt=0)
    #: The run's shared SQLite database (host path). When set, the swarm gets
    #: `--shared-db` and the teacher may answer a step with one SQL statement.
    shared_db: Path | None = None
    #: Let the teacher propose statements as well as commands (needs `shared_db`).
    teacher_sql: bool = False
    #: Add a dependent part: a worker whose step must reuse what another part ran (its question
    #: is "run the same check the other part ran"), so cooperation is necessary rather than
    #: optional. The peer-command history (bridge `peers`) is the only place that command exists.
    dependent: bool = False
    #: Cross-episode memory file (host path, JSONL): after a trial with a self-check part, the
    #: commands that ran cleanly are appended; before it, notes from a lexically similar earlier
    #: instruction are handed to the checker. Procedural, not state: carrying recurrent state
    #: across episodes was a measured NO-GO (docs/RESULTS.md, "Seeded agents").
    memory: Path | None = None
    #: Add a self-check part that uses only the instruction: run the deliverable the way the
    #: instruction says it will be used, and report each stated requirement as met or not, with
    #: what fails. This is the agent's own check, not the task's verifier (whose tests are not in
    #: the container during the trial): the swarm declares done on facts, and a fact filled from
    #: a weak observation lets it finish early. Measured: docs/RESULTS.md, "Self-check".
    self_check: bool = False
    #: Append the generic install guidance (distribution package before source build) to the
    #: proposer's system prompt. No task, package or test is named: the lesson came from this
    #: repo's own receipts, not from the benchmark's hidden tests.
    teacher_install_guidance: bool = False
    #: Append the deliverable-checklist guidance (every component the instruction names, including
    #: the closing step). Generic; off by default.
    teacher_checklist_guidance: bool = False
    #: Append the crash-debugging procedure (reproduce, backtrace, locally built library source,
    #: fix own code, re-verify). Generic; off by default.
    teacher_debug_guidance: bool = False
    #: Requirements declared from the instruction as `path|regex|message`: the container's artifact
    #: is inspected on every propose step and each unmet one reaches the proposer as an observation
    #: (`rwkv_clm_harbor.deliverable`). Structural, not advisory: measured inert when merely stated.
    teacher_deliverable_checks: list[str] = []
    #: Declared knowledge as `name|statement`: genus facts handed to the proposer once, at the first
    #: propose (`rwkv_clm_harbor.knowledge`).
    teacher_knowledge: list[str] = []
    #: Declared modes as `name|shell command`: a mode the proposer never ran becomes an observation
    #: carrying the declared command, every step, until it runs (`rwkv_clm_harbor.modes`).
    teacher_modes: list[str] = []
    #: Executable probes declared from the instruction as `name|command`: run after every propose
    #: step, and a failing one reaches the proposer as an observation carrying its output (the diff,
    #: the exit status). Verification with feedback, not a checklist (`rwkv_clm_harbor.probes`).
    teacher_probes: list[str] = []
    #: Let the proposer offer up to N candidates for one step and keep the first whose *command* leaves
    #: the instruction's acceptance test passing (`teacher_candidate_accept`, `name|shell command`).
    #: Constructing by trial, harness-side (`rwkv_clm_harbor.candidates`). 0 = off.
    teacher_candidates: int = 0
    #: Free precondition for the acceptance gate as `name|shell command`: while it fails the candidate
    #: is not judged (`test -x /app/release`). See `candidates.py`.
    teacher_candidate_when: str = ""
    #: Counterexample scenarios `name|n1,n2,...|command template using {n}`: the input space is
    #: searched and the SMALLEST failing case reaches the proposer as an observation
    #: (`rwkv_clm_harbor.counterexamples`).
    teacher_scenarios: list[str] = []
    teacher_candidate_accept: str = ""
    #: The workspace the trial fork copies (`WorkspaceFork.workspace`). Workspace-only isolation: state a
    #: candidate writes outside it is not isolated, and the receipt says so.
    teacher_candidate_workspace: str = "/workspace"
    #: Gatekeeper for what the proposer may do in the container (`writable=/a:/b,deny=cmd:cmd`
    #: to override the defaults). Off by default; on, a command that reconfigures or escapes the
    #: sandbox, or writes outside the writable roots, is refused and reported to the agent.
    capabilities: str | None = None
    #: One container, several parts: a part may not *replace* an artifact another part already
    #: wrote (append with `>>` or merge instead). Refusals are recorded in the receipt
    #: (`refusals`) and reported to the agent as an observation.
    own_artifacts: bool = False
    #: Parent directory for this trial's durable node state (agent logs, checkpoints). Each
    #: trial gets its own subdirectory (`<data_dir>/<trial>`): sharing one directory lets a
    #: later trial resume the earlier trial's agents, which the adapter refuses (an agent id is
    #: owned by one live connection) and which is not what "durable within a trial" means.
    data_dir: Path | None = None
    #: Start an agent from a saved agent of an earlier durable trial: `a0=<that data_dir>`.
    #: What it carries is the model's context, not skill (docs/RESULTS.md, "Seeded agents").
    seed_state: str | None = None
    #: Runtime-driven topology growth (spawn / clone) inside the trial, under these budgets.
    #: A clone's state is shared with its parent when the backend can (`fork_state`).
    growth: bool = False
    growth_max_agents: int = Field(default=8, gt=0)
    growth_max_children: int = Field(default=2, gt=0)
    #: Agents in the workload: one part per agent, a coordinator over the workers.
    agents: int = Field(default=1, gt=0)
    #: Who may change the container's deliverable. `shared` leaves every agent free to act
    #: (default); `coordinator` tells the workers their part is investigation and that the
    #: coordinator commits, which is what the traces say the failures need: three agents of
    #: the same trial each wrote /app/move.txt with a different move, and the last writer
    #: decided the verdict. Prompt-level only: the environment cannot refuse a write.
    ownership: Literal["shared", "coordinator"] = "shared"

    @model_validator(mode="after")
    def validate_proposer(self) -> "TerminalSwarmOptions":
        if self.proposer == "solution" and self.solution_script is None:
            raise ValueError("the solution proposer needs --ak solution_script=<path>")
        if self.teacher_sql and self.shared_db is None:
            raise ValueError("teacher_sql needs --ak shared_db=<path>")
        if self.teacher_sql and self.proposer != "teacher":
            raise ValueError("teacher_sql is a teacher-only option")
        if self.commit_by is not None and self.proposer != "teacher":
            raise ValueError("commit_by is a teacher-only option")
        if self.proposer == "scripted" and self.scripted_runbook is None:
            raise ValueError("the scripted proposer needs --ak scripted_runbook=<json>")
        if self.proposer == "retrieval" and not self.retrieval_corpus:
            raise ValueError("the retrieval proposer needs --ak retrieval_corpus=<jsonl>")
        if self.proposer == "student":
            if self.student_checkpoint is None or self.student_revision is None or self.student_python is None:
                raise ValueError(
                    "the student proposer needs --ak student_checkpoint=<path>, "
                    "student_revision=<sha256>, and student_python=<interpreter>"
                )
            if not re.fullmatch(r"[0-9a-f]{64}", self.student_revision):
                raise ValueError("student_revision must be a lowercase 64-character sha256")
            if self.teacher_candidates > 0:
                raise ValueError("student generation may not be wrapped in an executable candidate-trial proposer")
            if self.teacher_max_steps != 30 or self.self_check_max_steps != 6:
                raise ValueError("student checkpoint decoding pins task/self-check limits to 30/6")
            if self.memory is not None:
                raise ValueError("student mode cannot retrieve potentially teacher-authored cross-episode commands")
        elif (self.student_checkpoint is not None or self.student_revision is not None
              or self.student_python is not None):
            raise ValueError("student_checkpoint, student_revision and student_python are student-only options")
        if self.backend != "deterministic-test" and self.adapter_socket is None:
            raise ValueError("reference and hybrid backends require --ak adapter_socket=<path>")
        # Issue #47: constructing by trial runs each candidate in a workspace fork and rechecks the live
        # revision before returning one. It needs an acceptance command and a workspace to fork.
        if self.teacher_candidates > 0:
            if not self.teacher_candidate_accept:
                raise ValueError("teacher_candidates needs teacher_candidate_accept=name|command")
            if not self.teacher_candidate_workspace:
                raise ValueError("teacher_candidates needs a workspace to fork")
        return self


#: An AF_UNIX path is limited to 108 bytes on Linux, and a Harbor trial directory nests deep
#: (`<run>/<job>/<trial>/agent/environment.sock`). Tip CTF 2026-10-29: a long task name pushed the
#: path past the limit, `bind` failed inside `serve`, and the trial hung to Harbor's agent-phase
#: timeout with nothing in `agent/` but the scenario.
SOCKET_PATH_MAX = 100


def _socket_path(wanted: Path) -> Path:
    """The trial's own socket when it fits, else a short one keyed by the path's hash."""
    raw = str(wanted.resolve()) if wanted.is_absolute() else str(Path.cwd() / wanted)
    if len(raw.encode()) <= SOCKET_PATH_MAX:
        return wanted
    digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"rwkv-clm-{digest}.sock"


#: Instructions that state their acceptance criteria as a list. Extracting them verbatim is
#: deterministic (no model), and the measured failure class it targets is literal interface
#: conformance: adaptive-rejection-sampler requires a function named `ars`, and the swarm wrote
#: `ars_log` (docs/RESULTS.md, "TB2 breadth").
_REQUIREMENT_BULLET = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+(.+)$")


def instruction_requirements(instruction: str, max_items: int = 20) -> list[str]:
    """The instruction's own requirement bullets, verbatim, in order."""
    lines = instruction.splitlines()
    start = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*#{0,4}\s*requirements\s*:?\s*$", line, re.IGNORECASE):
            start = i + 1
            break
    if start is None:
        return []
    out: list[str] = []
    for line in lines[start:]:
        if not line.strip():
            continue
        m = _REQUIREMENT_BULLET.match(line)
        if m:
            out.append(" ".join(m.group(1).split()))
        elif out:
            break  #: the block ended
        if len(out) >= max_items:
            break
    return out


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_instruction(instruction: str, agents: int) -> list[str]:
    """`agents` parts of the instruction: each the leading words of **one** task sentence.

    The shard search is a conjunctive term match *within one sentence* (split on `.`, `!`,
    `?`, newline), so a part that joins two sentences, or that is cut mid-word, has terms
    that never co-occur in one span and its fact is never found: the task could never be
    ready. Same rule as `task_query`, applied to the i-th sentence.
    """
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", instruction)
        if s.strip() and not s.strip().startswith(("```", ">>>", "//", "#"))
    ]
    usable = [s for s in sentences if len(s.split()) >= 3]
    sentences = usable or sentences
    if not sentences:
        return [task_query(instruction)[0]]
    parts: list[str] = []
    for i in range(agents):
        sentence = sentences[i % len(sentences)].strip(" .!?")
        parts.append(" ".join(sentence.split()[:12]))
    return parts


def task_question(instruction: str, part: str, coordinator_only: bool) -> str:
    """What one worker's task says. Under `coordinator` ownership a worker investigates and
    reports; it must not change the deliverable, because the coordinator commits."""
    if coordinator_only:
        return (
            f"{instruction}\n\nYour part: {part}\n\nInvestigate your part in the container and "
            "report exactly what you find and what the fix must be. Do not modify the "
            "deliverable: the coordinator makes the change."
        )
    return f"{instruction}\n\nYour part: {part}"


def task_query(instruction: str) -> tuple[str, str]:
    """(query, expected): the first usable sentence's leading words.

    A shard search is a conjunctive per-sentence term match, so the fact's query has to come
    from one sentence of the task materials; the expected substring is the same words, which
    the resulting evidence sentence necessarily contains.
    """
    text = " ".join(instruction.split())
    # Sentence *or line*: a shell-search hit must fit one sentence of the source, and short
    # task instructions often put the one useful line above a code block.
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", instruction)
        if s.strip() and not s.strip().startswith(("```", ">>>", "//", "#"))
    ]
    usable = [s for s in sentences if len(s.split()) >= 3]
    sentence = (usable or sentences or [text])[0].strip(" .!?")
    words = sentence.split()[:12]
    return " ".join(words), " ".join(words[:4])


def _write_json_new(path: Path, value: object) -> bytes:
    encoded = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as target:
        target.write(encoded)
    return encoded


class TerminalSwarmAgent(BaseAgent):
    """One Rust swarm deciding which command the task environment runs next."""

    options_model = TerminalSwarmOptions

    @staticmethod
    def name() -> str:
        return "rwkv-clm-swarm-terminal"

    def version(self) -> str:
        return __version__

    async def setup(self, environment: BaseEnvironment) -> None:
        del environment

    @property
    def run_options(self) -> TerminalSwarmOptions:
        if not isinstance(self.options, TerminalSwarmOptions):
            raise RuntimeError("Harbor did not parse terminal swarm agent options")
        return self.options

    def _trial_data_dir(self, options: "TerminalSwarmOptions") -> Path:
        """`<data_dir>/<trial>`: Harbor hands the agent `<trial>/agent`, so the trial name is the
        *parent* of `logs_dir`. Using `logs_dir.name` gave every trial the same directory
        (`.../agent`), and each trial then recovered the previous trial's agents from its
        checkpoints — measured: five of six trials completed in 302 ms with `recovery …
        checkpoint_offset=Some(…)`."""
        assert options.data_dir is not None
        trial = self.logs_dir.parent.name
        return options.data_dir.expanduser().resolve() / trial

    def _scenario(self, instruction: str) -> dict[str, object]:
        """The workload's decomposition: one part per agent, a coordinator above the workers.

        Every agent's task is a root task, so every agent asks the task environment for its
        own steps and runs its own commands — the whole swarm acts in the container, not one
        agent. Each part is one line/sentence of the instruction, and the instruction text is
        each agent's source document, so every fact is grounded in the task materials.
        The coordinator's facts belong to the workers' topics, so its completion needs their
        findings: assignment, status and aggregation all engage.
        """
        parts = split_instruction(instruction, self.run_options.agents)
        dependent = self.run_options.dependent
        coordinator_only = self.run_options.ownership == "coordinator"
        coordinator = "c0"
        workers = [f"w{i + 1}" for i in range(len(parts))]
        agents: list[dict[str, object]] = [
            {
                "id": coordinator,
                "role": "terminal task coordinator",
                "actor": "coordinator",
                "responsibilities": [f"part-{i + 1}" for i in range(len(parts))],
            }
        ]
        shards: list[dict[str, object]] = []
        tasks: list[dict[str, object]] = []
        #: Facts held by the extra parts (`dependent`, `self_check`): (key, topic, query). A
        #: coordinator that assumes `part_{i+1}` for these asks for a fact nobody holds, and the
        #: episode then never completes: measured on large-scale-text-editing, whose self-check
        #: trial hung to Harbor's agent-phase timeout with `part_4` owned by no shard.
        extra_facts: list[tuple[str, str, str]] = []
        for i, (worker, part) in enumerate(zip(workers, parts)):
            topic = f"part-{i + 1}"
            agents.append(
                {
                    "id": worker,
                    "role": f"terminal operator for part {i + 1}",
                    "supervisor": coordinator,
                    "responsibilities": [topic],
                    "shard": f"s-{worker}",
                }
            )
            shards.append(
                {
                    "id": f"s-{worker}",
                    "owner": worker,
                    "topics": [topic],
                    "latency_ms": 0,
                    "documents": [
                        {"id": "instruction", "media_type": "text/plain", "text": instruction}
                    ],
                }
            )
            facts = [
                {
                    "key": f"part_{i + 1}",
                    "topic": topic,
                    "query": part,
                    "max_sources": 1,
                }
            ]
            tasks.append(
                {
                    "id": f"env-{i + 1}",
                    "assignee": worker,
                    "question": task_question(instruction, part, coordinator_only),
                    "facts": facts,
                    "answer_template": "{part_%d}" % (i + 1),
                    "expected": {f"part_{i + 1}": " ".join(part.split()[:4])},
                    "communication_useful": True,
                }
            )
        if dependent:
            # A part that *cannot* be answered alone: it must report the result of the check
            # another part already ran, and the only place that command exists is the bridge's
            # peer history. Its fact is grounded in its own document so the task can complete.
            topic = "verify"
            verify_text = (
                "Verify the work by running the same check the other part ran and report its "
                "result."
            )
            agents.append(
                {
                    "id": "w-verify",
                    "role": "terminal verifier",
                    "supervisor": coordinator,
                    "responsibilities": [topic],
                    "shard": "s-verify",
                }
            )
            shards.append(
                {
                    "id": "s-verify",
                    "owner": "w-verify",
                    "topics": [topic],
                    "latency_ms": 0,
                    "documents": [
                        {"id": "instruction", "media_type": "text/plain", "text": instruction},
                        {"id": "verify", "media_type": "text/plain", "text": verify_text},
                    ],
                }
            )
            tasks.append(
                {
                    "id": "env-verify",
                    "assignee": "w-verify",
                    "question": f"{instruction}\n\n{verify_text}",
                    "facts": [
                        {
                            "key": "verify",
                            "topic": topic,
                            "query": " ".join(verify_text.split()[:5]),
                            "max_sources": 1,
                        }
                    ],
                    "answer_template": "{verify}",
                    "expected": {"verify": " ".join(verify_text.split()[:4])},
                    "communication_useful": True,
                }
            )
            #: The verifier's fact is keyed `verify`, not `part_{n+1}`: the coordinator's fact list
            #: is built from (key, topic, query) triples below, never from an assumed index.
            extra_facts.append(("verify", topic, verify_text))
        if self.run_options.self_check:
            # The instruction states the deliverable and how it will be used; a part that runs it
            # that way is the agent's own acceptance check. No test file is read: the only source
            # is the instruction the agent already has.
            topic = "self-check"
            check_text = (
                "Self-check: run the deliverable exactly the way the instruction says it will be "
                "used (its commands, its file paths) and report, requirement by requirement, "
                "whether it is met; if one is not, say what failed and fix it before finishing."
            )
            requirements = instruction_requirements(instruction)
            if self.run_options.memory is not None:
                from rwkv_clm_harbor.memory import TaskMemory, note_text

                mem = TaskMemory.open(self.run_options.memory)
                check_text += note_text(mem.retrieve(instruction))
            if requirements:
                #: A literal checklist beats a general instruction: the names, formats and paths
                #: are what the acceptance check reads.
                listing = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(requirements))
                check_text += (
                    "\n\nThe instruction states these requirements verbatim; verify every one, "
                    "literally (names exactly as written):\n" + listing
                )
            agents.append(
                {
                    "id": "w-check",
                    "role": "acceptance self-checker",
                    "supervisor": coordinator,
                    "responsibilities": [topic],
                    "shard": "s-check",
                }
            )
            shards.append(
                {
                    "id": "s-check",
                    "owner": "w-check",
                    "topics": [topic],
                    "latency_ms": 0,
                    "documents": [
                        {"id": "instruction", "media_type": "text/plain", "text": instruction},
                        {"id": "selfcheck", "media_type": "text/plain", "text": check_text},
                    ],
                }
            )
            tasks.append(
                {
                    "id": "env-selfcheck",
                    "assignee": "w-check",
                    "question": f"{instruction}\n\n{check_text}",
                    "facts": [
                        {
                            "key": "self_check",
                            "topic": topic,
                            "query": " ".join(check_text.split()[:5]),
                            "max_sources": 1,
                        }
                    ],
                    "answer_template": "{self_check}",
                    "expected": {"self_check": " ".join(check_text.split()[:4])},
                    "communication_useful": True,
                }
            )
            extra_facts.append(("self_check", topic, check_text))
        # The coordinator's task wants the workers' answers, and it owns no document: its
        # facts are the parts, held by the workers.
        tasks.append(
            {
                "id": "env-coordinator",
                "assignee": coordinator,
                "question": (
                    f"{instruction}\n\nYou coordinate the parts, gather the workers' reports and "
                    "make the change the task asks for; the workers investigate only."
                    if coordinator_only
                    else f"{instruction}\n\nCoordinate the parts and finish the task."
                ),
                "facts": [
                    {"key": key, "topic": topic, "query": query, "max_sources": 1}
                    for key, topic, query in (
                        [(f"part_{i + 1}", f"part-{i + 1}", part) for i, part in enumerate(parts)]
                        + extra_facts
                    )
                ],
                "answer_template": "\n".join(
                    "{%s}" % key
                    for key in [f"part_{i + 1}" for i in range(len(parts))]
                    + [k for k, _t, _q in extra_facts]
                ),
                "expected": {
                    key: " ".join(query.split()[:4])
                    for key, _t, query in (
                        [(f"part_{i + 1}", f"part-{i + 1}", part) for i, part in enumerate(parts)]
                        + extra_facts
                    )
                },
                "communication_useful": True,
            }
        )
        return {
            "format": "rwkv-clm-swarm-scenario",
            "version": 1,
            "name": "harbor-terminal",
            "seed": 0,
            "agents": agents,
            "shards": shards,
            "tasks": tasks,
            "timeout_ms": self.run_options.episode_timeout_ms,
        }

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        options = self.run_options
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        scenario_path = self.logs_dir / "scenario.json"
        socket_path = _socket_path(self.logs_dir / "environment.sock")
        metrics_path = self.logs_dir / "summary.json"
        trace_path = self.logs_dir / "trace.jsonl"
        stdout_path = self.logs_dir / "swarm.stdout.log"
        stderr_path = self.logs_dir / "swarm.stderr.log"
        receipt_path = self.logs_dir / "terminal_receipt.json"
        context.metadata = {"rwkv_clm_terminal": {"status": "starting"}}

        scenario = self._scenario(instruction)
        scenario_bytes = _write_json_new(scenario_path, scenario)
        binary = options.swarm_binary.expanduser().resolve(strict=True)
        if options.proposer == "solution":
            proposer: object = SolutionProposer(
                solution_script=options.solution_script.expanduser().resolve(strict=True)
            )
        elif options.proposer == "teacher":
            proposer = TeacherProposer(
                model=options.teacher_model,
                python=options.teacher_python.expanduser().resolve(strict=True),
                repo=Path(__file__).resolve().parents[4],
                max_steps=options.teacher_max_steps,
                self_check_max_steps=options.self_check_max_steps,
                offer=options.teacher_offer,
                commit_by=options.commit_by,
                commit_paths=list(options.commit_paths),
                calls_log=options.teacher_calls_log,
                base_url=options.teacher_base_url,
                local_max_tokens=options.teacher_local_max_tokens,
                install_guidance=options.teacher_install_guidance,
                checklist_guidance=options.teacher_checklist_guidance,
                debug_guidance=options.teacher_debug_guidance,
                sql=options.teacher_sql,
            )
        elif options.proposer == "student":
            from .student import StudentProposer

            proposer = StudentProposer.from_checkpoint(
                options.student_checkpoint.expanduser().resolve(strict=True),
                expected_revision=options.student_revision,
                student_python=options.student_python.expanduser().absolute(),
            )
        elif options.proposer == "scripted":
            # A measured trajectory replayed from a runbook (issue #32, RSR): the frozen candidate
            # list the rewrite arm re-executes, so a keep rate is not confounded by a new proposer.
            proposer = ScriptedProposer.from_json(
                options.scripted_runbook.expanduser().resolve(strict=True)
            )
        elif options.proposer == "retrieval":
            from rwkv_clm_harbor.retrieval import Corpus, RetrievalProposer

            corpus = Corpus.load(
                [p.expanduser().resolve(strict=True) for p in options.retrieval_corpus]
            )
            proposer = RetrievalProposer(
                corpus=corpus, k=options.retrieval_k, min_score=options.retrieval_min_score
            )
        else:
            proposer = ScriptedProposer()
        if options.teacher_candidates > 0:
            from rwkv_clm_harbor.candidates import AcceptingProposer
            from rwkv_clm_harbor.isolation import WorkspaceFork

            proposer = AcceptingProposer(
                inner=proposer,
                environment=environment,
                accept_command=_accept_command(options.teacher_candidate_accept),
                accept_when_command=(
                    _accept_command(options.teacher_candidate_when)
                    if options.teacher_candidate_when
                    else None
                ),
                candidates=options.teacher_candidates,
                isolation=WorkspaceFork(environment, workspace=options.teacher_candidate_workspace),
            )

        from rwkv_clm_harbor.deliverable import parse_requirements
        from rwkv_clm_harbor.knowledge import parse_knowledge
        from rwkv_clm_harbor.modes import parse_modes
        from rwkv_clm_harbor.counterexamples import parse_scenarios
        from rwkv_clm_harbor.probes import parse_probes

        server = EnvironmentServer(
            socket_path=socket_path,
            environment=environment,
            author=proposer_author(proposer),
            deliverable_checks=parse_requirements(options.teacher_deliverable_checks),
            probes=parse_probes(options.teacher_probes),
            scenarios=parse_scenarios(options.teacher_scenarios),
            modes=parse_modes(options.teacher_modes),
            knowledge=parse_knowledge(options.teacher_knowledge),
            proposer=proposer,
            command_timeout_sec=options.command_timeout_sec,
            shared_db=options.shared_db,
            own_artifacts=options.own_artifacts,
            commit_paths=list(options.commit_paths) if options.commit_by is not None else None,
            capabilities=(
                Capabilities.from_spec(options.capabilities)
                if options.capabilities is not None
                else None
            ),
        )
        stop = asyncio.Event()
        ready = asyncio.Event()
        serving = asyncio.create_task(server.serve(stop, ready))
        #: A socket the server could not bind fails silently inside `serve`, and `ready` is then
        #: never set: wait for either, and surface the failure instead of hanging until Harbor's
        #: agent-phase timeout.
        done, _pending = await asyncio.wait(
            {serving, asyncio.create_task(ready.wait())},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            if task is not serving:
                continue
            exc = task.exception()
            if exc is not None:
                raise RuntimeError(f"the environment server did not start: {exc}") from exc
        if not ready.is_set():
            raise RuntimeError("the environment server never became ready")

        argv = [
            str(binary),
            "demo",
            "local",
            "--scenario",
            str(scenario_path),
            "--environment-socket",
            str(socket_path),
            "--environment-timeout-ms",
            str(max(30_000, options.command_timeout_sec * 1000 + 30_000)),
            "--backend",
            options.backend,
            "--comm-policy",
            "deterministic",
            "--budget",
            str(options.budget),
            "--timeout-ms",
            str(options.episode_timeout_ms),
            "--request-timeout-ms",
            str(options.request_timeout_ms),
            "--metrics-json",
            str(metrics_path),
            "--events-jsonl",
            str(trace_path),
        ]
        if options.shared_db is not None:
            argv.extend(("--shared-db", str(options.shared_db.expanduser().resolve())))
        if options.data_dir is not None:
            argv.extend(("--data-dir", str(self._trial_data_dir(options))))
        if options.seed_state is not None:
            argv.extend(("--seed-state", options.seed_state))
        if options.growth:
            argv.extend(
                (
                    "--growth",
                    "--growth-max-agents",
                    str(options.growth_max_agents),
                    "--growth-max-children",
                    str(options.growth_max_children),
                )
            )
        if options.adapter_socket is not None:
            argv.extend(("--adapter-socket", str(options.adapter_socket.expanduser().resolve())))
        if options.actionable_margin is not None:
            argv.extend(("--actionable-margin", str(options.actionable_margin)))
        if options.commands_for_coordinators:
            argv.append("--commands-for-coordinators")

        process = None
        try:
            if proposer_author(proposer) == "student":
                await proposer.start()
            process = await run_child(
                argv,
                cwd=Path.cwd(),
                timeout_seconds=host_deadline_seconds(
                    options.episode_timeout_ms, options.request_timeout_ms, False
                )
                + options.command_timeout_sec,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                receipt_path=self.logs_dir / "execution.json",
            )
        finally:
            stop.set()
            try:
                await serving
            finally:
                if proposer_author(proposer) == "student":
                    await proposer.close()

        execution = receipt_dict(process)
        summary = None
        if metrics_path.is_file():
            summary = json.loads(metrics_path.read_bytes())
        receipt = {
            "receipt_format": RECEIPT_FORMAT,
            "harbor_agent_version": __version__,
            "swarm_binary_sha256": _sha256_file(binary),
            "scenario_sha256": hashlib.sha256(scenario_bytes).hexdigest(),
            "settings": {
                "proposer": options.proposer,
                "solution_script": str(options.solution_script) if options.solution_script else None,
                "student_checkpoint": str(options.student_checkpoint) if options.student_checkpoint else None,
                "student_revision": options.student_revision,
                "student_python": str(options.student_python) if options.student_python else None,
                "teacher_model": options.teacher_model if options.proposer == "teacher" else None,
                "teacher_base_url": options.teacher_base_url if options.proposer == "teacher" else None,
                "agents": options.agents,
                "ownership": options.ownership,
                "backend": options.backend,
                "budget": options.budget,
                "episode_timeout_ms": options.episode_timeout_ms,
                "command_timeout_sec": options.command_timeout_sec,
                "shared_db": str(options.shared_db) if options.shared_db else None,
                "teacher_sql": options.teacher_sql,
                "growth": options.growth,
                "dependent": options.dependent,
                "data_dir": str(self._trial_data_dir(options)) if options.data_dir else None,
                "seed_state": options.seed_state,
                "own_artifacts": options.own_artifacts,
                "capabilities": options.capabilities,
                "self_check": options.self_check,
                "self_check_max_steps": options.self_check_max_steps,
                "teacher_offer": options.teacher_offer,
                "commit_by": options.commit_by,
                "commit_paths": list(options.commit_paths),
                "memory": str(options.memory) if options.memory else None,
            },
            "execution": execution,
            "shared_db_syncs": server.db_syncs,
            "peer_deliveries": server.peer_deliveries,
            "refusals": server.refusals,
            "capability_refusals": server.capability_refusals,
            "deliverable_notes": server.deliverable_notes,
            "commit_notes": server.commit_notes,
            "probe_notes": server.probe_notes,
            "counterexample_notes": server.counterexample_notes,
            "mode_notes": server.mode_notes,
            "knowledge_notes": server.knowledge_notes,
            "environment_ops": server.ops,
            "commands_served": [
                {"task": task, "step": step, "command": server.commands.get((task, step)), **answer}
                for (task, step), answer in server.served.items()
            ],
            "runtime": summary,
            #: Offline replay diagnostics live here and nowhere else: a replay is not a closed-loop
            #: outcome, and a reader must be able to tell them apart without reading this file.
            "replay": None,
        }
        receipt["attribution"] = attribution_receipt(
            server, proposer, receipt["settings"], receipt["swarm_binary_sha256"]
        )
        if proposer_author(proposer) == "student":
            receipt["student"] = proposer.summary()
        if isinstance(proposer, TeacherProposer):
            receipt["teacher"] = proposer.summary()
            #: A whole arm can die at the quota gate: every call fails, no proposal is ever served,
            #: and the trial then scores zero for a reason that is not the swarm's. Measured
            #: 2026-10-29 (`usage_limit`: openai-codex 7d and 5h gates) as two six-task arms of
            #: six zeros in under eight minutes. That is an infrastructure result: say so, and
            #: fail the trial rather than let it read as a benchmark score.
            summary_t = proposer.summary()
            if summary_t["calls"] > 0 and summary_t["call_failures"] == summary_t["calls"]:
                receipt["infrastructure_failure"] = {
                    "kind": "teacher_unavailable",
                    "calls": summary_t["calls"],
                    "errors": proposer.failure_kinds(),
                }
                _write_json_new(receipt_path, receipt)
                raise RuntimeError(
                    "every proposer call failed (teacher unavailable: "
                    f"{', '.join(proposer.failure_kinds()) or 'unknown'}); this trial measured "
                    "no proposal and is not a benchmark result"
                )
        from rwkv_clm_harbor.retrieval import RetrievalProposer as _RP

        if isinstance(proposer, _RP):
            receipt["retrieval"] = proposer.summary()
        if options.memory is not None and options.self_check:
            #: What crossed episodes is what the self-check part ran and what ran cleanly.
            from rwkv_clm_harbor.memory import TaskMemory

            checked = [
                {"command": c.get("command"), "exit_code": c.get("exit_code"), "timed_out": c.get("timed_out")}
                for c in (receipt.get("commands_served") or [])
                if str(c.get("task") or "").startswith("env-selfcheck")
            ]
            note = TaskMemory.open(options.memory).remember(
                instruction, instruction_requirements(instruction), checked
            )
            receipt["memory"] = {
                "path": str(options.memory),
                "instruction_digest": note.instruction_digest,
                "verified": note.verified,
            }
        _write_json_new(receipt_path, receipt)
        context.metadata = {"rwkv_clm_terminal": receipt}
        if process is None or process.timed_out or process.exit_code not in {0, 2}:
            raise RuntimeError(
                f"Rust swarm exited abnormally ({execution}); see swarm.stderr.log"
            )
