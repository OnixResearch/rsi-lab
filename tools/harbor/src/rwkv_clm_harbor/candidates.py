"""Executing-and-comparing candidates: the first proposal the instruction accepts wins.

Every *signal* mechanism tried in this repo - advice, component observation, executed feedback - left
`large-scale-text-editing`'s byte-equivalence gap where it was (docs/RESULTS.md, 2026-10-31). What no
arm has tried is *constructing by trial*: let the proposer offer several candidates for one step, run
each inside the container, and keep the first whose command leaves the instruction's own acceptance
test passing. The harness does the comparing, so the proposer never has to reason about a diff - it
only has to vary.

Declaration, from the task instruction, never from a verifier test: `name|shell command` that exits 0
iff the current state is acceptable. Candidates are tried in order; the first accepted one is the step
the runtime sees. Rejected candidates are an observation the *next* attempt reads, so a retry is not a
repeat.

A candidate is only ever tried inside a branch of the environment (`TrialIsolation`), because the
runtime executes the chosen command itself (issue #47): running it here as well made every step do its
work twice, let a rejected candidate's effects help the next one pass, and made candidate order decide
the outcome. With no isolation wired, `propose` executes nothing and returns the inner proposer's first
gatekeeper-admitted proposal, recording the refusal in `trials`.

The environment's gatekeeper runs *before* any trial (issue #110). `EnvironmentServer` binds its
`refusal(task, command)` predicate (capabilities, then artifact ownership) through `bind_gatekeeper`
(or `capabilities` may be passed directly); a candidate it refuses is never executed, not even in a
fork, never stands as a fallback, and reaches the next attempt as a `candidate_refused` observation.
The proposal handed back is therefore validated by the same predicate the server's `run` applies, and
`run` executes only that offered text.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .probes import probe_excerpt
from .terminal import Capabilities, Proposal, Proposer


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1e3, 3)


class TrialIsolation(Protocol):
    """A throwaway branch of the live environment a candidate may be run in (issue #47).

    `fork` returns something with the live environment's `exec` (and, for a real container, its
    revision); `discard` drops the branch without touching live state. A branch must start from the
    revision the live environment is at when `fork` is called, or the candidate was not tried against
    the state the runtime will commit to.
    """

    async def fork(self) -> Any: ...

    async def discard(self, branch: Any) -> None: ...


@dataclass
class AcceptingProposer:
    """Ask ``inner`` for up to ``candidates`` proposals per step; keep the first accepted."""

    inner: Proposer
    environment: Any
    accept_command: str
    #: A **free** precondition that says whether the acceptance test can be judged at all, e.g.
    #: `test -x /app/release` for a task whose acceptance runs a binary the proposer must build.
    #: Without it a per-step acceptance gate spends the episode rejecting candidates before their
    #: artifact exists: measured, one release-crash episode collapsed to 25 commands against 61 plain.
    accept_when_command: str | None = None
    candidates: int = 3
    accept_timeout_sec: int = 120
    #: Where a candidate may be run and thrown away. `None` = no isolation is wired, so nothing is
    #: executed here (issue #47); the step proceeds with the first proposal and the runtime runs it.
    isolation: TrialIsolation | None = None
    #: Direct capability policy (optional when bound via `EnvironmentServer.bind_gatekeeper`).
    capabilities: Capabilities | None = None
    #: The environment's gatekeeper, `(task, command) -> reason | None`, consulted before a
    #: candidate executes anywhere (issue #110). Bound by `EnvironmentServer`.
    gate: Callable[[str, str], str | None] | None = None
    #: What each attempt did, for the receipt.
    trials: list[dict[str, Any]] = field(default_factory=list)

    def bind_gatekeeper(self, gate: Callable[[str, str], str | None]) -> None:
        """Install the environment's refusal predicate (called by `EnvironmentServer`)."""
        self.gate = gate
        inner_bind = getattr(self.inner, "bind_gatekeeper", None)
        if callable(inner_bind):
            inner_bind(gate)

    def _refusal(self, task: str, command: str) -> str | None:
        if self.capabilities is not None:
            reason = self.capabilities.refuse(command)
            if reason is not None:
                return reason
        if self.gate is not None:
            return self.gate(task, command)
        return None

    def isolation_summary(self) -> dict[str, Any] | None:
        """What the isolation contract was and what it cost, for the receipt."""
        if self.isolation is None:
            return None
        summary = getattr(self.isolation, "summary", None)
        return summary() if callable(summary) else {"contract": type(self.isolation).__name__}

    async def propose(self, request: dict[str, Any]) -> list[Proposal]:
        task = str(request.get("task") or "")
        observations = list(request.get("observations") or [])
        last_admitted: Proposal | None = None
        for attempt in range(max(1, self.candidates)):
            proposals = await self.inner.propose({**request, "observations": list(observations)})
            if not proposals:
                return [last_admitted] if last_admitted is not None else []
            proposal: Proposal | None = None
            for candidate in proposals:
                if candidate.sql:
                    proposal = candidate
                    break
                reason = self._refusal(task, candidate.command)
                if reason is not None:
                    # Refused before anything executes: no fork, no trial, no live run.
                    self.trials.append({
                        "attempt": attempt,
                        "refused": "gatekeeper",
                        "reason": reason,
                        "command": candidate.command,
                    })
                    observations.append({
                        "step": len(observations),
                        "source": "candidate_refused",
                        "command": candidate.command,
                        "exit_code": 1,
                        "stdout": "",
                        "stderr": f"refused: {reason}; propose a different command",
                    })
                    continue
                proposal = candidate
                break
            if proposal is None:
                continue
            if proposal.sql:
                # A statement the runtime runs against the shared database cannot be tried here
                # first: the harness has no business executing it twice.
                return [proposal]
            if self.isolation is None:
                # Nothing may be executed against live state (issue #47): the runtime runs the
                # chosen command exactly once, and a candidate that was never tried cannot pass
                # because a rejected sibling changed the environment.
                self.trials.append({"attempt": attempt, "refused": "no isolation contract",
                                    "command": proposal.command})
                return [proposal]
            wall = time.perf_counter()
            cpu_started = time.process_time()
            fork_started = time.perf_counter()
            try:
                branch = await self.isolation.fork()
            except Exception as exc:  # noqa: BLE001 - no fork means no trial, never a live run
                self.trials.append({"attempt": attempt, "refused": "isolation unavailable",
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "fork_ms": _ms(fork_started)})
                return [proposal]
            fork_ms = _ms(fork_started)
            run_ms = accept_ms = discard_ms = 0.0
            try:
                run_started = time.perf_counter()
                try:
                    run = await branch.exec(proposal.command, timeout_sec=300)
                except Exception as exc:  # noqa: BLE001
                    # The candidate may have started and its outcome is unknown. It ran only in the
                    # fork, so live state is untouched; the step proceeds unjudged.
                    self.trials.append({"attempt": attempt, "isolated": True,
                                        "execution_unknown": True,
                                        "error": f"{type(exc).__name__}: {exc}",
                                        "fork_ms": fork_ms,
                                        "wall_ms": round((time.perf_counter() - wall) * 1e3, 3)})
                    return [proposal]
                run_ms = _ms(run_started)
                if self.accept_when_command is not None:
                    gate = await branch.exec(
                        self.accept_when_command, timeout_sec=self.accept_timeout_sec
                    )
                    if int(getattr(gate, "exit_code", 1) or 0) != 0:
                        # Not judgeable yet: the artifact does not exist. The candidate stands, unjudged.
                        self.trials.append({"attempt": attempt, "isolated": True,
                                            "run_exit": int(getattr(run, "exit_code", 1) or 0),
                                            "accept_exit": None,
                                            "gate_exit": int(getattr(gate, "exit_code", 1) or 0)})
                        return [proposal]
                accept_started = time.perf_counter()
                accept = await branch.exec(self.accept_command, timeout_sec=self.accept_timeout_sec)
                accept_ms = _ms(accept_started)
                exit_code = int(getattr(accept, "exit_code", 1) or 0)
                self.trials.append({
                    "attempt": attempt,
                    "isolated": True,
                    "run_exit": int(getattr(run, "exit_code", 1) or 0),
                    "accept_exit": exit_code,
                })
                if exit_code == 0:
                    # A stale trial tested a state the runtime will not commit to.
                    stale = getattr(self.isolation, "stale", None)
                    if stale is not None and await stale(branch):
                        self.trials[-1].update({"refused": "stale revision",
                                                "wall_ms": round((time.perf_counter() - wall) * 1e3, 3)})
                        return []
                    return [proposal]
                if exit_code == 127:
                    # The acceptance test cannot be judged yet: the artifact it runs does not exist.
                    # Measured - treating this as a rejection collapsed one episode to 25 commands
                    # against 61 plain, with the release binary never built.
                    self.trials[-1]["accept_exit"] = 127
                    return [proposal]
                last_admitted = proposal
                feedback = str(getattr(accept, "stdout", "") or "") or str(getattr(accept, "stderr", "") or "")
                observations.append({
                    "step": len(observations),
                    "source": "candidate_rejected",
                    "command": proposal.command,
                    "exit_code": exit_code,
                    "stdout": probe_excerpt(feedback),
                    "stderr": "this candidate did not pass the instruction's acceptance test; try another",
                })
            finally:
                discard_started = time.perf_counter()
                await self.isolation.discard(branch)
                discard_ms = _ms(discard_started)
                if self.trials:
                    # Harness CPU, not the container's: the environment surface does not report it.
                    self.trials[-1].update({
                        "fork_ms": fork_ms, "run_ms": run_ms, "accept_ms": accept_ms,
                        "discard_ms": discard_ms,
                        "wall_ms": round((time.perf_counter() - wall) * 1e3, 3),
                        "cpu_ms": round((time.process_time() - cpu_started) * 1e3, 3),
                    })
        # Nothing accepted: the last gatekeeper-admitted candidate stands, never a refused one.
        return [last_admitted] if last_admitted is not None else []
