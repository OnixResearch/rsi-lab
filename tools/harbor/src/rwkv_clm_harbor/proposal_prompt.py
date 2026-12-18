"""Shared instruction/observation rendering for local and teacher proposers.

The student and teacher are allowed the same task material. Only their response-format cue
differs: the teacher emits a JSON envelope, while the byte actor emits one command line.
"""

from __future__ import annotations

from typing import Any

PROMPT_STREAM_BYTES = 1500


def render_proposal_prompt(
    request: dict[str, Any],
    observations: list[dict[str, Any]],
    *,
    max_steps: int,
    asked: int,
    self_check_max_steps: int,
    self_check_task_prefix: str,
    peer_history: int,
    response_cue: str,
    note: str | None = None,
) -> str:
    """Render only instruction, observed outcomes and peer commands for a proposer."""
    instruction = str(request.get("question") or "").strip()
    lines = [f"Task instruction:\n{instruction}\n", "Steps you already took (oldest first):"]
    if not observations:
        lines.append("  (none)")
    for i, obs in enumerate(observations, 1):
        stdout = str(obs.get("stdout") or "")[-PROMPT_STREAM_BYTES:]
        stderr = str(obs.get("stderr") or "")[-PROMPT_STREAM_BYTES:]
        exit_code = obs.get("exit_code")
        flags = []
        if obs.get("timed_out"):
            flags.append("timed out")
        if obs.get("truncated"):
            flags.append("truncated")
        sql = obs.get("sql")
        shown = f"sql: {sql}" if sql else f"$ {obs.get('command')}"
        lines.append(
            f"  {i}. {shown}\n"
            f"     exit: {exit_code}{' (' + ', '.join(flags) + ')' if flags else ''}\n"
            f"     stdout: {stdout!r}\n"
            f"     stderr: {stderr!r}"
        )
    peers = list(request.get("peers") or [])
    if peers:
        lines.append(
            "\nCommands other agents of this swarm already ran in the same container "
            "(do not repeat them; if one already printed what you need, use it; if "
            "your step VERIFIES work another part did, rerun that part's exact "
            "command from this list so the check is the same one):"
        )
        for peer in peers[-peer_history:]:
            out = str(peer.get("stdout") or "")[:PROMPT_STREAM_BYTES]
            err = str(peer.get("stderr") or "")[:PROMPT_STREAM_BYTES]
            lines.append(
                f"  - [{peer.get('task')} step {peer.get('step')}] $ {peer.get('command')}\n"
                f"      exit: {peer.get('exit_code')} stdout: {out!r}"
                + (f" stderr: {err!r}" if err else "")
            )
    ceiling = (
        self_check_max_steps
        if str(request.get("task") or "").startswith(self_check_task_prefix)
        else max_steps
    )
    left = ceiling - asked
    if left <= 2:
        lines.append(f"\nOnly {max(left, 0)} command(s) may still be run: make the last one count.")
    if note:
        lines.append(note)
    lines.append(response_cue)
    return "\n".join(lines)
