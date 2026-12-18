"""Counterexample minimisation: hand the proposer the *smallest* failing case, not a verdict.

Every family in the repo's roster had its verdict by 2026-10-31 (docs/RESULTS.md, "task
decomposition"), and one stable task still fails one verifier test under every mechanism tried. The
new family this file names: treat the candidate as a program with an input space, search that space
for a failing input, and minimise it before reporting. A proposer that sees "max_concurrent=1,
tasks=2 raises CancelledError" has a case to fix; one that sees a failed test name does not.

Declared from the instruction, per arm:

    name|n1,n2,...|command template using {n}

Each declared number becomes a dimension of the input space; the harness tries the combinations from
smallest total to largest and reports the first that fails, with the command's own output."""

from __future__ import annotations

import itertools
from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    name: str
    params: tuple[int, ...]
    template: str

    def command(self, values: tuple[int, ...]) -> str:
        """Substitute {0}, {1}, ... in place.

        NOT ``str.format``: the templates are Python snippets full of literal braces
        (``{'peak': 0}``), which format reads as fields and raises on - measured, the first arm had
        one scenario erroring at every step for exactly that reason.
        """
        out = self.template
        for index, value in enumerate(values):
            out = out.replace("{" + str(index) + "}", str(value))
        return out


def parse_scenarios(items: list[str] | None) -> list[Scenario]:
    """["cancel|1,2,3|python3 -c '...{n}...'"] -> [Scenario(...)]"""
    out: list[Scenario] = []
    for item in items or []:
        name, sep, rest = item.partition("|")
        params_text, sep2, template = rest.partition("|")
        name = name.strip()
        if not sep or not sep2 or not name or not template.strip():
            raise ValueError(f"a scenario wants name|n1,n2,...|command template, got {item!r}")
        try:
            params = tuple(int(p) for p in params_text.split(",") if p.strip())
        except ValueError as e:
            raise ValueError(f"scenario {name!r}: unreadable numbers {params_text!r}: {e}") from e
        if not params:
            raise ValueError(f"scenario {name!r} has no numbers to vary")
        out.append(Scenario(name=name, params=params, template=template.strip()))
    return out


def combos(scenario: Scenario) -> list[tuple[int, ...]]:
    """The input space, smallest total first: a minimal failing case shows up early."""
    space = [list(range(p)) for p in scenario.params]
    return sorted(itertools.product(*space), key=lambda v: (sum(v), v))


async def minimal_failure(environment, scenario: Scenario, timeout_sec: int = 120):
    """First failing combination in size order: (values, output) or None if none fails."""
    for values in combos(scenario):
        result = await environment.exec(scenario.command(values), timeout_sec=timeout_sec)
        exit_code = int(getattr(result, "exit_code", 1) or 0)
        if exit_code == 2:
            continue  # the module is not there yet: nothing to vary
        if exit_code != 0:
            out = str(getattr(result, "stdout", "") or "") + str(getattr(result, "stderr", "") or "")
            return values, out
    return None
