"""Regression guard ensuring AGENTS.md never exceeds the 22 KB rule-truncation ratchet."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTS_MD = REPO_ROOT / "AGENTS.md"
MAX_AGENTS_MD_BYTES = 22_000  # 2 KB headroom under Antigravity's 24,000-byte hard cap


def test_agents_md_under_truncation_ratchet() -> None:
    raw = AGENTS_MD.read_bytes()
    assert len(raw) <= MAX_AGENTS_MD_BYTES, (
        f"AGENTS.md is {len(raw)} bytes (limit {MAX_AGENTS_MD_BYTES}, Antigravity truncates at 24,000). "
        "Move verbose details to docs/CAMPAIGN_GOVERNANCE.md so critical mandates are never silently dropped."
    )


def test_agents_md_contains_core_mandates_before_truncation_limit() -> None:
    prefix = AGENTS_MD.read_bytes()[:MAX_AGENTS_MD_BYTES].decode("utf-8", errors="ignore")
    required = [
        "Cross-Repo Rising-Tide Mandate",
        "Lattice-First Orchestration Mandate",
        "Upstream Friction:",
        "docs/CAMPAIGN_GOVERNANCE.md",
    ]
    for marker in required:
        assert marker in prefix, f"AGENTS.md missing required mandate marker {marker!r} within first {MAX_AGENTS_MD_BYTES} bytes"
