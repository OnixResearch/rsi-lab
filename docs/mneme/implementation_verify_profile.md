# Mneme Wave Verification Profile (`rsi-lab.wave-verify.v1`) & Live MCP Integration

## 1. Empirical Scope of `mneme implementation` in `mneme 0.1.0`

Inspection of `mneme 0.1.0` (`mneme implementation {project,profile,verify,check}` and `mneme-cli`'s `implementationcmd/{profile,projection,verify}.rs`) establishes two architectural facts:

1. **`mneme implementation` is currently hardcoded to the Mneme repository's own OpenSpec/Kiln controller catalog:**
   - `mneme implementation project --root .` on `rsi-lab` exits `2` (`status: "invalid"`, `handoff.sourceKind: "unsupported"`, diagnostic `plan-invalid: docs/plan.json: No such file or directory`) because it expects Mneme's own `docs/plan.json` + `scripts/required-capabilities.mjs` (`mneme.openspec-work-projection` v3).
   - `mneme implementation profile --root . bootstrap` fails (`scripts/loop-state.mjs: No such file or directory`) because `implementationcmd/profile.rs` hardcodes 12 Mneme-repo `PROFILE_SOURCE_PATHS`, 12 Mneme-repo `ADMITTED_GATES` (`mneme-notes`, `mneme-desktop`, `mneme-eval`, `mneme-cli`, etc.), and three fixed profile IDs (`mneme.bootstrap.v1`, `mneme.slice.v1`, `mneme.full-product.v1`).
2. **`mneme implementation verify` writes local observation files, not workspace ledger commits:**
   - It emits a local JSON `Observation` (`schema: "mneme.verification-observation"`, `version: 1`, `authority: "local-observation-only"`, `accepted: false`) plus SHA-256-indexed `stdout`/`stderr` `LogArtifact`s to `--artifact-dir` / `--report`, verified later with `mneme implementation check`.

## 2. `rsi-lab.wave-verify.v1` Verification Profile (`scripts/mneme-verify-wave.sh`)

To give `rsi-lab` the exact same tamper-evident local verification contract **plus** durable, content-addressed Mneme workspace persistence, `scripts/mneme-verify-wave.sh` implements `rsi-lab.wave-verify.v1`:

### Pinned Gates
1. **`wave-validate-spec`**:
   - Command: `rsi-run wave-validate-spec --spec <spec.json> --repo-root <repo_root>`
   - Auto-detects `RSI_RUN_BIN`, `rsi-run` in `PATH`, or `target/{release-fast,release,debug}/rsi-run`.
   - On hosts without a local prebuilt `rsi-run` binary (e.g., `linux-host-b` when Rust builds are offloaded to the 3-Spark fleet per `AGENTS.md §5`), records explicit disposition `skipped_no_local_binary` unless `--allow-cargo-run` or `--require-spec-validator` is passed — never fabricates a gate pass.
2. **`audit-wave`**:
   - Command: `python3 scripts/audit-wave.py --spec <spec.json> --evidence-dir <evidence_dir> --json`
   - Enforces `AGENTS.md §7.6` instrument invariants + 0-mismatch independent recomputation (`AUDIT_PASS`, `mismatch_count == 0`).
   - Strictly aggregate-only: scans parsed JSON output for forbidden per-task/EVAL keys (`eval_rows`, `per_task_rows`, `raw_token_ids`, `verify_detail`) and aborts if any appear.

### Tamper-Evident Local Observation & Independent Recheck
- Emits `observation.json` (`schema: "rsi-lab.wave-verification-observation"`, `version: 1`, `profileId: "rsi-lab.wave-verify.v1"`, `authority: "local-observation-only"`, `accepted: false`) with:
  - Pinned `sourceBindings` (`spec` SHA-256 + `scripts/audit-wave.py` SHA-256), `candidateCommit`, `candidateTree`.
  - Per-gate `argv`, `disposition`, `exitCode`, `elapsedMs`, and SHA-256-indexed `stdout`/`stderr` `LogArtifact`s under `<artifact-dir>/logs/`.
  - Strictly aggregate-only `specValidationSummary` and `auditSummary`.
- Independent recheck (`--check <observation.json> [--report-sha256 <hex>]`, mirroring `mneme implementation check`) re-hashes the report, every captured log artifact, and current repo `sourceBindings`, reporting `integrity: "valid" | "invalid"` and `sourceBindingState: "matched" | "drifted"`.

### Durable Mneme Workspace Ingestion
- Renders a content-deterministic, zero-host-path, strictly aggregate-only AsciiDoc note to `<workspace>/working/rsi-lab/verifications/<wave_slug>.adoc` with three explicit anchors:
  - `[[verify-<wave_slug>]]` (metadata & pinned source SHA-256 bindings)
  - `[[verify-<wave_slug>-gates]]` (gate dispositions, exit codes, and `stdout`/`stderr` SHA-256 digests)
  - `[[verify-<wave_slug>-aggregates]]` (verdict, custody digests, budgets, invariants, Stage 2c aggregates)
- Commits via Mneme's native CAS/idempotent CLI:
  ```bash
  mneme document import \
    --scope project:rsi-lab \
    --actor mneme-verify-wave \
    --idempotency-key "wave-verify:<wave_slug>:<adoc_sha256_prefix16>" \
    [--dry-run] \
    <workspace> "rsi-lab/verifications/<wave_slug>.adoc"
  ```
- Because the rendered AsciiDoc excludes ephemeral `runId`/`elapsedMs` (retained in local `observation.json`), re-running verification on identical inputs yields a bit-identical `adocSha256`, zero `previewDiagnostics`, and 100% idempotent Mneme replay (`sequence` and `documentId` unchanged).

## 3. Verified Commands

### Dry-Run Validation (Zero Vault Writes)
```bash
scripts/mneme-verify-wave.sh \
  --spec docs/prereg/sprint23_wave_w7_rustcore8_spec.json \
  --evidence-dir data/evidence/wave_w7_rev6 \
  --workspace /path/to/mneme-workspace \
  --dry-run
```

### Live Durable Import Into a Mneme Workspace
```bash
scripts/mneme-verify-wave.sh \
  --spec docs/prereg/sprint23_wave_w7_rustcore8_spec.json \
  --evidence-dir data/evidence/wave_w7_rev6 \
  --artifact-dir /tmp/wave-w7-rev6-verify \
  --workspace /workspace/.local/share/mneme \
  --scope project:rsi-lab
```

On a Spark worker with a prebuilt `rsi-run` binary, add `--rsi-run-bin target/release-fast/rsi-run --require-spec-validator` to enforce both gates end-to-end.

### Independent Recheck of a Prior Observation
```bash
scripts/mneme-verify-wave.sh \
  --check /tmp/wave-w7-rev6-verify/observation.json \
  --report-sha256 <64-hex-sha256>
```

## 4. Live `mneme agent mcp` Stdio Registration

`mneme agent mcp --session <SESSION_JSON>` serves newline-delimited JSON-RPC 2.0 (`protocolVersion: "2024-11-05"`) over stdin/stdout and re-reads `<SESSION_JSON>` before each call so scope changes apply without restarting the server.

### Session Document Schema (`mneme_api::SessionConfig`)
```json
{
  "principal": "antigravity",
  "workspace_root": "/workspace/.local/share/mneme",
  "scopes": [
    "project:rsi-lab",
    "user:default"
  ]
}
```
- **Why `/workspace/.local/share/mneme` for user-global MCP config:** It is the user's primary cross-project Mneme workspace (backed up automatically by `mneme-vault-sync.service`) and holds both `project:rsi-lab` (all committed vault notes, direction profile, and Wave W8 research investigation) and `user:default`, whereas `rsi-lab-mneme` is `project:rsi-lab`-only.

### Exposed MCP Tools (`12` total)
1. `mneme_command` — tagged-JSON `mneme.agent-command` envelope execution
2. `mneme_image` — read authorized retained PNG/JPEG attachments
3. `mneme_capabilities` — API versions, operations, and recall/reasoning modes
4. `mneme_recall` — bounded read-only recall (lexical/current defaults)
5. `mneme_explain` — read-only bounded evidence explanation
6. `mneme_resume` — read-only checkpoint inspection
7. `mneme_proposal_inspect` — read-only proposal/assertion lifecycle inspection
8. `mneme_record` — explicit Preserves record + source blob recording (never auto-accepts)
9. `mneme_accept` — explicit validated acceptance promotion path
10. `mneme_revise` — explicit supersede/correct/dispute/retract transition
11. `mneme_forget` — explicit retention-backed forgetting
12. `mneme_direction_context` — bounded read-only project direction handoff context
