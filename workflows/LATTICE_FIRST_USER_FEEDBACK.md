# First Real-World User Engineering Report: `OnixResearch/lattice`

**Context:** Turning `rsi-lab`'s (`rwkv-clm`) real `Nemotron-3.5-Lightning` + `noble-ssa/0` Phase-1 Bootstrap and Phase-3 Autonomous Forked-Clone Self-RSI (`G0* -> G1 -> G2`) pipelines into runnable typed Lattice Nickel workflows (`workflows/nemotron-phase1-bootstrap.ncl` and `workflows/nemotron-phase3-fork-rsi.ncl`).

**Tested Revision:** `OnixResearch/lattice` `main` @ `b6e318d` (`chore: archive role protocol runtime profile`), built via `CARGO_TARGET_DIR=~/.cargo-target/lattice nix develop --no-update-lock-file --command cargo build --release --locked --bin lattice -j 8` (4m03s, 54.5 MB binary).

**Existing Open Issues Checked for Deduplication (`gh issue list -R OnixResearch/lattice --limit 40` — 19 open issues):**
`#5, #6, #7, #9, #10, #11, #12, #24, #25, #26, #33, #34, #35, #36, #37, #38, #39, #40, #41` — all are roadmap/architecture evaluations (Cloud Hypervisor VMs, Iroh gateway, Pi/OMP worker contract, Cairn compiler, agent profiles, behavior trees, TrajectoryStore, MCP code mode, TUI streaming markdown). **Zero** of the 10 concrete runtime bugs and DX friction items below duplicate any existing open issue.

---

## Summary Table

| # | Priority | Kind | Title | Dedup |
|---|---|---|---|---|
| 1 | **P0** | `bug` | `lattice run` unconditionally fails closed (`AuthorityUnavailable`) on all effectful nodes, breaking the documented quickstart with zero error message | New |
| 2 | **P0** | `bug` | `condition` node non-matching branches do NOT skip downstream effectful nodes (they still execute with empty stdin) | New |
| 3 | **P1** | `bug` | `lattice --init` writes literal `data_dir = "~/.lattice"` which is never tilde-expanded, creating a literal `./~/` directory in `$PWD` | New |
| 4 | **P1** | `bug` | `lattice import` renumbers node/port IDs without rewriting `{{ node:N:port:P }}` expression references | New |
| 5 | **P1** | `bug` | Expression parser rejects whitespace before `\|` (`{{ node:0:port:1 \| trim }}`) and has no escape syntax for literal `{{`/`}}` | New |
| 6 | **P1** | `bug` | Hardcoded `/tmp/lattice.log` truncates concurrent runs; `runs show` omits failure reasons with no opt-in diagnostic flag | New |
| 7 | **P1** | `dx-friction` | `lattice import` and `workflow-exchange serve` swallow all Nickel & validation diagnostics into opaque one-liners | New |
| 8 | **P1** | `dx-friction` | No CLI to query a saved workflow's exact `workflow_revision` hash and no CLI client for `workflow-exchange` dispatch/observe | New |
| 9 | **P2** | `dx-friction` | Missing `--version` / `-V` flag on `lattice` CLI and no runtime `--env` / `--input` parameter passing on `lattice run` | New |
| 10 | **P2** | `enhancement` | `PortableNodeConfig` requires shell fields on pure control-flow nodes, and `WorkflowRequest` hard-requires `kiln` linkage for non-Kiln consumers | New |

---

## Detailed Issue Drafts (Ready for `gh issue create -R OnixResearch/lattice`)

### Issue 1: `lattice run` unconditionally fails closed (`AuthorityUnavailable`) on all effectful nodes, breaking documented quickstart

- **Kind:** `bug`
- **Severity / Priority:** `P0`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
Follow the exact quickstart in `examples/README.md`:
```bash
lattice --config ./demo/config.ncl --init
lattice --config ./demo/config.ncl import examples/workflows/csv-cleanup-report.ncl
lattice --config ./demo/config.ncl run csv-cleanup-report --output json
```
Observed output (exit code `1`):
```json
{"run_id":0,"workflow_name":"csv-cleanup-report","status":"failed","node_count":5,"steps_run":5,"completed":0,"failures":1,"cache_hits":0}
```
Root cause in `src/headless/shell.rs:32` (`run_saved_workflow_with_app_config`):
```rust
let authority_provider = crate::engine::effect::execution::UnavailableRunContextSource;
```
`tests/test_headless.rs:657` explicitly asserts `!output.status.success(), "default product execution must fail closed"`, yet `examples/README.md` still presents `lattice run daily-digest --output json` as a working command, and neither `lattice run` nor `lattice runs show 0` tells the operator *why* node 0 failed (`AuthorityUnavailable`). The only working execution path for effectful workflows is `lattice workflow-exchange serve` with a hand-authored `route_exact` handler profile plus a custom Rust Unix-socket client (~320 LOC).

**Proposed Fix / Improvement:**
1. Add an explicit, auditable local authority opt-in on `lattice run` (parallel to `lattice operation run --confirm-read-only`), e.g. `--allow-local-effects` or `--authority-profile <path.ncl>`, backed by a `LocalExactWorkflowAuthorityProvider` that binds the exact saved workflow revision, run ID, and Basalt contract.
2. When `lattice run` denies an effect under `UnavailableRunContextSource`, surface the exact denial reason (`AuthorityUnavailable`) in stderr/JSON summary instead of silently reporting `failures: 1`.
3. Update `examples/README.md` to match the real CLI contract.

---

### Issue 2: `condition` node non-matching branches do NOT skip downstream effectful nodes

- **Kind:** `bug`
- **Severity / Priority:** `P0`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
In a workflow with `src ("PROMOTE")` → `condition (promote: eq:PROMOTE, hold: eq:HOLD)` → `branch_a` (wired to `promote`) and `branch_b` (wired to `hold`):
- `condition` only emits a value on the `promote` port.
- **Expected:** `branch_b` (wired exclusively to the unmatched `hold` output port) is marked `Skipped` and does NOT execute its shell command.
- **Actual:** `branch_b` executes its shell command with empty stdin (`state: "completed", successful: true`) and creates side effects (`touch $PROBE_OUT/b.txt` actually created `b.txt`!).
- Code evidence: `src/engine/executor.rs` only marks a node `Skipped` when `Merge` lacks required inputs (line 2245) or `durable_runner_decision != Execute` (line 2555). Unemitted `Condition` output ports do not propagate a branch-skip / cancellation token to downstream nodes.

**Safety Impact:** For fail-closed gates (like our `blind-lockbox-gate` guarding a single-use `environment-lab` blind lockbox), an operator relying on Lattice's `condition` node would **spend a single-use blind lockbox even when the gate evaluated to `HOLD`** unless every downstream shell script manually re-checks its stdin!

**Proposed Fix / Improvement:**
Propagate explicit branch deactivation from `Condition` nodes through Choregraph's readiness/lifecycle decisions so any node whose incoming edge originates from an unselected condition branch is marked `Skipped` (and `Merge` with `first` / `any` policies can join after mutually exclusive branches without deadlocking).

---

### Issue 3: `lattice --config <path> --init` writes literal `data_dir = "~/.lattice"` which is never tilde-expanded

- **Kind:** `bug`
- **Severity / Priority:** `P1`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
```bash
T=$(mktemp -d /tmp/lattice-cfg.XXXX)
cd "$T"
lattice --config "$T/config.ncl" --init
lattice --config "$T/config.ncl" import examples/workflows/csv-cleanup-report.ncl
ls -la "$T/~/.lattice"
# -> -rw-r--r-- ... lattice.redb  (literal directory named `~` created in $PWD!)
```
Root cause: `src/config/default.ncl:57` writes `data_dir = "~/.lattice"`. `src/main.rs:1899` calls `shellexpand` on `--config`, but `src/config/mod.rs:385` (`load_app_config`) deserializes `AppConfig.data_dir` directly into `PathBuf` without expanding `~/`. Every invocation from a different `$PWD` silently creates a brand-new `./~/.lattice/lattice.redb` in the current working directory!

**Proposed Fix / Improvement:**
1. Expand leading `~/` in `load_app_config` (or resolve relative `data_dir` against the config file's parent directory).
2. Better yet, when `--config <dir>/config.ncl --init` is called with a non-default directory, write `data_dir = "<dir>/data"` (or `./data` resolved relative to the config file) so isolated test/CI configs are actually isolated.

---

### Issue 4: `lattice import` renumbers node and port IDs without rewriting `{{ node:N:port:P }}` expression references

- **Kind:** `bug`
- **Severity / Priority:** `P1`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
Author a valid Nickel workflow using 1-based IDs (just like every file in `examples/workflows/`, e.g. node `5` port `51` → node `7` port `70`) with an expression reference `command = "echo got {{ node:5:port:51|trim }}"`:
```bash
lattice --config "$T/config.ncl" import expr.ncl
# Import failed: node 1 has invalid expression dependency at shell.command: expression reference names a missing producer node
```
Why: `portable_to_workflow` renumbers nodes to `0, 1, ...` and ports sequentially (`0, 1, 2, 3, 4, ...`) and remaps `edges`, but does **not** remap `{{ node:N:port:P }}` references inside config strings before running `extract_expression_dependencies`. Writing `{{ node:0:port:1|trim }}` (using post-renumbering IDs instead of source IDs) makes import succeed!

**Proposed Fix / Improvement:**
Apply the same `(old_node_id -> new_node_id, old_port_id -> new_port_id)` remap table used for `edges` to all expression-bearing fields in `portable_to_workflow`, OR preserve portable node/port IDs on import.

---

### Issue 5: Expression parser rejects whitespace around `|` and provides no escape syntax for literal `{{` / `}}`

- **Kind:** `bug`
- **Severity / Priority:** `P1`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
1. Whitespace before `|`:
   `command = "echo {{ node:0:port:1 | trim }}"` fails import with:
   `Import failed: node 1 has invalid expression dependency at shell.command: invalid expression syntax: port id must be an unsigned integer`
   Root cause: `crates/lattice-core/src/expressions.rs:148` splits on `|` and calls `parse_identifier(port, "port id")` without `.trim()` (even though `parse_transform` trims the transform side!).
2. No escape syntax: `contains_expression` checks `input.contains("{{") || input.contains("}}")`, so any shell command containing Go/Docker/jq templates or nested braces (e.g. `docker inspect --format '{{.State.Running}}'`) is unconditionally rejected as invalid Lattice expression syntax.

**Proposed Fix / Improvement:**
1. `.trim()` `reference`, `node`, and `port` in `parse_reference`.
2. Add an explicit escape sequence (e.g. `\{{` or `{{{`) or a per-node `evaluate_expressions: bool` opt-out so shell commands with literal braces are usable.

---

### Issue 6: Hardcoded `/tmp/lattice.log` truncates concurrent runs; `runs show` omits error reasons

- **Kind:** `bug`
- **Severity / Priority:** `P1`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
- `src/main.rs:34`: `const LOG_FILE_PATH: &str = "/tmp/lattice.log";`
- `src/main.rs:545`: `let log_file = std::fs::File::create(LOG_FILE_PATH).ok();`
  Every `lattice` invocation truncates `/tmp/lattice.log` globally across all configs and concurrent runs (and fails silently if another user owns `/tmp/lattice.log`).
- Meanwhile, `lattice runs show 0 --output json` intentionally emits `error_present: true` with `errors=omitted`, and `/tmp/lattice.log` doesn't even log the node failure reason at `-v` (`DEBUG`) level, leaving the operator completely blind as to why a node failed.

**Proposed Fix / Improvement:**
1. Write logs to `<data_dir>/lattice.log` (or stderr when `-v` is passed in headless mode, or `LATTICE_LOG_FILE`), opening in append mode rather than truncating `/tmp/lattice.log`.
2. Add a redacted error-code field (e.g. `error_code: "authority_unavailable" | "exit_nonzero" | "timeout"`) to `runs show` so operators can diagnose failures without leaking arbitrary stdout/stderr payloads.

---

### Issue 7: `lattice import` and `workflow-exchange serve` swallow all Nickel & profile validation errors

- **Kind:** `dx-friction`
- **Severity / Priority:** `P1`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
- Any Nickel syntax/contract/recursion error during `lattice import foo.ncl` prints only:
  `Import failed: Nickel evaluation failed: Nickel evaluation failed` (literally duplicated, with zero file/line/column/message!).
- Any error in a handler profile passed to `lattice workflow-exchange serve --profile p.ncl` prints only:
  `workflow exchange handler profile is invalid` (zero indication whether it was Nickel parse error, JSON/Nickel syntax, missing non-claim, wrong `workflow_revision`, unsorted route, or bad socket path!).
- Root cause: `src/nickel/mod.rs:28` collapses `nickel_eval::NickelError` into a 6-variant unit enum `SafeFailure` discarding line/column/span, and `src/workflow_exchange/application/service.rs:12-14` maps all 3 stages (`evaluate_file`, `from_value`, `validate_handler_profile`) to `ApplicationError::Profile`.

**Proposed Fix / Improvement:**
Preserve structured non-secret diagnostics (Nickel error kind + line/column + contract field path; `ProfileError` variant name like `ProfileError::RouteOrder` or `ProfileError::SocketPath`) when rendering CLI errors on stderr.

---

### Issue 8: No CLI to inspect a saved workflow's `workflow_revision` hash and no CLI client for `workflow-exchange`

- **Kind:** `dx-friction`
- **Severity / Priority:** `P1`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
To configure `lattice workflow-exchange serve --profile <p.ncl>` (or `orchestration start`), `docs/workflow-exchange-application.md` says:
> "1. Import and review the saved Lattice workflow. 2. Get its exact workflow revision identity."

Yet `lattice` has **no** `workflow inspect` / `workflow revision <name>` subcommand! The only way we could extract the exact `workflow_revision` hash from the CLI without modifying `lattice` was a workaround: feeding a dummy orchestration file with `content_hash = "000...000"` into `lattice orchestration validate --output json` and reading the real `workflow_revision.content_hash` out of the validation error JSON!
Similarly, Lattice ships `workflow-exchange serve` with no corresponding `workflow-exchange dispatch` / `observe` CLI, forcing every first-time user to write and compile a standalone Rust client against `lattice-workflow-contract` + `lattice-workflow-transport`.

**Proposed Fix / Improvement:**
1. Add `lattice workflow list` and `lattice workflow show <name> --output json` returning `{ name, workflow_revision, nodes: [{ id, label, kind }], edges }`.
2. Add `lattice workflow-exchange dispatch --socket <path> --profile <p.ncl> --request <r.ncl> --wait` (or a `lattice-exchange-cli` binary in the workspace).

---

### Issue 9: Missing `--version` / `-V` flag and no runtime parameter/env injection on `lattice run`

- **Kind:** `dx-friction`
- **Severity / Priority:** `P2`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
```bash
lattice --version
# error: unexpected argument '--version' found
#   tip: a similar argument exists: '--verbose'
```
(`#[command(name = "lattice", about = "...")]` in `src/main.rs:47` omits `version`.)
Additionally, `lattice run <workflow>` has no `--env KEY=VAL` or `--input` flag; passing run-specific paths (like a workspace directory or eval endpoint) requires relying on ambient process environment inheritance rather than explicit, auditable run inputs.

**Proposed Fix / Improvement:**
1. Add `version` to `#[command(...)]` on `Args` (plus optional git revision from `build.rs`).
2. Support typed `--input key=value` (or `--params-file`) on `lattice run` bound into the run's input hash and replay ledger.

---

### Issue 10: `PortableNodeConfig` requires shell fields on control-flow nodes, and `WorkflowRequest` hard-requires `kiln` linkage

- **Kind:** `enhancement`
- **Severity / Priority:** `P2`
- **Dedup check:** Not covered by any open issue (`#5..#41`).

**Exact Repro / Evidence:**
1. In `src/workflow_format.rs:123-203`, `PortableNodeConfig` marks `command`, `cwd`, `env`, `timeout_secs`, and `pipe_stdin` as non-default required fields even when `kind = "condition"` or `kind = "merge"`. Every hand-written Nickel workflow must stuff dummy `command = "", cwd = [], env = [], timeout_secs = 60, pipe_stdin = true` into pure control-flow nodes.
2. In `crates/lattice-workflow-contract/src/model.rs:285`, `WorkflowRequest.kiln: KilnLinkage` is a required non-optional struct containing 5 BLAKE3 identities (`effect_identity`, `attempt_identity`, `candidate_identity`, `pipeline_revision_identity`, `workflow_policy_identity`). Non-Kiln consumers (like `rsi-lab` ML pipelines) must fabricate 5 fake BLAKE3 hashes just to pass contract admission.

**Proposed Fix / Improvement:**
1. Add `#[serde(default)]` to shell-only fields on `PortableNodeConfig` (or support a tagged union per node kind in the Nickel contract).
2. Make `WorkflowRequest.kiln` `Option<KilnLinkage>` (or a tagged `ConsumerLinkage` enum: `Kiln(...) | Generic { consumer_id, run_ref }`) so non-Kiln consumers don't have to forge Kiln identities.
