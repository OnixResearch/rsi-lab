# OnixResearch/rsi-lab (`rwkv-clm`) unified diff-routed shift-left pre-commit DAG (Lattice V5 / `ac8b8e40`).
#
# Auto-discovered and executed by `lattice pre-commit --fix` (installed into
# `.git/hooks/pre-commit` via `cargo xtask install-hooks`).
#
# Routes staged changes concurrently across specialized shift-left gates:
#   - Always: `lattice pre-commit hygiene` (host paths, lockfile SSH, secrets, vault policy)
#   - `*.rs`                                 -> `vein pre-commit` + fail-closed `cargo-octet guard --stdin --fail-on-errors`
#   - `*.nssa`                               -> `noble guard-nssa --stdin --file <rel> --fastvc` (when `noble` is installed)
#   - `docs/architecture.mneme`, `.cairn/**` -> `cairn validate --mneme-check` + `.cairn/claim-units.ncl` Nickel check
#   - `docs/vault/*.adoc`, `AGENTS.md`       -> `AGENTS.md` 22 KB size-cap/mandate check + Mneme vault AsciiDoc hygiene
#   - `tools/nemotron-rsi/*.py`              -> shift-left Python syntax/compile gate on staged blobs
#
# Validate:  lattice import --check workflows/pre-commit.ncl
# Lint:      lattice lint --strict workflows/pre-commit.ncl
# Simulate:  lattice sim --all-branches workflows/pre-commit.ncl
let Port = { id | Number, label | String, type_tag | String } in
let Node = {
  id | Number,
  label | String,
  x | Number,
  y | Number,
  input_ports | Array Port,
  output_ports | Array Port,
} in
let Edge = { source | Number, target | Number } in
let EnvVar = { key | String, value | String } in
let SecretEnvVar = {
  name | String,
  provider | String,
  key | String,
  field | Array String,
} in
let ConditionBranch = { label | String, predicate | String } in
let NodeConfig = {
  node_id | Number,
  kind | String,
  command | String,
  cwd | Array String,
  env | Array EnvVar,
  secret_env | Array SecretEnvVar,
  http_method | String,
  url | String,
  headers | Array EnvVar,
  body | Array String,
  file_operation | String,
  file_path | String,
  file_content | Array String,
  overwrite | Bool,
  allowed_roots | Array String,
  timeout_secs | Number,
  pipe_stdin | Bool,
  condition_branches | Array ConditionBranch | default = [],
  merge_policy | String | default = "",
  merge_required_inputs | Array String | default = [],
} in
let Meta = {
  name | String,
  description | String,
  created | String,
  modified | String,
} in
let Workflow = {
  meta | Meta,
  nodes | Array Node,
  edges | Array Edge,
  configs | Array NodeConfig,
} in

let root_shell_node = fun nid node_label px py => {
  id = nid,
  label = node_label,
  x = px,
  y = py,
  input_ports = [],
  output_ports = [
    { id = nid * 10 + 1, label = "stdout", type_tag = "string" },
    { id = nid * 10 + 2, label = "stderr", type_tag = "string" },
    { id = nid * 10 + 3, label = "exit", type_tag = "exitcode" },
  ],
} in

let routed_shell_node = fun nid node_label px py => {
  id = nid,
  label = node_label,
  x = px,
  y = py,
  input_ports = [
    { id = nid * 10, label = "stdin", type_tag = "string" },
  ],
  output_ports = [
    { id = nid * 10 + 1, label = "stdout", type_tag = "string" },
    { id = nid * 10 + 2, label = "stderr", type_tag = "string" },
    { id = nid * 10 + 3, label = "exit", type_tag = "exitcode" },
  ],
} in

let route_node = fun nid node_label px py branch_label => {
  id = nid,
  label = node_label,
  x = px,
  y = py,
  input_ports = [
    { id = nid * 10, label = "value", type_tag = "string" },
  ],
  output_ports = [
    { id = nid * 10 + 1, label = branch_label, type_tag = "string" },
  ],
} in

let shell_config = fun nid timeout env_vars cmd => {
  node_id = nid,
  kind = "shell",
  command = cmd,
  cwd = [],
  env = env_vars,
  secret_env = [],
  http_method = "",
  url = "",
  headers = [],
  body = [],
  file_operation = "",
  file_path = "",
  file_content = [],
  overwrite = false,
  allowed_roots = [],
  timeout_secs = timeout,
  pipe_stdin = false,
  condition_branches = [],
  merge_policy = "",
  merge_required_inputs = [],
} in

let route_config = fun nid branch_label pred => {
  node_id = nid,
  kind = "condition",
  command = "",
  cwd = [],
  env = [],
  secret_env = [],
  http_method = "",
  url = "",
  headers = [],
  body = [],
  file_operation = "",
  file_path = "",
  file_content = [],
  overwrite = false,
  allowed_roots = [],
  timeout_secs = 0,
  pipe_stdin = false,
  condition_branches = [
    { label = branch_label, predicate = pred },
  ],
  merge_policy = "",
  merge_required_inputs = [],
} in

let staged_worktree_env = [
  { key = "LATTICE_STAGED_WORKTREE", value = "1" },
] in

let classify = 1 in
let hygiene = 2 in
let route_rust = 3 in
let route_nssa = 4 in
let route_contracts = 5 in
let route_vault_agents = 6 in
let route_nemotron_py = 7 in
let check_rust = 10 in
let check_nssa = 11 in
let check_contracts = 12 in
let check_vault_agents = 13 in
let check_nemotron_py = 14 in
let merge_settled = 20 in

(
  {
    meta = {
      name = "rsi-lab-pre-commit",
      description = "Unified Lattice ac8b8e40 diff-routed shift-left pre-commit DAG for OnixResearch/rsi-lab: hygiene shield, Rust vein pre-commit + fail-closed Octet guard, optional staged-blob .nssa FastVC guard, Cairn + Mneme architecture contract validation, AGENTS.md 22 KB size-cap + Mneme vault AsciiDoc hygiene, and shift-left Python syntax/compile gate for tools/nemotron-rsi/*.py.",
      created = "2026-12-29T00:00:00Z",
      modified = "2026-12-31T05:55:00Z",
    },
    nodes = [
      root_shell_node classify "classify-staged" 0 200,
      root_shell_node hygiene "hygiene-shield" 0 0,
      route_node route_rust "route-rust" 220 120 "run_rust",
      route_node route_nssa "route-nssa" 220 220 "run_nssa",
      route_node route_contracts "route-contracts" 220 320 "run_contracts",
      route_node route_vault_agents "route-vault-agents" 220 420 "run_vault_agents",
      route_node route_nemotron_py "route-nemotron-py" 220 520 "run_nemotron_py",
      routed_shell_node check_rust "vein-and-octet-rust-gate" 480 120,
      routed_shell_node check_nssa "guard-nssa-fastvc-gate" 480 220,
      routed_shell_node check_contracts "cairn-mneme-contract-gate" 480 320,
      routed_shell_node check_vault_agents "vault-and-agents-hygiene-gate" 480 420,
      routed_shell_node check_nemotron_py "nemotron-py-shift-left-gate" 480 520,
      {
        id = merge_settled,
        label = "merge-pre-commit-settled",
        x = 760,
        y = 220,
        input_ports = [
          { id = 200, label = "hygiene", type_tag = "string" },
          { id = 201, label = "rust", type_tag = "string" },
          { id = 202, label = "nssa", type_tag = "string" },
          { id = 203, label = "contracts", type_tag = "string" },
          { id = 204, label = "vault_agents", type_tag = "string" },
          { id = 205, label = "nemotron_py", type_tag = "string" },
        ],
        output_ports = [
          { id = 209, label = "merged", type_tag = "string" },
        ],
      },
    ],
    edges = [
      { source = classify * 10 + 1, target = route_rust * 10 },
      { source = classify * 10 + 1, target = route_nssa * 10 },
      { source = classify * 10 + 1, target = route_contracts * 10 },
      { source = classify * 10 + 1, target = route_vault_agents * 10 },
      { source = classify * 10 + 1, target = route_nemotron_py * 10 },
      { source = route_rust * 10 + 1, target = check_rust * 10 },
      { source = route_nssa * 10 + 1, target = check_nssa * 10 },
      { source = route_contracts * 10 + 1, target = check_contracts * 10 },
      { source = route_vault_agents * 10 + 1, target = check_vault_agents * 10 },
      { source = route_nemotron_py * 10 + 1, target = check_nemotron_py * 10 },
      { source = hygiene * 10 + 1, target = 200 },
      { source = check_rust * 10 + 1, target = 201 },
      { source = check_nssa * 10 + 1, target = 202 },
      { source = check_contracts * 10 + 1, target = 203 },
      { source = check_vault_agents * 10 + 1, target = 204 },
      { source = check_nemotron_py * 10 + 1, target = 205 },
    ],
    configs = [
      shell_config
        classify
        30
        []
        "lattice pre-commit classify --rule rust=*.rs --rule nssa=*.nssa --rule contracts=docs/architecture.mneme,.cairn/** --rule vault_agents=docs/vault/*.adoc,AGENTS.md --rule nemotron_py=tools/nemotron-rsi/*.py --json",
      shell_config
        hygiene
        30
        []
        "lattice pre-commit hygiene --ban-host-paths --ban-lock-ssh --ban-secrets --check-vault-policy",
      route_config route_rust "run_rust" "json_eq:/has_rust=true",
      route_config route_nssa "run_nssa" "json_eq:/has_nssa=true",
      route_config route_contracts "run_contracts" "json_eq:/has_contracts=true",
      route_config route_vault_agents "run_vault_agents" "json_eq:/has_vault_agents=true",
      route_config route_nemotron_py "run_nemotron_py" "json_eq:/has_nemotron_py=true",
      shell_config
        check_rust
        180
        []
        m%"
set -eu
if ! command -v vein >/dev/null 2>&1; then
  echo "pre-commit: vein not found on PATH" >&2
  exit 1
fi
if ! command -v cargo-octet >/dev/null 2>&1; then
  echo "pre-commit: cargo-octet not found on PATH" >&2
  exit 1
fi
vein pre-commit
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
export RSI_OCTET_TMP="$tmp_dir"
export RSI_OCTET_SOCK="/run/user/$(id -u)/octet-guardd.sock"
git -c core.quotepath=false -c diff.renames=false diff --cached --name-only --no-renames --diff-filter=ACMT -z -- '*.rs' > "$tmp_dir/rs_files.nul"
if [ -s "$tmp_dir/rs_files.nul" ]; then
  xargs -0 -r -n 1 sh -eu -c '
    rel="$1"
    blob="$RSI_OCTET_TMP/blob.rs"
    git show ":$rel" > "$blob"
    if [ -S "$RSI_OCTET_SOCK" ]; then
      cargo-octet guard "$rel" --stdin --daemon-socket "$RSI_OCTET_SOCK" --fail-on-errors < "$blob"
    else
      cargo-octet guard "$rel" --stdin --fail-on-errors < "$blob"
    fi
  ' _ < "$tmp_dir/rs_files.nul"
fi
echo "rust-gate: PASS (vein pre-commit + cargo-octet guard)"
"%,
      shell_config
        check_nssa
        120
        staged_worktree_env
        m%"
set -eu
if ! command -v noble >/dev/null 2>&1; then
  echo "guard-nssa: noble binary not installed on PATH; skipping FastVC pre-check"
  exit 0
fi
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
export RSI_NSSA_TMP="$tmp_dir"
git -c core.quotepath=false -c diff.renames=false diff --cached --name-only --no-renames --diff-filter=ACMT -z -- '*.nssa' > "$tmp_dir/nssa_files.nul"
if [ ! -s "$tmp_dir/nssa_files.nul" ]; then
  echo "guard-nssa: 0 staged .nssa files"
  exit 0
fi
xargs -0 -r -n 1 sh -eu -c '
  rel="$1"
  blob="$RSI_NSSA_TMP/blob.nssa"
  git show ":$rel" > "$blob"
  noble guard-nssa --stdin --file "$rel" --fastvc < "$blob"
' _ < "$tmp_dir/nssa_files.nul"
echo "guard-nssa: PASS"
"%,
      shell_config
        check_contracts
        60
        staged_worktree_env
        m%"
set -eu
if ! command -v cairn >/dev/null 2>&1; then
  echo "pre-commit: cairn not found on PATH" >&2
  exit 1
fi
cairn validate --mneme-check
if [ -f .cairn/claim-units.ncl ] && command -v nickel >/dev/null 2>&1; then
  nickel eval .cairn/claim-units.ncl >/dev/null
fi
echo "contracts-gate: PASS (cairn validate --mneme-check)"
"%,
      shell_config
        check_vault_agents
        60
        staged_worktree_env
        m%"
set -eu
if [ -f AGENTS.md ]; then
  bytes="$(wc -c < AGENTS.md | tr -d '[:space:]')"
  if [ "$bytes" -gt 22000 ]; then
    echo "AGENTS.md size ratchet FAILED: ${bytes} bytes > 22000 byte limit" >&2
    exit 1
  fi
  prefix="$(head -c 22000 AGENTS.md)"
  for marker in \
    "Cross-Repo Rising-Tide Mandate" \
    "Lattice-First Orchestration Mandate" \
    "Upstream Friction:" \
    "docs/CAMPAIGN_GOVERNANCE.md"; do
    case "$prefix" in
      *"$marker"*) ;;
      *)
        echo "AGENTS.md missing required mandate marker within first 22,000 bytes: $marker" >&2
        exit 1
        ;;
    esac
  done
  echo "agents-md-ratchet: PASS (${bytes}/22000 bytes)"
fi
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
git -c core.quotepath=false -c diff.renames=false diff --cached --name-only --no-renames --diff-filter=ACMT -z -- 'docs/vault/*.adoc' > "$tmp_dir/vault_files.nul"
if [ -s "$tmp_dir/vault_files.nul" ]; then
  export RSI_VAULT_TMP="$tmp_dir"
  xargs -0 -r -n 1 sh -eu -c '
    rel="$1"
    blob="$RSI_VAULT_TMP/note.adoc"
    git show ":$rel" > "$blob"
    if grep -nE "(/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|/root/)" "$blob"; then
      echo "vault-hygiene FAILED: host-local absolute path found in $rel" >&2
      exit 1
    fi
    if ! grep -qE "^= " "$blob"; then
      echo "vault-hygiene FAILED: missing AsciiDoc document title (^= ) in $rel" >&2
      exit 1
    fi
  ' _ < "$tmp_dir/vault_files.nul"
  echo "vault-hygiene: PASS"
fi
"%,
      shell_config
        check_nemotron_py
        60
        staged_worktree_env
        m%"
set -eu
PY_BIN=""
if [ -n "${RSI_PYTHON_BIN:-}" ] && [ -x "${RSI_PYTHON_BIN:-}" ]; then
  PY_BIN="$RSI_PYTHON_BIN"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="$(command -v python3)"
else
  for cand in /nix/store/*python3-3.*-env/bin/python3 /nix/store/*python3-3.*/bin/python3; do
    if [ -x "$cand" ]; then
      PY_BIN="$cand"
      break
    fi
  done
fi
if [ -z "$PY_BIN" ]; then
  echo "nemotron-py-gate: python3 not installed on PATH (set RSI_PYTHON_BIN); skipping syntax pre-check"
  exit 0
fi
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
export RSI_PY_TMP="$tmp_dir"
export RSI_PY_BIN="$PY_BIN"
git -c core.quotepath=false -c diff.renames=false diff --cached --name-only --no-renames --diff-filter=ACMT -z -- 'tools/nemotron-rsi/*.py' > "$tmp_dir/py_files.nul"
if [ ! -s "$tmp_dir/py_files.nul" ]; then
  echo "nemotron-py-gate: 0 staged tools/nemotron-rsi/*.py files"
  exit 0
fi
xargs -0 -r -n 1 sh -eu -c '
  rel="$1"
  blob="$RSI_PY_TMP/blob.py"
  git show ":$rel" > "$blob"
  "$RSI_PY_BIN" -c "import sys; src = open(sys.argv[1], \"rb\").read(); compile(src, sys.argv[2], \"exec\")" "$blob" "$rel"
' _ < "$tmp_dir/py_files.nul"
echo "nemotron-py-gate: PASS (shift-left syntax/compile check)"
"%,
      {
        node_id = merge_settled,
        kind = "merge",
        command = "",
        cwd = [],
        env = [],
        secret_env = [],
        http_method = "",
        url = "",
        headers = [],
        body = [],
        file_operation = "",
        file_path = "",
        file_content = [],
        overwrite = false,
        allowed_roots = [],
        timeout_secs = 0,
        pipe_stdin = false,
        condition_branches = [],
        merge_policy = "settled",
        merge_required_inputs = [
          "hygiene",
          "rust",
          "nssa",
          "contracts",
          "vault_agents",
          "nemotron_py",
        ],
      },
    ],
  } | Workflow
)
