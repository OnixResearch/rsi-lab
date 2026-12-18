# rsi-lab Lattice workflow helpers (MIT OR Apache-2.0).
#
# Independently written typed builders for Lattice's portable workflow format
# (`lattice import` / `lattice export`). Field names follow the documented
# `PortableNodeConfig` interface; no AGPL example text is copied.
#
# Notes on `OnixResearch/lattice` portable workflow format (`@ e25965be+`):
# * Node and port IDs are authored in canonical 0-based order so expression
#   references `{{ node:N:port:P|trim }}` match imported IDs directly.
# * Upstream Rising-Tide landings (`2c661898`, `e25965be`, `fb2775ee`) provide:
#   `--data-dir <PATH>` on `--init`/`import`/`run`, `ne:` & `in:` condition
#   predicates, `--progress text|jsonl` live stderr streaming, `\\{{`/`\\}}`
#   literal escapes, and skipped-branch `Merge(First|Last|Collect)` joins.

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
let ConditionBranch = { label | String, predicate | String } in
let NodeConfig = {
  node_id | Number,
  kind | String,
  command | String,
  cwd | Array String,
  env | Array EnvVar,
  timeout_secs | Number,
  pipe_stdin | Bool,
  condition_branches | Array ConditionBranch | optional,
  merge_policy | String | optional,
  merge_required_inputs | Array String | optional,
} in
let Meta = { name | String, description | String, created | String, modified | String } in
let _Workflow = { meta | Meta, nodes | Array Node, edges | Array Edge, configs | Array NodeConfig } in

# Shell node `i` owns ports 4*i .. 4*i+3 only when every preceding node is a
# shell node; callers pass the explicit first port id instead to stay honest.
let _shell_node = fun node_id node_label first_port column row =>
  {
    id = node_id,
    label = node_label,
    x = column * 28,
    y = row * 8,
    input_ports = [ { id = first_port, label = "stdin", type_tag = "string" } ],
    output_ports = [
      { id = first_port + 1, label = "stdout", type_tag = "string" },
      { id = first_port + 2, label = "stderr", type_tag = "string" },
      { id = first_port + 3, label = "exit", type_tag = "exitcode" },
    ],
  }
in
let _condition_node = fun node_id node_label first_port branch_labels column row =>
  {
    id = node_id,
    label = node_label,
    x = column * 28,
    y = row * 8,
    input_ports = [ { id = first_port, label = "value", type_tag = "any" } ],
    output_ports =
      std.array.map_with_index
        (fun i branch => { id = first_port + 1 + i, label = branch, type_tag = "any" })
        branch_labels,
  }
in
let _merge_node = fun node_id node_label first_port input_labels column row =>
  let n = std.array.length input_labels in
  {
    id = node_id,
    label = node_label,
    x = column * 28,
    y = row * 8,
    input_ports =
      std.array.map_with_index
        (fun i input => { id = first_port + i, label = input, type_tag = "any" })
        input_labels,
    output_ports = [ { id = first_port + n, label = "merged", type_tag = "any" } ],
  }
in
# Every portable config must carry command/cwd/env/timeout/pipe_stdin, even
# for pure control-flow nodes (Lattice decodes them as required fields).
let base_config = fun nid => {
  node_id = nid,
  command = "",
  cwd = [],
  env = [],
  timeout_secs = 60,
  pipe_stdin = true,
} in
{
  Workflow = _Workflow,
  shell_node = _shell_node,
  condition_node = _condition_node,
  merge_node = _merge_node,
  shell = fun nid timeout cmd =>
    base_config nid & { kind = "shell", timeout_secs | force = timeout, command | force = cmd },
  condition = fun nid branches =>
    base_config nid & { kind = "condition", condition_branches = branches },
  merge = fun nid policy inputs =>
    base_config nid & { kind = "merge", merge_policy = policy, merge_required_inputs = inputs },
  # POSIX-sh prologue shared by every shell node: strict mode, repo root, and
  # the workspace path read from stdin (passed node-to-node along DAG edges).
  prologue = "set -eu; cd \"${RSI_LAB_ROOT:-$PWD}\"; RSI=tools/nemotron-rsi; STEPS=workflows/steps; ",
}
