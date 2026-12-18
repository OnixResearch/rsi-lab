# Reproducible configurations

Checked-in inputs for deployments and evaluations. Node identities (secret keys) are
generated locally and are **never committed**: `configs/**/keys/`, `configs/**/run/`
and `*.key` are gitignored. The key format and all config fields are described in
docs/ARCHITECTURE.md ("CLI and configuration"); the scenario format in
docs/SCENARIO_FORMAT.md.

## `two-node/`: example deployment

| file | what |
|---|---|
| `n1.toml` | node n1: agents a0, a2 (+ `bench@n1`), listens on 127.0.0.1:7401 |
| `n2.toml` | node n2: agents a1, a3 (+ `bench@n2`), listens on 127.0.0.1:7402 |
| `ctl.toml` | controller that drives the scenario on both nodes |

All three load the same scenario (`builtin:cooperative-dependent`, 4 agents, seed 7:
the dependency-chain workload, where the codename payload item matters). Paths inside
the files are relative to the file. Peers and controllers are named by **id files**
(`id_file`, `controller_id_files`), not by pasted ids, so the templates never change.
`swarm keygen --out keys/<name>.key` writes the secret key (mode 0600, refuses to
overwrite) and the public endpoint id next to it as `keys/<name>.id`.

One host (loopback, labelled `loopback-network`):

```sh
cd configs/two-node
swarm keygen --out keys/n1.key
swarm keygen --out keys/n2.key
swarm keygen --out keys/ctl.key
swarm node --config n1.toml &          # terminal 1
swarm node --config n2.toml &          # terminal 2
swarm demo controller --config ctl.toml
swarm bench network --config n1.toml --target n2   # with n1's node stopped (same identity)
```

Two hosts: on each host run `swarm keygen` only for the node that lives there (and for
the controller wherever it runs), then copy the **`.id` files** (public) to the other
hosts' `keys/` directories. Never copy `.key` files. Then edit, identically on all hosts:
`listen` (this host's reachable address), the peers' and controller's `addrs`, and
`transport = "real-network"`. Use the same `swarm` binary (same wire protocol version)
everywhere. Real-model backends: set `backend = "reference"` or `"hybrid"`,
`adapter_socket`, `adapter_timeout_s` and a larger `request_timeout_ms` (e.g. 60000).

For evaluation only, a node can inject transport faults into the messages it sends:
`interventions = ["drop:finding,evidence_response:0.5"]` and `intervention_seed = 1`, at
the top of the file. The syntax is that of the `swarm eval` fault conditions
(docs/EVALUATION.md). Give every node the same list and seed, as `swarm eval --transport
loopback` does. A `peer-down` window counts from the node's first controller event
subscription, which comes right before the episode's first task.

## `eval/suite-v2/`: fixed evaluation suite

12 scenarios (5 dependency-chain, 7 independent) written by

```sh
swarm eval --generate 12 --seed 2026 --write-suite configs/eval/suite-v2 \
  --condition multi-comm --condition multi-no-payload --out target/eval/suite-v2.jsonl
```

Rerun evaluations on identical inputs with `--suite` instead of `--generate`, e.g.

```sh
swarm eval --suite configs/eval/suite-v2 --condition multi-comm \
  --condition multi-no-payload --condition multi-all-payload --condition single-agent \
  --out target/eval/suite-v2.jsonl
```

Deterministic-test backend, local transport, at generation time: `multi-comm` 100% (both
kinds), `multi-no-payload` 58% (dependent 0%, independent 100%). Records are keyed by
scenario hash, so results from different runs of this suite are directly comparable.
Regenerating with the same command reproduces the files as long as the generator
(`scenario::random_episode`) is unchanged; a generator change needs a new suite
directory (`suite-v3`), not an edit of this one.

## `eval/suite-hier-v1/`: hierarchical coordination suites

Six hierarchical episodes per shape (docs/SCENARIO_FORMAT.md, "Hierarchical generator"),
fanout 2, 2 clones per holding group, in `w<W>-d<D>/` for W = 4, 8, 16 workers at depth 2
and W = 16 at depth 3, written by

```sh
swarm eval --hier-generate 6 --hier-workers W --hier-depth D --hier-fanout 2 \
  --hier-replicas 2 --seed 2026 --write-suite configs/eval/suite-hier-v1/wW-dD \
  --condition hierarchical --condition flat --condition no-coordinator \
  --condition peer-down:w0:0..8000 --out target/eval/hier-wW-dD.jsonl
```

Rerun with `--suite configs/eval/suite-hier-v1/wW-dD` (add `--traces-dir DIR` for
per-run traces). Results: docs/RESULTS.md ("Hierarchical coordination").
