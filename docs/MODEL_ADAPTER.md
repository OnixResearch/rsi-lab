# Model adapter (Rust runtime ↔ Python model process)

The Rust runtime never links Python and irpc stays Rust-to-Rust. The runtime starts one
adapter process per host and talks to it over an explicit boundary: **length-framed
binary messages on a Unix domain socket**, with **msgpack** metadata and raw tensor
bytes. Code: `python/src/rwkv_clm_adapter/` (`framing.py` codec, `server.py`
transport, `service.py` ops). Background and design rationale: `MODEL_NOTES.md` §4–5.

```
rwkv-clm runtime (Rust) ──UDS, framed msgpack──► python -m rwkv_clm_adapter.server
                                                 ├─ memory: ONE RWKV-7 model, per-agent state tensors
                                                 ├─ action space: ONE Qwen3-8B encoder + CLM heads
                                                 ├─ action-embedding cache (LRU + SQLite)
                                                 └─ optional trained hybrid projection
```

## 1. Running

```
cd python
uv sync --extra cpu            # local / CI (CPU torch)
uv sync --extra rocm           # linux-host-a (torch 2.14.0+rocm7.2, fla, triton-rocm)

# deterministic-test backends (no weights) — runtime integration tests
uv run python -m rwkv_clm_adapter.server --socket /run/user/$UID/rwkv-clm.sock \
    --memory deterministic-test --reference deterministic-test

# real backends on linux-host-a (paths from models/MANIFEST.tsv)
uv run python -m rwkv_clm_adapter.server --socket $SOCK --device cuda \
    --memory fla --rwkv-path models/hf/fla-hub/RWKV7-G1j-1.5B-20260831 \
    --rwkv-id fla-hub/RWKV7-G1j-1.5B-20260831 --rwkv-revision 1045beb21e5be5cad784a9f47531850586e74015 --rwkv-dtype bf16 \
    --reference clm --encoder-path models/hf/Qwen/Qwen3-8B --encoder-revision b968826d9c46dd6066d109eabc6255188de91218 \
    --head-path models/hf/Contrastive-LM/CLM-v0.1-8B/CLM_v0.1-8B.pt --head-revision e939398d4556fcd9400c76fa8c5a513202f42b0a \
    --cache-db runs/cache/actions.sqlite [--projection runs/hybrid/<run>/best | --comm-policy runs/stage_d/<run>/policy/best] \
    [--reserve-vram-gb 20]
```

`--memory rwkv-pip` (upstream `rwkv` package, pure torch, one agent at a time) is the
fallback and the parity reference. `--packet-memory keep` lets the reference path see the packet's RWKV-derived
`memory` fact (default: dropped). `--read-summary-tokens N` makes `read` return a greedy
RWKV summary (default: empty summary).

`--comm-policy DIR` loads a Stage D checkpoint: the communication heads plus the action
projection they were trained with. It serves `score_communication` and `score_hybrid`, and it
cannot be combined with `--projection`.

linux-host-a's GPU is shared with a restart-looping system service that periodically fills VRAM
(docs/ENVIRONMENT.md, known blockers). Two flags guard against it:
- `--load-retries N` / `--load-retry-s S` (default 12 × 30 s) retry a model load that hits
  CUDA OOM;
- `--reserve-vram-gb G` grows the torch pool to G GiB right after loading, so later
  activations never allocate new device memory. The weights (Qwen3-8B + RWKV-1.5B + CLM) take
  17 GiB, and the runtime scripts reserve 20 GiB (`RESERVE_VRAM_GB`). Reserve only what the
  job needs, and run one model process at a time on linux-host-a.

The socket is created with mode 0600. Logs go
to stderr, never onto the protocol stream.

## 2. Frame

All integers are little-endian.

| offset | size | field |
|---|---|---|
| 0 | 4 | magic `b"RWCL"` |
| 4 | 2 | version = 1 |
| 6 | 2 | kind: 1 request, 2 response, 3 error |
| 8 | 8 | `request_id` u64 (chosen by the client, echoed back) |
| 16 | 4 | `meta_len` u32 |
| 20 | 4 | reserved, must be 0 |
| 24 | 8 | `blob_len` u64 |
| 32 | `meta_len` | meta: a msgpack **map** (str keys, no ext types) |
| … | `blob_len` | blob: concatenated tensor bytes |

Meta key `tensors` is reserved for the tensor table: a list of
`{name: str, dtype: "f32"|"f16"|"bf16"|"u8"|"i32"|"i64", shape: [u64…], offset, nbytes}`.
Rules: offsets 8-byte aligned, entries sorted by offset, no overlap, within the blob,
`nbytes == prod(shape) * itemsize`, unique names, rank ≤ 8, ≤ 256 tensors. `bf16` is sent
as raw 16-bit words. Padding bytes between tensors are zero.

Meta by kind:
- request: `{op: str, args: map, tensors: [...]}`
- response: `{op: str, result: map, tensors: [...]}`
- error: `{error: {code: str, message: str, details: map}, tensors: []}`

**Limits** (server flags `--max-meta`, `--max-blob`): meta ≤ 1 MiB, blob ≤ 256 MiB by
default. They are checked on the 32-byte header **before** any payload is read or
allocated. A framing error (bad magic, version, kind, reserved field, limits, malformed
msgpack, bad tensor table) produces one error frame with code `FRAME_ERROR`, carrying the
header's `request_id` when it was readable. The server then **closes the connection**.
Op-level errors (§4) keep the connection open.

**Ordering.** A connection may have up to 64 requests in flight; after that the server
stops reading until one completes. Model work runs on one worker thread in arrival
order, but responses are written as they complete, so **clients must match responses
by `request_id` and must not assume ordering**.

**Connection lifetime.**
- **EOF or a socket / framing error** closes a connection. Its ops that have not started are
  skipped, so they never hold the single model thread ahead of the next connection's work.
  The op already running finishes, and its response is dropped.
- **Snapshots** are owned by the connection that took them and are released when it closes.
- **Agents** are owned by the connection that last ran `init_state` / `restore_state` on them.
  While that connection is live, `init_state` or `restore_state` of the same agent from
  another connection is refused with `AGENT_EXISTS`. After it closes, the agent's state stays
  and any connection may snapshot, ingest into, re-init or restore it.
- **Observability.** `info.hybrid.comm` reports the loaded Stage D checkpoint's `revision`,
  `hedge_margin` and `payload_threshold` (the runtime rules its heads were trained against),
  or `{loaded: false}`.

## 3. Ops

The ops mirror `swarm_model::InferenceBackend` (`crates/swarm-model/src/backend.rs`); the
Rust client (`crates/swarm-model/src/adapter/`) maps them 1:1. Field names follow
`crates/swarm-model/src/types.rs`. A version is `{epoch, offset}` (`StateVersion`).
Live state changes only through `init_state`, `ingest` and `restore_state`. `read`,
`score_*` and `generate` run on **snapshots** (copies), and snapshots stay valid until
released, whatever is ingested later.

| op | args | result (+ tensors) |
|---|---|---|
| `info` | – | protocol/adapter versions; `memory {kind, revision, feature_dim, state_bytes, state_dims, batching, latent}` (`latent`: §3.5, `null` without support); `reference {available, label, revision, dim, scale, max_tokens, packet_memory}`; `hybrid {loaded, label, projection_revision, training}`; `runtime_revisions {reference, hybrid}` (exact `Revisions` for the Rust side); `limits` (`ContextLimits`); `action_embedding_dim`; cache stats; counts; `load_times_s` |
| `init_state` | `agent`, `epoch` | `{version}`. Creates, or resets to empty, at `(epoch, 0)` |
| `drop_state` | `agent` | `{dropped}`. The agent's snapshots stay valid until released |
| `ingest` | `batches: [{agent, events: [{offset, kind, text, latent?}]}]` (+ tensor `latents` when an event carries a latent, §3.5) | `{results: [{ok: version, tokens, latent_rows?} \| {error: {code, message, details}}]}`, one per batch, in order |
| `compose_latent` | `snapshot`, `packet`, `k` | `{revision, dims: [k, dim], dtype: "bf16", read_tokens, version, call: {k, read_reused}}` + `latent: bf16[k, dim]`; §3.5 |
| `snapshot` | `agent` | `{id: u64, agent, version}` |
| `release_snapshot` | `snapshot` | `{released}` |
| `read` | `snapshot`, `question`, `project?` | `{version, summary, summary_generated_by, feature_space, feature_version, feature_dim, read_tokens}` + `features: f32[D]` (raw RWKV read features; the trained projection's 512-d output if `project=true`, which is refused without one) |
| `score_reference` | `packet`, `candidates`, `snapshot?`, `temperature?` | score result (§3.2), `path: "reference"`; `version` of the snapshot if given (RWKV state does not enter) |
| `score_hybrid` | `snapshot`, `packet`, `candidates`, `temperature?` | score result, `path: "hybrid"`; **refuses** (`NO_TRAINED_PROJECTION`) without a trained projection |
| `encode_actions` | `candidates`, `return_embeddings?` (default true) | `{keys, namespace, cache, action_tokens}` + `embeddings: f32[n, dim]` |
| `checkpoint_state` | `agent` | `{agent, version, tokens, nbytes, memory_revision}` + `state: u8[nbytes]` |
| `restore_state` | `agent` + tensor `state: u8[n]` | `{agent, version, tokens, source_agent}`. Replaces (or creates) the live state |
| `load_projection` | `path` | `{projection_revision, training, label}`; a failed load keeps the previous projection; refused (`BAD_REQUEST`) while a comm policy is loaded |
| `load_comm_policy` | `path` (Stage D checkpoint dir) | `{comm_revision, projection_revision, label}`; revision-checked (memory, action space, read variant, candidate template, text templates, paired projection sha); replaces the projection together with the heads |
| `generate` | `snapshot`, `packet`, `max_bytes`, `temperature?` (default 0 = greedy), `seed?` | `{text (≤ max_bytes UTF-8), version, tokens, finish_reason, generated_by}`: `generated_by` is the generating backbone, `"rwkv"` (`"gdn"` under `--memory gdn`). Optional; `UNSUPPORTED` on deterministic-test |
| `restore_state` extra arg | `expected_version?` | refuses (`CHECKPOINT_INVALID`) before touching live state if the bytes carry another version |
| `state_digest` | `agent` | `{agent, version, digest}`: sha256 over the live state's version and each tensor's name, dtype, shape and raw bytes (equal digests = identical states; the runtime logs parent and clone digests at every fork, trace `agent_forked`) |
| `score_communication` | `snapshot`, `request: CommRequest` (packet, about, message_types, recipients, payload_items, max_recipients) | `{backend, version, send_gate[2], message_types, recipients, payload_items}`, each a list of `{index, score, softmax_over_candidates}`. deterministic-test: mirror of the Rust rule version (`scorer: "rule_table"`); hybrid: Stage D heads on the snapshot's hybrid read feature (the same read as `score_hybrid`) plus cached CLM vectors of the about / self / peer / item texts (`scorer: "comm_heads"`, `backend: "hybrid"`); raw scores fit the runtime rules (gate: send iff s0 >= s1; hedge 0.25; payload attach iff raw >= 0). Without a loaded policy: `NO_TRAINED_COMM_POLICY` |

`read.summary` is `""` by default. With `--read-summary-tokens N` the server writes a greedy
RWKV summary of up to N tokens on the snapshot copy and sets
`summary_generated_by: "rwkv-greedy"`. The runtime puts `summary` into the packet's
`memory` fact.

Versioned rendering, set per server (all ids enter `runtime_revisions.encoder` and cache
keys):
- `--packet-template structured_v2|prose_v3`: how the DecisionPacket reaches CLM's state
  head. `prose_v3` turns status facts into sentences, e.g. `task.ready=true` becomes "All
  required facts have verified evidence; the task can be completed now."
- `--candidate-template runtime_v1|prose_v1`: the text CLM's action encoder embeds per
  candidate. It is either the runtime description verbatim, or a neutral informative
  sentence from kind + args with no label words.
- `--hybrid-variant hybrid|hybrid+facts`: the hybrid read suffix. It is question +
  evidence (the default: task state has to come from the RWKV stream), or additionally the
  status facts (ablation). A projection trained for another variant or candidate
  template refuses to load. The projection revision string is `{variant}:{sha256}`.

The deterministic-test reference scorer mirrors the Rust stand-in's rule table
(`rules.py` ↔ `DeterministicTestBackend::rule_score`), with a ≤0.01 per-definition
tie-break. The Rust version uses a hash-chain affinity there, so only the ordering of
equal rule scores can differ. Runtime demos through the adapter's stand-ins therefore
behave like the in-process stand-in.

### 3.1 Ingest semantics
- Events of one batch must continue the agent's offset contiguously
  (`events[i].offset == version.offset + i`). Otherwise that batch fails with
  `OFFSET_MISMATCH {agent, expected, got}` (Rust `OffsetGap`) and **nothing from it is
  applied**. The same holds for an unknown agent, an event text over `max_event_bytes`
  (16 KiB), or an agent that appears twice in one call.
- All valid batches in the call advance together in **one backend call**:
  - fla: packed varlen forwards, with the 1-token sequences packed separately because of
    an fla 0.5.2 bug (§8);
  - rwkv-pip: a loop over agents on shared weights;
  - deterministic-test: vectorised.
- A call with more than `max_ingest_events` (4096) events in total fails as a whole with
  `LIMIT_EXCEEDED`.
- Rendering uses `event_template_v3`: `[{offset}] {kind}: {text}\n`, with every line break in
  `text` (`\r\n` once, plus every boundary `str.splitlines` honours) rendered as `\n` followed by
  the continuation marker `"  | "` (issue #10). The only lines that start at column 0 are then
  event lines, so a message or document cannot forge an event (`[57] msg.result: …`) or a G1 turn
  (`User: …`). The escape is applied when the stream is rendered, exactly once, by
  `templates.render_event` and by the native backend's `swarm_model::render_ingest_event`, which
  agree byte for byte on `crates/swarm-model/tests/fixtures/stream_text_v3.json`. It is lossless and
  the identity on text without line breaks. `kind` must be one ASCII catalog tag
  (`[A-Za-z0-9._-]{1,256}`); anything else fails the batch with `BAD_REQUEST`. The template id is
  part of the memory revision.

### 3.2 Candidates and scores
Candidate = `CandidateAction`: `{kind, description, args: {str: str}}`. `kind` comes from
`swarm_model::catalog`: `wait`, `defer`, `search_local`, `request_information`,
`fetch_evidence`, `share_finding`, `cancel_redundant`, `complete`. Only `description` goes
to the action encoder. The **complete** definition keys the cache. A request carries at
most `max_candidates` (64) candidates.

A score result is `{path, backend, score_kind: "candidate_relative_softmax", version,
scores: [{index, score, softmax_over_candidates}], cosine, temperature, scale, cache
{memory_hits, disk_hits, misses, keys}, action_tokens, actions_truncated, revisions
(runtime Revisions), timing_ms}`. `score_reference` adds `packet` and `state_tokens`;
`score_hybrid` adds `read_tokens`. `score = scale · cos / temperature`, and the softmax
runs over the supplied candidates only. The scores are **not** calibrated success
probabilities.

`backend` is `reference`, `hybrid` or `deterministic-test`. The label is
`deterministic-test` whenever any component involved is the test stand-in, so test
output can never be mistaken for model inference.

### 3.3 Decision packet
`packet = DecisionPacket {question, facts: [{key, value}], evidence: [{reference, text}]}`,
limited to `max_packet_bytes` (6 KiB) measured like `DecisionPacket::rendered_len`.
- **Reference.** The CLM state head sees
  `state_text("Status:\n- key: value…\n\nEvidence:\n- [reference] text…", question)`
  (template `reference_packet_v2`). That is the upstream `clm.schema` layout: context,
  blank line, question. The `memory` fact is the backend's own RWKV read summary. It is
  **dropped** unless the server runs with `--packet-memory keep`, so by default the
  reference decision does not depend on RWKV. `packet.memory_fact` reports
  `dropped|kept|absent`. Nothing is silently truncated: above the encoder token budget
  (`--max-tokens`, 2048) the op fails with `PACKET_TOO_LARGE`. `packet` also reports
  `tokens`, `facts`, `evidence_references` and `text_sha256`.
- **Hybrid.** The same facts (minus `memory`, which comes from this very state), the
  evidence and the question form the read suffix (`read_template_v3`, every inserted field
  escaped as above, so the only column-0 `Question:` / `Answer:` are the template's). It is appended to
  a copy of the snapshot, and the read features are projected into CLM's action space.
  `read` uses the same template with the question only. `generate` and the read summary
  (`generate_template_v3`) escape their inserted fields the same way, so the only column-0
  `User:` / `Assistant:` are the template's. The CLM reference packet templates
  (`structured_v2`, `prose_v3`) are a separate surface, the CLM encoder's input rather than text the
  RWKV model continues, and are unchanged.

Artifacts (bundles, projections, comm policies, checkpoints) recorded with the v2 text templates are
refused with `REVISION_MISMATCH` and a message that says so. `--accept-v2-text-artifacts` loads a v2
bundle, projection or comm policy anyway. That is sound only when its training streams held no line
breaks, where v2 and v3 render the same bytes. It holds for simulator-trained artifacts: the simulator
carries a search hit or an evidence item as one sentence, so its streams hold no line breaks (0 of
13,719 events over 80 cooperative, random and `suite-v2` scenarios with and without a drop fault,
including the cooperative revision whose document has two). It does not hold for noble- or
mimo-trained ones, whose streams carry source chunks of whole lines and task prompts verbatim. Serving
still changes where the live stream has line breaks: in a Harbor trial only `task.assigned` does (4 of
316 ingested events in `tb2heapPd1`, the multi-line task instruction), and v3 renders it escaped where
v2 rendered it raw. A served v2 artifact is marked
`|text:v2-artifact-on-v3` in the runtime projection revision, and `info.memory.text_templates`
reports it. `run_runtime_eval.sh` and `run_runtime_demo.sh` pass the flag only with
`ACCEPT_V2_TEXT_ARTIFACTS=1`, and `sealed_runtime_eval.py` strips that variable, so a sealed run on a
v2 bundle fails closed. Checkpoints have no such path: a refused restore falls back to replay, which
re-renders under v3. Training refuses v2 prepared data, projections and Stage D checkpoints with the
same message; continuing from one means re-preparing and retraining under v3.

### 3.4 Checkpoint bytes
`b"RWCLSTAT"` + sha256(body) (32 bytes) + body, where body is a msgpack map
`{format: "rwkv-clm-state/2", agent, epoch, offset, tokens, memory_revision, tensors:
{name: {dtype, shape, data: bin}}}`. The Rust client wraps these bytes in
`StateCheckpoint {agent, kind, revisions, version, state}` and runs
`check_checkpoint_compat` (kind + runtime revisions) before sending them back.
The adapter independently rejects:
- corrupted bytes (`CHECKPOINT_INVALID`);
- any `memory_revision` that differs from the loaded backend: impl, model id/revision,
  weights sha256, tokenizer, dtype, state layout, templates or feature version
  (`REVISION_MISMATCH`, with the differing keys);
- wrong tensor names, shapes or dtypes (`CHECKPOINT_INVALID`).

Round-trip tolerance: restored state bytes are identical, and later reads were
bit-identical (max |diff| = 0) for rwkv-pip on CPU fp32, fla bf16 on gfx1151 and
deterministic-test (`tests/memory_contract.py`).

fla on CUDA (DGX Spark GB10, torch 2.14.0+cu130, fla 0.5.2) is not batch-invariant. Restored
bytes are still identical (the state digest matches), and the same ingest calls give identical
states. But a restored agent that is replayed in a different varlen packing than the
uninterrupted run (other agents in the same `ingest`, another offset in the pack) matches the
uninterrupted state only up to a few bf16 ulps: up to 2.0 on read features of magnitude up to 161,
measured on gb10-node-3.

The ROCm build is not batch-invariant either. An earlier gfx1151 check found it bit-exact in this
situation, but on linux-host-a (gfx1151, torch 2.14.0+rocm7.2, 2026-11-07) the same reads differ by up to
6.5 in a feature under another packing (cosine ≥ 0.9997). Crash recovery by checkpoint + event replay
is therefore exact on CPU and approximate on both GPU builds. Replaying a run's decisions in other
packings flips about 1% of the multi-candidate ones on ROCm, all near-ties with a top-two score gap
under 0.1 (docs/RESULTS.md, "Decision flips under packing").

**Cross-agent restore (runtime `clone_self`).** A checkpoint taken from agent A may be restored
under another id B, which is created if absent. Dynamic ids contain `/` (`w3/1`, `c0/0/1`). The
adapter does not use agent ids in file paths or cache keys, so these ids work everywhere.
- **Checks kept:** the adapter checks the memory revision, the tensor spec and
  `expected_version`, and the checkpoint's agent is never compared with B. Connection ownership
  still applies: a B owned by another live connection is refused `AGENT_EXISTS`.
- **A is untouched:** the restore copies the bytes into new tensors, so ingesting into B never
  changes A.
- **Clone streams:** a fork of a live A inside the same adapter carries A's exact event stream
  up to the fork offset (djev can render the clone's view). A recovery restore with no live
  source stays stream-less, and djev fusion is refused for it with a label.
- **Untrained kinds:** growth kinds (`spawn_child`, `clone_self`, `specialize`, `retire_child`)
  are scored by the default head, which has no labels for them. The score result lists them as
  `untrained_kinds`, `info.hybrid.untrained_kinds` names them, and runtime traces copy the
  label.

### 3.5 Latent messages (issue #16)
A latent is `k` vectors in the model's input-embedding space that one agent sends beside a
message's text and another ingests as input embeddings right after that text. Raw states are never
sent or merged, and the receiver's state stays "own state + ingested inputs". The construction is in
`memory/latent.py`, after LatentMAS (Zou et al. 2025, arXiv 2511.20639):
- **Compose.** `compose_latent` copies the snapshot and runs the packet's hybrid read suffix (the text
  `score_hybrid` reads). It then takes the final-norm hidden of the last position, maps it into
  input-embedding space and feeds it back as the next input, `k` times; the `k` mapped vectors are the
  latent. The live state is untouched and a repeated call returns the same bytes.
  - When that snapshot's solo read of the same suffix has just run (an evidence-mode `score_hybrid`,
    the decision that composes), compose starts from its result instead of repeating it. The latent
    is the same bytes, since it is the same call, and costs one forward fewer. The timing log's call
    shape records `read_reused`.
- **Map** (`--latent-mode`, part of the revision):
  - `realign` (default): the LatentMAS ridge map `W_a = (W_outᵀW_out + 1e-5·I)⁻¹ W_outᵀW_in` computed
    once in fp32;
  - `identity`: no map.
  - `learned` (`--latent-map DIR`): `realign` plus a trained low-rank residual,
    `e = h W_a + h A B` (`LearnedLatentMap`; recipe in docs/TRAINING.md). Loading refuses a map
    trained for another model or whose weights do not match its recorded digest.
    - **The documented construction** (docs/RESULTS.md, 2026-11-07) is the map trained at k = 2
      for the selected bundle's backbone, `runs/latent_map/proto-r1-bundle-k2t` (weights on
      linux-host-b and linux-host-a, not in git), sent with `--latent-k 2`.
    - On the transfer probe it carries the fact 0.792 of the time, against 0.677 for the map
      trained at 4 and 0.490 for the map trained at 16. A compose after the decision's reused
      read costs 50 ms, against 149 ms and 738 ms.
    - A map serves the k it was trained at. Cutting the k = 16 map to 8 thoughts lost information
      (0.375).
  - `placebo`, the ablation: `k` Gaussian directions seeded by the read suffix's sha256, with no
    forward. Nothing the sender has read reaches them, so a swarm arm with it measures the effect
    of ingesting `k` extra rows alone.

  Either way each vector is rescaled to the mean input-embedding row norm. G1j normalises block 0's
  input (`norm_first`), so only the direction reaches the model.
- **Revision.** `info.memory.latent = {revision, dim, dtype: "bf16", max_k: 64, mode}`. The revision
  names the map and the exact model (id, revision, weights, tokenizer, read template, LoRA adapter);
  a learned map's revision also carries its weights digest.
  Under a bundle the LoRA adapts the backbone in place, so latents come from the adapted model. The
  revision names that model, and a learned map must have been fit for it: the server refuses one fit
  for the plain backbone (`bind_latent_model`). `latent_map_train.py --bundle` fits or scores a map for
  a bundle's adapted backbone.
  An event whose latent carries another revision fails its batch with `REVISION_MISMATCH`, so a latent
  never crosses models or constructions. A memory without the path reports `null`, fails a
  latent-carrying batch with `UNSUPPORTED`, and answers `compose_latent` with `UNSUPPORTED`.
- **Ingest.** An event may carry `latent: {revision, rows: [start, count]}` (`count` 1..=64).
  - The call then carries exactly one tensor `latents: bf16[N, dim]`, the rows of every latent in
    event order, each used once. A tensor that does not tile that way fails the whole call with
    `BAD_REQUEST`.
  - Per batch, the text up to and including a latent-carrying event is tokenized and run, then that
    event's rows as input embeddings, then the next text.
  - The stream records the latent as `latent: {revision, rows, sha256}` (never the vectors), so
    stream digests, checkpoints and forks distinguish a latent-carrying prefix.
  - A call without any latent runs exactly the text path above.
  - In swarm mode a latent-carrying call is never coalesced with other ingests (merging concatenates
    events, not tensors).
- **Exactness.** On G1j/fla in bf16, token segments sent through the `inputs_embeds` path reproduce
  `input_ids` ingest bit for bit, both for one agent and for a packed batch with mixed lengths
  (`python/scripts/latent_transfer_probe.py check`). Splitting a sequence into segments equals running
  it whole. fla 0.5.2 shifts every token against the cache in a pack whose longest sequence has
  exactly as many tokens as the pack has sequences, so the backend pads such packs with a throwaway
  sequence (`tests/test_fla_tiny.py`).
- **Size.** `k = 64` at `dim = 2048` in bf16 is 256 KiB, the runtime's `max_latent_bytes`.

## 4. Error codes
`BAD_REQUEST`, `UNKNOWN_OP`, `UNKNOWN_AGENT`, `AGENT_EXISTS` (agent owned by another live connection), `UNKNOWN_SNAPSHOT`, `OFFSET_MISMATCH`,
`NO_TRAINED_PROJECTION`, `NO_TRAINED_COMM_POLICY`, `REVISION_MISMATCH`, `BACKEND_UNAVAILABLE` (no action space loaded),
`PACKET_TOO_LARGE`, `LIMIT_EXCEEDED` (details `{what, limit, actual}`), `CHECKPOINT_INVALID`,
`UNSUPPORTED`, `INTERNAL` (an op bug, logged; the connection stays open), `FRAME_ERROR`
(the connection is closed). The Rust client maps these to `ModelError` variants.

## 5. Caches and revisions
- **Action embeddings**: namespace = sha256 of the action-space revision (encoder id,
  revision and dtype, pooling `last-token/final-norm/l2`, `max_tokens`, truncation
  policy, head id/revision/**sha256 of the head file**/cfg, library versions). Key =
  sha256(namespace ‖ canonical candidate definition), where canonical means sorted keys
  and compact UTF-8 JSON, used **only** as hash input. Values are 512-d f32 head outputs.
  Lookup order: in-memory LRU, then SQLite (`--cache-db`), then encoder. Any revision
  change misses; `ActionCache.purge_other_namespaces()` deletes stale rows. If the head
  file changes on disk while the server runs (upstream `HeadPair` hot-reloads), the
  adapter refuses with `REVISION_MISMATCH` instead of mixing weights under one key.
- **Hybrid projection**: `projection.safetensors` + `projection.json`. Loading requires
  the recorded memory revision and action-space revision to equal the loaded ones, a
  recorded training run (`steps > 0`, `data_manifest_sha256`), and a weights sha256
  that matches. Otherwise `REVISION_MISMATCH` / `NO_TRAINED_PROJECTION`.

## 6. Copy costs

Counted per payload byte, on the Python side unless noted. "Kernel" is the socket
syscall copy.

| path | copies |
|---|---|
| receive frame | kernel → preallocated `bytearray` via `sock_recv_into` (1). msgpack meta is decoded into Python objects (meta only). Tensors are `np.frombuffer` **views** (0) |
| send frame | contiguous numpy tensors go out as memoryviews → kernel (1). Non-contiguous arrays are copied once first. Device tensors pay `.cpu()` (1) before that (a real memcpy even on unified memory) |
| Rust client, receive | header into a 32-byte stack array; meta and blob `read_exact` into `Vec<u8>`s sized from the checked header (kernel, 1); `rmp-serde` decodes meta; tensor bytes are borrowed slices of the blob (0). `read.features` is copied into `Vec<f32>` (1, 16 KiB); `checkpoint.state` is copied into `StateCheckpoint::state` (1) |
| Rust client, send | header + msgpack meta + tensor bytes are assembled into one buffer (1: only `restore_state` carries a tensor), then `write_all` (kernel, 1) |

| op | payload / copies |
|---|---|
| `ingest` | event text in meta (msgpack str decode 1, render 1), token ids → device (1). State never crosses the socket. fla gathers nonempty agents' states into at most two length-class batches (`torch.stack`, 1 device copy of `state_bytes` each) and scatters results (1); only empty-token inputs need a separate state clone. rwkv-pip clones each state (1) and restacks (1) |
| `snapshot` | 1 device copy of `state_bytes` (12.8 MB for 1.5B, 2.4 MB for 0.1B) |
| `read` | 1 device copy of state (the run happens on a copy), suffix forward, `features` f32[2C] (16 KiB for 1.5B) device→host (1) + kernel (1) |
| `score_reference` / `score_hybrid` | inputs and outputs are meta only (a few floats per candidate). Cached action vectors are host numpy (0); a miss runs the encoder and head and stores the vector (1 host copy) |
| `encode_actions` | `np.stack` of cached vectors (1) + kernel (1): 2 KiB per candidate |
| `checkpoint_state` | device→host (1), `tobytes` (1), msgpack `bin` pack (1), magic+digest concat (1), kernel (1): ≈ 5 × `state_bytes` |
| `restore_state` | kernel (1), `tobytes` (1), msgpack unpack (1), `bytearray` for `torch.frombuffer` (1), host→device (1) |

Checkpoint/restore are off the decision hot path, so their extra copies are accepted
for a self-describing, integrity-checked format.

## 7. Rust client (`crates/swarm-model/src/adapter/`)

`AdapterBackend::connect(&AdapterOptions::new(socket, AdapterPath::Reference | AdapterPath::Hybrid))`
returns an `InferenceBackend`:
- `frame.rs` mirrors the codec, with the same limits checked on the header before
  allocation.
- `conn.rs` runs one multiplexed `UnixStream` with two tasks.
  - A reader task routes responses by `request_id`.
  - A dedicated writer task sends complete frames that callers enqueue (mpsc, capacity 64).
    A cancelled or timed-out call therefore never leaves a partial frame on the socket.
  - A waiter guard removes the waiter on timeout or cancellation. The call timeout (600 s
    by default) covers both the enqueue and the response.
  - When the adapter goes away (EOF / socket error), calls fail with the fatal
    `ModelError::ConnectionLost` (`is_fatal()`). The runtime then ends the run with an error
    instead of retrying. Timeouts and frame errors stay `ModelError::Backend`.

What `connect` does:
- Calls `info` and requires `protocol_version == 1`.
- Takes `BackendInfo.kind` from the **server's label**. If the adapter runs its stand-ins,
  the kind is `DeterministicTest`, never `Reference`/`Hybrid`.
- Takes `revisions` from `runtime_revisions[path]`, and `limits`, `state_dims` and
  `action_embedding_dim` from `info`.
- `AdapterPath::Hybrid` fails with `ModelError::Unsupported` when no trained projection is
  loaded.

Mapping of the trait onto ops:
- `read` asks for the projected read on the hybrid path.
- **Score responses.** Every `score_*` and `score_communication` response passes
  `checked_head`: the label, and indices exactly `0..n` in order, must match the request,
  and every score and softmax must be finite. The response's `revisions` must equal the
  `BackendInfo.revisions` read at connect, so a projection or comm policy swapped
  mid-run is refused. A missing `revisions` field is accepted only from `deterministic-test`
  (its rule-table comm path sends none).
- **`comm_head_params()`** exposes `info.hybrid.comm` `{loaded, hedge_margin,
  payload_threshold}`.
  - The CLI refuses `--comm-policy learned` when these differ from the runtime's
    `CommunicationPolicy` (0.25 / 0.0).
  - It also refuses `--backend reference` with learned communication, because the heads
    need the hybrid read feature.
- `restore` runs `check_checkpoint_compat` first. It then sends `expected_version`, so a
  mismatched `StateCheckpoint.version` is refused before live state changes.
- Error codes map to `ModelError` as follows: `UNKNOWN_AGENT` → `UnknownAgent`,
  `UNKNOWN_SNAPSHOT` → `UnknownSnapshot`, `OFFSET_MISMATCH` → `OffsetGap`,
  `LIMIT_EXCEEDED` → `LimitExceeded`, `CHECKPOINT_INVALID` → `CorruptCheckpoint`,
  `UNSUPPORTED`/`NO_TRAINED_PROJECTION`/`NO_TRAINED_COMM_POLICY` → `Unsupported`,
  `AGENT_EXISTS` → `Backend` ("agent X is owned by another live runtime connection"), and
  anything else → `Backend`.

Tests (`adapter/tests.rs`) spawn the real Python server with the deterministic-test
backends when `RWKV_CLM_ADAPTER_PYTHON=python/.venv/bin/python` is set. They cover every
trait method, 32 concurrent callers on one connection, and hybrid refusal. Unit tests cover
out-of-order routing, cancel-safety with an 8 MiB frame, a timeout covering a stalled write,
adapter exit → `ConnectionLost`, `checked_head` and the revisions check.

### Native admission and parity boundary (not a CLI backend)

`swarm-model::rwkv7_weights` validates the source-bound G1j config, all BF16
tensor names/shapes/byte intervals, and the SHA-256/size pins in `models/MANIFEST.tsv`
before a zero-copy weight mapping can be used. Its header admission was exercised
against the actual remote G1j header without copying the 3 GB payload.
`swarm-model::rwkv7_recurrent` executes the FP32 FLA recurrent update for
already-projected token vectors, with independent, cloneable per-agent state.
`swarm-model::rwkv7_cpu` now includes native embedding, token shift, ranked
low-rank projections, recurrent update, group/layer norms, FFN, final hidden
state and LM head using those pinned BF16 weight bytes. The
`rwkv7_tokenizer` reproduces the upstream RWKV byte trie rather than invoking
the released JSON's different generic WordPiece algorithm. Its F32 CPU
arithmetic is **not** an assertion of parity with CUDA FLA BF16. The Python
backend remains the only selectable trained model path until the native
implementation passes matched state/logit/policy outcome gates.

On isolated Britton ext4, the pinned safetensors executor matched the
original PTH through upstream `rwkv==0.8.32` pure-torch FP32 on independent
7-, 21-, and 112-token ingests, each followed by the same seven-token
question read. In all three cases the input tokens matched, serialization
then checkpoint replay was bit-identical, an alternate fork diverged,
logits cosine was 1.0 with maximum absolute error at most 0.0000802,
and top-1 IDs matched (332, 326, 326). All 65,529 ordinary tokenizer IDs
matched the upstream vocabulary byte-for-byte. The full measured vectors,
source/asset/binary hashes, and per-case timings are retained on Britton at
`~/.cache/rwkv-clm-g1j-parity-20261008/parity-report.json`.

The scalar BF16-to-F32 CPU implementation took 7.130/21.295/114.062 seconds
for those ingests: about **0.98 tokens/second**, plus about seven seconds for
each seven-token read. It misses the predeclared interactive gate of at least
32 ingest tokens/second (112 tokens in at most 3.5 seconds) and a seven-token
read in at most 0.25 seconds, while preserving at least 80 GiB MemAvailable
and the existing Qwen/DeepSeek services. Do not promote this kernel.
This CPU comparison is not FLA BF16 parity, policy-outcome equivalence, or an
inference/training cutover.

On the same pinned weights, a private zero-copy AVX2/FMA prototype measured
all 334 BF16 projections executed per `step()` (2,516,058,112 weight bytes).
Four threads took 6.188 seconds for 112 consecutive projection-only passes,
or 18.10 passes/second; seven passes took 0.400 seconds. The 32-token/second
ingest and 0.25-second seven-token-read gates are already out of reach for
this implementation *before* recurrent, norm, tokenization and LM-head work.
This is a projection-only bound, **not** an integrated accelerated backend
or an end-to-end measurement. The 112 samples and source/binary pins are in
`~/.cache/rwkv-clm-g1j-parity-20261008/accel-research/measurements.json`
on Britton. Neither scalar nor the prototype can be promoted.

`swarm-model::NativeG1jClefBackend` implements the Rust `InferenceBackend`
contract as a **library-only, non-selectable** path: source-bound G1j per-agent
recurrent state, prevalidated atomic multi-agent event ingestion and
per-agent workspaces; bounded, immutable
snapshots; exact last/mean question-read features; revision- and
content-bound checkpoint/restore/fork; and Clef candidate-relative joint-head
choices. The recurrent tensor remains intact across long streams, while its
Clef evidence image retains only the most recent 2,048 event-text bytes and
explicitly counts omitted earlier events. Clef receives the untruncated
image plus the decision packet only when no event was omitted; ranking
**rejects** any stream with omitted events and any state exceeding Clef's
2,048-token context rather than silently discarding earlier evidence. When
there is exactly one legal candidate, the validated snapshot instead yields
that action deterministically (finite score 0 and softmax 1) without a Clef
call, even if older evidence left the image: no ranking is needed. Clef
does **not** receive a trained or verified decoder of the RWKV tensor.
The native backend advertises three independent ingest limits: 16 KiB of
event text, 4,096 events per call, **and 256 KiB of total rendered text**
(`[{offset}] {kind}: {text}\n` across all agents). The first two bounds do
not imply the third: 16 maximum-size events plus rendering can exceed
256 KiB. The runtime chunks each agent's replay and cross-agent batches
within both the count and aggregate byte limit, retaining the 256 KiB
tokenizer/computation cap. In an atomic multi-agent failure, no state commits;
structured offset/unknown-agent errors are delivered only to the named
offender, while other agents receive a retryable atomic-abort error rather
than resynchronizing or becoming unhealthy on another agent's behalf.
Last/mean `read()` features currently do not enter Clef ranking. Consequently
the RWKV state has **no demonstrated influence on Clef choices** and the path must not be presented as a
closed-loop neural benefit. A source-cited or trained/verified RWKV-to-Clef
bridge, same-packet ablation and outcome replay are needed before promotion;
do not substitute dumped floats, state hashes or an uncalibrated heuristic.
The separately verified released Clef `joint_head.safetensors` header has
122 BF16 tensors (256,112,648 tensor bytes) and its
`global_projection.weight` is `[1024, 5120]`; its published head config
specifies a 5120-wide backbone. G1j's pinned config is 2048-wide. These
incompatible hidden widths cannot yield a trained bridge by simply wiring
the existing head to RWKV. More importantly, the released
`joint_schema_model.py` consumes tokenwise `[sequence, 5120]` backbone states
for question/option spans and attention memory, and Qwen output-embedding
rows for lexical option features. A single projected 2048-wide `read()`
vector would not be an authentic Clef-head input or a verified adapter.
All 23 backbone/head files have since passed source-bound SHA validation
on Britton ext4, but neither a live authorized TT inference endpoint nor
source-bound backbone activations/held-out adapter outcomes have been
observed. File verification alone does not establish a runnable neural
decision path.
Clef is also **not** a typed next-transition-state advisor: the current
`swarm-core/src/policy/decision.rs::Policy::candidates` offers actions, while
`swarm-core/src/agent.rs::Agent::execute` performs live action admissibility
checks, `Agent::apply` handles incoming state events/receipts, and
`Agent::complete` changes task status after evidence handling.
There is no common pure transition projector used by both enumeration and
commit. Projecting a status from an offered action alone would duplicate
that state machine and could rank an inadmissible transition. Extract that
shared guard/projector and verify its receipt/evidence invariants before
presenting any Clef ranking as a machine-state decision.
The present `async fn ingest` and `read` execute multi-second scalar CPU work
synchronously. Per-agent locks prevent shared-state serialization but do
**not** prevent a Tokio current-thread executor from stalling other tasks;
a bounded blocking pool plus the unmet throughput gates are required before
making this backend selectable.
The existing Python backend remains selectable and unchanged. The real Clef
choice path also cannot be exercised until a separately authorized TT
deployment serves the pinned identity, and FLA BF16 and policy gates remain
required.

`swarm-model::clef` is a separate opt-in joint-head SystemOne client, not a
next-token Qwen proxy and not a CLI scorer. It accepts only direct loopback
`:8190/v1/systemone`, pins Cloudflare/Clef revision, tokenizer and head hashes,
reproduces the exact schema token budget, refuses state truncation, and checks
returned candidate IDs/probabilities/usage. Redirects are disabled for both
identity GET and decision POST, so agent state cannot be resent to a different
endpoint; non-success HTTP statuses (including 503) are reported before
mandatory successful-response identity headers are inspected. An
**isolated, not-yet-deployed**
TT source worktree adds `GET /v1/identity` after startup hashes all 23
released files. Rust binds their source-pinned map and checkpoint digest,
requires `tt_tensor_cache=empty-at-startup` (a reused unverified tensor
cache is rejected), then checks identity, revision, checkpoint and cache
headers again on every POST. This route is not available on the running
service; HTTP headers are not cryptographic proof against a malicious
intermediary, nor do they detect files changed after startup or verify TT
compiled kernels. A trusted direct SSH forward remains necessary. Do not
use the mesh route before an explicit Clef registration and attestation;
the deployed named-model-only mesh currently returns 503 for Cloudflare/Clef
rather than proxying to Qwen.

For a native G1j cutover, run paired fixed-seed calls from the **same** pinned
weights/tokenizer: FLA BF16 and Rust on empty state, 1/2/64-token ingest, a
replayed checkpoint, divergent forks, read features, and candidate decisions.
Capture layer-level shifts/recurrent states and final logits. Report maximum
and RMS absolute/relative errors, logits cosine, top-1 and action rank per
case, including near-ties. Require logits cosine ≥ 0.9999, **zero** top-1 or
policy/outcome divergences on the fixed replay corpus, and explicitly triage
any near-tie discrepancy before promotion; a numerically close tensor alone
does not pass the behavioral gate. Run this on a host with spare memory and
the already-present weights, not by copying the 3 GB file onto near-full
linux-host-b or disrupting the live Qwen service. Training additionally requires
matched gradients and optimizer-state/checkpoint recovery before replacing
the existing Python learner.

## 8. Known upstream issues handled here
- **fla 0.5.2, varlen token-shift cache.** In one packed `cu_seqlens` forward that mixes
  1-token and longer sequences, the returned `conv_state`/`ffn_state` of the 1-token
  sequences are wrong. `wkv` is right. Measured cosine against single-sequence runs was
  −0.93…0.0, while packs made only of 1-token sequences, or only of ≥2-token sequences,
  matched at cosine 1.000 (`python/scripts/diag_fla_cache.py`, linux-host-a). The adapter
  packs the two length classes in separate forwards, and `tests/test_fla.py` covers
  mixed lengths.
- The fla RWKV7 layer warns that its implementation may differ from BlinkDL's. Parity on
  G1j-1.5B against the upstream `rwkv` package (fp32, CPU) on the same weights: final
  hidden-state cosine 0.99992, logits cosine 0.99999, same top-1 token.

## 9. Inference engine fit and ingest copy

Keep the pinned Transformers Qwen3-8B encoder + CLM heads and FLA RWKV7 backend for
the adapter. Qwen's final-norm **last-token** 4096-d hidden state is L2-normalised
before the CLM state/action heads produce 512-d vectors; candidate logits then use
the pinned heads, hybrid projection and revision-keyed action cache (§3.2, §5).
Generic generation or an engine's own similarity score cannot reproduce these
outputs. The RWKV path additionally needs independent per-agent `wkv` and token-shift
states, incremental ingest, deep snapshots/restore and FLA backward for LoRA.

An optional *Qwen-only* encoder experiment could use
[vLLM 0.23 pooling](https://docs.vllm.ai/en/v0.23.0/models/pooling_models/) with
[`--convert embed`/LAST pooling](https://docs.vllm.ai/en/v0.23.0/models/pooling_models/embed/)
or [SGLang's Qwen embedding path](https://docs.sglang.io/docs/supported-models/embedding_models.md), provided the
same checkpoint, token IDs, pooled vectors and CLM head outputs pass parity checks.
vLLM explicitly does **not** guarantee pooling is faster than Transformers;
its [model list](https://docs.vllm.ai/en/v0.23.0/models/supported_models/)
registers Qwen3 but not RWKV7. SGLang's
[Qwen pooler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen3.py)
does LAST/L2 embedding, not this adapter's RWKV state management.
[TensorRT-LLM embeddings](https://nvidia.github.io/TensorRT-LLM/features/embeddings.html)
target the Qwen3-Embedding family, not a proven replacement for our Qwen3-8B
CLM checkpoint or RWKV7; its
[install guide](https://nvidia.github.io/TensorRT-LLM/installation/installation-guide.html)
targets CUDA 13.2 for wheels on NVIDIA GB10, not AMD ROCm. None is a drop-in
per-agent snapshot/backprop engine.

The targeted change is in `FlaRwkv7Memory.ingest`: nonempty batches already
receive new states from FLA, so cloning their input states first discards a
12.1875 MiB device copy per agent (24 layers, 2048 hidden, 32 heads of 64;
fp32 `wkv` plus two bf16 shifts), about 780 MiB at batch 64. Empty-token
results still deep-clone; the 1-token/longer split stays. This is an
**avoidable-copy estimate, not a measured wall-time speedup**. It applies
both to frozen-feature preparation
(`train/features.py::compute_features`) and Stage D online rollouts, where
historical GPU measurements attribute 48% of rollout time to ingest and 50% to
read ([training measurements](TRAINING.md)). Before any performance claim,
compare warm original/candidate runs on the same host with fresh feature stores
and fixed packing; report first-call compiler/JIT time separately from steady
state. Also require exact state/hidden parity.

The [GO#8A/B/C TRAIN controls](TRAINING.md) on gb10-node-2 (4,942 decisions)
recorded feature-preparation walls of 430.475/139.487/421.838 s for
original/candidate/original-warm, but **do not establish a full-TRAIN speedup**:
A/B matched all 11 state hashes and 9,884 feature blobs, while the independent
A/C comparison using the *same original source*, corpus, model, torch and runner
disagreed on all 11 state hashes and 7,637/9,884 feature blobs. The cause is
unknown; compiler/JIT caches were not isolated. A paired warm batch-64 full
ingest measured 605.644→593.369 ms (about 2%) only as a provisional local
observation, not an end-to-end attribution. The opt-in real-GPU regression
passed once; historical training and selected weights remain unchanged.
