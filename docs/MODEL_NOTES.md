# Model notes: CLM, RWKV-7, communication learning

Phase 1 research record for the model side (`python/`). Everything below was read
from the pinned sources listed in §0 on 2026-09-26 unless marked **[INFERENCE]**
(reasoned, not observed) or **[TO VERIFY ON linux-host-a]** (depends on the build host).

## 0. Pinned sources

| Source | Revision | Notes |
|---|---|---|
| https://github.com/Contrastive-LM/CLM | `bb42c6c5bf914fd449bed2f6ca65be80602cb1f7` (2026-09-24) | package `contrastive-lm` 0.1.0, Apache-2.0 |
| https://huggingface.co/Contrastive-LM/CLM-v0.1-8B | `e939398d4556fcd9400c76fa8c5a513202f42b0a` | not gated, Apache-2.0; `CLM_v0.1-8B.pt` 75,557,149 B, sha256 `b2b4a8c9c2d39263eff78a351eb909a342ce9b3bf21a3f07c1d1bf15f1c4eda5` |
| https://huggingface.co/Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | not gated, Apache-2.0; 5 bf16 safetensors = 16,381,516,776 B |
| https://github.com/BlinkDL/RWKV-LM | `aeda8a06fc4803655473c7e7359b1d7166e2c604` (2026-09-21) | canonical upstream, Apache-2.0 |
| https://github.com/RWKV/RWKV-LM | `846b08c1f192f93a72b1064c1637186f0e2c19af` | **stale fork** of BlinkDL/RWKV-LM (last push 2025-03-17); lacks `RWKV-v7/train_temp` — do not use |
| https://github.com/BlinkDL/ChatRWKV (`rwkv` pip source) | `2e2bb1cd390cefbedae0a89f4a343f6f754d6621` | PyPI `rwkv` 0.8.32 (2026-02-11) |
| https://github.com/fla-org/flash-linear-attention | `2a39ae5fe834f1e87f6cef888eb3ea2b8cbd0b9d` (`fla.__version__` 0.6.0 dev) | MIT; PyPI `flash-linear-attention` 0.5.2 has `[rocm]` extra |
| https://github.com/BlinkDL/Albatross | `545dd1870ea6cf424d7f7d4da16b7f87491405db` | batched official RWKV-7 engine, Apache-2.0, custom CUDA kernels |
| https://github.com/cgisky1980/rwkv7-state-embedding | `e51c24ec2a3491c94cec1e4aca503fe298488df7` | README claims MIT but repo has **no LICENSE file** → ideas only, no code reuse |
| https://huggingface.co/fla-hub/rwkv7-0.1B-g1a | `212410124ccec1199db846f15960111aa1fca59e` | small: L12 C768, fp32 safetensors 382 MB |
| https://huggingface.co/fla-hub/RWKV7-G1j-1.5B-20260831 | `1045beb21e5be5cad784a9f47531850586e74015` | mid: L24 C2048, bf16 3.05 GB |
| https://huggingface.co/shoumenchougou/RWKV7-G1l-1.5B-20261031-FLA | `d8aeef85e31f0f07ee7d0cbf2999853ac43b1cde` | **candidate, not served**: community fla conversion of BlinkDL's G1L 1.5B (2026-10-31). Every tensor equals BlinkDL's `.pth` and the RWKV organisation's release, and fp32 forward parity is within the G1j control's errors (issue #29, docs/RESULTS.md). The selected bundle refuses it (`REVISION_MISMATCH`): its LoRA and heads are bound to G1j |
| https://huggingface.co/BlinkDL/rwkv7-g1 | `4b033f8f4c78f1322994cc85d939fb69b4e3155c` | native `.pth`; `rwkv7-g1j-1.5b-20260831-ctx16384.pth` = same model as the fla-hub 1.5B (parity checks) |
| vLLM (reference only) | `379e9a1ea8a5995464d9bf775bcd36bb03a0995f` | `as_embedding_model`: "normalized hidden state corresponding to the last token" |

Build host (from infra, 2026-09-26): linux-host-a = AMD Ryzen AI MAX+ 395, Radeon 8060S
**gfx1151, ROCm, unified memory — not CUDA**. Proven stack on a sibling host:
torch 2.12.1+rocm7.2, Python 3.12, device `cuda:0` via HIP; on linux-host-a itself infra verified torch 2.14.0+rocm7.2 (gfx1151, 64 GiB VRAM carve-out, bf16 matmul 32 TFLOP/s), which `python/uv.lock` pins. This decides several
choices below. Memory (infra): 64 GiB dedicated VRAM carve-out (+48 GiB GTT) for the
GPU, 62 GiB OS RAM (~50 GiB free when idle); physically one LPDDR5X pool. Model layout on the host (infra): `models/hf/<org>/<repo>/`
plain dirs at the pinned revisions, `models/src/<repo>/`, `models/MANIFEST.tsv`
(repo, rev, file, bytes, sha256).

## 1. CLM-v0.1-8B

### 1.1 What the model is (observed)
- Two MLP projection heads (state head, action head) on a **frozen Qwen3-8B**
  encoder; score = `exp(logit_scale) * cos(state_head(e_s), action_head(e_a))`
  (`src/clm/heads.py`). Softmax over one question's candidates is the answer
  distribution (`src/clm/schema.py`, `engine.py`).
- Checkpoint (`torch.save` dict, fp32, inspected by unpickling structure only):
  `cfg = {model: Qwen/Qwen3-8B, hidden_size: 4096, projection_dim: 512, width: 1536,
  depth: 3, activation: gelu, layernorm: True, residual: False}`.
  Each head: `Linear(4096→1536) → GELU → [Linear(1536→1536) → LayerNorm → GELU] → Linear(1536→512)`.
  9,443,840 params per head, 18,887,680 total (README says "20M-parameter" per encoder; it is ~9.4M each).
- `logit_scale = 4.613249` → `exp = 100.81`, **clamped to 100** at load (`heads.py`) ⇒ effective τ = 0.01.
  API `temperature` (0,100] further divides logits.
- Encoder embedding = Qwen3-8B **last-token pooling of the final (post-RMSNorm) hidden
  state**, then L2-normalised (`embedder.py` `l2`, HF `config.json`: `encoder_pooling:
  last-token`, `embedding_dim: 4096`). The heads' outputs are L2-normalised again before the dot product.
- Training objective: bidirectional in-batch InfoNCE; mid-training adds explicit hard
  negatives in the s→a direction; `finetune.py` masks same-(task, step) pairs as negatives;
  `--task choice` supports per-question softmax CE with soft (annotator) or hard targets.
- Limits stated on the model card: encoder-locked (Qwen3-8B last-token only), no
  generation, probabilities are **relative to the candidate set**, SOTA verifier
  numbers need fine-tuned heads.

### 1.2 Input formatting (observed, serving path)
- State text = `to_text(state).strip() + "\n\n" + to_text(instructions).strip()`
  ("context first, question last", `schema.state_text`). Objects render as
  `key: value` prose (blank line between top-level fields), arrays as `- item` lines;
  **never JSON** ("heads are trained on prose").
- Candidate text: choice → the option's description verbatim (key if empty), nothing
  prefixed; score → each level text; noul → `"true: Yes. This is true: {instructions}"` /
  `"false: No. This is false: {instructions}"` unless descriptions are given.
- Served path sends raw strings to vLLM `/v1/embeddings` (no chat template); Qwen3's
  tokenizer adds no BOS. Default `max_tokens` 2048 (`clm-serve --max-tokens`, vLLM
  `--max-model-len 2048`); fine-tuning default 8192 for `clm`, 2048 for `choice`.
- Fine-tuning recipe (`train/embed_utils.py`): message-list states → Qwen chat template,
  keep the **last** `max_len-1` tokens; string states keep the tail; actions keep the
  **head** (`text_ids(keep="head")`).

### 1.3 Upstream entry points we reuse
- `clm.heads.make_head` / `HeadPair` (load + project), `clm.schema.build_pairs`,
  `state_text`, `candidates`, `to_text`, `softmax` — import from the pinned
  `contrastive-lm` git revision; do not re-implement.
- Not reused: `clm.embedder.Embedder` (HTTP to a vLLM server; its LRU is keyed by text
  only, no model revision) and `clm.cache.VectorArena` (keyed by `name@generation`,
  a load counter, not content). We need revision-keyed persistent caches (§5.4).
- Encoder backend: `embed_utils.OfflineBackend` (in-process vLLM) is the upstream
  path, but vLLM on gfx1151 is **unproven** [TO VERIFY ON linux-host-a]. Plan: Hugging Face
  `transformers` `AutoModel` (Qwen3Model) in bf16, take `last_hidden_state[:, last]`
  (post final norm, same tensor vLLM pools [INFERENCE from vLLM docstring + HF Qwen3
  code]), L2-normalise. Parity evidence available without vLLM: the README/model-card
  examples (`billing` 0.93878 vs `technical` 0.06122; tides top prob 0.997 README /
  0.993 card — note the two upstream numbers already differ by 0.004).

### 1.4 Resource needs
- Qwen3-8B bf16 weights 16.4 GB + heads 75 MB fp32; activations for ≤2048-token
  batches are small relative to weights [INFERENCE]. On unified memory this competes
  with RWKV weights/state only in one shared pool.
- Compute: ~2·8e9 FLOP/token ⇒ a 2048-token packet ≈ 33 TFLOP; on an iGPU sustaining
  10–20 TFLOPS that is ~2–3 s cold, ~0.3 s for 200 tokens [INFERENCE — measure].

### 1.5 Unsupported / unclear (identified before design)
1. **Generation**: none. New actions, tool arguments, free-text messages must come
   from templates, evidence extraction, or a separate generator (§5.6).
2. **Calibration**: softmax at scale 100 is sharp and candidate-relative. We name it
   `candidate_relative_softmax`, never "probability of success".
3. **Formatting of the reference head's pre/post-training data is not published**
   (research repo `main` branch is private). Serving uses raw text; DeepSWE
   fine-tuning used the chat template. We follow the serving path (raw text) for the
   `reference` backend and record the template id with every score.
4. **Truncation side** of vLLM `truncate_prompt_tokens` not verified. We never
   silently truncate: the packet builder budgets tokens explicitly; overflow is an
   error or an explicit, reported tail-keep for state / head-keep for actions (the
   `embed_utils` recipe).
5. **Encoder numerical parity** HF-bf16 vs vLLM-bf16 is unverified; scale 100 turns a
   0.01 cosine difference into a 1-logit difference. Mitigation: fp32 head, parity
   check against upstream examples, report tolerances.
   *Measured on linux-host-a, adapter reference path (HF transformers, Qwen3-8B):*
   - Tides example: top probability 0.99286 in bf16 and 0.99349 in fp32. The model card
     says 0.993 and the README says 0.997.
   - Department example: billing probability 0.98916 in bf16 and 0.98798 in fp32. README
     and model card both say 0.93878.

   The department gap (about 1.8 logits) is therefore **not** encoder precision. It
   stays unexplained until a vLLM parity run is possible; vLLM on gfx1151 is untested.
   Possible explanations are a stale number in the docs or a vLLM pooling/tokenisation
   difference [INFERENCE]. `python/scripts/clm_golden_check.py` →
   `runs/stage_b/clm_golden.json`.
6. Heads only make sense with Qwen3-8B last-token embeddings: **never** feed RWKV
   features into `state_head`/`action_head`.
7. Upstream example caveat: `examples/t_rex/trex/backends.py` "labeled" prompt puts
   `"Best."` into the gold candidate's text. Our generators must never leak outcome
   labels into candidate text (tested, §6.2).
8. Multimodal inputs: unsupported in v0.1.

## 2. RWKV-7 ("Goose", x070)

### 2.1 State (observed)
Per layer, 3 tensors (`rwkv` pip `generate_zero_state`, RWKV-LM demos, fla cache):
- `att_shift` (token-shift of the time-mix input): `[C]` in model dtype
  (fla: `conv_state [B, C]`)
- `wkv` (matrix-valued recurrent state): `[H, 64, 64]` **fp32** (fla:
  `recurrent_state [B, H, K, V]`, fp32 from `fused_recurrent`/`chunk` kernels;
  RWKV-LM/rwkv-pip layout is transposed relative to fla — never exchange state
  bytes between implementations)
- `ffn_shift` (token-shift of channel-mix input): `[C]` (fla: `ffn_state [B, C]`)

`v_first` (layer-0 value residual) is recomputed per forward; it is not state.

| model (fla-hub) | L | C | H | wkv bytes (fp32) | shift bytes (bf16) | total / agent |
|---|---|---|---|---|---|---|
| 0.1B g1a | 12 | 768 | 12 | 2,359,296 | 36,864 | 2.40 MB |
| 0.4B g1a | 24 | 1024 | 16 | 6,291,456 | 98,304 | 6.39 MB |
| 1.5B G1j | 24 | 2048 | 32 | 12,582,912 | 196,608 | 12.78 MB |
| 2.9B G1j | 32 | 2560 | 40 | 20,971,520 | 327,680 | 21.30 MB |
| 7.2B G1j | 32 | 4096 | 64 | 33,554,432 | 524,288 | 34.08 MB |
| 13.3B G1j | 61 | 4096 | 64 | 63,963,136 | 999,424 | 64.96 MB |

(wkv = L·H·64·64·4; shifts = 2·L·C·2. The 0.1B fla-hub checkpoint is fp32; loaded in
fp32 its shifts double to 73,728 B.) Constant in sequence length.

### 2.2 Implementations compared
| | streaming per-agent state | cross-agent batching, shared weights | gradients | ROCm gfx1151 |
|---|---|---|---|---|
| RWKV-LM `RWKV-v7/rwkv_v7_demo_fast.py` | yes, explicit list state, mutated in place | no (B=1) | no (`no_grad`) | CUDA ext `wkv7s`; pure-torch path is slow |
| RWKV-LM `RWKV-v7/train_temp` | training only | batch of sequences | yes | CUDA kernels (`wkv7_clampw…`); hipify unproven |
| `rwkv` pip 0.8.32 (`RWKV_V7_ON=1`) | yes, same layout | no (B=1); DTYPE/DEVICE are module globals | no | `RWKV_CUDA_ON=0` pure torch works anywhere [INFERENCE: slow per-token loop] |
| Albatross | yes, `state[1]: [L, B, H, N, N]` | yes (batched, "concurrent") | no | NVIDIA-tuned CUDA kernels; unlikely on gfx1151 |
| **fla `RWKV7ForCausalLM`** | yes via `Cache` (`recurrent_state`, `conv_state`, `ffn_state`) | yes: `[B,T]` or packed varlen `cu_seqlens` with per-sequence initial state `[N,H,K,V]` and per-sequence shift caches | yes (`chunk_rwkv7` Triton backward) | Triton; README says verified on AMD; `[rocm]` extra [TO VERIFY on gfx1151] |

fla layer detail (`fla/layers/rwkv7.py`): chunk kernel if `training or seq_len >= 64 or
grad enabled`, else `fused_mul_recurrent_rwkv7`. The two paths differ numerically, so
results depend on how a stream is split into ingest calls → tolerance-based tests.

**Decision.** (i) Streaming/batching: **fla** RWKV7 with fla-hub checkpoints. One
model instance; per-agent state tensors owned by the adapter; each `ingest` packs all
agents' new tokens into one varlen batch (`cu_seqlens`, gathered initial states),
then scatters final states back. Snapshot = `clone()` of the agent's tensors (12.8 MB
device copy for 1.5B). (ii) Gradients: the same fla model (chunk backward), so
inference and training features are bit-for-bit the same code path. **Cross-check**:
`rwkv` pip pure-torch on the BlinkDL `.pth` of the same G1j-1.5B weights — logits
parity within a stated tolerance. **Fallback** if Triton fails on gfx1151: `rwkv` pip
pure torch (B=1 loop, no batching, no grad); Stage C still trains because RWKV is
frozen and features are precomputed; the backbone-adaptation path would then be blocked.

### 2.3 rwkv7-state-embedding findings (observed, README + `albatross_wrapper.py`)
- Features: final-layer residual stream after last FFN (**pre-`ln_out`**), mean-pooled
  over tokens (no template) or **last token when a prompt template is appended**; WKV
  state of one layer flattened `[H·N·N]`.
- Unsupervised use is poor (STS Spearman 0.46; clustering v-measure 0.29–0.45);
  **supervised projectors** recover it (STS 0.8188 with 3.15M-param projector
  h1024/out512; classification 0.93). **Pure WKV-state readout failed** (0.11;
  state std 0.13); multi-layer concat hurt (0.26); projectors are task-specific.
- Adopted: read features from the hidden stream at the end of an appended
  question/evidence template on a state *copy*, then a supervised projection. Not
  adopted: raw WKV readout, unsupervised similarity.

## 3. Communication-learning references (Stage D)

- **Foerster et al. 2016, RIAL/DIAL** (arXiv:1605.06676): centralised training,
  decentralised execution; parameter sharing across agents with agent index input;
  messages as discrete actions (RIAL) or a differentiable channel in training with
  discretisation at execution (DIAL). *Adopt*: shared weights + role/agent embedding,
  discrete messages at execution, CTDE. *Not initially*: DIAL-style gradients through
  the channel (our payloads are pointers to exact evidence; a Gumbel relaxation is a
  possible ablation).
- **TarMAC, Das et al. ICML 2019** (PMLR 97:1538–1546, https://proceedings.mlr.press/v97/das19a.html):
  senders emit signature+value, receivers attend with queries → targeting learned from
  task reward alone; multi-round communication; actor-critic with centralised critic.
  *Adopt*: targeted recipient scoring, but explicit and auditable — score the **current
  peer descriptors** (role, capabilities, last-seen, load) against the sender's feature;
  centralised critic in training only. *Not adopted*: implicit broadcast soft attention
  (we need an explicit recipient for the Rust transport and message accounting).
- **Lowe et al. 2019, "On the Pitfalls of Measuring Emergent Communication"**
  (arXiv:1903.05168, AAMAS 2019): messages can correlate with the speaker's action
  (positive signalling) while having **no effect on listeners**; reward gains alone are
  coarse. *Adopt*: evaluate by causal intervention — remove / delay / shuffle /
  replace selected messages and measure change in listener decisions and reward;
  report positive-listening metrics, not only speaker statistics.

## 4. Backends (explicit in code, logs and every response)

| backend | what runs | when valid |
|---|---|---|
| `reference` | released CLM head + Qwen3-8B encoder on an explicit bounded text packet (state summary + question + selected exact evidence) | always (baseline) |
| `hybrid` | RWKV read features → **trained** projection → cos vs CLM `action_head` outputs | only with a loaded projection checkpoint whose metadata matches the loaded RWKV/tokenizer/CLM revisions; otherwise the op **refuses** (`NO_TRAINED_PROJECTION` / `REVISION_MISMATCH`) |
| `deterministic-test` | seeded hash embeddings and a toy recurrent state with identical op semantics; no weights | tests / runtime integration only; outputs tagged `deterministic-test`, never presented as model inference |

### 4.1 Gated-DeltaNet memory backend (`--memory gdn`, opt-in)

`python/src/rwkv_clm_adapter/memory/gdn.py` holds each agent's recurrent state for a `Qwen3_5`
causal LM: `recur [L, H_v, head_k_dim, head_v_dim]` fp32 and `conv [L, 2*key_dim + value_dim,
conv_kernel]`. It is generic over the transformers 5 classes, so it serves an all-GDN checkpoint such
as issue #7's Longbook (`qwen3_5_gdn24`, 64 layers, 16/48 heads, 128-d heads) and a tiny test model.

RWKV-7 stays the default. `gdn` changes no default and no contract: it is a fourth `--memory`
choice, reports `batching: per-agent-loop`, and its `revision` carries the transformers version, the weight
shards' sha256, the tokenizer, the dtype and the state layout like every other backend.

`--gdn-recur-storage {fp32,bf16,fp8}` (issue #7, default `fp32`) sets how `recur` is kept between forwards.
- Compute stays fp32: the backend casts on load and store.
- `fp8` stores e4m3 bytes (a `uint8` view) plus a power-of-two scale per (layer, value head) in
  `recur_scale [L, H_v]`, so dequantizing is exact.
- The storage is part of the state layout name, so checkpoints and bundles bind to it. `fp32` keeps the
  original name.
- Longbook per agent: 197.0 / 101.0 / 53.0 MiB, so 83 / 162 / 309 agents per 16 GiB (docs/RESULTS.md,
  "an opt-in storage dtype for `recur`").

Three findings from wiring it, each now enforced by a test or a comment in the code:

1. **`has_previous_state` is the flag that makes a continuation a continuation.** transformers 5's
   linear-attention cache layer exposes `conv_states`/`recurrent_states` and two booleans. Populating
   the tensors is not enough: without `has_previous_state[0] = True` the forward tests
   `use_precomputed_states` false and **silently restarts from zero state**, and `update_conv_state`
   drops the previous conv window too. `tests/gdn_contract.py` (run explicitly; not named `test_*`, so it spends no skip budget) catches this in fp32 (a 8+4 split
   must reproduce a 12-token run to 1e-4); the earlier bf16 comparison was 1.5e-2 apart, which is
   chunk-kernel quantisation, so the claim is made in fp32 where it is falsifiable.
   - **bf16-exact on a constructed model (issue #12).** `constructed_model` sets the first GDN layer
     by hand, with no random weight, after qwenFS's `Delta.register`
     (vixhal-baraiya/qwenFS@`fe3f5c0`, `qfs/circuit.py`). Two registers with one-row q/k, saturated
     beta, no decay, a silu(32) gate and four rails per 16-dim head make every value exact.
   - In bf16 on the CPU reference kernels, with 16-dim heads, these hold **bit for bit**:
     - a marker writes exactly 16.0 into its `recur` row;
     - a write one token after a marker waits in the conv window;
     - an 8+4 split (chunked kernel with an initial state) and an 11+1 split (single-token
       recurrent kernel and conv update) reproduce the 12-token run's whole hidden;
     - `clone` and the checkpoint's tensor codec round-trip the known state.
   - Removing `has_previous_state`, the carried conv window or the carried recurrent state each
     fails these checks. The random-weight fp32 check misses the last: its fast decay forgets the
     8 tokens it drops, within 1e-4.
   - **The fla Triton kernels production dispatches to keep it exact.** One run on linux-host-a
     (gfx1151, ROCm torch 2.14, fla 0.5.2, transformers 5.20.2) matched every check exactly. The
     12-token run and the 8+4 split ran `fla.ops.gated_delta_rule.chunk_gated_delta_rule`, and
     the 11+1 split `fused_recurrent_gated_delta_rule`. The causal conv ran transformers'
     reference code, because `causal_conv1d` is not installed.
2. **An all-linear-attention cache breaks transformers' own helpers.** `get_seq_length` and
   `get_query_offset` raise when the cache has no attention layer, so the backend passes explicit
   `position_ids` and a `{full_attention: None, linear_attention: None}` mask mapping; the GDN block
   only consumes a 2-D padding mask anyway.
3. **transformers 5 dispatches to `fla` Triton kernels when the package is importable** - including for
   CPU tensors, where it fails with "Pointer argument cannot be accessed from Triton". Production keeps
   whatever the dispatch chose (issue #7 gap 7 asks whether those kernels are correct on gfx115x and
   GB10); the CPU contract test substitutes the reference implementation via the dispatch wrapper's
   `__wrapped__`, and says so.

A **mixed** checkpoint (any `full_attention` layer) is refused with a `ValueError`, not accepted: an
attention layer's KV cache is context too, and this state layout carries only GDN state, so a mixed
model would silently lose attention context between ingests. Issue #7's target is all-GDN.

Not done, and stated: agents are fed **one forward each** (a packed multi-sequence forward would run
the conv across sequence boundaries, and the cache writes state in place), `generate` reuse is
unexercised on a real checkpoint, and no Longbook weights have been loaded here - the 27B is a
Spark-sized fetch.

Every score carries: `backend`, `score_kind: "candidate_relative_softmax"`, logits,
temperature, all revision ids, template ids, token counts, cache hit/miss, timings.

## 5. Design for Phases 2–4

### 5.1 Process and ops (Phase 2)
`python -m rwkv_clm_adapter.server --socket PATH` (Unix domain socket is the only
transport); uv project in `python/`, torch via exclusive `cpu`/`rocm` extras (ROCm 7.2
wheel on linux-host-a). Loads RWKV (fla) once, Qwen3-8B once, CLM heads
once. Ops mirror `swarm_model::InferenceBackend`: `info`, `init_state`, `drop_state`,
`ingest` (multi-agent, batched), `snapshot`, `release_snapshot`, `read`, `score_reference`, `score_hybrid`, `encode_actions`,
`checkpoint_state`, `restore_state`, `load_projection`, optional `generate` (RWKV
sampling on a copy). State never crosses the boundary except as checkpoint bytes.
Authoritative op/wire reference: docs/MODEL_ADAPTER.md.

Reference packet (decided, then aligned to the published runtime contract): CLM sees the
runtime's explicit, bounded `DecisionPacket` (status facts `task.*`, `agent.holdings`,
`fact.<key>`, selected exact evidence with provenance, question). RWKV still ingests
every event (live state, snapshots, checkpoints), but the reference decision does not
depend on RWKV: the packet's `memory` fact (the RWKV read summary) is dropped unless the
adapter runs with `--packet-memory keep`, and every response reports the disposition.
The hybrid path is the one that decides from RWKV state.

Event rendering for ingestion is adapter-owned and versioned (`event_template_v3`:
`[{offset}] {kind}: {text}\n`, every line break in `text` rendered as `\n` + `"  | "`, so only
event lines start at column 0; issue #10, MODEL_ADAPTER.md §3.1).
Offsets are per agent and contiguous; the epoch changes only when history is discarded.

### 5.2 RWKV feature extraction point
On a clone of the agent state, ingest the read suffix
`read_template_v3` (`templates.render_read`: `"\nStatus:\n- key: value…\n\nEvidence:\n- [reference] text…\n\nQuestion: {question}\n\nAnswer:"`, every inserted field escaped; `read` passes only the question, hybrid scoring passes the packet facts minus `memory` + evidence).
Feature `f = concat(h_last, mean_suffix(h))` where `h` is the fla model's final
`last_hidden_state` (after the final norm) — `2C` dims (4096 for 1.5B). Feature
version string `feat_v1:last+meansuffix:final_norm` is part of every cache key. The
live state is untouched (clone; test asserts bytes equal before/after).

### 5.3 Hybrid projection and loss (Phase 3)
- Projection `P`: same MLP family as CLM heads (`make_head(hidden=2C, width=1536,
  depth=3, proj=512, gelu, layernorm)`), output L2-normalised; learnable `logit_scale`
  initialised from CLM's (clamp 100). Frozen: RWKV, Qwen3 encoder, CLM `action_head`.
- Score `s_i = exp(logit_scale)·cos(P(f), A_i)` with `A_i = action_head(qwen(c_i))`
  from the action cache.
- Loss `L = CE(softmax(s), gold) + λ_kl·KL(p_teacher^T ‖ p_student^T) +
  λ_align·(1 − cos(P(f), state_head(qwen(packet))))`; candidates per decision = gold +
  hard negatives (near-miss entity, superseded fact, valid-elsewhere action,
  wait/request-info/defer); for "absent correct candidate" decisions the gold is
  request-info/defer. Optional in-batch negatives with identical-candidate-hash masking.
  Teacher terms use cached reference-CLM outputs.
- Because RWKV is frozen, features are precomputed per decision and cached; training
  touches only `P` (9,443,840 params for 2C=4096 — same shape as one CLM head;
  smoke runs in minutes [INFERENCE]).
- Checkpoint: `projection.safetensors` + `projection.json` {rwkv model rev,
  tokenizer rev, fla rev, feature version, CLM encoder rev, CLM head rev + sha256,
  action-cache namespace, projection weights sha256 (= projection revision), data
  manifest sha256, step, optimizer + scheduler state, torch/numpy/python RNG states,
  config}. Resume is exact (test: N steps == k steps + resume + N−k steps).
- Backbone adaptation (documented, runnable): LoRA (`peft`) on `r/k/v/o_proj` of the
  last N fla RWKV7 blocks, or unfreeze the last N blocks, or train an initial-state
  tensor (state tuning via fla `initial_state`). Truncated BPTT: stream prefix run
  without grad, grad through the last W tokens + read suffix. Any backbone change bumps
  the RWKV revision hash ⇒ feature/score caches invalidated.

### 5.4 Cache keys
- Action embedding: `sha256(canonical_json({encoder: "Qwen/Qwen3-8B@b968826d…",
  pooling: "last-token/final-norm/l2", max_tokens, keep: "head", head:
  "CLM-v0.1-8B@e939398d…#sha256:b2b4a8c9…", candidate: <complete definition: id, kind,
  template id + args, rendered text, tool name/args>}))`. Stores the 512-d head output
  (and optionally the 4096-d encoder output). In-memory LRU + on-disk SQLite
  (`key → fp32 blob`, namespace column); a revision change never matches old keys;
  `ActionCache.purge_other_namespaces()` removes stale rows.
- RWKV features: `(rwkv rev, fla rev, dtype, feature version, read template id,
  sha256(stream tokens), sha256(question), sha256(evidence))`.
- Teacher scores: `(reference namespace, sha256(packet text), [candidate keys])`.

### 5.5 Adapter wire format (Rust ↔ Python)
Transport: Unix domain socket only; one frame per message, requests carry a
`request_id`, responses may arrive out of order. Meta is **msgpack** (JSON is only
used for config/inspection files such as `projection.json`, never on the wire).

```
offset size  field (little-endian)
0      4     magic  b"RWCL"
4      2     version = 1
6      2     kind   1=request 2=response 3=error
8      8     request_id u64
16     4     meta_len u32         (msgpack map: op, args|result|error, tensor table)
20     4     reserved = 0
24     8     blob_len u64         (concatenated raw tensor bytes)
32     …     meta (meta_len bytes), then blob (blob_len bytes)
```
Tensor table entries in meta: `{name, dtype: "f32"|"f16"|"bf16"|"u8"|"i32"|"i64", shape,
offset, nbytes}` into the blob (8-byte aligned). Limits: `meta_len ≤ 1 MiB`,
`blob_len ≤ 256 MiB` (configurable), checked **before** allocation; violations close
the connection with an error frame.
Copy costs: Python `recv_into` a preallocated buffer (1 kernel→user copy), NumPy
`frombuffer` view (0), `torch.from_numpy` (0), `.to(device)` (1; still a copy on
unified memory). Rust: `read_exact` into `Vec<u8>` (1), tensor views via
`bytemuck` (0 when aligned). msgpack meta is parsed once (`rmp-serde` on the Rust
side); no base64 anywhere. Embeddings and checkpoint bytes are the only large payloads
(512·4 B per action; ≤65 MB state). Per-op copy table: MODEL_ADAPTER.md §6.

### 5.6 Candidates, evidence, messages
The runtime/templating layer generates candidates: typed actions from templates,
tool arguments filled from extracted evidence spans (exact source ids + byte ranges),
messages from templates with evidence pointers; always include `wait`,
`request_information(target)`, `defer` where the scenario allows. Exact evidence lives
outside recurrent memory (runtime evidence store); the adapter only receives selected
excerpts with ids and returns scores referencing candidate ids.

### 5.7 Stage D (Phase 4)
- Policy heads on the shared hybrid feature `f` (+ role embedding): send gate
  (Bernoulli), recipient (bilinear score over current peer-descriptor embeddings),
  message type (softmax over templates), payload (pointer over the agent's own exact
  evidence items). Factorised log-prob → REINFORCE/PPO-clip with learned baseline.
- Reward = task success − c_msg·messages − c_byte·bytes − c_compute·tokens − c_delay·steps.
- Supervised warm start from grounded oracle trajectories (who lacks which fact),
  then outcome-based optimisation, replaying Phase 3 decisions.
- Centralised critic gets privileged state in training only; actor inputs are a
  separate `ActorObservation` type without privileged/future fields; a test perturbs
  privileged inputs and asserts identical actor outputs.
- Environments: split-information tasks and no-communication-needed tasks, random team
  size and roles, delayed/dropped messages, stale results, unavailable peers.
  Eval conditions: single agent (matched compute), multi-agent no-comm, structured
  comm, messages removed/delayed/shuffled (Lowe et al. interventions). All numbers
  labelled simulator/synthetic.

## 6. Risks

1. **gfx1151/ROCm**: (verified 2026-09-26: torch 2.14.0+rocm7.2, fla 0.5.2 Triton kernels
   and HF Qwen3-8B bf16 all run on linux-host-a; see §7) Originally: these needed
   verification; vLLM likely unavailable; RWKV-LM/Albatross CUDA kernels unusable
   without hipify. Fallbacks in §2.2; the backbone-adaptation path depends on Triton.
2. **Encoder parity** (HF vs vLLM) under scale-100 logits; unknown reference-head
   training format (raw vs chat template).
3. **Hybrid capacity**: RWKV hidden features may not map into CLM action space from
   synthetic data; hybrid may underperform reference. Report per-category honestly;
   do not ship an untrained projection.
4. **Leakage**: labels in candidate text (cf. T-Rex example), split by neighbouring
   events, identical (stream, question) pairs across splits → hash-by-episode splits +
   leakage tests.
5. **Numerical tolerance**: chunk vs recurrent kernel paths, bf16, Triton
   nondeterminism ⇒ checkpoint/restore and chunking tests use explicit tolerances,
   not bitwise equality (bitwise only for raw state bytes round-trip).
6. **Throughput/memory on one iGPU**: Qwen3-8B packet encoding is seconds for long
   packets; the 64 GiB VRAM carve-out must hold 16.4 GB encoder + 3.05 GB RWKV-1.5B +
   agent states (12.8 MB each) + caches + the OS/runtime. Stage C avoids co-residency
   by precomputing teacher scores/action embeddings first, then unloading Qwen3 for
   projection training; backbone adaptation of 1.5B needs activation memory for BPTT
   windows — bound W and N accordingly.
7. **Small-model weakness**: 0.1B features are for tests/smoke only.
8. **Calibration**: candidate-relative scores are sharp; never report them as
   success probabilities.
9. **Stage D sample efficiency** on one iGPU; must state exactly what remains untrained.
10. **Upstream churn**: fla API and HF checkpoints move fast — everything pinned by sha.
11. **Build-host link**: flaky tailscale to linux-host-a; runs must be resumable.
12. **fla 0.5.2 varlen bug (observed).** In a packed varlen forward that mixes 1-token
    and longer sequences, the token-shift caches of the 1-token sequences come back
    wrong. The adapter packs the two length classes separately (MODEL_ADAPTER.md §8).
    Any Stage C/D path that packs sequences through fla must do the same, or use equal
    lengths.
13. **Cold Triton compilation**: the first fla ingest in a fresh Triton cache took
    101.8 s on gfx1151. After that, the first call of a process takes ~0.9 s and later
    calls tens of ms. Timeouts and benchmarks must separate warm-up from steady state.

## 7. Stage B results (real inference on linux-host-a, 2026-09-26)

**Setup.**
- Host: AMD Radeon 8060S (gfx1151), torch 2.14.0+rocm7.2 (HIP 7.2.53211), Python 3.12.14.
- Adapter: `python/` at repo git 4105bd4a plus the uncommitted working tree.
- Memory: fla 0.5.2 `RWKV7-G1j-1.5B-20260831` @1045beb2, bf16.
- Reference: Qwen3-8B @b968826d (HF transformers 4.57.6, bf16, last-token pooling) with
  `CLM_v0.1-8B.pt` @e939398d (sha256 b2b4a8c9…), max_tokens 2048.
- Runtime revision strings are recorded in `runs/stage_b/run3/report_*.json`
  (`info.runtime_revisions`). Command: `python/scripts/run_stage_b.sh` (adapter +
  `rwkv_clm_adapter.demo`). It runs twice, the second time a restart on the same SQLite
  action cache. Reports are in `runs/stage_b/run{1,2,3}/`, which is gitignored and
  lives on linux-host-a plus a local copy.

**Correctness (all hold on real weights).**
- Two agents' features diverge: max |Δ| = 15.1.
- Snapshot read and generation left live state byte-identical.
- Checkpoint (12,780,313 B for G1j-1.5B) → restore → the same further ingest gives
  reads with max |Δ| = 0.0.
- pytest on linux-host-a (`runs/pytest/linux-host-a_full3.log`): 56 passed. This includes:
  - rwkv-pip (0.1B g1d, CPU fp32): our hidden·head equals the upstream `forward`
    logits bit-exactly; split vs whole ingest relative Δ = 6.0e-7.
  - fla vs rwkv-pip parity on the same G1j-1.5B weights: hidden cosine 0.99992, logits
    cosine 0.99999, same top-1 token.
  - Mixed-length varlen batches after the fla workaround (§6 risk 12).
  - The fla service contract (restore Δ = 0; split vs whole Δ = 0).
  - Real CLM golden examples.
- `cargo test -p swarm-model`: 12 passed, including 3 tests that drive the Python
  adapter from the Rust client.

**Timings (client-measured over the socket unless noted; `run3`, cold process / restart).**

| what | value |
|---|---|
| load: RWKV G1j-1.5B / Qwen3-8B + heads / socket ready | 6.3 s / 3.6 s (page cache warm; 6.0 s first time) / 11–12 s |
| device memory after load + demo | 17.0 GiB allocated (Qwen3Model without lm_head ≈ 14.1 GiB, RWKV ≈ 2.8 GiB) |
| first fla ingest ever (empty Triton cache, run1) | 101.8 s (JIT compile + autotune) |
| first fla ingest of a process (Triton cache on disk) | 0.8–0.95 s |
| batched ingest, 2 agents, 72 + 41 tokens, steady | 61–71 ms |
| single-agent 1-event ingest, steady | 44–50 ms (first call 144–163 ms) |
| snapshot read (12-token suffix, 4096-d features) | 51–53 ms |
| CLM reference score, packet 39–41 tokens / 97 tokens, action cache hit | 145–148 ms / 207–209 ms (almost all Qwen3 state encoding; action lookup 0.05–0.14 ms) |
| action embedding: miss (3–5 candidates) / memory hit / disk hit after restart | 155–197 ms / 0.07 ms / ≤0.5 ms |
| optional RWKV generate, 120 tokens | 6.2 s (~50 ms/token; per-token loop, no batching) |

**Reference-CLM ranking** (zero-shot, candidate-relative softmax) on runtime-shaped packets:

| packet | outcome |
|---|---|
| `delayed_fact_evidence_known` (`task.ready=true`, evidence present) | prefers `search_local` 0.511 ≈ `request_information` 0.484 over `complete` 0.004 |
| `missing_fact_peer_holds_it` | `request_information` 0.706 |
| `fetch_known_unfetched` | `request_information` 0.713 over `fetch_evidence` 0.287 |

Released CLM is therefore not a good zero-shot policy over these status-fact packets,
and softmaxes at scale 100 are sharp. That is expected, and it motivates Stage C/D
training plus per-category evaluation. Hybrid scoring is **refused**
(`NO_TRAINED_PROJECTION`) in these runs: no projection has been trained yet.

**Generation quality.** The optional RWKV generate on G1j-1.5B is weak. With the G1
fake-think template it echoed the event log. With the plain template it started a
`<think>` trace. The greedy read summary on a simple case was correct ("The red key is
under the doormat."). Generation is off by default and labelled `generated_by: "rwkv"`.

**Open.**
- The CLM department-example gap (§1.5 item 5).
- vLLM parity is untested on gfx1151.
- Steady-state numbers are single runs, not percentiles. Stage C/D benchmarks will
  report p50/p95/p99.

## 8. Stage C (hybrid training) — data, parity, results (synthetic)

**Simulator parity with the runtime.** `sim/` generator `rwkv-clm-sim/2`, compared
against real `swarm demo local` / `swarm eval` traces from linux-host-a, 2026-09-26, with
the deterministic-test backend and the v2 payload protocol.

- Scenario generators are exact mirrors: `cooperative_with` matches 12/12 scenario
  JSONs, and `random_episode` matches 200/200.
- On 15 demo traces (859 ingest events, 379 committed decisions):
  - messages and postcard bytes are exact in 15/15;
  - ingest texts match 0.992 as a multiset and 0.728 by position;
  - decision packets 0.947, candidate lists 0.947, chosen action 0.926.
  - These numbers use the bit-exact emulation of the deterministic-test backend. The
    dataset's rules.py path breaks ties differently: 0.764 / 0.675 / 0.699 / 0.620.
- On the 200-episode v2 eval suite:
  - messages and bytes are equal in 190/200. The other 10 are dependent update_task
    episodes where eval and demo runs of the same scenario already differ inside the
    runtime (a race).
  - Committed decisions total 5,244 in the sim vs 5,451 in the runtime. Tokio
    interleaving produces about 4% extra `wait` commits.
- Known differences are listed in the `sim/__init__.py` docstring.
- The simulator surfaced runtime behaviours that the runtime worker has since fixed and
  the sim now mirrors:
  - a pre-resolution local search on a fact with `needs` was never offered again;
  - corrections did not propagate through a relay agent;
  - a document update that landed while a local search was running left stale evidence.
    The fix is agent-side: `doc_updates` / `search_updates` discard the result and
    search again. `StaleRevision` covers the case where the update lands before the
    search starts.
- **Re-measured with `rwkv-clm-sim/4`** against `runs/parity_v4`: the fixed 12-scenario
  suite-v2, run twice (r1/r2) with the current runtime binary, plus `swarm eval`.
  - 24 runs, 1,492 ingest events, 674 decisions.
  - Per-kind message counts and bytes are exact in 24/24, and `eval_suite_v2` records
    are exact in 12/12.
  - Ingest texts match 0.981 as a multiset and 0.656 by position (the runtime's own
    r1-vs-r2 multiset agreement is 0.999).
  - Packets 0.941, candidates 0.942, chosen actions 0.935.
  - The lowest run, at 0.949, differs only by 3 extra runtime `wait` commits.
  - With rules.py instead of the exact emulation: 0.757 / 0.651 / 0.715.
- **`rwkv-clm-sim/5`** mirrors two runtime changes and adds one feature:
  - the runtime liveness change (f0318ae: `wait` only while work is pending, bounded-backoff
    re-decisions);
  - runtime2's learned-comm no-send fix. The simulator found the spin it fixes: tens of
    thousands of backend calls under `peer-down` + `--comm-policy learned`.
  - it adds the Stage D stepping API.

  Measured against `runs/parity_v5b` (binary `caf32117…`):
  - rule-communication traces: multiset 0.987, packets 0.944, candidates 0.946, chosen
    0.935, communication records 54/54, and messages / bytes exact in 24/24;
  - learned-communication traces: multiset 0.946, chosen 0.905, communication records
    26/28, and messages / bytes 12/12 (the one dip is the known update_task race);
  - `eval_suite_v2`: 11/12 exact;
  - 11 eval conditions × 12 episodes, deterministic and learned: success and counters exact
    except the drop / shuffle conditions (7–12 of 12).

**Smoke run (linux-host-a, 2026-09-26, synthetic).**
Command: `python/scripts/stage_c_pipeline.sh`. Output in `runs/stage_c/smoke/`.

*Data.* Generator `rwkv-clm-sim/4`, config `gen_smoke_runtime.json`.
- 600 simulator episodes plus 200 `runtime_random` episodes from the runtime's own
  `swarm eval --generate 200 --seed 11` suite: 800 episodes and 6,086 decision points in
  total.
- Leakage check is clean. Manifest sha256 `8a6f6da7…`.
- Gold kinds: wait 1701, complete 1506, search_local 1309, request_information 633,
  fetch_evidence 420, defer 347, share_finding 151, cancel_redundant 19.
- Gold differs from the rule-table choice in 27.5% of decision points.

*Setup.*
- Features: frozen RWKV-7 G1j-1.5B (fla, bf16). `feat_v1` concatenates the last token and the
  suffix mean after the final norm, 2×2048 = 4096-d.
- Candidates: CLM action vectors of the `prose_v1` candidate text.
- Projection: MLP 4096 → 1536 → 1536 → 512 with LayerNorm, 9.44M f32 params plus
  `logit_scale`. 600 steps, batch 128, AdamW lr 1e-3 (wd 0.01, 50 warmup), CE on outcome soft
  targets (λ_kl = λ_align = 0).
- Best checkpoint chosen by val accuracy: step 500 for hybrid, step 400 for hybrid+facts.
  Training takes about 8 s per variant on cached features.
- `projection_sha256` for hybrid: `6c3c5131…`.

*Metrics.* Held-out test split: 561 decisions, identical for every method.
- acc = argmax equals gold (gold is tie-broken by cost, then index).
- opt = the chosen candidate reaches the best valid outcome return.
- succ = the chosen candidate's counterfactual branch succeeds.
- inv = an invalid candidate was chosen.
- regret = best valid return minus chosen return.

| method | acc | opt | succ | inv | regret | mean top prob |
|---|---|---|---|---|---|---|
| hybrid (question + evidence read) | 0.567 | 0.643 | 0.923 | 0.011 | 0.025 | 0.48 |
| hybrid+facts (ablation) | 0.636 | 0.715 | 0.932 | 0.007 | 0.014 | 0.49 |
| reference_old (structured_v2 packet, runtime descriptions), zero-shot CLM | 0.383 | 0.439 | 0.692 | 0.266 | 0.307 | 0.78 |
| reference_new (prose_v3 packet, prose_v1 candidates), zero-shot CLM | 0.433 | 0.480 | 0.645 | 0.217 | 0.352 | 0.79 |
| rules_table (runtime deterministic rule table; not a model) | 0.453 | 0.503 | 0.715 | 0.376 | 0.272 | 0.72 |
| uniform random candidate | 0.225 | 0.317 | 0.611 | 0.185 | 0.397 | – |
| first candidate (always `wait` in this data, so it equals majority_kind) | 0.280 | 0.280 | 0.360 | 0.000 | 0.696 | – |

Per category (opt):

| method | absent_correct | changed_question | correction | delayed_fact | dependent | invalid_cands | no_comm | runtime_random |
|---|---|---|---|---|---|---|---|---|
| hybrid | 0.75 | 0.54 | 0.61 | 0.55 | 0.66 | 0.60 | 0.52 | 0.75 |
| hybrid+facts | 0.78 | 0.64 | 0.70 | 0.55 | 0.70 | 0.65 | 0.83 | 0.80 |
| reference_new | 0.16 | 0.59 | 0.61 | 0.49 | 0.57 | 0.38 | 0.65 | 0.45 |

*Reading.*
- The prose template improves zero-shot CLM's exact and optimal choice over the
  structured template (acc 0.383 → 0.433, opt 0.439 → 0.480) and lowers invalid picks
  (0.266 → 0.217). But its chosen actions succeed less often (0.692 → 0.645) and regret
  rises. It is a mixed change, not a clear win.
- Zero-shot CLM is weakest when the correct action is absent. There it rarely prefers
  wait/defer or request-info (opt 0.16–0.25).
- Both hybrid variants learn to avoid invalid candidates (inv ≤ 0.011) and reach low
  regret.
- The facts ablation beats the default hybrid in every category except delayed_fact,
  where they tie. The largest gap is no_comm (0.83 vs 0.52). So task status in the RWKV
  stream alone is not yet read out as well as explicit facts.
- The gap between exact acc and opt shows how many return ties the labels have.
- Scores are candidate-relative. The top probability is 0.48 for the hybrid and 0.78 for
  zero-shot CLM; neither is calibrated (ECE of "top is gold" is 0.12–0.40).

*Latency.* bench on 100 test decisions, one at a time, GPU, action cache warm.

| path | p50 | p95 | p99 | tokens processed |
|---|---|---|---|---|
| reference_old | 174 ms | 249 ms | 282 ms | 83 Qwen3 tokens |
| reference_new | 210 ms | 282 ms | 339 ms | 110 Qwen3 tokens |
| hybrid (RWKV read + projection) | 60 ms | 88 ms | 100 ms | 50 RWKV tokens |
| hybrid+facts | 86 ms | 95 ms | 96 ms | 94 RWKV tokens |

The hybrid needs no Qwen3 state encode per decision. Its cost is the read suffix on a
copied RWKV state plus the 9.44M-param MLP.

*Backbone adaptation smoke.*
- LoRA on r/k/v/o of the last 2 RWKV blocks (`--last-n 2`; the script reports `lora_params: 8`), trained jointly with a
  small projection head, 8 decisions × 2 steps.
- Loss 1.576 → 1.488. The `lora_revision` sha256 is recorded.
- It took 331 s, which is mostly first-time Triton backward compilation on gfx1151.
- This demonstrates the path only; it is not a trained adaptation.

*Not done yet.* The larger config (`gen_large.json`, `train_large.json`) is set up and
resumable but has not been run. The KL/align teacher terms are implemented and covered
by tests but are off in the smoke run.

**Runtime demo with real models (linux-host-a, 2026-09-26).**
- Setup: the Rust runtime runs `swarm demo local` on scenario `cooperative-3` (seed 7,
  3 agents, root tasks t1 and t2) against the Python adapter over the Unix socket.
- Adapter flags: `--packet-template prose_v3 --candidate-template prose_v1`, with the RWKV-7
  G1j-1.5B fla memory and CLM-v0.1-8B.
- Communication uses the deterministic rules, with a 600 s timeout.
- Command: `python/scripts/run_runtime_demo.sh`.
- Output: `runs/stage_c/demo_{reference,hybrid}/{scenario.json,trace.jsonl,metrics.json,demo.log,adapter.log}`.

| backend | outcome | decisions traced (committed) | decision latency | messages |
|---|---|---|---|---|
| reference (zero-shot CLM, prose) | TIMED OUT, 0/2 correct | 2 (2) | 665 ms each (both first, cold) | 0 |
| hybrid (projection `6c3c5131…`, loaded) | TIMED OUT, 1/2 correct (t2) | 9 (7, 2 stale) | p50 322 ms, p95 611 ms, min 131 ms | 3 (448 B) |

What the models decided:
- *reference:*
  - a0/t1 chose `complete` straight away (p = 0.77 over search_local 0.15) and published
    "Brief: [missing: …] ×3".
  - a1/t2 chose `wait` (0.63) with nothing pending. Nothing ever woke it, so the run idled
    until the timeout.
  - This matches the structured-template plumbing run, so the prose template did not
    change the outcome here.
- *hybrid:*
  - a1/t2 ran search_local and got a hit. A `wait` decided on the snapshot taken while
    the search was still running was dropped as stale. It then chose `complete` with the
    evidence, giving the correct answer "13 May".
  - a0/t1 ran search_local for fuel_type and got 0 hits (fuel is on a2's shard).
    It then chose request_information for orbit_altitude and delegated it to a1.
  - On the delegated sub-task, a1 chose `complete` (0.53) over search_local (0.23) and
    returned NotFound.
  - a0 then chose `wait` (0.33, with defer at 0.30) with nothing pending and was never
    woken. mission_codename and fuel_type were never requested.
- Both failures end in the same stall: an idle `wait` that nothing wakes. The simulator
  labels that branch as a failure (it has no wake source either), so the smoke-trained
  projection has not learned it well enough yet.
- Decision latency in the runtime is higher than in the isolated bench (60 ms p50).
  [INFERENCE] Two causes: the adapter serialises requests while it ingests, with the ingest
  p95 at 1.36 s including cold Triton compiles, and the first decisions run on cold paths.

## 9. DAgger for the action policy (design note)

**Problem.** Stage C's decision points come from trajectories the rules policy drives, and
their labels come from rules continuations (`sim/generate.py`). The projection is trained on the
state distribution d^{π*} of the expert. In closed loop it acts on d^{π̂}, its own
distribution. Errors move it to states it never saw, and they compound over the 12–130
decisions of an episode (Ross & Bagnell 2010: O(T²ε) for behaviour cloning).

What we observed, all synthetic:
- per decision, test acc 0.691 / opt 0.729;
- closed loop, 0.319–0.363 multi-agent success;
- the warm-start argmax policy succeeded in 6% of val episodes;
- runtime episodes re-decided 92–131 times.

That pattern fits the problem, but the fit is not proof: the DAgger closed-loop eval tests
it.

**Method** (Ross, Gordon & Bagnell 2011, "A reduction of imitation learning and structured
prediction to no-regret online learning"):
- Round r rolls out π_r = β_r π* + (1 − β_r) π̂_{r−1}, mixed per decision, with β_r =
  `beta_p`^r.
- It labels states sampled from those rollouts with the expert's action values.
- It trains π̂_r on D₀ ∪ D₁ ∪ … ∪ D_r, where D₀ is the Stage C data.

The expert is not queried for its action. Each label is the counterfactual outcome of
every candidate followed by the expert's continuation (Q^{π*}(s, a) up to the horizon), so
the loss stays Stage C's soft-target CE over the same action space. This is closer to
AggreVaTe (Ross & Bagnell 2014) than to plain DAgger, because it imitates cost-to-go rather
than the expert's argmax. It keeps learning where the rules policy is itself wrong: rules
choose the gold candidate in only ~0.45 of Stage C test decisions.

**Choices.**
- *Rules continuation is the default label.*
  - It is the expert DAgger assumes, and it is the same labeller as D₀, so the aggregate
    carries one consistent target.
  - The learner-continuation variant (`continuation: "learner"`) labels Q^{π̂}: the value of
    acting once and then behaving like the current policy. That is closer to policy iteration.
  - It needs RWKV features inside every branch, so it is several times slower.
  - It can also reinforce the policy's own blind spots, since a recovery the policy does not
    make is never credited. It exists behind a flag and is never mixed in silently.
- *Branch points are exact.* `World.branch_point` pickles the external world as a rules world
  holds it at commit time: in-flight cleared, backend call counted, and scheduled but
  unanswered decisions given the rules choice. A test re-reaches learner-visited states
  through a native rules World whose hook replays the learner's choices, and requires equal
  labels.
- *Aggregation, not replacement.* D₀ stays in every round. The Stage C val split (rules
  states) is the trainer's validation set, but the round policy defaults to the final step:
  validation accuracy on d^{π*} is exactly the quantity DAgger does not optimise.
- *Only the train pool is rolled out.* The eval uses test-pool episodes. The leakage report
  covers every round and the held-out points.
- *Candidates.* Hard negatives are drawn only from the episode's own facts, so the cached-only
  action space covers them. The closed-loop policy only ever sees runtime candidates.
- *Communication* follows the rules during collection, so action-policy improvements are not
  confounded with comm-head quality. The optional learned-comm eval pairs Stage D heads with
  retrained trunks, which is off their training distribution.

**What would falsify the hypothesis.** If later rounds raise `own` and `heldout`
per-decision acc/opt but not `multi` closed-loop success, covariate shift is not the
bottleneck. The next suspects are then:
- the liveness / defer dynamics, visible in stale decisions and liveness re-decisions per
  episode;
- label noise from the finite branch horizon.

## 10. Real data: MiMo-V2.6-RL-oss (design note)

**Facts (revision `639865fd3374018d6cb29b9fb82dd531406fcf5f`, unauthenticated Hub API and
datasets-server, 2026-09-27).**
- **Terms.** Apache-2.0, not gated, not private.
- **Size.** 41,292 files, 12.10 GB. The 5 parquet configs are 21 MB; the rest is
  `general/envs/**`: 925 environment directories, 10.9 GB of workspaces, 0.95 GB of system
  SQLite, MCP sidecars and verifiers.
- **Rows, one split each.** code 2,698 (`opensource-code`, SWE), cyber 1,000 (`arvo`: reproduce a
  sanitizer crash; 176 projects), general 989 (925 `general_agent` + 64 `terminal_bench`), music
  1,000 (ABC composition, en 496 / zh 504), webdev 2,093 (static sites).
- **Schema.** `prompt` = one user message. `reward_model.ground_truth` is empty in every row and
  `style` is always `rule`. `extra_info.instance_json` carries the container image, cwd and task
  specifics:
  - code: `test_patch` and `test_command`;
  - general_agent: env dir and `num_turns`;
  - terminal_bench: category/subcategory/tags and base64 `tests_files`;
  - music: constraints (lang, tag, length, voices, bpm, meter).
- **Difficulty.** Only the general_agent id tier `t1..t5` (111 / 307 / 338 / 137 / 32; meaning
  undocumented). terminal_bench `difficulty` is empty.
- **Verifiers.** 5,125 general rubric items, 87% LLM-judged, 688 rule checks, 0 gold answers;
  722 of the 925 tasks are read-only. Code, cyber and webdev need per-task Docker images (3,764 in
  `image-mapping.jsonl`, amd64 only), and webdev is graded visually.
- **No trajectories.** The dataset has no model responses, rollouts, rewards or multi-turn
  trajectories.

**Options (TRAINING.md "Real data").**
- (a) Response candidates labelled by rewards/verifiers is the brief's main target, but it needs
  generated responses and verification.
- (b) Individual-task replay in Stage D / DAgger has no simulator semantics for these tasks: no
  facts or expected values, so the sim cannot judge success.
- (c) Tool-action decisions have no trajectories to take them from.

What the data labels exactly without running anything is the task's **domain**, so Phase 1 adds
real-text routing decisions: the runtime's `request_information` candidates to domain peers.
They give the reference CLM and the hybrid identical real decisions, and each domain keeps
held-out problems. This is a metadata label and says nothing about response quality.

**Phase 2 proposal (not run; needs a go).** Generate candidates, then label them with verifiers:
- **Music first.** It is single-turn, needs no containers, and has rule-checkable constraints.
  The official checker is not in the dataset, so the verifier would be ours: key, BPM, meter,
  voices, bar count, no ornaments.
- **General read-only rubric tasks next.** These need an agent loop over the MCP sidecars plus an
  LLM judge.
- **Code / cyber / webdev** need amd64 per-task containers and are out of reach on the aarch64
  Sparks.

## 11. Self-learning hybrid (design note)

**Reading of the request.** "Train these models to hybrid together for self learning" is read as
follows (the user may correct it):
- **"Hybrid together."** RWKV-7, the projection and the CLM action side train jointly as one model.
  RWKV gets LoRA, the action head is trained, and the base weights and Qwen3-8B stay frozen.
- **"Self learning."** The labels come from the data itself and from the model's own mistakes: the
  training corpus is the user's Noble repository. There is no rules expert and no metadata label in
  the loop.
- **Corpus.** How the Noble decisions, LM shards and pools are built: §12.

**Trainable parts.**
- **LoRA** (rank 8, alpha 16) on r/k/v/o of the last N RWKV blocks, trained with truncated BPTT
  (`memory/lora.py`).
- **Projection P**, initialised from the mixed MiMo-routing hybrid
  (`runs/stage_c/mimo_route_full/train/hybrid/best`):
  - It is the only existing projection trained on real text decisions (routing acc 0.962 on 2,227
    held-out real prompts) and keeps Stage C sim competence (acc 0.578).
  - DAgger round 3 is better closed loop (0.406 multi-agent), but it has never seen real text
    (sim-only routing 0.059).
  - DAgger closed-loop competence is kept through replay of the DAgger rounds, and the DAgger
    round-3 row stays a regression baseline.
- **CLM action head**, initialised from CLM-v0.1-8B's released action head and trained on cached
  Qwen3-8B last-token embeddings.

**Why the action head trains on cached embeddings.**
- The encoder is frozen, so its output for a text is a constant.
- Caching it once (`selflearn-embed`, one Qwen3 process) removes Qwen3 from every training step and
  keeps the phases to one model process at a time.
- The cost is that only texts embedded ahead of time can be scored during training: a miss is a
  hard `EmbeddingMiss`.

**Revisions.** Adapter and head revisions change with every optimiser step, and the served bundle
pins both (`bundle.py`). A cache or projection keyed on an older adapter or head never matches.

**Signals.**
- **LM.** Next-token loss on corpus windows (continued pretraining; reaches only LoRA).
- **Decision CE through the full hybrid path.**
  - `next_chunk` measures local continuation.
  - `recall` measures memory beyond the reference CLM's 2048-token packet window. It is the task
    where the RWKV state should matter and a packet-only model cannot see the answer's context.
- **Self-mined distractors.** The model's own top-scored wrong chunks become the next round's
  negatives: hard-negative mining from its mistakes.
- **Replay** keeps the swarm-action competence of P and the head. Its share is recorded; there is a
  no-replay ablation.

**Deferred: simulator learner-continuation + PPO loop.** It was designed first and is not built in
this pass:
- collect episodes with the current joint policy;
- label learner-visited decisions by counterfactual branching with learner continuation (policy
  evaluation by the policy itself, `dagger/points.py` `continuation: learner`, batched over points);
- improve toward higher-return candidates;
- add PPO with the privileged centralised critic.

What it needs:
- the recorded stream offset, packet and candidates per sampled step, to recompute features with
  grad through LoRA;
- batched branch continuations;
- a provenance guard that `label_point`'s default rules continuation is never called for
  self-generated rows.

**Design note, to implement later: learning from the running swarm's own traces.**
- **(a) Replay runtime scenarios in the simulator.** `sim.parity` already replays runtime traces:
  - label the runtime's visited decisions by counterfactual branching with learner continuation;
  - train as above;
  - labels are exact within the simulator's fidelity (known parity gaps in the sim docstring).
- **(b) Advantage-weighted updates straight from traces.** Use each episode's outcome (success,
  messages, bytes, time) as the return, a baseline from a critic over trace features that the actor
  never sees, and advantage-weighted CE on the logged choices (AWR; off-policy, clipped weights).
  This needs no simulator but is noisier and biased by the logging policy's coverage. Traces must
  record the bundle revision that chose, so updates never mix policies silently.
- **Safe checkpoint swap into a running swarm.** A bundle changes the memory revision, so live
  agent states computed by the old adapter are invalid for the new one. `load_bundle` refuses on
  an adapter with agents. A swap therefore means:
  - start a second adapter with the new bundle;
  - re-ingest (or restore) each agent's event log into it (the runtime owns the logs);
  - verify revisions and a canary decision set. Score the canary under concurrent re-ingest on the
    target backend, not one agent at a time. Expect packing to flip near-ties, so compare argmax
    only where the reference top-two gap exceeds the measured movement: 1.1 points on ROCm,
    where about 1% of multi-candidate decisions flip and all have gaps under 0.1 (docs/RESULTS.md,
    "Decision flips under packing"). CUDA is not yet measured;
  - switch the runtime's socket at an episode boundary;
  - keep the old adapter until the switch commits.

  The runtime's `Revisions` strings change with the bundle, so a mixed-revision decision is
  detectable in traces.

**Bundle format /2: coordination heads and djev fusion.** The format and loading rules below are
implemented (`bundle.py`, `tests/test_selflearn.py`). The djev client and applying the fusion in
scoring come later.
- **Format.** `bundle.json` becomes a component list: `{name, kind, files[sha256], revision, applies_to}`.
  The loader refuses unknown kinds and checks each component's revision exactly as today.
  Format `rwkv-clm-joint-bundle/2`; /1 bundles load unchanged.
- **Coordination head.** A second action head (and optionally a P_coord), trained on teacher
  labels.
  - It is keyed by candidate kind: `applies_to.kinds` lists the coordination kinds from the
    runtime's new catalog.
  - A candidate's vector and score come from the head whose kinds include it, and every candidate
    kind maps to exactly one head (checked on load).
  - Its revision = head sha256 + the kind list + the candidate-template revision + the
    teacher-label data manifest (teacher id, e.g. Opus 5.5 / GPT-6-sol, prompt-template revision,
    label sha).
- **djev fusion.** It combines hybrid logits with djev `/v1/systemone` log-probs per decision kind:
  `score = a_k · hybrid + b_k · djev_logp + c_k`.
  - The fusion component carries (a, b, c) per kind plus the djev revision: model id, NVFP4
    checkpoint sha, djev commit, canvas template, question template.
  - Both djev scores and the fused score are candidate-relative and labelled (`score_kind`,
    `djev_revision`).
  - A fusion component without a training record (`steps > 0`, data manifest) refuses to load, the
    same rule as projections. An untrained fusion is therefore never served as meaningful; the
    hybrid-only score stays the default.
- **Runtime.** `runtime_revisions` appends `|coord:<sha>|fusion:<sha>@djev:<rev>`, so traces show
  which components decided.
- **Spark e442 budget.** djev stays resident (≤ ~30 GB), plus one of our model processes at a time
  under memguard 12 GiB.

## 12. Noble corpus: self-supervised decisions (design note)

**Source.** The user's Noble repository (a concatenative language compiled to Wasm: Rust crates,
Lean proofs, Cairn specs, JS/Bun gates, Nix/Nickel policy), read only through the git objects of
one pinned commit (`096b3d820b66a94f78e46ac3a2dd5c5660bfe6e2`, 2026-09-26). The working tree is
never read, so concurrent edits to the repository cannot enter the data, and nothing is written
there. Commands, filter table and counts: TRAINING.md "Noble corpus (self-supervised)".

**Why these two tasks.** The corpus has no labels, so every label comes from the text itself:
- **`next_chunk`** (stream a file prefix, pick the true next chunk among K = 8). Local continuity:
  the reference CLM sees the newest context chunks in its packet, the hybrid sees them in its read
  suffix and the whole prefix in its RWKV stream. It checks that the joint model can use exact code
  and spec text at all.
- **`recall`** (after reading a document, pick the chunk that appeared earlier). The gold lies at
  least 2048 Qwen3 tokens (the budget counter) before the decision point, and the packet is capped at
  2048 tokens, so the gold is never in the reference CLM's packet (asserted per decision; the
  distance is recorded). Only a model that carries state over the stream can know it. This is the
  capability the hybrid claims over the packet-bound reference.

**Candidate kind.** `response` (the music-response precedent): the candidate text is an exact chunk,
both candidate templates fall back to the description for a non-runtime kind, the rules table gives
it 0, and the action cache keys on content. A new `continuation` kind would behave identically and
add a second convention for free-text candidates.

**Leakage controls.**
- Authored text only: generated compatibility views (`specs/*.md` with the generated-view marker;
  their canonical `.cairn/specs` exist), Aeneas-generated Lean, receipts, exports, lockfiles, logs,
  archives and the historical handoff snapshot are excluded by rule (the snapshot records the rule
  of every tree entry).
- Exact duplicates are dropped to one file. Near duplicates are grouped: MinHash Jaccard ≥ 0.5
  (all pairs), a shared normalised chunk of ≥ 64 tokens, or a shared normalised line of ≥ 120
  characters. The last one catches archived spec deltas that copy requirement text into the
  canonical specs, and gate scripts that copy helpers between milestones.
- The split is by group, stratified by category (cumulative-token midpoint over hash-ordered
  groups), so a group never crosses splits and a large group lands in train.
- Distractors come only from the decision's own split; LM shards and candidate pools use the same
  split.
- Chunks containing a leakage label word (`correct`, `best`, `gold`, …) are never candidates, so
  `leakage_report` stays clean unchanged. They still appear in streams and packets.

**Shortcut controls.** Every candidate is an *interior* chunk from the same chunker (never the
first or last chunk of a file, ≥ 16 tokens). Distractors are drawn from the gold's own population:
- `next_chunk`: every eligible chunk;
- `recall`: eligible chunks followed by at least the recall distance in their window, since recall
  golds are exactly such chunks.

Easy-tier distractors choose their category with fitted weights, so each category is as frequent
among distractors as among golds (the weights are fitted to the task's decision points per
category, not to pool sizes). They are also length matched (within 4 tokens of the gold),
because categories differ in chunk length: conformance JSON and spec chunks close earlier than
Rust or JS chunks. Without matching, "pick the longest candidate" scored 0.21 on the smoke test
`recall/easy`, and a ±32-token window still left 0.22. Caps are seeded uniform
subsamples, not category round robins, which would skew the gold category mix.

Test-split probes that see only the candidates (length bucket and first token, both learned on
train, and the longest candidate) should sit at 1/8. The BM25 lexical baseline (candidate against
the last context chunk; document frequencies from the train pool) is stored per decision as
`meta.baseline_scores.lexical_bm25` and is a real baseline row.

**What it can show.** Whether streamed RWKV state, adapted jointly with the projection and action
head, carries document content that a 2048-token packet lacks (`recall`, above all the `hard` tier),
and whether it models local continuation better than lexical overlap (`next_chunk/hard`).

**What it cannot show.**
- No cooperative or agentic decision: these are reading-comprehension proxies inside the decision
  interface.
- Single repository, single style, ~1.8M Qwen3 tokens. Test measures generalisation to held-out
  files of the same project, not general code understanding.
- The `medium` and `easy` tiers are mostly topical: BM25 alone solves most of them, so `hard` is the
  informative tier and should be reported separately.
- `recall/hard` distractors are unseen chunks of the same file, so they come *after* the context,
  and position cues (a test module at the end of a file) remain. Its test decisions come from 2
  files, and all test recall from 17 files.
- Decisions of one window share a stream and are correlated, so the effective sample size is
  smaller than the count.
- Scores are candidate-relative, not calibrated. The reference's recall handicap is by
  construction, not a measure of CLM quality.

## 13. Teacher labels for coordination decisions (design note)

**Why.** Real-model runtime episodes fail mostly by looping: with the Stage D head and the DAgger
round-3 head, 19 of 20 suite-v2 episodes hit the 180 s timeout, and the spark_b demo traces are 585
`defer` choices out of 626 real-model decisions (93%). The simulator's counterfactual oracle labels
simulator states well, but the runtime reaches states the simulator rarely visits: long
`defer` streaks after a request timed out, `request_information` with every peer already asked, and
coordinator hand-offs. Frontier teachers can label those states directly from the agent's view.

**What a teacher sees.** Exactly the agent's view (§5.6), rendered once (`teach/render.py`): role,
question, status facts, exact evidence with provenance, peer descriptors, pending requests, the last 8
ingest events, and the indexed candidates with their description and args. For a request it also
sees the offered comm options. The prompt never contains the scenario's expected values, other
agents' documents, oracle returns or runtime scores, so a teacher cannot copy the answer; it has to
judge the coordination move. The objective in the system prompt is the oracle's (correct answers at
low steps / messages / bytes / time cost), stated in words, so accuracy against the simulator oracle
is a fair calibration.

**Two teachers, one adjudicator budget.** GPT-6-sol (3 ChatGPT Pro OAuth accounts, round-robin) does
the bulk. Claude Opus 5.5 shares the single Anthropic OAuth account with every worker session, so it
adjudicates at most 10% of the views: disagreements with djev first, then Sol's low-confidence labels,
then a calibration sample. Agreement is therefore measured on a hard-biased subset and is a lower
bound on agreement over all views.

**Why djev.** DiffusionGemma structured reads answer one `choice` question in one denoise step over a
seeded canvas. That gives a full distribution over the candidates, not just a sampled answer, at a
fraction of a frontier call. It serves two roles: a third opinion that breaks teacher ties
(`teacher:majority`) and flags single-teacher labels it confirms (`single-djev`), and a feature for
the hybrid + djev fusion (`labels.djev.probs`). Its answer labels must be single tokens in the
server's answer template: the server writes `A`..`Z` and checks them, so we name options by
candidate index and put the full candidate text in `criteria`.

**Labels as training data.** Hard one-hot targets (weight 1) for teacher agreement and for a single
teacher confirmed by djev. A plain single-teacher label is flagged and weighted 0.5, because Opus is
capped at 10% and most views have only Sol. Contested views are dropped, not softened (TRAINING.md,
"Teacher labels"). Converted points keep their exact streams, so RWKV features
are rebuilt as for Stage C, and `source = teacher` lets `--train-sources` train with or without them.
Scenarios of the runtime eval suite go to `test` only.

**Risks.**
- Teachers share a prior (web-scale LMs) and can agree on the same wrong move. The simulator
  calibration measures this only on simulator states.
- Rendering is lossy where the runtime is implicit: pending requests and derived comm options are
  reconstructed from the stream, and a real-model runtime state may hinge on timers the view does
  not show (backoff, request timeout).
- The real-model runtime points so far come from one builtin scenario (`cooperative-3`, 3 demos), so
  they form one split group and teach one team layout. The earlier runtime eval runs kept no traces;
  `swarm eval --traces-dir` and the collection plan (TRAINING.md) cover generated flat and
  hierarchical scenarios.
- Subscription quota: the Anthropic window is shared with the workers; the gate pauses Opus first.

**Pilot (RESULTS.md, "Teacher labels (coordination): pilot").** Against the simulator oracle,
GPT-6-sol matches the rules continuation policy (acc 0.833 each; opt 0.917 vs 0.944). Opus agrees with
it on all 12 adjudicated views. On the real-model runtime views it never keeps a `defer` loop going:
it asks the orbit peer or closes the empty lookup. That is the move the runtime heads miss.

## 14. Self-improving djev program (DSRs) (design note)

**What is optimised.** The djev coordination read is a DSPy-style program with one predictor,
`Predict<Coordinate>` (situation → candidate letter). The student model stays DiffusionGemma NVFP4
behind djev. Only the prompt side changes: the choice question's text, and up to two worked demos in
djev's system text. The exported template is plain data (question text + demos), so `djev.py` in the
Python adapter applies it and a fusion head can pin it by sha. Nothing runs inside the Rust runtime yet.
The choice of DSRs over Python DSPy keeps a later in-actor Rust program on one toolchain.

**One implementation of each contract.**
- The djev request is built identically in Rust and Python, checked byte for byte on shared fixtures.
- The subscription guard exists only in Python. Rust reaches it through the JSON bridge, so a second
  copy cannot drift or be weaker.

**Why the loopback endpoints.** DSRs picks its LM client from a closed enum of rig providers. A local
OpenAI-compatible base URL is the supported extension point, so both clients are chat endpoints
inside the `coord-opt` process. The djev endpoint turns the DSRs prompt back into exactly the Python
request. A second implementation of the Chat protocol parsing would be the alternative, and it would
not be byte-checked.

**Caveats found in DSRs `72b247e2`.**
- COPRO ignores `prompt_model`, and MIPROv2 has no proposal LM: their instruction candidates are
  fixed templated suffixes. So they measure "does this instruction wording or these bootstrapped demos
  help djev", not LM-proposed prompts.
- Only GEPA reflects with an LM. It swallows reflection failures, which is why the omp endpoint turns
  a guard refusal into an aborted run.

**Limits.**
- Oracle labels come from rules-policy continuations. A program tuned to them inherits the
  simulator's notion of a good move, just as the teachers were calibrated against it.
- The runtime views in the data are the 6 Sol+Opus-agreed pilot views, all in test. Tuning is
  therefore effectively on simulator states until traced runtime runs exist.
- djev reads are not bit-deterministic under concurrent load: two zero-shot passes over the same
  test views differ by about 1 point of accuracy, so smaller differences are noise.
- The prompt budget is 3,840 tokens next to the 256-token canvas, so there is room for 2 demos.
  More demos need a context bump on the server (ops' sizing: MAX_MODEL_LEN 16384 with KV_CACHE_GB 4
  adds ≈ 2 GiB to the ≈ 27 GiB djev uses now).

**First bounded runs (RESULTS.md, "djev program optimised by DSRs").** At 300 metric calls:
- On test, MIPROv2 (two bootstrapped demos) gains 3 accuracy points and GEPA (instruction written by
  Sol) 2 points; COPRO loses. Every gain is within the ±1-point noise between zero-shot passes and
  the ≈3.5-point standard error at n = 102.
- On validation, both MIPROv2 and GEPA sit below zero-shot accuracy.
- MIPROv2 is the only one that lowers regret on both splits.

The next useful step is more data (the traced runtime collection), not a larger optimizer budget.

## 15. Coordination specialisation: teacher labels, coordination head, djev fusion (design note)

Goal: a CLM-space policy that coordinates, i.e. picks the coordinator actions (assign / reassign a
fact, assign a subtask, ask for status, aggregate) and the worker's information request the way
the teachers do, without losing what DAgger taught the flat swarm.

- **Why a coordination head, not only P.** The released CLM head places candidate texts in its own
  action space. The coordination actions are new texts for which that space was never tuned. A copy
  of the head, trained only on those kinds, moves just their vectors; the default head (its drift
  was about 0 in the self-learning run) stays frozen, so every other action scores as before. The
  bundle /2 routes by candidate kind (baadc46).
- **Why P from DAgger round 3.** It is the best head through the runtime (19/40 tasks), and the
  replay guard in selection compares against it: a checkpoint that costs replay or closed-loop
  accuracy cannot ship.
- **Why LoRA off.** A first run with cached read features is cheaper and lower risk: the
  self-learning run showed how a moving memory interacts with replay (RESULTS, "Self-learning hybrid").
- **Fusion.** The per-kind affine combination of the hybrid logit and djev's log-probability is the
  smallest model that can learn "trust djev here, not there". It is fitted, never assumed, and served
  only against the djev revision it was fitted with. The adapter falls back to the hybrid score on
  any djev failure and says so per decision, so the runtime cost is measurable (`djev_ms`,
  `fusion.status`) and the policy stays live if djev is slow or down.
- **Scores stay candidate-relative.** No component or fused score is a calibrated probability.

## 16. Springdrift: sensorium, case memory, supervision (design note)

Source: Brady, *Springdrift: An Auditable Persistent Runtime for LLM Agents with Case-Based
Memory, Normative Safety, and Ambient Self-Perception*, arXiv:2604.04660 (§2 runtime, §3
sensorium, §4 CBR, §5 normative calculus, §6–§7 deployment, App. D housekeeping/supervision).
The typed-actor-protocol paper (NVLang, arXiv:2512.05224) is mapped by the `swarm` worker
(protocol typing); it is referenced here only where the two meet.

**Why now.** With the real models, agents and coordinators choose `defer` in 92–99 % of
decisions until the episode times out (RESULTS §11–§12). The packet shows the task's state
but nothing about the agent's own recent behaviour, so a policy that defers cannot see that
it has deferred 40 times, that its request timed out or that its child retired.
Springdrift's answer is **ambient self-perception** (a structured self-state block every
cycle, no tool calls) plus **case memory** (what worked in similar situations).

### 16.1 Mapping

| Springdrift concept | here | decision | reason |
|---|---|---|---|
| Append-only memory, state = replay of the log | per-agent `events.log` (write-ahead, replayed on recovery), traces | **present** | ARCHITECTURE "Persistence and recovery" |
| Forensic reconstruction of any decision | `decision` trace records (packet, candidates, scores, outcome) after their `ingest` records | **present; extended** | The opt-in packet parts are rebuilt from the log: `Committed.context` logs the live-only sensorium inputs and the retrieval (store digest, ids, scores) |
| Sensorium (structured self-state each cycle, computed from live state + history, no model calls) | `self.*` packet facts (`sensorium.rs`) | **adopt now** (opt-in) | Targets the defer loop directly; zero model cost; the rule table ignores it |
| Vitals from persistent history (success rate, novelty by keyword Jaccard, recent failures), surviving restarts | `AgentState::vitals`, folded from every applied event with the logged clock; checkpointed (format 6) | **adopt now** | Deterministic under replay by construction |
| Vitals *cost trend*, *CBR hit rate*, affect dimensions (desperation, frustration, …) | — | **later / rejected** | Cost trend = inference budget left (adopted as `self.budget`). CBR hit rate is only meaningful once cases carry train-split utility over rounds. Affect scores are telemetry heuristics with no measured effect; rejected |
| Delegation / sub-agent health in the sensorium | `self.children` (health, load), `self.requests` (ages, status notes) | **adopt now** | The coordinator failure mode involves children and requests |
| CBR cases (problem–solution–outcome) | `cases.rs`: problem (actor, question, fact states, team, offered kinds, topics), solution (kind + args), outcome (task/episode success, cost, timeouts), provenance, reflection | **adopt now** (opt-in) | Gives an untrained head examples from its own history |
| Hybrid retrieval: index 0.25, semantic 0.40, fields 0.10, recency 0.05, domain 0.10, utility 0.10; K ≤ 4 | BM25 over problem keywords, field match (fact key=state pairs + state multiset), recency (store order), domain (actor, offered kinds, topic), utility | **adopt now without semantic** | No embedding model in the runtime. The remaining five weights are renormalised (÷ 0.60). **Semantic signal: later**, via the adapter's Qwen3 action/state embeddings (an `embed` op over problem text, cached by store digest); it needs the GPU window |
| Utility = (successes + 1)/(retrievals + 2) | usage rows in `usage.jsonl` | **adopt now** | Only rows whose split = the store's split (train) count, so test runs can never tune utility |
| Archivist after each cycle (two-phase LLM reflection) | `swarm cases build`: offline, after episodes, deterministic template reflection ("deferred 40x, request timed out 1x, 1 child retired, task unfinished") | **adopt, changed** | An LLM reflection costs teacher quota, and it would be non-reproducible. Teacher labels enter instead as labelled cases, from synthetic simulator points only |
| Housekeeping: dedup by weighted field similarity, prune old low-confidence failures, fact decay | `swarm cases housekeep`: exact dedup (same problem + solution), prune by utility after ≥ n retrievals, into a **new** store (`derived_from` digest) | **adopt now (exact), later (similarity)** | Stores stay append-only; originals are never rewritten. Similarity dedup waits for the semantic signal |
| Preamble budget: identity + sensorium never shed | `augment()` adds the sensorium, then cases, within the backend's `max_packet_bytes`; the base packet is never cut | **adopt now** | The base packet is the scorer contract; the additions are optional |
| Supervision (OTP restart strategies, 714 LLM timeouts absorbed) | liveness backoff, ingest retry/resync, fail-fast on lost backend, crash recovery from the log, typed `Retired` rejection → reassign (ARCHITECTURE "Liveness", "Model ingestion", "Dynamic growth") | **present** | Our unit of restart is the agent (recovery replays its log); decisions that fail back off. No restart *strategies* per actor kind: not needed while an episode is the lifetime |
| Normative calculus (D′ scorer + Becker axioms) gating tools and outputs | commit-time validation of the chosen action against live state (`Resolution::Invalid`), growth budgets with typed refusals, candidates offered only when legal | **present in spirit; calculus rejected** | Our gate is deterministic and total already: every action kind has a validity check with a named reason (traced as `rejected`, `growth_refused`). There are no conflicting normative propositions to resolve (no external side effects beyond the swarm; no operator norms). Revisit if actions ever touch the outside world |
| Git-backed recovery, cycle DAG | registry digests (`python/scripts/registry.py`), traces keyed by run/episode/condition | **present** (swarm's registry) | — |
| Typed channels (Gleam `Subject(T)`), NVLang typed protocols | irpc typed requests; protocol typing work by `swarm` | **swarm's slice** | See the swarm worker's note |

### 16.2 Sensorium (runtime, opt-in)

Node config `sensorium = true`, eval condition suffix `+sensorium`. Default off: the packet
is exactly today's (test `packet_budget_is_respected`, off branch, and
`sensorium_does_not_change_rule_decisions_and_is_off_by_default`). Facts (≤ 1 KiB in total,
each value ≤ 200 B): `self.task_age_ms`, `self.since_progress_ms`, `self.noop_streak` ("N
(defer d, wait w, invalid i)" since the last material event), `self.redecisions` (liveness
re-decisions and backoff exponent since progress), `self.requests` (pending requests with
recipient, state, age and status note; settled counts), `self.failures` (timeouts,
rejections, invalid actions, unresolved replies in the last 30 s), `self.budget` (inference
left, growth agents/children left), `self.children` (id:health:load), `self.success`
(completed / closed over the last 20 tasks and overall), `self.kinds` (top kinds: chosen,
invalid, tasks ok / closed), `self.novelty` (1 − max keyword Jaccard against past task
questions). Details: ARCHITECTURE "Sensorium".

### 16.3 Case memory (offline archivist + runtime retrieval, opt-in)

Details: ARCHITECTURE "Case memory". Decisions:
- One Rust implementation (`swarm_core::cases`) serves both the archivist and retrieval, so
  the problem representation cannot drift between them.
- Cases are grouped per agent task: consecutive decisions in the same situation (fact states
  and offered kinds) form one case. Its solution is the first executed non-no-op choice, else
  the no-op. At most 8 cases per task.
- Split isolation: retrieval opens only stores whose manifest split is `train`, and skips any
  case whose provenance split is not `train`. Eval runs append usage rows as `test`, which
  never change utility or the store digest.
- Privacy: episodes or trace paths naming noble/selflearn are skipped by the archivist.
  Teacher-labelled cases come only from simulator points carrying the store's split.

### 16.4 Evaluation plan

EVALUATION "Sensorium and case-memory ablations": base / `+sensorium` /
`+cases` / `+sensorium+cases` on suite-v2, hier-v1 and growth-v1 with the round-1 teacher
bundle. The metrics that matter are tasks and episodes solved and the **defer share**
(`defer_share` in the summary). Hypothesis: `+sensorium` lowers the defer share of
coordinators, because `self.noop_streak` and `self.since_progress_ms` separate "waiting on
a live request" from "stuck". It can only help if the head reads those facts, i.e. after
it is trained on views that carry them (round 3), or zero-shot through CLM's text encoder.
