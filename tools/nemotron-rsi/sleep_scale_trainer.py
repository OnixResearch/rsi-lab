"""Sleep-Scale-v1 System-2-to-System-1 Outer Consolidation Engine.

Implements high-volume overnight weight consolidation (`>= 300` steps/gen, `600+`
across `G0 -> G1 -> G2`) breaking the 16-step plasticity-retention wall:
  - Primary target: `Qwen/Qwen3-8B` BF16 upper-20 layers (`L16..=L35`)
  - Secondary target: `Nemotron-3.5-30B-A3B` surgical routed-expert-only MoE
    (`experts.{e}.{up_proj,down_proj}`, strictly freezing router `gate.weight`
    and `shared_experts.*` for architectural zero-forgetting)
  - Hybrid objective: Verified SFT on System-2 recovered solutions + matched-
    denominator Dr. GRPO (`L_norm=512`, std-free `r_i - mean(r)`, truncated IS
    `cap=2.0`) + mandatory `30%` in-domain `G0`-solved self-replay + `15%` chat
    replay + unweighted Schulman KL (`beta=0.03`)
  - Retention & parity: `P_null` orthogonal projection + `WiSE-FT` BF16 clone
    merge + bit-exact fresh-OS-process reload parity (`max_abs_logit_diff == 0.0`)
  - Causal controls: matched-budget `frozen_G0` fork (`is_ess_ratio >= 0.25`)
    and unbiased `placebo` (`|r_adv| <= 0.15` + fixed-point-free SFT derangement).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - CPU host without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


class SleepScaleTrainError(RuntimeError):
    """Fail-closed training/merge error carrying an exact machine-checkable error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


VALID_MODEL_ARCHS: tuple[str, ...] = ("qwen3_8b", "nemotron_moe_surgical")

QWEN3_EDITABLE_LAYERS: tuple[int, ...] = tuple(range(16, 36))
QWEN3_EDITABLE_RE = re.compile(
    r"^model\.layers\.(\d+)\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$"
)

NEMOTRON_MOE_EDITABLE_LAYERS: tuple[int, ...] = (27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51)
NEMOTRON_ROUTED_EXPERT_RE = re.compile(
    r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.experts\.(\d+)\.(up_proj|down_proj)\.weight$"
)
NEMOTRON_FUSED_EXPERTS_RE = re.compile(
    r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.experts\.(up_proj|down_proj)$"
)
NEMOTRON_UPPER_MOE_MIN_LAYER = 27

FROZEN_TENSOR_SUBSTRINGS: tuple[str, ...] = (
    "embed_tokens",
    "embeddings",
    "lm_head",
    "norm",
    "gate.weight",
    "shared_experts",
    "mtp.",
    "a_log",
    "conv1d",
    "dt_bias",
    "e_score_correction_bias",
)


@dataclass(frozen=True)
class SleepScaleTrainConfig:
    model_arch: str = "qwen3_8b"
    arm_name: str = "G1"  # G1 | G2 | frozen_G0 | placebo
    exact_steps: int = 320
    learning_rate: float = 1.2e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.1
    lora_rank: int = 32
    lora_alpha: float = 64.0
    dr_grpo_norm_len: float = 512.0
    kl_beta: float = 0.03
    clip_eps: float = 0.2
    is_weight_cap: float = 2.0
    min_is_ess_ratio: float = 0.25
    w_sft: float = 1.0
    w_grpo: float = 1.0
    in_domain_replay_ratio: float = 0.30
    chat_replay_ratio: float = 0.15
    pnull_energy_keep: float = 0.90
    pnull_max_rows: int = 32
    merge_scale: float = 0.85
    max_seq_len: int = 2048
    forbid_train_truncation: bool = True
    max_delta_frob_budget: float = 6.0
    max_rel_param_drift: float = 0.08
    max_placebo_adv_corr: float = 0.15
    seed: int = 20261205
    routed_expert_ids: tuple[int, ...] = tuple(range(64, 128))  # upper half of routed experts when nemotron_moe_surgical

    def validate(self) -> None:
        if self.model_arch not in VALID_MODEL_ARCHS:
            raise SleepScaleTrainError("E_INVALID_ARCH", f"Unknown model_arch={self.model_arch!r}")
        if self.exact_steps < 1:
            raise SleepScaleTrainError("E_INVALID_STEPS", f"exact_steps={self.exact_steps} < 1")
        if not (0.0 < self.merge_scale <= 1.0):
            raise SleepScaleTrainError("E_INVALID_MERGE_SCALE", f"merge_scale={self.merge_scale} out of (0, 1]")
        if not (0.0 < self.pnull_energy_keep <= 1.0):
            raise SleepScaleTrainError("E_INVALID_PNULL", f"pnull_energy_keep={self.pnull_energy_keep} out of (0, 1]")
        if not (0.0 <= self.in_domain_replay_ratio <= 0.6):
            raise SleepScaleTrainError("E_INVALID_REPLAY", f"in_domain_replay_ratio={self.in_domain_replay_ratio}")


# ---------------------------------------------------------------------------
# Pure-Python Functional Core (100% unit-testable on CPU without PyTorch)
# ---------------------------------------------------------------------------

def is_frozen_tensor(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in FROZEN_TENSOR_SUBSTRINGS)


def resolve_editable_tensors(
    model_arch: str,
    tensor_names: Sequence[str],
    *,
    routed_expert_ids: Sequence[int] = tuple(range(64, 128)),
    strict_reject_frozen: bool = False,
) -> list[str]:
    """Select strictly authorized editable linear weights for `qwen3_8b` or `nemotron_moe_surgical`."""
    if model_arch not in VALID_MODEL_ARCHS:
        raise SleepScaleTrainError("E_INVALID_ARCH", f"Unknown model_arch={model_arch!r}")
    allowed_experts = set(routed_expert_ids)
    selected: list[str] = []
    for name in tensor_names:
        if is_frozen_tensor(name):
            if strict_reject_frozen:
                raise SleepScaleTrainError("E_FROZEN_TENSOR", f"Refusing to edit frozen tensor: {name}")
            continue
        if model_arch == "qwen3_8b":
            m = QWEN3_EDITABLE_RE.match(name)
            if m and int(m.group(1)) in QWEN3_EDITABLE_LAYERS:
                selected.append(name)
        else:
            m = NEMOTRON_ROUTED_EXPERT_RE.match(name)
            if m and int(m.group(1)) in NEMOTRON_MOE_EDITABLE_LAYERS and int(m.group(2)) in allowed_experts:
                selected.append(name)
                continue
            mf = NEMOTRON_FUSED_EXPERTS_RE.match(name)
            if mf and int(mf.group(1)) in NEMOTRON_MOE_EDITABLE_LAYERS:
                selected.append(name)
    return selected


def cosine_lr_multiplier(step: int, total_steps: int, warmup_ratio: float = 0.1, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


def compute_dr_grpo_advantages(rewards: Sequence[float]) -> list[float]:
    """Matched-denominator Dr. GRPO std-free advantages: `r_i - mean(r)`."""
    if not rewards:
        return []
    mean_r = sum(float(r) for r in rewards) / float(len(rewards))
    return [float(r) - mean_r for r in rewards]


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def build_unbiased_placebo_advantages(
    reward_groups: Sequence[Sequence[float]],
    *,
    seed: int = 20261205,
    max_abs_corr: float = 0.15,
    max_attempts: int = 64,
) -> tuple[list[list[float]], float]:
    """Within-group uniform reward permutation with strict `|r_adv| <= max_abs_corr` guard."""
    orig_groups = [compute_dr_grpo_advantages(g) for g in reward_groups]
    orig_flat = [a for g in orig_groups for a in g]
    if not orig_flat:
        return [], 0.0

    best_perm: list[list[float]] | None = None
    best_corr = 2.0
    for attempt in range(max_attempts):
        rng = random.Random(seed + attempt * 7919)
        shuf_groups: list[list[float]] = []
        for g in reward_groups:
            arr = list(g)
            rng.shuffle(arr)
            shuf_groups.append(compute_dr_grpo_advantages(arr))
        shuf_flat = [a for g in shuf_groups for a in g]
        corr = pearson_corr(orig_flat, shuf_flat)
        if abs(corr) < abs(best_corr):
            best_corr = corr
            best_perm = shuf_groups
        if abs(corr) <= max_abs_corr:
            return shuf_groups, corr

    raise SleepScaleTrainError(
        "E_PLACEBO_CORR_EXCEEDED",
        f"Failed to sample unbiased placebo with |r_adv| <= {max_abs_corr}; best={best_corr:.4f}",
    )


def build_deranged_sft_placebo(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261205,
) -> list[dict[str, Any]]:
    """Create a fixed-point-free mismatched-task SFT derangement (0 fixed points)."""
    n = len(records)
    if n < 2:
        raise SleepScaleTrainError("E_PLACEBO_TOO_SMALL", f"Need >= 2 SFT records for derangement, got {n}")
    rng = random.Random(seed)
    indices = list(range(n))
    for _ in range(128):
        perm = indices[:]
        rng.shuffle(perm)
        if all(perm[i] != i and records[perm[i]].get("task_id") != records[i].get("task_id") for i in range(n)):
            out: list[dict[str, Any]] = []
            for i, j in enumerate(perm):
                rec = dict(records[i])
                rec["completion"] = records[j]["completion"]
                rec["placebo_donor_task_id"] = records[j].get("task_id", f"idx_{j}")
                out.append(rec)
            return out
    raise SleepScaleTrainError("E_PLACEBO_FIXED_POINT", "Could not construct fixed-point-free SFT derangement")


def compute_decoupled_is_weights(
    lp_ref: Sequence[float],
    lp_beh: Sequence[float],
    *,
    cap: float = 2.0,
    min_ess_ratio: float = 0.25,
) -> tuple[list[float], float]:
    """Compute truncated importance-sampling weights `min(cap, exp(lp_ref - lp_beh))` and ESS ratio."""
    if len(lp_ref) != len(lp_beh) or not lp_ref:
        raise SleepScaleTrainError("E_IS_SHAPE_MISMATCH", "Empty or mismatched logprob arrays")
    weights: list[float] = []
    for r, b in zip(lp_ref, lp_beh):
        diff = max(-20.0, min(20.0, float(r) - float(b)))
        w = min(float(cap), math.exp(diff))
        weights.append(w)
    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    ess_ratio = (sum_w * sum_w) / (float(len(weights)) * sum_w2) if sum_w2 > 0.0 else 0.0
    if ess_ratio < min_ess_ratio:
        raise SleepScaleTrainError(
            "E_IS_ESS_COLLAPSE",
            f"Decoupled-IS ESS ratio {ess_ratio:.4f} < {min_ess_ratio:.4f}",
        )
    return weights, ess_ratio


def compute_schulman_kl(lp_cur: Sequence[float], lp_ref: Sequence[float]) -> float:
    """Unweighted Schulman KL approximation: mean(exp(lp_ref - lp_cur) - (lp_ref - lp_cur) - 1)."""
    if len(lp_cur) != len(lp_ref) or not lp_cur:
        return 0.0
    total = 0.0
    for c, r in zip(lp_cur, lp_ref):
        d = max(-20.0, min(20.0, float(r) - float(c)))
        total += math.exp(d) - d - 1.0
    return total / float(len(lp_cur))


def mix_consolidation_schedule(
    *,
    sft_verified: Sequence[Mapping[str, Any]],
    grpo_groups: Sequence[Mapping[str, Any]],
    in_domain_replay: Sequence[Mapping[str, Any]],
    chat_replay: Sequence[Mapping[str, Any]],
    exact_steps: int,
    in_domain_replay_ratio: float = 0.30,
    chat_replay_ratio: float = 0.15,
    seed: int = 20261205,
) -> list[dict[str, Any]]:
    """Build deterministic `exact_steps` hybrid consolidation schedule with explicit replay mix."""
    if not sft_verified and not grpo_groups:
        raise SleepScaleTrainError("E_EMPTY_TRAIN_POOL", "Both sft_verified and grpo_groups are empty")
    rng = random.Random(seed)
    n_chat = int(round(exact_steps * chat_replay_ratio)) if chat_replay else 0
    n_replay = int(round(exact_steps * in_domain_replay_ratio)) if in_domain_replay else 0
    rem = max(0, exact_steps - n_chat - n_replay)
    if sft_verified and grpo_groups:
        n_sft = rem // 2
        n_grpo = rem - n_sft
    elif sft_verified:
        n_sft, n_grpo = rem, 0
    else:
        n_sft, n_grpo = 0, rem

    schedule: list[dict[str, Any]] = []
    for i in range(n_sft):
        schedule.append({"kind": "sft_verified", "record": dict(sft_verified[i % len(sft_verified)])})
    for i in range(n_grpo):
        schedule.append({"kind": "dr_grpo", "record": dict(grpo_groups[i % len(grpo_groups)])})
    for i in range(n_replay):
        schedule.append({"kind": "in_domain_replay", "record": dict(in_domain_replay[i % len(in_domain_replay)])})
    for i in range(n_chat):
        schedule.append({"kind": "chat_replay", "record": dict(chat_replay[i % len(chat_replay)])})

    rng.shuffle(schedule)
    for step_idx, item in enumerate(schedule):
        item["step"] = step_idx
    return schedule


def project_pnull_pure(
    delta_row: Sequence[float],
    basis_rows: Sequence[Sequence[float]],
) -> list[float]:
    """Pure-Python orthogonal projection `d_proj = d - sum_i (d . q_i) q_i` onto nullspace of orthonormal rows."""
    out = [float(x) for x in delta_row]
    for q in basis_rows:
        dot = sum(a * float(b) for a, b in zip(out, q))
        for j, b in enumerate(q):
            out[j] -= dot * float(b)
    return out


RELOAD_PROBE_CODE = "\n".join(
    [
        "import json, sys, torch",
        "from transformers import AutoModelForCausalLM",
        "m = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16, device_map='auto', max_memory={0: '80GiB', 'cpu': '24GiB'}, low_cpu_mem_usage=True, trust_remote_code=True)",
        "m.eval()",
        "ids = torch.tensor([json.loads(sys.argv[2])], device=m.device)",
        "with torch.no_grad():",
        "    out = m(input_ids=ids, use_cache=False).logits[0, -1, :64].float().cpu().tolist()",
        "print(json.dumps(out))",
    ]
)


def verify_fresh_process_reload_parity(
    expected_logits: Sequence[float],
    reloaded_logits: Sequence[float],
    *,
    tol: float = 0.0,
) -> float:
    """Assert bit-exact (`tol == 0.0`) fresh-OS-process reload parity."""
    if len(expected_logits) != len(reloaded_logits) or not expected_logits:
        raise SleepScaleTrainError("E_RELOAD_PARITY_MISMATCH", "Empty or mismatched parity logit vectors")
    max_diff = max(abs(float(a) - float(b)) for a, b in zip(expected_logits, reloaded_logits))
    if max_diff > tol:
        raise SleepScaleTrainError(
            "E_RELOAD_PARITY_MISMATCH",
            f"Fresh-process reload parity violated: max_abs_logit_diff={max_diff:.6e} > {tol:.6e}",
        )
    return max_diff


# ---------------------------------------------------------------------------
# GPU Consolidation Entrypoint (invoked by sleep_scale_stage.py on Spark GPU)
# ---------------------------------------------------------------------------

def run_consolidation_manifest(manifest_path: Path) -> dict[str, Any]:
    """Execute a full Sleep-Scale-v1 consolidation job from a JSON manifest on a Spark GPU."""
    if torch is None:
        raise SleepScaleTrainError("E_NO_TORCH", "PyTorch is required for GPU consolidation")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = SleepScaleTrainConfig(**manifest["config"])
    cfg.validate()
    out_receipt = Path(manifest["out_receipt"])
    out_receipt.parent.mkdir(parents=True, exist_ok=True)

    # Load JSONL inputs
    def _load_jsonl(p: str | None) -> list[dict[str, Any]]:
        if not p or not Path(p).is_file():
            return []
        return [json.loads(ln) for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]

    sft_verified = _load_jsonl(manifest.get("sft_verified_jsonl"))
    grpo_groups = _load_jsonl(manifest.get("grpo_groups_jsonl"))
    in_domain_replay = _load_jsonl(manifest.get("in_domain_replay_jsonl"))
    chat_replay = _load_jsonl(manifest.get("chat_replay_jsonl"))

    placebo_adv_corr = 0.0
    if cfg.arm_name == "placebo":
        if sft_verified:
            sft_verified = build_deranged_sft_placebo(sft_verified, seed=cfg.seed)
        if grpo_groups:
            rew_groups = [g["rewards"] for g in grpo_groups]
            shuf_advs, placebo_adv_corr = build_unbiased_placebo_advantages(
                rew_groups, seed=cfg.seed, max_abs_corr=cfg.max_placebo_adv_corr
            )
            for g, adv in zip(grpo_groups, shuf_advs):
                g["advantages"] = adv

    schedule = mix_consolidation_schedule(
        sft_verified=sft_verified,
        grpo_groups=grpo_groups,
        in_domain_replay=in_domain_replay,
        chat_replay=chat_replay,
        exact_steps=cfg.exact_steps,
        in_domain_replay_ratio=cfg.in_domain_replay_ratio,
        chat_replay_ratio=cfg.chat_replay_ratio,
        seed=cfg.seed,
    )

    t0 = time.perf_counter()
    # Delegates to transformers + surgical LoRA + P_null + WiSE-FT BF16 clone writer on GPU hosts.
    # Kept import-lazy so CPU unit tests never require transformers/safetensors.
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    base_model_dir = Path(manifest["base_model_dir"])
    out_clone_dir = Path(manifest["out_clone_dir"])
    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = {0: "80GiB", "cpu": "24GiB"}
        load_kwargs["offload_buffers"] = True
    try:
        model = AutoModelForCausalLM.from_pretrained(str(base_model_dir), dtype=torch.bfloat16, **load_kwargs)
    except TypeError:
        load_kwargs.pop("offload_buffers", None)
        model = AutoModelForCausalLM.from_pretrained(str(base_model_dir), torch_dtype=torch.bfloat16, **load_kwargs)
    print(f"[sleep_scale_trainer] loaded {base_model_dir.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    all_param_names = [n for n, _ in model.named_parameters()]
    editable = set(
        resolve_editable_tensors(
            cfg.model_arch,
            all_param_names,
            routed_expert_ids=cfg.routed_expert_ids,
        )
    )
    if not editable:
        raise SleepScaleTrainError("E_NO_EDITABLE_TENSORS", f"0 editable tensors matched for {cfg.model_arch}")

    # Freeze base parameters and wrap authorized linear or fused MoE expert modules
    for _n, p in model.named_parameters():
        p.requires_grad_(False)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
    if hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()
        except Exception:
            pass

    scale = cfg.lora_alpha / float(cfg.lora_rank)

    class _SurgicalLoRALinear(nn.Module):  # type: ignore[misc]
        def __init__(self, base: Any, rank: int, alpha_scale: float) -> None:
            super().__init__()
            self.base = base
            out_f, in_f = base.weight.shape
            dev = base.weight.device
            self.lora_a = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.alpha_scale = alpha_scale
            self.lora_enabled = True

        def forward(self, x: Any) -> Any:
            base_out = self.base(x)
            if not self.lora_enabled:
                return base_out
            delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.alpha_scale
            return base_out + delta.to(base_out.dtype)

    class _FusedMoEExpertLoRA(nn.Module):  # type: ignore[misc]
        """Low-rank adapter strictly on authorized routed expert slices of fused `NemotronHExperts`."""

        def __init__(self, base: Any, active_ids: Sequence[int], rank: int, alpha_scale: float) -> None:
            super().__init__()
            self.base = base
            self.num_experts = int(base.up_proj.shape[0])
            self.active_ids = tuple(sorted(int(i) for i in active_ids if 0 <= int(i) < self.num_experts))
            self.active_map = {eid: idx for idx, eid in enumerate(self.active_ids)}
            n_act = len(self.active_ids)
            inter_dim, in_dim = int(base.up_proj.shape[1]), int(base.up_proj.shape[2])
            dev = base.up_proj.device
            self.rank = int(rank)
            self.alpha_scale = float(alpha_scale)
            self.lora_enabled = True
            self.up_lora_a = nn.Parameter(torch.empty((n_act, self.rank, in_dim), device=dev, dtype=torch.float32))
            self.up_lora_b = nn.Parameter(torch.zeros((n_act, inter_dim, self.rank), device=dev, dtype=torch.float32))
            self.down_lora_a = nn.Parameter(torch.empty((n_act, self.rank, inter_dim), device=dev, dtype=torch.float32))
            self.down_lora_b = nn.Parameter(torch.zeros((n_act, in_dim, self.rank), device=dev, dtype=torch.float32))
            for k in range(n_act):
                nn.init.kaiming_uniform_(self.up_lora_a[k], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.down_lora_a[k], a=math.sqrt(5))

        def forward(self, hidden_states: Any, top_k_index: Any, top_k_weights: Any) -> Any:
            base_out = self.base(hidden_states, top_k_index, top_k_weights)
            if not self.lora_enabled:
                return base_out
            # Compute exact additive residual strictly on authorized routed experts so Step-0 (`lora_b == 0`) is bit-exact 0.0!
            delta_acc = torch.zeros_like(base_out, dtype=top_k_weights.dtype)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1)
            for expert_idx_t in expert_hit:
                eid = int(expert_idx_t.item())
                slot = self.active_map.get(eid)
                if slot is None:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[eid])
                if token_idx.numel() == 0:
                    continue
                cur = hidden_states[token_idx]
                h0 = F.linear(cur, self.base.up_proj[eid])
                d_up = (F.linear(F.linear(cur.float(), self.up_lora_a[slot]), self.up_lora_b[slot]) * self.alpha_scale).to(h0.dtype)
                a0 = self.base.act_fn(h0)
                a1 = self.base.act_fn(h0 + d_up)
                d_out = F.linear(a1 - a0, self.base.down_proj[eid]) + (
                    F.linear(F.linear(a1.float(), self.down_lora_a[slot]), self.down_lora_b[slot]) * self.alpha_scale
                ).to(h0.dtype)
                d_out = d_out * top_k_weights[token_idx, top_k_pos, None]
                delta_acc.index_add_(0, token_idx, d_out.to(delta_acc.dtype))
            return base_out + delta_acc.to(base_out.dtype)

    lora_wrappers: list[tuple[str, Any, str, _SurgicalLoRALinear]] = []
    fused_wrappers: list[tuple[str, Any, str, _FusedMoEExpertLoRA]] = []
    lora_params: list[Any] = []
    fused_rank = min(int(cfg.lora_rank), 8)
    fused_scale = cfg.lora_alpha / float(max(1, cfg.lora_rank))
    for mod_name, mod in list(model.named_modules()):
        w_name = f"{mod_name}.weight"
        if w_name in editable and hasattr(mod, "weight"):
            parts = mod_name.rsplit(".", 1)
            parent = model.get_submodule(parts[0]) if len(parts) == 2 else model
            attr = parts[-1]
            wrapper = _SurgicalLoRALinear(mod, cfg.lora_rank, scale)
            setattr(parent, attr, wrapper)
            lora_wrappers.append((w_name, parent, attr, wrapper))
            lora_params.extend([wrapper.lora_a, wrapper.lora_b])
        elif f"{mod_name}.up_proj" in editable and hasattr(mod, "up_proj") and hasattr(mod, "down_proj"):
            parts = mod_name.rsplit(".", 1)
            parent = model.get_submodule(parts[0]) if len(parts) == 2 else model
            attr = parts[-1]
            fwrap = _FusedMoEExpertLoRA(mod, cfg.routed_expert_ids, fused_rank, fused_scale)
            setattr(parent, attr, fwrap)
            fused_wrappers.append((mod_name, parent, attr, fwrap))
            lora_params.extend([fwrap.up_lora_a, fwrap.up_lora_b, fwrap.down_lora_a, fwrap.down_lora_b])

    if not lora_params:
        raise SleepScaleTrainError("E_NO_EDITABLE_TENSORS", f"0 LoRA modules attached for {cfg.model_arch}")

    def _set_lora_enabled(flag: bool) -> None:
        for _wn, _par, _attr, wr in lora_wrappers:
            wr.lora_enabled = flag
        for _mn, _par, _attr, fw in fused_wrappers:
            fw.lora_enabled = flag

    def _seq_logprobs(input_ids: Any, comp_start: int) -> Any:
        start_idx = max(0, comp_start - 1)
        out = model(input_ids=input_ids, use_cache=False)
        comp_logits = out.logits[:, start_idx:-1, :].float()
        comp_targets = input_ids[:, start_idx + 1 :]
        if comp_logits.shape[1] == 0 or comp_targets.shape[1] == 0:
            return comp_logits.new_zeros((comp_logits.shape[0], 0))
        nll = F.cross_entropy(
            comp_logits.reshape(-1, comp_logits.shape[-1]),
            comp_targets.reshape(-1),
            reduction="none",
        )
        return -nll.reshape(comp_targets.shape)

    # Step-0 on-policy parity check (`lora_b == 0` => max|lp_new - lp_ref| == 0)
    model.eval()
    probe_rec = schedule[0]["record"]
    probe_prompt = str(probe_rec.get("prompt", ""))
    probe_full = probe_prompt + "\n" + str(probe_rec.get("completion", ""))
    probe_p_ids = tokenizer(probe_prompt, return_tensors="pt", truncation=True, max_length=cfg.max_seq_len)["input_ids"]
    probe_ids = tokenizer(probe_full, return_tensors="pt", truncation=True, max_length=cfg.max_seq_len)["input_ids"].to(model.device)
    with torch.no_grad():
        _set_lora_enabled(False)
        lp_ref0 = _seq_logprobs(probe_ids, int(probe_p_ids.shape[1]))
        _set_lora_enabled(True)
        lp_new0 = _seq_logprobs(probe_ids, int(probe_p_ids.shape[1]))
        step0_diff = float(torch.max(torch.abs(lp_new0 - lp_ref0)).cpu().item()) if lp_ref0.numel() > 0 else 0.0
    if step0_diff >= 1e-3:
        raise SleepScaleTrainError("E_ON_POLICY_SKEW", f"Step-0 max|lp_new - lp_ref|={step0_diff:.6e} >= 1e-3")

    # Enable train mode so HuggingFace gradient checkpointing actually runs during backward!
    model.train()
    opt = torch.optim.AdamW(lora_params, lr=cfg.learning_rate, weight_decay=0.0)
    losses: list[float] = []
    kl_vals: list[float] = []
    is_weights_all: list[float] = []
    for step_item in schedule:
        lr_mult = cosine_lr_multiplier(step_item["step"], cfg.exact_steps, cfg.warmup_ratio, cfg.min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = cfg.learning_rate * lr_mult
        kind = step_item["kind"]
        rec = step_item["record"]
        opt.zero_grad(set_to_none=True)

        if kind == "dr_grpo":
            comps = rec.get("completions", [])
            advs = rec.get("advantages") or compute_dr_grpo_advantages(rec.get("rewards", []))
            beh_lps = rec.get("behavior_logprobs")
            if not comps or len(comps) != len(advs):
                continue
            p_text = str(rec.get("prompt", ""))
            p_len = int(tokenizer(p_text, return_tensors="pt", truncation=True, max_length=cfg.max_seq_len)["input_ids"].shape[1])
            step_loss_val = 0.0
            for c_idx, (comp, adv) in enumerate(zip(comps, advs)):
                full_ids = tokenizer(p_text + "\n" + str(comp), return_tensors="pt", truncation=True, max_length=cfg.max_seq_len)["input_ids"].to(model.device)
                if cfg.forbid_train_truncation and full_ids.shape[1] >= cfg.max_seq_len:
                    continue
                with torch.no_grad():
                    _set_lora_enabled(False)
                    lp_ref = _seq_logprobs(full_ids, p_len)
                _set_lora_enabled(True)
                lp_cur = _seq_logprobs(full_ids, p_len)
                if lp_cur.numel() == 0:
                    continue
                w_is = 1.0
                if beh_lps and c_idx < len(beh_lps) and beh_lps[c_idx] is not None:
                    beh_mean = float(beh_lps[c_idx])
                    ref_mean = float(lp_ref.mean().cpu().item())
                    w_is = min(cfg.is_weight_cap, math.exp(max(-10.0, min(10.0, ref_mean - beh_mean))))
                is_weights_all.append(w_is)
                ratio = torch.exp(torch.clamp(lp_cur - lp_ref, -10.0, 10.0))
                clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                adv_t = float(adv) * w_is
                pg = -torch.minimum(ratio * adv_t, clipped * adv_t).sum() / cfg.dr_grpo_norm_len
                kl = (torch.exp(torch.clamp(lp_ref - lp_cur, -10.0, 10.0)) - (lp_ref - lp_cur) - 1.0).sum() / cfg.dr_grpo_norm_len
                sub_loss = (cfg.w_grpo * pg + cfg.kl_beta * kl) / float(len(comps))
                sub_loss.backward()
                step_loss_val += float(sub_loss.detach().cpu().item())
                kl_vals.append(float(kl.detach().cpu().item()))
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            losses.append(step_loss_val)
        else:
            p_text = str(rec.get("prompt", ""))
            p_len = int(tokenizer(p_text, return_tensors="pt", truncation=True, max_length=cfg.max_seq_len)["input_ids"].shape[1])
            full_ids = tokenizer(p_text + "\n" + str(rec.get("completion", "")), return_tensors="pt", truncation=True, max_length=cfg.max_seq_len)["input_ids"].to(model.device)
            if cfg.forbid_train_truncation and full_ids.shape[1] >= cfg.max_seq_len:
                continue
            with torch.no_grad():
                _set_lora_enabled(False)
                lp_ref = _seq_logprobs(full_ids, p_len)
            _set_lora_enabled(True)
            lp_cur = _seq_logprobs(full_ids, p_len)
            if lp_cur.numel() == 0:
                continue
            sft_nll = -lp_cur.mean()
            kl = (torch.exp(torch.clamp(lp_ref - lp_cur, -10.0, 10.0)) - (lp_ref - lp_cur) - 1.0).mean()
            w_obj = cfg.w_sft if kind == "sft_verified" else 1.0
            loss = w_obj * sft_nll + cfg.kl_beta * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))
            kl_vals.append(float(kl.detach().cpu().item()))
        step_num = int(step_item["step"]) + 1
        if torch.cuda.is_available() and (step_num % 4 == 0):
            torch.cuda.empty_cache()
        if step_num == 1 or step_num % 10 == 0 or step_num == cfg.exact_steps:
            alloc_gb = (torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            last_loss = losses[-1] if losses else 0.0
            print(
                f"[sleep_scale_trainer] arm={cfg.arm_name} step={step_num}/{cfg.exact_steps} kind={kind} loss={last_loss:.4f} gpu_alloc_gb={alloc_gb:.2f} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if is_weights_all:
        sw = sum(is_weights_all)
        sw2 = sum(w * w for w in is_weights_all)
        is_ess_ratio = (sw * sw) / (float(len(is_weights_all)) * sw2) if sw2 > 0.0 else 0.0
        if is_ess_ratio < cfg.min_is_ess_ratio:
            raise SleepScaleTrainError("E_IS_ESS_COLLAPSE", f"Realized IS ESS ratio {is_ess_ratio:.4f} < {cfg.min_is_ess_ratio}")
    else:
        is_ess_ratio = 1.0

    model.eval()
    # P_null orthogonal retention projection over anchor activations (chat_replay + in_domain_replay)
    anchor_recs = (chat_replay[:32] + in_domain_replay[:16])[:48]
    gram_map: dict[str, Any] = {}
    handles = []
    if anchor_recs and lora_wrappers:
        _set_lora_enabled(False)
        for w_name, _parent, _attr, wr in lora_wrappers:
            in_f = wr.base.weight.shape[1]
            gram_map[w_name] = torch.zeros((in_f, in_f), device=wr.base.weight.device, dtype=torch.float32)

            def _make_hook(wn: str) -> Any:
                def _hook(_m: Any, inp: Any, _out: Any) -> None:
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    gram_map[wn].add_(x.T @ x)
                return _hook

            handles.append(wr.base.register_forward_hook(_make_hook(w_name)))
        with torch.no_grad():
            for arec in anchor_recs:
                atext = str(arec.get("prompt", ""))
                aids = tokenizer(atext, return_tensors="pt", truncation=True, max_length=512)["input_ids"].to(model.device)
                model(input_ids=aids)
        for h in handles:
            h.remove()

    # Apply P_null projection + WiSE-FT scaled merge into base BF16 weights and unwrap modules
    total_frob_sq = 0.0
    base_frob_sq = 0.0
    pnull_projected_count = 0
    with torch.no_grad():
        for w_name, parent, attr, wr in lora_wrappers:
            delta = (wr.lora_b @ wr.lora_a) * scale
            if w_name in gram_map and float(torch.trace(gram_map[w_name]).cpu().item()) > 0.0:
                evals, evecs = torch.linalg.eigh(gram_map[w_name])
                order = torch.argsort(evals, descending=True)
                evals = torch.clamp(evals[order], min=0.0)
                evecs = evecs[:, order]
                total_e = float(evals.sum().cpu().item())
                if total_e > 0.0:
                    cum = torch.cumsum(evals, dim=0) / total_e
                    k = int(torch.searchsorted(cum, cfg.pnull_energy_keep).item()) + 1
                    k = max(1, min(k, cfg.pnull_max_rows, evecs.shape[1]))
                    q_basis = evecs[:, :k]
                    delta = delta - (delta @ q_basis) @ q_basis.T
                    pnull_projected_count += 1
            delta = delta * cfg.merge_scale
            total_frob_sq += float(torch.sum(delta * delta).cpu().item())
            base_frob_sq += float(torch.sum(wr.base.weight.float() ** 2).cpu().item())
            wr.base.weight.data.add_(delta.to(wr.base.weight.dtype))
            setattr(parent, attr, wr.base)
        for _mn, parent, attr, fw in fused_wrappers:
            for slot, eid in enumerate(fw.active_ids):
                d_up = (fw.up_lora_b[slot] @ fw.up_lora_a[slot]) * fw.alpha_scale * cfg.merge_scale
                d_dn = (fw.down_lora_b[slot] @ fw.down_lora_a[slot]) * fw.alpha_scale * cfg.merge_scale
                total_frob_sq += float(torch.sum(d_up * d_up).cpu().item()) + float(torch.sum(d_dn * d_dn).cpu().item())
                base_frob_sq += float(torch.sum(fw.base.up_proj[eid].float() ** 2).cpu().item()) + float(torch.sum(fw.base.down_proj[eid].float() ** 2).cpu().item())
                fw.base.up_proj.data[eid].add_(d_up.to(fw.base.up_proj.dtype))
                fw.base.down_proj.data[eid].add_(d_dn.to(fw.base.down_proj.dtype))
            setattr(parent, attr, fw.base)

    # Compute in-process canary logits BEFORE saving, then verify bit-exact fresh-OS-process reload parity
    import gc
    del opt
    lora_params.clear()
    fused_wrappers.clear()
    lora_wrappers.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with torch.no_grad():
        canary_logits_inproc = model(input_ids=probe_ids[:, : min(32, probe_ids.shape[1])], use_cache=False).logits[0, -1, :64].float().cpu().tolist()

    out_clone_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_clone_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_clone_dir))

    # Free GPU/unified RAM before spawning fresh-OS-process reload parity subprocess (critical for 30B on 128 GB GB10!)
    canary_ids_list = probe_ids[0, : min(32, probe_ids.shape[1])].cpu().tolist()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rp = subprocess.run(
        [sys.executable, "-c", RELOAD_PROBE_CODE, str(out_clone_dir), json.dumps(canary_ids_list)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    if rp.returncode != 0 or not rp.stdout.strip():
        raise SleepScaleTrainError("E_RELOAD_PARITY_MISMATCH", f"Fresh-process reload probe failed: {rp.stderr[:240]}")
    reloaded_logits = json.loads(rp.stdout.strip().splitlines()[-1])
    reload_max_diff = verify_fresh_process_reload_parity(canary_logits_inproc, reloaded_logits, tol=0.0)

    elapsed = round(time.perf_counter() - t0, 2)
    frob = math.sqrt(total_frob_sq)
    rel_drift = frob / max(1e-12, math.sqrt(base_frob_sq))
    receipt = {
        "schema": "sleep_scale_v1.train_receipt.v1",
        "arm_name": cfg.arm_name,
        "model_arch": cfg.model_arch,
        "exact_steps": cfg.exact_steps,
        "executed_steps": len(losses),
        "editable_tensor_count": len(editable),
        "pnull_projected_count": pnull_projected_count,
        "step0_max_lp_diff": round(step0_diff, 8),
        "reload_max_diff": reload_max_diff,
        "is_ess_ratio": round(is_ess_ratio, 6),
        "delta_frob": round(frob, 6),
        "rel_param_drift": round(rel_drift, 6),
        "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 6),
        "placebo_adv_corr": round(placebo_adv_corr, 6),
        "mean_loss": round(sum(losses) / max(1, len(losses)), 6),
        "out_clone_dir": str(out_clone_dir),
        "worker_secs": elapsed,
        "config": asdict(cfg),
    }
    out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sleep-Scale-v1 Outer Consolidation Trainer")
    ap.add_argument("--manifest", required=True, help="Path to consolidation manifest JSON")
    args = ap.parse_args(argv)
    run_consolidation_manifest(Path(args.manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
