"""Open-Ended Cross-Run RSI Persistent Champion Lineage & Bounded PolicyGenome Core.

Pure functional core (zero GPU/network/subprocess dependencies) implementing:
  - Content-addressed `ChampionState` (`G_0 -> G_1 -> G_2 -> G_3 -> ... -> G_t`)
    with SHA-256 verification across runs (never resets to `G_0`).
  - Unbounded growable `SkillBank` slot registration (`K_t -> K_{t+1}` via
    `UnsupervisedSkillRouter.fit_expanded`) preserving every prior epoch's slots.
  - Rolling Prior-Epoch Anchor Battery & Hard Ratchet cross-run promotion gate.
  - Bounded `PolicyGenome` meta-RSI evolution driven by typed epoch outcomes.
  - Clean fail-closed bootstrap from a confirmed `G0 -> G1 -> G2` (`v38`) run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


CHAMPION_STATE_SCHEMA = "rsi-lab.open-ended-champion-state.v1"
MAX_HISTORY_ENTRIES = 4096
MAX_ANCHOR_SUITES = 256
MAX_ADAPTERS = 512

DEFAULT_FRONTIER_DOMAINS: tuple[str, ...] = (
    "ct_crypto_fold",
    "wire_frame_codec",
    "fixed_point_dsp",
    "atomic_wal_state",
    "bitvec_index_scan",
    "graph_queue_sched",
)


class OpenEndedRsiError(RuntimeError):
    """Typed fail-closed error carrying an explicit `E_*` error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise OpenEndedRsiError("E_ARTIFACT_MISSING", f"Required artifact missing: {path}")
    return sha256_bytes(path.read_bytes())


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def exact_one_sided_sign_p(wins: int, losses: int) -> float:
    """Exact one-sided binomial sign test P(X >= wins | n = wins + losses, p = 0.5)."""
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    if wins <= 0:
        return 1.0
    denom = float(1 << n)
    tail = sum(math.comb(n, k) for k in range(int(wins), n + 1))
    return min(1.0, float(tail) / denom)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(val)))


@dataclass(frozen=True)
class PolicyGenome:
    """Bounded, evolvable search + sleep-consolidation meta-parameters."""

    repair_turns: int = 4
    repair_temp: float = 1.05
    train_steps: int = 4
    train_lr: float = 2.0e-4
    kl_beta: float = 0.03
    replay_ratio: int = 1
    surprise_weight_alpha: float = 1.5
    repair_diff_weight: float = 2.0
    frontier_temp: float = 0.90
    domain_weights: tuple[tuple[str, float], ...] = field(
        default_factory=lambda: tuple((d, 1.0) for d in DEFAULT_FRONTIER_DOMAINS)
    )

    def validate(self) -> "PolicyGenome":
        if not (2 <= self.repair_turns <= 6):
            raise OpenEndedRsiError("E_POLICY_BOUNDS", f"repair_turns={self.repair_turns} out of [2, 6]")
        if not (0.70 <= self.repair_temp <= 1.30):
            raise OpenEndedRsiError("E_POLICY_BOUNDS", f"repair_temp={self.repair_temp} out of [0.70, 1.30]")
        if not (2 <= self.train_steps <= 8):
            raise OpenEndedRsiError("E_POLICY_BOUNDS", f"train_steps={self.train_steps} out of [2, 8]")
        if not (6.0e-5 <= self.train_lr <= 3.5e-4):
            raise OpenEndedRsiError("E_POLICY_BOUNDS", f"train_lr={self.train_lr} out of [6e-5, 3.5e-4]")
        if not (0.01 <= self.kl_beta <= 0.20):
            raise OpenEndedRsiError("E_POLICY_BOUNDS", f"kl_beta={self.kl_beta} out of [0.01, 0.20]")
        if not (1 <= self.replay_ratio <= 4):
            raise OpenEndedRsiError("E_POLICY_BOUNDS", f"replay_ratio={self.replay_ratio} out of [1, 4]")
        if not (0.70 <= self.frontier_temp <= 1.25):
            raise OpenEndedRsiError("E_POLICY_BOUNDS", f"frontier_temp={self.frontier_temp} out of [0.70, 1.25]")
        if not self.domain_weights:
            raise OpenEndedRsiError("E_POLICY_BOUNDS", "domain_weights must be non-empty")
        for dom, w in self.domain_weights:
            if not dom or not (0.1 <= w <= 5.0):
                raise OpenEndedRsiError("E_POLICY_BOUNDS", f"invalid domain weight {dom}={w}")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "repair_turns": int(self.repair_turns),
            "repair_temp": round(float(self.repair_temp), 4),
            "train_steps": int(self.train_steps),
            "train_lr": float(self.train_lr),
            "kl_beta": round(float(self.kl_beta), 4),
            "replay_ratio": int(self.replay_ratio),
            "surprise_weight_alpha": round(float(self.surprise_weight_alpha), 4),
            "repair_diff_weight": round(float(self.repair_diff_weight), 4),
            "frontier_temp": round(float(self.frontier_temp), 4),
            "domain_weights": {k: round(float(v), 4) for k, v in self.domain_weights},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PolicyGenome":
        dw_raw = data.get("domain_weights") or {d: 1.0 for d in DEFAULT_FRONTIER_DOMAINS}
        dw = tuple(sorted((str(k), float(v)) for k, v in dw_raw.items()))
        return cls(
            repair_turns=int(data.get("repair_turns", 4)),
            repair_temp=float(data.get("repair_temp", 1.05)),
            train_steps=int(data.get("train_steps", 4)),
            train_lr=float(data.get("train_lr", 2.0e-4)),
            kl_beta=float(data.get("kl_beta", 0.03)),
            replay_ratio=int(data.get("replay_ratio", 1)),
            surprise_weight_alpha=float(data.get("surprise_weight_alpha", 1.5)),
            repair_diff_weight=float(data.get("repair_diff_weight", 2.0)),
            frontier_temp=float(data.get("frontier_temp", 0.90)),
            domain_weights=dw,
        ).validate()


def evolve_policy_genome(
    current: PolicyGenome,
    *,
    outcome: str,
    hold_reason: str | None = None,
    winning_domains: Sequence[str] = (),
) -> PolicyGenome:
    """Deterministically adapt bounded `PolicyGenome` across epochs based on typed outcomes.

    `outcome` must be `"PROMOTE"` or `"HOLD"`.
    `hold_reason` (when `"HOLD"`) is one of:
      `"ANCHOR_REGRESSION"`, `"LOW_FRONTIER_SOLVE"`, `"FROZEN_TIE"`, `"LOW_NOVELTY"`, `"OTHER"`.
    """
    current.validate()
    weights = {k: float(v) for k, v in current.domain_weights}
    rt = current.repair_turns
    rtemp = current.repair_temp
    steps = current.train_steps
    lr = current.train_lr
    kl = current.kl_beta
    rep = current.replay_ratio
    ftemp = current.frontier_temp

    if outcome == "PROMOTE":
        # Reinforce domains that yielded genuine compounding gains, gently decay others toward 1.0
        win_set = set(winning_domains)
        for d in list(weights.keys()):
            if d in win_set:
                weights[d] = _clamp(weights[d] * 1.15, 0.25, 4.0)
            else:
                weights[d] = _clamp(0.95 * weights[d] + 0.05, 0.25, 4.0)
        # Mildly pull exploration temperature back toward balanced center
        ftemp = _clamp(0.8 * ftemp + 0.2 * 0.90, 0.75, 1.20)
    elif outcome == "HOLD":
        reason = str(hold_reason or "OTHER")
        if reason == "ANCHOR_REGRESSION":
            kl = _clamp(kl * 1.35, 0.01, 0.18)
            lr = _clamp(lr * 0.85, 8.0e-5, 3.0e-4)
            rep = _clamp_int(rep + 1, 1, 4)
        elif reason == "LOW_FRONTIER_SOLVE":
            rt = _clamp_int(rt + 1, 2, 6)
            # Keep repair temperature in the proven 1.05..1.10 sweet spot (avoid noisy 1.25 drift)
            rtemp = _clamp(rtemp + 0.03, 0.75, 1.10)
            ftemp = _clamp(ftemp - 0.05, 0.75, 1.20)
        elif reason == "STOP_DEV_NO_REPAIR_GAIN":
            rt = _clamp_int(max(rt, 5), 2, 6)
            rtemp = _clamp(0.5 * rtemp + 0.5 * 1.08, 0.90, 1.10)
            ftemp = _clamp(ftemp + 0.03, 0.75, 1.15)
        elif reason == "FROZEN_TIE":
            steps = _clamp_int(steps + 1, 3, 7)
            lr = _clamp(lr * 1.10, 8.0e-5, 3.0e-4)
            kl = _clamp(kl * 0.85, 0.01, 0.18)
        elif reason == "LOW_NOVELTY":
            ftemp = _clamp(ftemp + 0.08, 0.75, 1.22)
            # Rotate weights toward under-sampled domains
            if weights:
                avg_w = sum(weights.values()) / float(len(weights))
                for d in list(weights.keys()):
                    weights[d] = _clamp(2.0 * avg_w - weights[d], 0.30, 3.5)
        else:
            ftemp = _clamp(ftemp + 0.03, 0.75, 1.20)
    else:
        raise OpenEndedRsiError("E_UNKNOWN_OUTCOME", f"Unsupported epoch outcome `{outcome}`")

    return PolicyGenome(
        repair_turns=rt,
        repair_temp=round(rtemp, 4),
        train_steps=steps,
        train_lr=round(lr, 8),
        kl_beta=round(kl, 4),
        replay_ratio=rep,
        surprise_weight_alpha=current.surprise_weight_alpha,
        repair_diff_weight=current.repair_diff_weight,
        frontier_temp=round(ftemp, 4),
        domain_weights=tuple(sorted((k, round(v, 4)) for k, v in weights.items())),
    ).validate()


@dataclass(frozen=True)
class AdapterRecord:
    adapter_name: str
    remote_path: str
    origin_generation: int
    parent_adapter: str | None
    slot_ids: tuple[int, ...]
    manifest_sha256: str


@dataclass(frozen=True)
class AnchorSuiteRef:
    suite_id: str
    origin_generation: int
    tasks_path: str
    tasks_sha256: str
    baseline_pass_count: int
    total_tasks: int


@dataclass(frozen=True)
class EpochLedgerEntry:
    epoch_index: int
    epoch_id: str
    parent_generation: int
    candidate_generation: int
    verdict: str  # "PROMOTE" | "HOLD" | "VOID"
    hold_reason: str | None
    frontier_parent_wins: int
    frontier_parent_losses: int
    frontier_parent_p1: float
    frontier_frozen_wins: int
    frontier_frozen_losses: int
    frontier_frozen_p1: float
    anchor_all_non_regressing: bool
    lockbox_epoch_used: int | None
    lockbox_verdict_digest: str | None
    lockbox_in_family_net_vs_parent: int | None
    lockbox_ood_net_vs_g0: int | None
    dev_gpu_secs: float
    val_gpu_secs: float
    timestamp_utc: str


@dataclass(frozen=True)
class ChampionState:
    generation: int
    epoch_id: str
    parent_state_sha256: str | None
    base_model_id: str
    router_path: str
    router_sha256: str
    router_k: int
    adapter_registry: tuple[AdapterRecord, ...]
    anchor_suites: tuple[AnchorSuiteRef, ...]
    exposed_spec_manifests: tuple[str, ...]
    lockbox_epoch_next: int
    policy_genome: PolicyGenome
    history: tuple[EpochLedgerEntry, ...]
    state_sha256: str = ""
    ca_store_blobs: tuple[tuple[str, str], ...] = ()
    meta_generation: int = 0
    meta_program_blake3: str | None = None
    meta_kernel_slots_blake3: str | None = None

    def payload_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": CHAMPION_STATE_SCHEMA,
            "generation": int(self.generation),
            "epoch_id": str(self.epoch_id),
            "parent_state_sha256": self.parent_state_sha256,
            "base_model_id": str(self.base_model_id),
            "router_path": str(self.router_path),
            "router_sha256": str(self.router_sha256),
            "router_k": int(self.router_k),
            "adapter_registry": [asdict(a) for a in self.adapter_registry],
            "anchor_suites": [asdict(s) for s in self.anchor_suites],
            "exposed_spec_manifests": list(self.exposed_spec_manifests),
            "lockbox_epoch_next": int(self.lockbox_epoch_next),
            "policy_genome": self.policy_genome.to_dict(),
            "history": [asdict(h) for h in self.history],
        }
        if self.ca_store_blobs:
            payload["ca_store_blobs"] = {str(k): str(v) for k, v in sorted(self.ca_store_blobs)}
        if self.meta_generation > 0 or self.meta_program_blake3 or self.meta_kernel_slots_blake3:
            payload["meta_generation"] = int(self.meta_generation)
            payload["meta_program_blake3"] = self.meta_program_blake3
            payload["meta_kernel_slots_blake3"] = self.meta_kernel_slots_blake3
        return payload

    def sealed(self) -> "ChampionState":
        if len(self.adapter_registry) > MAX_ADAPTERS:
            raise OpenEndedRsiError("E_CAPACITY_EXCEEDED", f"adapter_registry > {MAX_ADAPTERS}")
        if len(self.anchor_suites) > MAX_ANCHOR_SUITES:
            raise OpenEndedRsiError("E_CAPACITY_EXCEEDED", f"anchor_suites > {MAX_ANCHOR_SUITES}")
        if len(self.history) > MAX_HISTORY_ENTRIES:
            raise OpenEndedRsiError("E_CAPACITY_EXCEEDED", f"history > {MAX_HISTORY_ENTRIES}")
        self.policy_genome.validate()
        digest = sha256_bytes(canonical_json_bytes(self.payload_dict()))
        return ChampionState(
            generation=self.generation,
            epoch_id=self.epoch_id,
            parent_state_sha256=self.parent_state_sha256,
            base_model_id=self.base_model_id,
            router_path=self.router_path,
            router_sha256=self.router_sha256,
            router_k=self.router_k,
            adapter_registry=self.adapter_registry,
            anchor_suites=self.anchor_suites,
            exposed_spec_manifests=self.exposed_spec_manifests,
            lockbox_epoch_next=self.lockbox_epoch_next,
            policy_genome=self.policy_genome,
            history=self.history,
            state_sha256=digest,
            ca_store_blobs=tuple(sorted((str(k), str(v)) for k, v in self.ca_store_blobs)),
            meta_generation=int(self.meta_generation),
            meta_program_blake3=self.meta_program_blake3,
            meta_kernel_slots_blake3=self.meta_kernel_slots_blake3,
        )

    def save(self, path: Path) -> "ChampionState":
        sealed = self.sealed()
        out = sealed.payload_dict()
        out["state_sha256"] = sealed.state_sha256
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return sealed

    @classmethod
    def load(cls, path: Path, *, verify_files: bool = True) -> "ChampionState":
        if not path.is_file():
            raise OpenEndedRsiError("E_STATE_MISSING", f"ChampionState missing: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != CHAMPION_STATE_SCHEMA:
            raise OpenEndedRsiError(
                "E_STATE_SCHEMA",
                f"Unexpected ChampionState schema `{raw.get('schema_version')}`",
            )
        recorded_sha = str(raw.get("state_sha256", ""))
        adapters = tuple(
            AdapterRecord(
                adapter_name=str(a["adapter_name"]),
                remote_path=str(a["remote_path"]),
                origin_generation=int(a["origin_generation"]),
                parent_adapter=a.get("parent_adapter"),
                slot_ids=tuple(int(s) for s in a["slot_ids"]),
                manifest_sha256=str(a["manifest_sha256"]),
            )
            for a in raw.get("adapter_registry", [])
        )
        anchors = tuple(
            AnchorSuiteRef(
                suite_id=str(s["suite_id"]),
                origin_generation=int(s["origin_generation"]),
                tasks_path=str(s["tasks_path"]),
                tasks_sha256=str(s["tasks_sha256"]),
                baseline_pass_count=int(s["baseline_pass_count"]),
                total_tasks=int(s["total_tasks"]),
            )
            for s in raw.get("anchor_suites", [])
        )
        history = tuple(
            EpochLedgerEntry(
                epoch_index=int(h["epoch_index"]),
                epoch_id=str(h["epoch_id"]),
                parent_generation=int(h["parent_generation"]),
                candidate_generation=int(h["candidate_generation"]),
                verdict=str(h["verdict"]),
                hold_reason=h.get("hold_reason"),
                frontier_parent_wins=int(h["frontier_parent_wins"]),
                frontier_parent_losses=int(h["frontier_parent_losses"]),
                frontier_parent_p1=float(h["frontier_parent_p1"]),
                frontier_frozen_wins=int(h["frontier_frozen_wins"]),
                frontier_frozen_losses=int(h["frontier_frozen_losses"]),
                frontier_frozen_p1=float(h["frontier_frozen_p1"]),
                anchor_all_non_regressing=bool(h["anchor_all_non_regressing"]),
                lockbox_epoch_used=h.get("lockbox_epoch_used"),
                lockbox_verdict_digest=h.get("lockbox_verdict_digest"),
                lockbox_in_family_net_vs_parent=h.get("lockbox_in_family_net_vs_parent"),
                lockbox_ood_net_vs_g0=h.get("lockbox_ood_net_vs_g0"),
                dev_gpu_secs=float(h["dev_gpu_secs"]),
                val_gpu_secs=float(h["val_gpu_secs"]),
                timestamp_utc=str(h["timestamp_utc"]),
            )
            for h in raw.get("history", [])
        )
        state = cls(
            generation=int(raw["generation"]),
            epoch_id=str(raw["epoch_id"]),
            parent_state_sha256=raw.get("parent_state_sha256"),
            base_model_id=str(raw["base_model_id"]),
            router_path=str(raw["router_path"]),
            router_sha256=str(raw["router_sha256"]),
            router_k=int(raw["router_k"]),
            adapter_registry=adapters,
            anchor_suites=anchors,
            exposed_spec_manifests=tuple(str(p) for p in raw.get("exposed_spec_manifests", [])),
            lockbox_epoch_next=int(raw["lockbox_epoch_next"]),
            policy_genome=PolicyGenome.from_dict(raw.get("policy_genome", {})),
            history=history,
            state_sha256=recorded_sha,
            ca_store_blobs=tuple(
                sorted((str(k), str(v)) for k, v in (raw.get("ca_store_blobs") or {}).items())
            ),
            meta_generation=int(raw.get("meta_generation", 0)),
            meta_program_blake3=raw.get("meta_program_blake3"),
            meta_kernel_slots_blake3=raw.get("meta_kernel_slots_blake3"),
        )
        expected_sha = state.sealed().state_sha256
        if recorded_sha != expected_sha:
            raise OpenEndedRsiError(
                "E_STATE_TAMPERED",
                f"ChampionState sha256 mismatch: recorded={recorded_sha[:12]} expected={expected_sha[:12]}",
            )
        if verify_files:
            r_sha = sha256_file(Path(state.router_path))
            if r_sha != state.router_sha256:
                raise OpenEndedRsiError(
                    "E_ROUTER_SHA_MISMATCH",
                    f"Router sha256 mismatch for {state.router_path}",
                )
            for anc in state.anchor_suites:
                a_sha = sha256_file(Path(anc.tasks_path))
                if a_sha != anc.tasks_sha256:
                    raise OpenEndedRsiError(
                        "E_ANCHOR_SHA_MISMATCH",
                        f"Anchor suite `{anc.suite_id}` sha256 mismatch",
                    )
        return state


@dataclass(frozen=True)
class AnchorEvalResult:
    suite_id: str
    parent_passes: int
    candidate_passes: int
    paired_wins: int
    paired_losses: int
    total_tasks: int


@dataclass(frozen=True)
class CrossRunPromotionSummary:
    verdict: str  # "PROMOTE" | "HOLD"
    hold_reason: str | None
    frontier_all_5_pass: bool
    anchor_all_pass: bool
    retention_all_pass: bool
    lockbox_ok: bool
    details: dict[str, Any]


def evaluate_cross_run_promotion_gate(
    *,
    frontier_vs_parent: tuple[int, int],
    frontier_vs_g0: tuple[int, int],
    frontier_vs_frozen: tuple[int, int],
    frontier_vs_pl_shuf: tuple[int, int],
    frontier_vs_pl_wrong: tuple[int, int],
    anchor_results: Sequence[AnchorEvalResult],
    ret_coding_losses: int,
    oof_chat_losses: int,
    ood_net_vs_g0: int,
    max_trunc_rate: float,
    think_hits: int,
    lockbox_replay_refused: bool | None = None,
    lockbox_ood_net_vs_g0: int | None = None,
    lockbox_in_family_net_vs_parent: int | None = None,
    alpha: float = 0.05,
) -> CrossRunPromotionSummary:
    """Hard Ratchet gate for Open-Ended Cross-Run RSI (`G_t -> G_{t+1}`)."""
    contrasts = {
        "vs_parent": frontier_vs_parent,
        "vs_g0": frontier_vs_g0,
        "vs_frozen": frontier_vs_frozen,
        "vs_pl_shuf": frontier_vs_pl_shuf,
        "vs_pl_wrong": frontier_vs_pl_wrong,
    }
    p_map: dict[str, float] = {}
    pass_map: dict[str, bool] = {}
    for name, (w, l) in contrasts.items():
        p = exact_one_sided_sign_p(w, l)
        p_map[name] = round(p, 6)
        pass_map[name] = bool(w > l and p < alpha)

    frontier_all_5 = all(pass_map.values())
    instrument_ok = bool(max_trunc_rate <= 0.05 and int(think_hits) == 0)

    failing_anchors: list[str] = []
    for ar in anchor_results:
        if ar.candidate_passes < ar.parent_passes or ar.paired_losses > 1:
            failing_anchors.append(ar.suite_id)
    anchor_all_pass = len(failing_anchors) == 0

    retention_all_pass = bool(
        int(ret_coding_losses) == 0
        and int(oof_chat_losses) <= 1
        and int(ood_net_vs_g0) >= 0
    )

    lockbox_ok = True
    if lockbox_replay_refused is not None:
        lockbox_ok = bool(
            lockbox_replay_refused
            and (lockbox_ood_net_vs_g0 is not None and lockbox_ood_net_vs_g0 >= 0)
            and (lockbox_in_family_net_vs_parent is not None and lockbox_in_family_net_vs_parent >= 0)
        )

    hold_reason: str | None = None
    if not instrument_ok:
        verdict = "HOLD"
        hold_reason = "INSTRUMENT_DEFECT"
    elif not anchor_all_pass or not retention_all_pass:
        verdict = "HOLD"
        hold_reason = "ANCHOR_REGRESSION"
    elif not pass_map["vs_parent"] or not pass_map["vs_g0"]:
        verdict = "HOLD"
        hold_reason = "LOW_FRONTIER_SOLVE"
    elif not pass_map["vs_frozen"]:
        verdict = "HOLD"
        hold_reason = "FROZEN_TIE"
    elif not frontier_all_5:
        verdict = "HOLD"
        hold_reason = "PLACEBO_FAIL"
    elif not lockbox_ok:
        verdict = "HOLD"
        hold_reason = "LOCKBOX_HOLD"
    else:
        verdict = "PROMOTE"

    return CrossRunPromotionSummary(
        verdict=verdict,
        hold_reason=hold_reason,
        frontier_all_5_pass=frontier_all_5,
        anchor_all_pass=anchor_all_pass,
        retention_all_pass=retention_all_pass,
        lockbox_ok=lockbox_ok,
        details={
            "p_values": p_map,
            "contrast_pass": pass_map,
            "failing_anchors": failing_anchors,
            "instrument_ok": instrument_ok,
        },
    )


def bootstrap_champion_state_from_v4_run(
    *,
    v4_ws: Path,
    out_state_path: Path,
    epoch_id: str,
    remote_adapters_base: str,
    exposed_spec_manifests: Sequence[str],
    anchor_suites: Sequence[AnchorSuiteRef],
) -> ChampionState:
    """Promote a verified `v4` (`G0 -> G1 -> G2`) workspace into `ChampionState(generation=2)`."""
    confirm_path = v4_ws / "stage_b_eval_confirm.json"
    if not confirm_path.is_file():
        raise OpenEndedRsiError("E_V4_CONFIRM_MISSING", f"Missing {confirm_path}")
    confirm = json.loads(confirm_path.read_text(encoding="utf-8"))
    if confirm.get("decision") != "PROMOTE" and confirm.get("verdict") != "PROMOTE":
        raise OpenEndedRsiError(
            "E_V4_NOT_PROMOTED",
            f"Cannot bootstrap ChampionState from non-PROMOTE run `{confirm.get('decision') or confirm.get('verdict')}`",
        )
    router_path = v4_ws / "skillbank_g2" / "router.json"
    router_sha = sha256_file(router_path)
    router_raw = json.loads(router_path.read_text(encoding="utf-8"))
    k = int(router_raw["k"])
    adapter_names: Mapping[str, str] = router_raw.get("adapter_names", {})
    by_name: dict[str, list[int]] = {}
    for cid_str, aname in adapter_names.items():
        if str(aname) and str(aname) != "base_model":
            by_name.setdefault(str(aname), []).append(int(cid_str))

    adapters: list[AdapterRecord] = []
    for aname, slots in sorted(by_name.items()):
        sub = "g2" if aname.startswith("g2_") else "g1"
        origin = 2 if sub == "g2" else 1
        parent_a = aname.replace("g2_", "g1_", 1) if sub == "g2" else None
        adapters.append(
            AdapterRecord(
                adapter_name=aname,
                remote_path=f"{remote_adapters_base}/{sub}/{aname}",
                origin_generation=origin,
                parent_adapter=parent_a,
                slot_ids=tuple(sorted(slots)),
                manifest_sha256=router_sha,
            )
        )

    cfg_path = v4_ws / "run_config.json"
    if not cfg_path.is_file():
        cfg_path = v4_ws / "run_cfg.json"
    run_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    base_model_id = str(run_cfg.get("base_model_id", "nemotron-3.5-lightning-30b-a3b-bf16"))
    state = ChampionState(
        generation=2,
        epoch_id=epoch_id,
        parent_state_sha256=None,
        base_model_id=base_model_id,
        router_path=str(router_path),
        router_sha256=router_sha,
        router_k=k,
        adapter_registry=tuple(adapters),
        anchor_suites=tuple(anchor_suites),
        exposed_spec_manifests=tuple(exposed_spec_manifests),
        lockbox_epoch_next=0,
        policy_genome=PolicyGenome(),
        history=(),
    )
    return state.save(out_state_path)
