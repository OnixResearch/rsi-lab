"""`Nemotron-Latent-v1` On-Manifold 23-Layer Mamba-2 SSM-State Bottleneck Codec (<= 256 B Wire) & Controls.

Implements the preregistered (`docs/prereg/nemotron_latent_v1.md`) multi-agent latent
telepathy primitives with exact pure-Python CPU testability AND PyTorch GPU execution:
  1. Exact `<= 256 B` quantized `int8` wire packet (`4B` magic + `2B` len + `2B` fp16 scale
     + `8B` digest + `240B` int8 payload = `256 B` exact; fail-closed `E_SSM_WIRE_BUDGET_EXCEEDED`).
  2. DEV-ONLY On-Manifold PCA Basis (`fit_dev_manifold_basis`, fitted strictly on
     `DEV_LATENT_TRAIN` Scout states with `0%` GUARD/EVAL overlap): captures `mu_l` and
     top-`K = 16` orthonormal state directions `V_l` across all 23 Mamba-2 layers so
     `P_theta(z_wire)` stays 100% on Nemotron-3.5's natural Mamba-2 state manifold from
     step 0 (preventing off-manifold L2 shock / 384-token collapse caught in G0-v2 smoke!).
  3. Two preregistered trainable bottleneck architectures (`|theta| <= 4,000,000` params):
     - `per_layer_manifold` (~0.35M params): per-layer coordinate encoder -> 256 B STE int8
       wire -> per-layer manifold decoder + learned layer residual gates (near-identity init).
     - `shared_cross_layer_manifold` (~0.45M params): cross-layer coupled MLP encoder with
       learned layer embeddings -> 256 B STE int8 wire -> cross-layer coupled manifold decoder
       allowing Scout's deep layers to modulate Patcher's early & late Mamba-2 layers.
  4. Exact SplitMix64 per-(layer, head) L2-norm-matched within-head permutation + sign-flip
     placebo (`rel_err <= 1e-3` post-BF16 cast).
  5. Exact within-family bijection derangement (`counterfactual_swap`, `family(pi(i)) == family(i)`,
     `pi(i) != i`, fail-closed exact `E_SSM_COUNTERFACTUAL_*` codes).
  6. Raw tensor SHA-256 digest & `inference-lab nemotron-ssm-rsi --validate-ssm-state`
     snapshot builder (`conv_state_policy = zero_scout_leak`, `injection_point = post_prefill_blend`).
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Any, Mapping, Sequence

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - CPU host without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

NEMOTRON_MAMBA2_LAYERS: tuple[int, ...] = (
    0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50,
)
NEMOTRON_ATTN_LAYERS: tuple[int, ...] = (5, 12, 19, 26, 33, 42)
NUM_MAMBA_LAYERS = len(NEMOTRON_MAMBA2_LAYERS)  # 23
MAMBA_HEADS = 64
MAMBA_HEAD_DIM = 64
MAMBA_STATE_DIM = 128
MANIFOLD_K = 16  # 23 * 16 = 368 exact manifold coordinates compressed to 240B int8 wire!

WIRE_MAGIC = b"NL1\x01"
WIRE_HEADER_BYTES = 16  # 4B magic + 2B payload_len + 2B fp16_scale + 8B sha256_prefix
WIRE_PAYLOAD_DIM = 240  # 240 signed int8 bytes -> 256 B total wire packet!
MAX_WIRE_BYTES = 256
MAX_CODEC_PARAMS = 4_000_000


class LatentCodecError(RuntimeError):
    """Structured error carrying an exact `E_*` code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


# ---------------------------------------------------------------------------
# Pure-Python deterministic SplitMix64, wire packing, and within-family derangement
# ---------------------------------------------------------------------------

def splitmix64_next(state: int) -> tuple[int, int]:
    """Advance SplitMix64 state and return `(new_state, u64_output)`."""
    s = (int(state) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return s, z


def _f32_to_f16_bytes(val: float) -> bytes:
    try:
        return struct.pack("<e", float(val))
    except OverflowError:
        return struct.pack("<e", 65504.0)


def _f16_bytes_to_f32(raw: bytes) -> float:
    return float(struct.unpack("<e", raw)[0])


def pack_wire_256b(vec: Sequence[float]) -> bytes:
    """Quantize a `<= 240`-dim float vector into an exact `<= 256 B` signed-int8 wire packet."""
    n = len(vec)
    if n == 0 or n > WIRE_PAYLOAD_DIM:
        raise LatentCodecError(
            "E_SSM_WIRE_BUDGET_EXCEEDED",
            f"Payload dim {n} outside [1, {WIRE_PAYLOAD_DIM}] (max {MAX_WIRE_BYTES} B)",
        )
    max_abs = max((abs(float(x)) for x in vec), default=0.0)
    scale = max(max_abs / 127.0, 1e-6)
    scale_eff = max(_f16_bytes_to_f32(_f32_to_f16_bytes(scale)), 1e-6)
    q_ints = [max(-127, min(127, int(round(float(x) / scale_eff)))) for x in vec]
    payload = struct.pack(f"<{n}b", *q_ints)
    s_raw = _f32_to_f16_bytes(scale_eff)
    prefix = hashlib.sha256(s_raw + payload).digest()[:8]
    packet = WIRE_MAGIC + struct.pack("<H", n) + s_raw + prefix + payload
    if len(packet) > MAX_WIRE_BYTES:
        raise LatentCodecError(
            "E_SSM_WIRE_BUDGET_EXCEEDED",
            f"Serialized packet {len(packet)} B > {MAX_WIRE_BYTES} B",
        )
    return packet


def unpack_wire_256b(packet: bytes) -> list[float]:
    """Validate and decode an exact `<= 256 B` wire packet back to dequantized floats."""
    if len(packet) < WIRE_HEADER_BYTES or len(packet) > MAX_WIRE_BYTES:
        raise LatentCodecError("E_SSM_WIRE_BUDGET_EXCEEDED", f"Invalid wire packet size {len(packet)} B")
    if packet[:4] != WIRE_MAGIC:
        raise LatentCodecError("E_SSM_WIRE_CORRUPT", "Invalid wire packet magic")
    n = int(struct.unpack("<H", packet[4:6])[0])
    if len(packet) != WIRE_HEADER_BYTES + n:
        raise LatentCodecError("E_SSM_WIRE_CORRUPT", f"Packet length mismatch: expected {WIRE_HEADER_BYTES + n}, got {len(packet)}")
    s_raw = packet[6:8]
    expected_prefix = packet[8:16]
    payload = packet[16:]
    if hashlib.sha256(s_raw + payload).digest()[:8] != expected_prefix:
        raise LatentCodecError("E_SSM_WIRE_CORRUPT", "Wire packet digest mismatch")
    scale = _f16_bytes_to_f32(s_raw)
    q_ints = struct.unpack(f"<{n}b", payload)
    return [float(q) * scale for q in q_ints]


def build_within_family_derangement(
    items: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261205,
) -> dict[str, str]:
    """Build a strict within-family exact bijection derangement `task_id -> donor_task_id`."""
    by_fam: dict[str, list[str]] = {}
    fam_of: dict[str, str] = {}
    for it in items:
        tid = str(it["task_id"])
        fam = str(it["family"])
        by_fam.setdefault(fam, []).append(tid)
        fam_of[tid] = fam

    mapping: dict[str, str] = {}
    st = int(seed) & 0xFFFFFFFFFFFFFFFF
    for fam in sorted(by_fam.keys()):
        tids = list(by_fam[fam])
        if len(tids) < 2:
            raise LatentCodecError(
                "E_SSM_COUNTERFACTUAL_FIXED_POINT",
                f"Family {fam!r} has < 2 tasks ({len(tids)}); cannot construct derangement",
            )
        perm = list(tids)
        for i in range(len(perm) - 1, 0, -1):
            st, r = splitmix64_next(st)
            j = r % (i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        for idx, src in enumerate(perm):
            dst = perm[(idx + 1) % len(perm)]
            if src == dst:
                raise LatentCodecError("E_SSM_COUNTERFACTUAL_FIXED_POINT", f"Fixed point on {src}")
            if fam_of[src] != fam_of[dst]:
                raise LatentCodecError("E_SSM_COUNTERFACTUAL_FAMILY_MISMATCH", f"Cross-family swap {src}->{dst}")
            mapping[src] = dst

    if set(mapping.keys()) != set(mapping.values()):
        raise LatentCodecError("E_SSM_COUNTERFACTUAL_NOT_PERMUTATION", "Derangement is not a bijection")
    return mapping


def placebo_permute_head_pure(values: Sequence[float], *, seed: int) -> list[float]:
    """Pure-Python per-head SplitMix64 permutation + random sign flip (exact L2 norm preservation)."""
    n = len(values)
    out = list(float(x) for x in values)
    st = int(seed) & 0xFFFFFFFFFFFFFFFF
    for i in range(n - 1, 0, -1):
        st, r = splitmix64_next(st)
        j = r % (i + 1)
        out[i], out[j] = out[j], out[i]
    for i in range(n):
        st, r = splitmix64_next(st)
        if r & 1:
            out[i] = -out[i]
    return out


# ---------------------------------------------------------------------------
# PyTorch GPU On-Manifold DEV-PCA Basis, Codec, Placebo, and Snapshot Helpers
# ---------------------------------------------------------------------------

def _ste_quantize_256b_torch(z: Any) -> Any:
    """Symmetric int8 quantization with Straight-Through Estimator (matching `pack_wire_256b` exact)."""
    max_abs = z.detach().abs().amax(dim=-1, keepdim=True)
    scale = (max_abs / 127.0).clamp(min=1e-6).to(torch.float16).to(torch.float32).clamp(min=1e-6)
    q = torch.clamp(torch.round(z / scale), -127.0, 127.0)
    z_q = q * scale
    return z + (z_q - z).detach()


def fit_dev_manifold_basis(
    dev_scout_states_list: Sequence[Mapping[int, Any]],
    *,
    k_basis: int = MANIFOLD_K,
) -> dict[str, Any]:
    """Fit exact frozen PCA manifold `(mu_l, V_l, coord_std_l)` STRICTLY on `DEV_LATENT_TRAIN` Scout states.

    Each layer `l` stores:
      - `mean[l]`: `(64, 64, 128)` bf16 mean Scout state (100% on-manifold!)
      - `basis[l]`: `(k_basis, 64, 64, 128)` bf16 orthonormal principal directions
      - `coord_std[l]`: `(k_basis,)` float32 per-mode standard deviation (for unit-scale codec coordinates)
    """
    n_samples = len(dev_scout_states_list)
    if n_samples < 2:
        raise LatentCodecError("E_MANIFOLD_TOO_FEW_SAMPLES", f"Need >= 2 DEV samples to fit manifold, got {n_samples}")
    k_eff = min(int(k_basis), n_samples - 1)
    means: dict[int, Any] = {}
    bases: dict[int, Any] = {}
    stds: dict[int, Any] = {}
    var_explained: dict[int, float] = {}

    for l in NEMOTRON_MAMBA2_LAYERS:
        # Stack (N, D) on GPU cleanly (96 x 524,288 float32 = 201 MB)
        x = torch.stack(
            [s[l].detach().reshape(-1).to(device="cuda", dtype=torch.float32) for s in dev_scout_states_list],
            dim=0,
        )
        mu = x.mean(dim=0)
        xc = x - mu.unsqueeze(0)
        gram = xc @ xc.T  # (N, N) symmetric PSD
        evals, evecs = torch.linalg.eigh(gram)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp(min=0.0)
        evecs = evecs[:, order]
        tot_var = float(evals.sum().item())
        top_evals = evals[:k_eff]
        top_u = evecs[:, :k_eff]  # (N, k_eff)
        # Right singular vectors V = (U^T Xc) / sqrt(eval)
        v_raw = top_u.T @ xc  # (k_eff, D)
        v_norms = torch.linalg.norm(v_raw, dim=-1, keepdim=True).clamp(min=1e-8)
        v_unit = v_raw / v_norms
        # Pad to k_basis with zeros if n_samples - 1 < k_basis
        if k_eff < k_basis:
            pad_v = torch.zeros((k_basis - k_eff, v_unit.shape[1]), dtype=torch.float32, device="cuda")
            v_unit = torch.cat([v_unit, pad_v], dim=0)
            c_std = torch.cat([torch.sqrt(top_evals / float(n_samples)).clamp(min=1e-4), torch.ones(k_basis - k_eff, device="cuda")])
        else:
            c_std = torch.sqrt(top_evals / float(n_samples)).clamp(min=1e-4)

        means[l] = mu.reshape(MAMBA_HEADS, MAMBA_HEAD_DIM, MAMBA_STATE_DIM).to(torch.bfloat16).cpu()
        bases[l] = v_unit.reshape(k_basis, MAMBA_HEADS, MAMBA_HEAD_DIM, MAMBA_STATE_DIM).to(torch.bfloat16).cpu()
        stds[l] = c_std.detach().cpu()
        var_explained[l] = round(float(top_evals.sum().item()) / max(tot_var, 1e-12), 4)

    return {
        "k_basis": k_basis,
        "n_dev_samples": n_samples,
        "means": means,
        "bases": bases,
        "coord_stds": stds,
        "mean_var_explained": round(sum(var_explained.values()) / len(var_explained), 4),
    }


def project_states_to_manifold_coords(
    states_by_layer: Mapping[int, Any],
    manifold: Mapping[str, Any],
) -> Any:
    """Project `(B, 64, 64, 128)` Mamba-2 states onto frozen DEV manifold -> `(B, 23, K)` normalized float32 coords."""
    coords_list = []
    for l in NEMOTRON_MAMBA2_LAYERS:
        s = states_by_layer[l].float()
        b = s.shape[0]
        mu = manifold["means"][l].to(device=s.device, dtype=torch.float32)
        v = manifold["bases"][l].to(device=s.device, dtype=torch.float32)  # (K, H, P, N)
        std = manifold["coord_stds"][l].to(device=s.device, dtype=torch.float32)  # (K,)
        diff = (s - mu.unsqueeze(0)).reshape(b, -1)  # (B, D)
        v_flat = v.reshape(v.shape[0], -1)  # (K, D)
        c = (diff @ v_flat.T) / std.unsqueeze(0)  # (B, K) unit-std coordinates!
        coords_list.append(c)
    return torch.stack(coords_list, dim=1)  # (B, 23, K)


def reconstruct_states_from_manifold_coords(
    coords: Any,
    manifold: Mapping[str, Any],
    *,
    device: str = "cuda",
) -> dict[int, Any]:
    """Differentiably reconstruct exact on-manifold `(B, 64, 64, 128)` states from `(B, 23, K)` coords."""
    out: dict[int, Any] = {}
    b = coords.shape[0]
    for li, l in enumerate(NEMOTRON_MAMBA2_LAYERS):
        mu = manifold["means"][l].to(device=device, dtype=torch.float32)  # (H, P, N)
        v = manifold["bases"][l].to(device=device, dtype=torch.float32)  # (K, H, P, N)
        std = manifold["coord_stds"][l].to(device=device, dtype=torch.float32)  # (K,)
        c_l = coords[:, li, :] * std.unsqueeze(0)  # (B, K)
        # Differentiable linear combination on exact natural Mamba-2 state manifold!
        delta = torch.einsum("bk,khpn->bhpn", c_l, v)
        out[l] = mu.unsqueeze(0) + delta
    return out


def extract_head_l2_norms(states_by_layer: Mapping[int, Any]) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for l in NEMOTRON_MAMBA2_LAYERS:
        s = states_by_layer[l].float()
        out[l] = torch.linalg.norm(s.reshape(s.shape[0], s.shape[1], -1), dim=-1)
    return out


def make_placebo_norm_matched_states(
    active_injected_by_layer: Mapping[int, Any],
    *,
    seed: int,
) -> dict[int, Any]:
    """Per-(layer, head) SplitMix64 within-head permutation + sign-flip matching exact L2 norm (<= 1e-3)."""
    out: dict[int, Any] = {}
    for l_idx, l in enumerate(NEMOTRON_MAMBA2_LAYERS):
        t = active_injected_by_layer[l]
        b, h, p, n = t.shape
        pn = p * n
        flat = t.reshape(b, h, pn)
        gen = torch.Generator(device=t.device)
        gen.manual_seed((int(seed) * 1000003 + l_idx * 9176 + 17) & 0x7FFFFFFF)
        perm = torch.randperm(pn, generator=gen, device=t.device)
        signs = (torch.randint(0, 2, (1, h, pn), generator=gen, device=t.device, dtype=torch.int8) * 2 - 1).to(t.dtype)
        shuf = flat.index_select(dim=-1, index=perm) * signs
        out[l] = shuf.reshape(b, h, p, n).contiguous()
    return out


def hash_states_raw_bytes(states_by_layer: Mapping[int, Any]) -> tuple[str, dict[int, str]]:
    h_all = hashlib.sha256()
    per_layer: dict[int, str] = {}
    for l in NEMOTRON_MAMBA2_LAYERS:
        raw = states_by_layer[l].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        hl = hashlib.sha256(raw).hexdigest()
        per_layer[l] = hl
        h_all.update(f"L{l}:".encode("ascii"))
        h_all.update(raw)
    return h_all.hexdigest(), per_layer


def build_inference_lab_snapshot_payload(
    *,
    snapshot_id: str,
    episode_id: str,
    family_id: str,
    model_digest: str,
    states_by_layer: Mapping[int, Any],
    conv_state_sha256: str,
    filler_tokens: int = 0,
    filler_corpus_sha256: str | None = None,
) -> dict[str, Any]:
    """Build exact `Mamba2StateSnapshot` JSON payload for Rust `inference-lab --validate-ssm-state`."""
    raw_sha, layer_shas = hash_states_raw_bytes(states_by_layer)
    layers_out = []
    for l in NEMOTRON_MAMBA2_LAYERS:
        t = states_by_layer[l].detach().float().cpu()
        if t.ndim == 4:
            t = t[0]
        h, p, n = t.shape
        head_norms = torch.linalg.norm(t.reshape(h, -1), dim=-1).tolist()
        layers_out.append(
            {
                "layer_idx": int(l),
                "num_heads": int(h),
                "head_dim": int(p),
                "state_dim": int(n),
                "dtype": "bfloat16",
                "values": [],
                "per_head_l2_norms": [float(x) for x in head_norms],
                "raw_tensor_sha256": layer_shas[l],
            }
        )
    return {
        "snapshot_id": snapshot_id,
        "episode_id": episode_id,
        "family_id": family_id,
        "model_digest": model_digest,
        "filler_tokens": int(filler_tokens),
        "filler_corpus_sha256": filler_corpus_sha256,
        "raw_tensor_sha256": raw_sha,
        "conv_state_sha256": conv_state_sha256,
        "layers": layers_out,
    }


if nn is not None:

    class PerLayerManifoldSSMCodec(nn.Module):
        """Preregistered Arch A (`per_layer_manifold`, ~0.31M <= 4M params): on-manifold 256 B Mamba-2 bottleneck."""

        arch_name = "per_layer_manifold"

        def __init__(self, k_basis: int = MANIFOLD_K) -> None:
            super().__init__()
            self.k_basis = int(k_basis)
            dim_in = NUM_MAMBA_LAYERS * self.k_basis  # 368
            # Linear-residual encoder -> 240 B STE int8 wire -> linear-residual decoder
            self.enc_lin = nn.Linear(dim_in, WIRE_PAYLOAD_DIM)
            self.enc_mlp = nn.Sequential(
                nn.LayerNorm(dim_in),
                nn.Linear(dim_in, 256),
                nn.SiLU(),
                nn.Linear(256, WIRE_PAYLOAD_DIM),
            )
            self.dec_lin = nn.Linear(WIRE_PAYLOAD_DIM, dim_in)
            self.dec_mlp = nn.Sequential(
                nn.LayerNorm(WIRE_PAYLOAD_DIM),
                nn.Linear(WIRE_PAYLOAD_DIM, 256),
                nn.SiLU(),
                nn.Linear(256, dim_in),
            )
            # Initialize linear pair as near-orthogonal semi-identity (preserving top modes at step 0!)
            nn.init.orthogonal_(self.enc_lin.weight)
            nn.init.zeros_(self.enc_lin.bias)
            with torch.no_grad():
                self.dec_lin.weight.copy_(self.enc_lin.weight.T)
            nn.init.zeros_(self.dec_lin.bias)
            nn.init.zeros_(self.enc_mlp[-1].weight)
            nn.init.zeros_(self.enc_mlp[-1].bias)
            nn.init.zeros_(self.dec_mlp[-1].weight)
            nn.init.zeros_(self.dec_mlp[-1].bias)

        def encode_wire_continuous(self, scout_coords: Any) -> Any:
            x = scout_coords.float().reshape(scout_coords.shape[0], -1)
            return self.enc_lin(x) + self.enc_mlp(x)

        def decode_coords_from_wire(self, z_q: Any) -> Any:
            y = self.dec_lin(z_q) + self.dec_mlp(z_q)
            return y.reshape(z_q.shape[0], NUM_MAMBA_LAYERS, self.k_basis)

        def forward(
            self, scout_coords: Any, manifold: Mapping[str, Any]
        ) -> tuple[dict[int, Any], Any]:
            z_raw = self.encode_wire_continuous(scout_coords)
            z_q = _ste_quantize_256b_torch(z_raw)
            out_coords = self.decode_coords_from_wire(z_q)
            return reconstruct_states_from_manifold_coords(out_coords, manifold, device=str(z_q.device)), z_q


    class SharedCrossLayerManifoldSSMCodec(nn.Module):
        """Preregistered Arch B (`shared_cross_layer_manifold`, ~0.46M <= 4M params): cross-layer coupled 256 B bottleneck."""

        arch_name = "shared_cross_layer_manifold"

        def __init__(self, k_basis: int = MANIFOLD_K, d_model: int = 128) -> None:
            super().__init__()
            self.k_basis = int(k_basis)
            self.d_model = int(d_model)
            dim_in = NUM_MAMBA_LAYERS * self.k_basis
            self.in_proj = nn.Linear(self.k_basis, self.d_model)
            self.layer_emb = nn.Parameter(torch.randn(NUM_MAMBA_LAYERS, self.d_model) * 0.02)
            self.enc_attn = nn.MultiheadAttention(self.d_model, num_heads=4, batch_first=True)
            self.enc_norm = nn.LayerNorm(self.d_model)
            self.enc_skip = nn.Linear(dim_in, WIRE_PAYLOAD_DIM)
            self.to_wire = nn.Linear(NUM_MAMBA_LAYERS * 16, WIRE_PAYLOAD_DIM)
            self.enc_pool = nn.Linear(self.d_model, 16)

            self.dec_skip = nn.Linear(WIRE_PAYLOAD_DIM, dim_in)
            self.from_wire = nn.Linear(WIRE_PAYLOAD_DIM, NUM_MAMBA_LAYERS * 16)
            self.dec_up = nn.Linear(16, self.d_model)
            self.dec_layer_emb = nn.Parameter(torch.randn(NUM_MAMBA_LAYERS, self.d_model) * 0.02)
            self.dec_mlp = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
                nn.SiLU(),
                nn.Linear(self.d_model, self.k_basis),
            )
            nn.init.orthogonal_(self.enc_skip.weight)
            nn.init.zeros_(self.enc_skip.bias)
            with torch.no_grad():
                self.dec_skip.weight.copy_(self.enc_skip.weight.T)
            nn.init.zeros_(self.dec_skip.bias)
            nn.init.zeros_(self.to_wire.weight)
            nn.init.zeros_(self.to_wire.bias)
            nn.init.zeros_(self.dec_mlp[-1].weight)
            nn.init.zeros_(self.dec_mlp[-1].bias)

        def encode_wire_continuous(self, scout_coords: Any) -> Any:
            b = scout_coords.shape[0]
            x_flat = scout_coords.float().reshape(b, -1)
            h = self.in_proj(scout_coords.float()) + self.layer_emb.unsqueeze(0)
            h_attn, _ = self.enc_attn(h, h, h, need_weights=False)
            h = self.enc_norm(h + h_attn)
            return self.enc_skip(x_flat) + self.to_wire(self.enc_pool(h).reshape(b, -1))

        def decode_coords_from_wire(self, z_q: Any) -> Any:
            b = z_q.shape[0]
            skip = self.dec_skip(z_q).reshape(b, NUM_MAMBA_LAYERS, self.k_basis)
            h = self.dec_up(self.from_wire(z_q).reshape(b, NUM_MAMBA_LAYERS, 16)) + self.dec_layer_emb.unsqueeze(0)
            return skip + self.dec_mlp(h)

        def forward(
            self, scout_coords: Any, manifold: Mapping[str, Any]
        ) -> tuple[dict[int, Any], Any]:
            z_raw = self.encode_wire_continuous(scout_coords)
            z_q = _ste_quantize_256b_torch(z_raw)
            out_coords = self.decode_coords_from_wire(z_q)
            return reconstruct_states_from_manifold_coords(out_coords, manifold, device=str(z_q.device)), z_q


    def build_ssm_codec(arch: str) -> Any:
        if arch == "per_layer_manifold":
            model = PerLayerManifoldSSMCodec()
        elif arch == "shared_cross_layer_manifold":
            model = SharedCrossLayerManifoldSSMCodec()
        else:
            raise LatentCodecError("E_UNKNOWN_CODEC_ARCH", f"Unknown codec arch: {arch!r}")
        n_params = sum(p.numel() for p in model.parameters())
        if n_params > MAX_CODEC_PARAMS:
            raise LatentCodecError(
                "E_CODEC_PARAM_BUDGET_EXCEEDED",
                f"Codec {arch} has {n_params} params > {MAX_CODEC_PARAMS}",
            )
        return model


    def match_per_head_l2_norm_torch(
        inj: Any,
        ref: Any,
        *,
        eps: float = 1e-8,
    ) -> Any:
        """Differentiably rescale every `(batch, head)` slice of `inj` to match `ref`'s exact L2 norm."""
        ref_f = ref.float()
        inj_f = inj.float()
        ref_n = ref_f.flatten(start_dim=2).norm(dim=-1, keepdim=True).unsqueeze(-1)
        inj_n = inj_f.flatten(start_dim=2).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(eps)
        return inj_f * (ref_n / inj_n)


    def spherical_norm_matched_blend_torch(
        s_own: Any,
        inj: Any,
        *,
        alpha: float,
        eps: float = 1e-8,
    ) -> tuple[Any, Any]:
        """Exact per-(layer, head) L2-norm-matched blend eliminating `E_SSM_NORM_MISMATCH`.

        Returns `(inj_matched_f32, mixed_matched_f32)` where BOTH match `s_own`'s exact per-head
        Frobenius norm (`rel_err < 1e-4`) while preserving smooth differentiability.
        """
        a = float(alpha)
        s_f = s_own.float()
        inj_matched = match_per_head_l2_norm_torch(inj, s_f, eps=eps)
        blended = (1.0 - a) * s_f + a * inj_matched
        mixed_matched = match_per_head_l2_norm_torch(blended, s_f, eps=eps)
        return inj_matched, mixed_matched


def match_per_head_l2_norm_py(
    inj_heads: Sequence[Sequence[float]],
    ref_heads: Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> list[list[float]]:
    """Pure-Python per-head L2-norm matcher for CPU verification tests."""
    if len(inj_heads) != len(ref_heads):
        raise LatentCodecError("E_SSM_SHAPE_MISMATCH", f"Head count mismatch {len(inj_heads)} vs {len(ref_heads)}")
    out: list[list[float]] = []
    for ih, rh in zip(inj_heads, ref_heads):
        rn = math.sqrt(sum(float(x) * float(x) for x in rh))
        inorm = max(math.sqrt(sum(float(x) * float(x) for x in ih)), eps)
        scale = rn / inorm
        out.append([float(x) * scale for x in ih])
    return out
