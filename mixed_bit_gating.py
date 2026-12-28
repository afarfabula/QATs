"""Differentiable multi-bit mixed-precision gating for OFQ QAT.

Supports two granularities:
- "submodule" (legacy 24-dim): shared W=A gate per blocks.{i}.attn / blocks.{i}.mlp
- "op96" (96-dim operator-level W/A decoupled): 8 independent gates per block
  (qkv_w, qkv_a, proj_w, proj_a, fc1_w, fc1_a, fc2_w, fc2_a) x 12 blocks = 96 gates,
  with exact differentiable triple-budget constraints:
    - Full-Block BitOPs (Linear + QK^T + Attn*V MatMuls) <= target_bitops (1.00x W2A2)
    - Linear BitOPs <= target_bitops (1.00x W2A2)
    - Param-weighted Weight AvgBit <= target_wbits (2.00)
    - MAC-weighted & Linear-weighted Activation AvgBit <= target_abits (2.00)
    - Optional lower anti-collapse floor (e.g. FullBitOPs >= 0.97x) and gate entropy reg
    - Smooth per-step exponential temperature annealing (eliminating st_hard shock/oscillation)
  plus exact discrete triple-budget projection at freeze time and static JSON loading.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

CANDIDATE_BITS: Tuple[int, ...] = (0, 2, 3)
EFFECTIVE_BITS: Tuple[float, ...] = (math.log2(3.0), 2.0, 3.0)
BIT_LABELS: Tuple[str, ...] = ("T", "2", "3")

OP96_SLOTS: Tuple[Tuple[str, str, str], ...] = (
    ("qkv_w", "qkv", "weight"),
    ("qkv_a", "qkv", "act"),
    ("proj_w", "proj", "weight"),
    ("proj_a", "proj", "act"),
    ("fc1_w", "fc1", "weight"),
    ("fc1_a", "fc1", "act"),
    ("fc2_w", "fc2", "weight"),
    ("fc2_a", "fc2", "act"),
)

OP108_SLOTS: Tuple[Tuple[str, str, str], ...] = (
    ("qkv_w", "qkv", "weight"),
    ("qkv_a", "qkv", "act"),
    ("attn_mm_a", "attn_mm", "act"),
    ("proj_w", "proj", "weight"),
    ("proj_a", "proj", "act"),
    ("fc1_w", "fc1", "weight"),
    ("fc1_a", "fc1", "act"),
    ("fc2_w", "fc2", "weight"),
    ("fc2_a", "fc2", "act"),
)

WEIGHT_QUANT_ATTRS: Tuple[str, ...] = ("statsq_fn", "qk_quant", "v_quant", "lsqw_fn")
ACT_QUANT_ATTRS: Tuple[str, ...] = (
    "input_quant_fn",
    "quan_a_qkx_fn",
    "quan_a_v_fn",
    "quan_a_softmax_fn",
    "quan_a_q_fn",
    "quan_a_k_fn",
)
SUPPORTED_QUANT_CLASSES = {
    "StatsQuantizer",
    "LsqQuantizer",
    "LsqQuantizer4v",
    "LsqQuantizerWeight",
}


def parse_candidate_bits(
    spec: Optional[object],
) -> Tuple[Tuple[int, ...], Tuple[float, ...], Tuple[str, ...]]:
    """Parse mixed-bit candidate specification into (bits, effective_bits, labels).

    Supports integer bits >= 1 (e.g. 1, 2, 3, 4) and ternary ('T' or '0', log2(3) bits).
    """
    if spec is None:
        return CANDIDATE_BITS, EFFECTIVE_BITS, BIT_LABELS
    if isinstance(spec, str):
        raw_items = [item.strip() for item in spec.split(",") if item.strip()]
        if not raw_items:
            return CANDIDATE_BITS, EFFECTIVE_BITS, BIT_LABELS
    else:
        raw_items = [str(item).strip() for item in spec if str(item).strip()]
        if not raw_items:
            return CANDIDATE_BITS, EFFECTIVE_BITS, BIT_LABELS

    cand_bits: List[int] = []
    eff_bits: List[float] = []
    labels: List[str] = []
    for tok in raw_items:
        if tok.upper() == "T" or tok == "0":
            cand_bits.append(0)
            eff_bits.append(math.log2(3.0))
            labels.append("T")
        else:
            b = int(tok)
            if b < 1:
                raise ValueError(f"Mixed-bit candidate integer must be >= 1 or T/0, got {tok!r}")
            cand_bits.append(b)
            eff_bits.append(float(b))
            labels.append(str(b))

    if len(cand_bits) < 2:
        raise ValueError(f"Mixed-bit candidates must contain at least 2 entries, got {spec!r}")
    if any(eff_bits[i] >= eff_bits[i + 1] for i in range(len(eff_bits) - 1)):
        raise ValueError(f"Mixed-bit candidates must be strictly ascending in bit-width, got {spec!r}")
    return tuple(cand_bits), tuple(eff_bits), tuple(labels)


def bit_to_effective(bit: int) -> float:
    return math.log2(3.0) if int(bit) == 0 else float(int(bit))


def bit_to_label(bit: int) -> str:
    return "T" if int(bit) == 0 else str(int(bit))


def maybe_unwrap_ddp(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _depth_block_name(module_name: str) -> Optional[str]:
    for suffix in (".attn", ".mlp"):
        if module_name.endswith(suffix):
            return module_name[: -len(suffix)]
    return None


def _natural_sort_key(name: str) -> Tuple[Tuple[int, object], ...]:
    import re

    tokens = []
    for part in re.split(r"(\d+)", str(name)):
        if not part:
            continue
        tokens.append((0, int(part)) if part.isdigit() else (1, part))
    return tuple(tokens)


def _clone_quantizer_for_bit(orig_q: nn.Module, bit: int) -> nn.Module:
    cls_name = type(orig_q).__name__
    if cls_name == "StatsQuantizer":
        device = orig_q.clip_val.device if hasattr(orig_q, "clip_val") else torch.device("cpu")
        cloned = type(orig_q)(num_bits=int(bit), clip_learnable=False).to(device)
        if hasattr(orig_q, "aoq_scale_ratio"):
            cloned.aoq_scale_ratio = float(orig_q.aoq_scale_ratio)
        return cloned
    if cls_name in {"LsqQuantizer", "LsqQuantizer4v", "LsqQuantizerWeight"}:
        cloned = type(orig_q)(
            bit=int(bit),
            all_positive=bool(getattr(orig_q, "all_positive", False)),
            per_channel=bool(getattr(orig_q, "per_channel", True)),
            learnable=bool(getattr(orig_q, "learnable", True)),
        )
        return cloned
    raise TypeError(f"Unsupported quantizer class for MultiBitGatedQuantizer: {cls_name}")


class MixedBitGateParam(nn.Module):
    """Lightweight owner module holding a single gate logit vector `mixed_bit_alpha`."""

    def __init__(
        self,
        init_logits: Sequence[float],
        module_name: str,
        block_name: str,
        block_idx: int,
        op_name: str,
        role: str,
        param_weight: float,
        mac_weight: float,
        attn_mm_macs: float,
        cand_bits: Tuple[int, ...],
        eff_bits: Tuple[float, ...],
        labels: Tuple[str, ...],
    ) -> None:
        super().__init__()
        self.mixed_bit_alpha = nn.Parameter(torch.tensor(tuple(float(v) for v in init_logits), dtype=torch.float32))
        self._mixed_bit_module_name = str(module_name)
        self._mixed_bit_block_name = str(block_name)
        self._mixed_bit_block_idx = int(block_idx)
        self._mixed_bit_op_name = str(op_name)
        self._mixed_bit_role = str(role)
        self._mixed_bit_param_weight = float(param_weight)
        self._mixed_bit_mac_weight = float(mac_weight)
        self._mixed_bit_attn_mm_macs = float(attn_mm_macs)
        self._mixed_bit_candidate_bits = tuple(cand_bits)
        self._mixed_bit_effective_bits = tuple(eff_bits)
        self._mixed_bit_labels = tuple(labels)
        self._mixed_bit_forward_id: int = 0
        self._cached_forward_id: int = -1
        self._cached_probs: Optional[torch.Tensor] = None

    def reset_forward_cache(self) -> None:
        self._mixed_bit_forward_id += 1
        self._cached_probs = None

    def sample_gate_probs(
        self,
        tau: float,
        use_hard: bool,
        use_gumbel: bool,
        gate_active: bool,
        training: bool,
        eval_use_argmax: bool,
        num_branches: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        alpha = self.mixed_bit_alpha
        if not training:
            if eval_use_argmax or use_hard:
                idx = int(alpha.detach().argmax().item())
                return F.one_hot(
                    torch.tensor(idx, device=alpha.device), num_classes=num_branches
                ).to(dtype=dtype)
            return F.softmax(alpha.detach() / max(float(tau), 1e-4), dim=0).to(dtype=dtype)

        if (
            self._mixed_bit_forward_id > 0
            and self._cached_forward_id == self._mixed_bit_forward_id
            and self._cached_probs is not None
            and self._cached_probs.device == alpha.device
        ):
            return self._cached_probs.to(dtype=dtype)

        alpha_eff = alpha if gate_active else alpha.detach()
        ftau = max(float(tau), 1e-4)
        if use_gumbel:
            g = -torch.empty_like(alpha_eff).exponential_().clamp_min(1e-12).log()
            y_soft = F.softmax((alpha_eff + g) / ftau, dim=0)
            if use_hard:
                idx = y_soft.detach().argmax()
                y_hard = F.one_hot(idx, num_classes=num_branches).to(dtype=y_soft.dtype)
                probs = (y_hard - y_soft).detach() + y_soft
            else:
                probs = y_soft
        else:
            y_soft = F.softmax(alpha_eff / ftau, dim=0)
            if use_hard:
                idx = alpha_eff.detach().argmax()
                y_hard = F.one_hot(idx, num_classes=num_branches).to(dtype=y_soft.dtype)
                probs = (y_hard - y_soft).detach() + y_soft
            else:
                probs = y_soft

        if self._mixed_bit_forward_id > 0:
            self._cached_forward_id = self._mixed_bit_forward_id
            self._cached_probs = probs
        return probs.to(dtype=dtype)


class MultiBitGatedQuantizer(nn.Module):
    """Wraps candidate-bit quantizer branches with tensor-level continuous/Gumbel-ST/ST-hard gating."""

    def __init__(
        self,
        branches: Sequence[nn.Module],
        gate_owner: nn.Module,
        module_name: str,
        is_weight: bool,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList(list(branches))
        # Store gate_owner outside nn.Module._modules to avoid module cycle while preserving deepcopy memoization.
        object.__setattr__(self, "_gate_owner", gate_owner)
        self.module_name = str(module_name)
        self.is_weight = bool(is_weight)
        self.gate_active: bool = False
        self.tau: float = 1.5
        self.use_hard: bool = False
        self.use_gumbel: bool = False
        self.frozen_idx: Optional[int] = None
        self.eval_use_argmax: bool = False

    def _gate_probs(self, dtype: torch.dtype) -> torch.Tensor:
        owner = self._gate_owner
        if hasattr(owner, "sample_gate_probs"):
            return owner.sample_gate_probs(
                tau=self.tau,
                use_hard=self.use_hard,
                use_gumbel=self.use_gumbel,
                gate_active=self.gate_active,
                training=self.training,
                eval_use_argmax=self.eval_use_argmax,
                num_branches=len(self.branches),
                dtype=dtype,
            )
        alpha = owner.mixed_bit_alpha
        if not self.gate_active:
            alpha = alpha.detach()
        if not self.training:
            if self.eval_use_argmax or self.use_hard:
                idx = int(alpha.detach().argmax().item())
                return F.one_hot(
                    torch.tensor(idx, device=alpha.device), num_classes=len(self.branches)
                ).to(dtype=dtype)
            return F.softmax(alpha.detach() / max(float(self.tau), 1e-4), dim=0).to(dtype=dtype)

        y_soft = F.softmax(alpha / max(float(self.tau), 1e-4), dim=0)
        if self.use_hard:
            idx = alpha.detach().argmax()
            y_hard = F.one_hot(idx, num_classes=len(self.branches)).to(dtype=y_soft.dtype)
            probs = (y_hard - y_soft).detach() + y_soft
        else:
            probs = y_soft
        return probs.to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.frozen_idx is not None:
            return self.branches[int(self.frozen_idx)](x)
        if not self.training and (self.eval_use_argmax or self.use_hard):
            idx = int(self._gate_owner.mixed_bit_alpha.detach().argmax().item())
            return self.branches[idx](x)

        outs = [branch(x) for branch in self.branches]
        probs = self._gate_probs(outs[0].dtype)
        mixed = probs[0] * outs[0]
        for idx in range(1, len(outs)):
            mixed = mixed + probs[idx] * outs[idx]
        return mixed


def _compute_submodule_param_weight(owner: nn.Module) -> float:
    total = 0
    for mod in owner.modules():
        if isinstance(mod, nn.Linear):
            weight = getattr(mod, "weight", None)
            if torch.is_tensor(weight):
                total += int(weight.numel())
    return float(max(1, total))


def _infer_seq_len(root: nn.Module, fallback: int = 198) -> int:
    pos_embed = getattr(root, "pos_embed", None)
    if torch.is_tensor(pos_embed) and pos_embed.ndim == 3 and pos_embed.shape[1] > 0:
        return int(pos_embed.shape[1])
    return int(fallback)


def _discover_block_names(root: nn.Module, runtime_args: Optional[SimpleNamespace] = None) -> List[str]:
    qmodules = getattr(runtime_args, "qmodules", ()) if runtime_args is not None else ()
    block_set = set()
    for name in qmodules:
        bname = _depth_block_name(str(name))
        if bname is not None:
            block_set.add(bname)
    if not block_set and hasattr(root, "blocks") and isinstance(root.blocks, nn.ModuleList):
        for i in range(len(root.blocks)):
            block_set.add(f"blocks.{i}")
    return sorted(block_set, key=_natural_sort_key)


def _slots_for_granularity(granularity: str) -> Tuple[Tuple[str, str, str], ...]:
    return OP108_SLOTS if granularity == "op108" else OP96_SLOTS


def _collect_block_op_targets(
    block: nn.Module, block_name: str, granularity: str = "op96"
) -> Tuple[Dict[str, List[Tuple[nn.Module, str]]], Dict[str, int], int]:
    """Collect exact (parent_module, attr_name) quantizer targets & param counts for op96 (8 slots) or op108 (9 slots)."""
    attn = block.attn
    mlp = block.mlp

    slots = _slots_for_granularity(granularity)
    targets: Dict[str, List[Tuple[nn.Module, str]]] = {slot: [] for slot, _, _ in slots}
    op_params: Dict[str, int] = {}
    mm_slot = "attn_mm_a" if granularity == "op108" else "qkv_a"

    if hasattr(attn, "qk_quant") or hasattr(attn, "v_quant"):
        for attr in ("qk_quant", "v_quant"):
            if getattr(attn, attr, None) is not None:
                targets["qkv_w"].append((attn, attr))
        qkv_p = 0
        for sub_name in ("q", "k", "v"):
            sub = getattr(attn, sub_name, None)
            if sub is not None and hasattr(sub, "weight") and torch.is_tensor(sub.weight):
                qkv_p += int(sub.weight.numel())
        op_params["qkv"] = max(1, qkv_p)
        qx = getattr(attn, "quant_x_4_qkv", None)
        if qx is not None and getattr(qx, "input_quant_fn", None) is not None:
            targets["qkv_a"].append((qx, "input_quant_fn"))
        for attr in ("quan_a_qkx_fn", "quan_a_v_fn", "quan_a_softmax_fn"):
            if getattr(attn, attr, None) is not None:
                targets[mm_slot].append((attn, attr))
    elif hasattr(attn, "qkv"):
        for attr in ("statsq_fn", "lsqw_fn"):
            if getattr(attn.qkv, attr, None) is not None:
                targets["qkv_w"].append((attn.qkv, attr))
        op_params["qkv"] = int(attn.qkv.weight.numel())
        if getattr(attn.qkv, "input_quant_fn", None) is not None:
            targets["qkv_a"].append((attn.qkv, "input_quant_fn"))
        for attr in ("quan_a_q_fn", "quan_a_k_fn", "quan_a_v_fn", "quan_a_softmax_fn"):
            if getattr(attn, attr, None) is not None:
                targets[mm_slot].append((attn, attr))
    else:
        raise ValueError(f"Unsupported attention module structure in {block_name}.attn: {type(attn).__name__}")

    for attr in ("statsq_fn", "lsqw_fn"):
        if getattr(attn.proj, attr, None) is not None:
            targets["proj_w"].append((attn.proj, attr))
    if getattr(attn.proj, "input_quant_fn", None) is not None:
        targets["proj_a"].append((attn.proj, "input_quant_fn"))
    op_params["proj"] = int(attn.proj.weight.numel())
    embed_dim = int(attn.proj.in_features)

    for attr in ("statsq_fn", "lsqw_fn"):
        if getattr(mlp.fc1, attr, None) is not None:
            targets["fc1_w"].append((mlp.fc1, attr))
    if getattr(mlp.fc1, "input_quant_fn", None) is not None:
        targets["fc1_a"].append((mlp.fc1, "input_quant_fn"))
    op_params["fc1"] = int(mlp.fc1.weight.numel())

    for attr in ("statsq_fn", "lsqw_fn"):
        if getattr(mlp.fc2, attr, None) is not None:
            targets["fc2_w"].append((mlp.fc2, attr))
    if getattr(mlp.fc2, "input_quant_fn", None) is not None:
        targets["fc2_a"].append((mlp.fc2, "input_quant_fn"))
    op_params["fc2"] = int(mlp.fc2.weight.numel())
    op_params["attn_mm"] = 0

    for slot, items in targets.items():
        if not items:
            raise ValueError(f"No quantizers found for {granularity} slot {block_name}.{slot}")
    return targets, op_params, embed_dim


def _collect_block_op96_targets(
    block: nn.Module, block_name: str
) -> Tuple[Dict[str, List[Tuple[nn.Module, str]]], Dict[str, int], int]:
    return _collect_block_op_targets(block, block_name, granularity="op96")


def _build_block_ops_spec(
    root: nn.Module, block_names: Sequence[str], granularity: str = "op96"
) -> List[Dict[str, Any]]:
    seq_len = _infer_seq_len(root)
    block_ops: List[Dict[str, Any]] = []
    for b_idx, block_name in enumerate(block_names):
        block = root.get_submodule(block_name)
        _, op_params, embed_dim = _collect_block_op_targets(block, block_name, granularity=granularity)
        attn_mm_macs = float(2 * seq_len * seq_len * embed_dim)
        ops_info = {}
        for op_name in ("qkv", "proj", "fc1", "fc2"):
            params = float(op_params[op_name])
            ops_info[op_name] = {
                "params": params,
                "macs": float(seq_len) * params,
                "w_gate_name": f"{block_name}.{op_name}_w",
                "a_gate_name": f"{block_name}.{op_name}_a",
            }
        block_ops.append(
            {
                "block_idx": b_idx,
                "block_name": block_name,
                "embed_dim": embed_dim,
                "seq_len": seq_len,
                "attn_mm_macs": attn_mm_macs,
                "attn_mm_a_gate_name": f"{block_name}.attn_mm_a" if granularity == "op108" else f"{block_name}.qkv_a",
                "ops": ops_info,
            }
        )
    return block_ops


def _register_mixed_bit_forward_pre_hook(root: nn.Module) -> None:
    if getattr(root, "_mixed_bit_pre_hook_registered", False):
        return

    def _pre_hook(mod: nn.Module, _inputs: Tuple[Any, ...]) -> None:
        for sub in mod.modules():
            if isinstance(sub, MixedBitGateParam):
                sub.reset_forward_cache()

    root.register_forward_pre_hook(_pre_hook)
    root._mixed_bit_pre_hook_registered = True


def _install_mixed_bit_gating_op(
    model: nn.Module, runtime_args: SimpleNamespace, granularity: str = "op96"
) -> int:
    root = maybe_unwrap_ddp(model)
    base_cand_spec = getattr(runtime_args, "mixed_bit_candidates", "1,2,3")
    w_cand_spec = getattr(runtime_args, "mixed_bit_weight_candidates", None) or base_cand_spec
    a_cand_spec = getattr(runtime_args, "mixed_bit_act_candidates", None) or base_cand_spec

    w_cand_bits, w_eff_bits, w_labels = parse_candidate_bits(w_cand_spec)
    a_cand_bits, a_eff_bits, a_labels = parse_candidate_bits(a_cand_spec)

    base_init = tuple(float(v) for v in getattr(runtime_args, "mixed_bit_init_logits", (0.0, 1.5, 0.0)))
    w_init = tuple(float(v) for v in (getattr(runtime_args, "mixed_bit_weight_init_logits", None) or base_init))
    a_init = tuple(float(v) for v in (getattr(runtime_args, "mixed_bit_act_init_logits", None) or base_init))
    if len(w_init) != len(w_cand_bits):
        raise ValueError(f"weight init_logits length {len(w_init)} != weight candidates {w_cand_bits}")
    if len(a_init) != len(a_cand_bits):
        raise ValueError(f"act init_logits length {len(a_init)} != act candidates {a_cand_bits}")

    block_names = _discover_block_names(root, runtime_args)
    if not block_names:
        raise ValueError(f"No transformer blocks found for {granularity} mixed-bit gating")

    seq_len = _infer_seq_len(root)
    installed = 0
    gate_entries: List[Tuple[str, float]] = []
    block_ops: List[Dict[str, Any]] = []
    slots = _slots_for_granularity(granularity)

    for b_idx, block_name in enumerate(block_names):
        block = root.get_submodule(block_name)
        targets, op_params, embed_dim = _collect_block_op_targets(block, block_name, granularity=granularity)
        attn_mm_macs = float(2 * seq_len * seq_len * embed_dim)

        gate_dict = getattr(block, "mixed_bit_gates", None)
        if not isinstance(gate_dict, nn.ModuleDict):
            gate_dict = nn.ModuleDict()
            block.mixed_bit_gates = gate_dict

        ops_info = {}
        for op_name in ("qkv", "proj", "fc1", "fc2"):
            params = float(op_params[op_name])
            ops_info[op_name] = {
                "params": params,
                "macs": float(seq_len) * params,
                "w_gate_name": f"{block_name}.{op_name}_w",
                "a_gate_name": f"{block_name}.{op_name}_a",
            }
        block_ops.append(
            {
                "block_idx": b_idx,
                "block_name": block_name,
                "embed_dim": embed_dim,
                "seq_len": seq_len,
                "attn_mm_macs": attn_mm_macs,
                "attn_mm_a_gate_name": f"{block_name}.attn_mm_a" if granularity == "op108" else f"{block_name}.qkv_a",
                "ops": ops_info,
            }
        )

        for slot, op_name, role in slots:
            is_weight = role == "weight"
            cand_bits = w_cand_bits if is_weight else a_cand_bits
            eff_bits = w_eff_bits if is_weight else a_eff_bits
            labels = w_labels if is_weight else a_labels
            init_logits = w_init if is_weight else a_init
            gate_name = f"{block_name}.{slot}"
            params = float(op_params.get(op_name, 0))
            lin_macs = float(seq_len) * params
            if granularity == "op108":
                mm_macs = attn_mm_macs if slot == "attn_mm_a" else 0.0
            else:
                mm_macs = attn_mm_macs if slot == "qkv_a" else 0.0

            if slot not in gate_dict:
                gate_dict[slot] = MixedBitGateParam(
                    init_logits=init_logits,
                    module_name=gate_name,
                    block_name=block_name,
                    block_idx=b_idx,
                    op_name=op_name,
                    role=role,
                    param_weight=params,
                    mac_weight=lin_macs + mm_macs,
                    attn_mm_macs=mm_macs,
                    cand_bits=cand_bits,
                    eff_bits=eff_bits,
                    labels=labels,
                )
            owner = gate_dict[slot]
            gate_entries.append((gate_name, params if params > 0 else mm_macs))

            for parent_mod, attr in targets[slot]:
                orig_q = getattr(parent_mod, attr, None)
                if orig_q is None or isinstance(orig_q, MultiBitGatedQuantizer):
                    continue
                branches = [_clone_quantizer_for_bit(orig_q, b) for b in cand_bits]
                wrapper = MultiBitGatedQuantizer(branches, owner, gate_name, is_weight=is_weight)
                setattr(parent_mod, attr, wrapper)
                installed += 1

        for sub_name, sub_mod in list(block.attn.named_modules()) + list(block.mlp.named_modules()):
            if type(sub_mod).__name__ in SUPPORTED_QUANT_CLASSES:
                if ".branches." not in sub_name:
                    raise RuntimeError(
                        f"Unwrapped quantizer {block_name}: {sub_name} ({type(sub_mod).__name__}) in {granularity} mode"
                    )

    _register_mixed_bit_forward_pre_hook(root)
    root._mixed_bit_granularity = granularity
    root._mixed_bit_block_ops = block_ops
    runtime_args._mixed_bit_granularity = granularity
    runtime_args._mixed_bit_block_ops = block_ops
    runtime_args._mixed_bit_candidate_bits = w_cand_bits
    runtime_args._mixed_bit_effective_bits = w_eff_bits
    runtime_args._mixed_bit_labels = w_labels
    runtime_args._mixed_bit_weight_candidate_bits = w_cand_bits
    runtime_args._mixed_bit_act_candidate_bits = a_cand_bits
    runtime_args._mixed_bit_gate_entries = gate_entries
    runtime_args._mixed_bit_frozen = False
    return installed


def _install_mixed_bit_gating_op96(model: nn.Module, runtime_args: SimpleNamespace) -> int:
    return _install_mixed_bit_gating_op(model, runtime_args, granularity="op96")


def install_mixed_bit_gating(model: nn.Module, runtime_args: SimpleNamespace) -> int:
    if not bool(getattr(runtime_args, "mixed_bit_gate_enable", False)):
        return 0
    granularity = str(getattr(runtime_args, "mixed_bit_granularity", "submodule")).strip().lower()
    if granularity in {"op96", "op", "operator", "96"}:
        return _install_mixed_bit_gating_op(model, runtime_args, granularity="op96")
    if granularity in {"op108", "108"}:
        return _install_mixed_bit_gating_op(model, runtime_args, granularity="op108")
    if granularity != "submodule":
        raise ValueError(
            f"Unsupported mixed_bit_granularity: {granularity!r} (expected 'submodule', 'op96', or 'op108')"
        )

    root = maybe_unwrap_ddp(model)
    cand_bits, eff_bits, bit_labels = parse_candidate_bits(getattr(runtime_args, "mixed_bit_candidates", None))
    init_logits = tuple(float(v) for v in getattr(runtime_args, "mixed_bit_init_logits", (0.0, 1.5, 0.0)))
    if len(init_logits) != len(cand_bits):
        raise ValueError(f"mixed_bit_init_logits must have {len(cand_bits)} entries for {cand_bits}, got {init_logits}")

    qmodules = sorted(
        (str(name) for name in getattr(runtime_args, "qmodules", ()) if _depth_block_name(str(name)) is not None),
        key=_natural_sort_key,
    )
    installed = 0
    gate_entries: List[Tuple[str, float]] = []
    for module_name in qmodules:
        try:
            owner = root.get_submodule(module_name)
        except AttributeError:
            continue
        if not hasattr(owner, "mixed_bit_alpha"):
            owner.mixed_bit_alpha = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32))
        param_weight = _compute_submodule_param_weight(owner)
        owner._mixed_bit_param_weight = param_weight
        owner._mixed_bit_module_name = module_name
        owner._mixed_bit_candidate_bits = cand_bits
        owner._mixed_bit_effective_bits = eff_bits
        owner._mixed_bit_labels = bit_labels
        gate_entries.append((module_name, param_weight))

        for submodule in owner.modules():
            for attr in WEIGHT_QUANT_ATTRS:
                orig_q = getattr(submodule, attr, None)
                if orig_q is None or isinstance(orig_q, MultiBitGatedQuantizer):
                    continue
                branches = [_clone_quantizer_for_bit(orig_q, b) for b in cand_bits]
                setattr(submodule, attr, MultiBitGatedQuantizer(branches, owner, module_name, is_weight=True))
                installed += 1
            for attr in ACT_QUANT_ATTRS:
                orig_q = getattr(submodule, attr, None)
                if orig_q is None or isinstance(orig_q, MultiBitGatedQuantizer):
                    continue
                branches = [_clone_quantizer_for_bit(orig_q, b) for b in cand_bits]
                setattr(submodule, attr, MultiBitGatedQuantizer(branches, owner, module_name, is_weight=False))
                installed += 1

    root._mixed_bit_granularity = "submodule"
    runtime_args._mixed_bit_granularity = "submodule"
    runtime_args._mixed_bit_candidate_bits = cand_bits
    runtime_args._mixed_bit_effective_bits = eff_bits
    runtime_args._mixed_bit_labels = bit_labels
    runtime_args._mixed_bit_gate_entries = gate_entries
    runtime_args._mixed_bit_frozen = False
    return installed


def evaluate_op96_bits_metrics(
    block_ops: Sequence[Dict[str, Any]],
    bits_by_gate: Dict[str, float],
    bits_sq_by_gate: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Compute exact Full-Block BitOPs, Linear BitOPs, W_avg, A_avg_mac, A_avg_lin from gate effective bits."""
    lin_bitops = 0.0
    lin_macs_total = 0.0
    mm_bitops = 0.0
    mm_macs_total = 0.0
    w_num = 0.0
    w_den = 0.0
    a_mac_num = 0.0
    a_mac_den = 0.0
    a_lin_num = 0.0
    a_lin_den = 0.0

    for blk in block_ops:
        mm_macs = float(blk["attn_mm_macs"])
        ops = blk["ops"]
        mm_gate = blk.get("attn_mm_a_gate_name", ops["qkv"]["a_gate_name"])
        b_mm_a = float(bits_by_gate[mm_gate])
        b_mm_a_sq = float(bits_sq_by_gate[mm_gate]) if bits_sq_by_gate is not None else (b_mm_a * b_mm_a)
        mm_bitops += mm_macs * b_mm_a_sq
        mm_macs_total += mm_macs
        a_mac_num += mm_macs * b_mm_a
        a_mac_den += mm_macs

        for info in ops.values():
            p = float(info["params"])
            m = float(info["macs"])
            bw = float(bits_by_gate[info["w_gate_name"]])
            ba = float(bits_by_gate[info["a_gate_name"]])
            lin_bitops += m * bw * ba
            lin_macs_total += m
            w_num += p * bw
            w_den += p
            a_mac_num += m * ba
            a_mac_den += m
            a_lin_num += p * ba
            a_lin_den += p

    w2a2_lin = max(1e-8, 4.0 * lin_macs_total)
    w2a2_full = max(1e-8, 4.0 * (lin_macs_total + mm_macs_total))
    full_ratio = (lin_bitops + mm_bitops) / w2a2_full
    lin_ratio = lin_bitops / w2a2_lin
    w_avg = w_num / max(1e-8, w_den)
    a_avg_mac = a_mac_num / max(1e-8, a_mac_den)
    a_avg_lin = a_lin_num / max(1e-8, a_lin_den)
    return {
        "full_bitops_ratio": full_ratio,
        "lin_bitops_ratio": lin_ratio,
        "w_avg": w_avg,
        "a_avg_mac": a_avg_mac,
        "a_avg_lin": a_avg_lin,
        "mean_bits": 0.5 * (w_avg + a_avg_mac),
    }


def apply_static_op_bit_profile(
    model: nn.Module,
    profile_source: object,
    runtime_args: Optional[SimpleNamespace] = None,
) -> Dict[str, Any]:
    """Apply a static 96-dim bit profile JSON/dict directly onto a QAT model (single branch per quantizer)."""
    root = maybe_unwrap_ddp(model)
    if isinstance(profile_source, (str, Path)):
        payload = json.loads(Path(profile_source).read_text(encoding="utf-8"))
    elif isinstance(profile_source, dict):
        payload = profile_source
    else:
        raise TypeError(f"Unsupported profile_source type: {type(profile_source)}")

    raw_bits = payload.get("bits", payload)
    if not isinstance(raw_bits, dict):
        raise ValueError("op96 bit profile JSON must contain a dict of gate_name -> bit")

    block_names = _discover_block_names(root, runtime_args)
    granularity = str(payload.get("granularity", "")).strip().lower()
    if granularity not in {"op96", "op108"}:
        granularity = "op108" if any(k.endswith(".attn_mm_a") for k in raw_bits.keys()) else "op96"
    block_ops = _build_block_ops_spec(root, block_names, granularity=granularity)
    slots = _slots_for_granularity(granularity)
    replaced = 0
    bits_eff_map: Dict[str, float] = {}
    w_counts: Dict[str, int] = {}
    a_counts: Dict[str, int] = {}

    for blk in block_ops:
        block_name = blk["block_name"]
        block = root.get_submodule(block_name)
        targets, _, _ = _collect_block_op_targets(block, block_name, granularity=granularity)
        for slot, _, role in slots:
            gate_name = f"{block_name}.{slot}"
            if gate_name not in raw_bits:
                raise KeyError(f"Missing gate {gate_name!r} in static {granularity} bit profile")
            val = raw_bits[gate_name]
            bit_int = 0 if str(val).strip().upper() == "T" else int(val)
            bits_eff_map[gate_name] = bit_to_effective(bit_int)
            lbl = bit_to_label(bit_int)
            if role == "weight":
                w_counts[lbl] = w_counts.get(lbl, 0) + 1
            else:
                a_counts[lbl] = a_counts.get(lbl, 0) + 1
            for parent_mod, attr in targets[slot]:
                orig_q = getattr(parent_mod, attr, None)
                if orig_q is None:
                    continue
                setattr(parent_mod, attr, _clone_quantizer_for_bit(orig_q, bit_int))
                replaced += 1

    metrics = evaluate_op96_bits_metrics(block_ops, bits_eff_map)
    return {
        "replaced_quantizers": replaced,
        "num_gates": len(bits_eff_map),
        "w_counts": w_counts,
        "a_counts": a_counts,
        **metrics,
    }


def iter_gate_owners(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    root = maybe_unwrap_ddp(model)
    owners: List[Tuple[str, nn.Module]] = []
    for name, module in root.named_modules():
        if hasattr(module, "mixed_bit_alpha"):
            canonical = str(getattr(module, "_mixed_bit_module_name", name))
            owners.append((canonical, module))
    owners.sort(key=lambda item: _natural_sort_key(item[0]))
    return owners


def get_mixed_bit_granularity(model: nn.Module) -> str:
    root = maybe_unwrap_ddp(model)
    return str(getattr(root, "_mixed_bit_granularity", "submodule"))


def is_op96_model(model: nn.Module) -> bool:
    return get_mixed_bit_granularity(model) in {"op96", "op108"}


def is_mixed_bit_gate_parameter(name: str) -> bool:
    return name.endswith("mixed_bit_alpha") or ".mixed_bit_alpha" in name


def _anneal_value(start: float, end: float, progress: float, mode: str = "linear") -> float:
    progress = min(1.0, max(0.0, float(progress)))
    s = float(start)
    e = float(end)
    if mode == "exp" and s > 0.0 and e > 0.0:
        return s * ((e / s) ** progress)
    return s + (e - s) * progress


def mixed_bit_schedule_for_step(
    epoch: int, batch_fraction: float, runtime_args: SimpleNamespace
) -> Dict[str, object]:
    """Continuous step-level schedule for tau, bit_weight, and entropy_weight (zero epoch-boundary jumps)."""
    search_start = int(getattr(runtime_args, "mixed_bit_search_start_epoch", 2))
    hard_start = int(getattr(runtime_args, "mixed_bit_hard_start_epoch", 10))
    freeze_epoch = int(getattr(runtime_args, "mixed_bit_freeze_epoch", 14))
    ramp_epochs = max(1e-6, float(getattr(runtime_args, "mixed_bit_weight_ramp_epochs", 4)))
    max_bit_weight = float(getattr(runtime_args, "mixed_bit_budget_weight", 20.0))
    tau_start = float(getattr(runtime_args, "mixed_bit_tau_start", 1.5))
    tau_mid = float(getattr(runtime_args, "mixed_bit_tau_mid", 0.4))
    tau_end = float(getattr(runtime_args, "mixed_bit_tau_end", 0.25))
    tau_mode = str(getattr(runtime_args, "mixed_bit_tau_anneal_mode", "linear")).strip().lower()
    ent_max = float(getattr(runtime_args, "mixed_bit_entropy_weight", 0.0))
    ent_start_cfg = float(getattr(runtime_args, "mixed_bit_entropy_start_epoch", -1.0))
    ent_start = float(search_start) if ent_start_cfg < 0.0 else ent_start_cfg
    use_gumbel = bool(getattr(runtime_args, "mixed_bit_use_gumbel", False))
    warmup_hard = bool(getattr(runtime_args, "mixed_bit_warmup_hard", False))
    eval_argmax_cfg = bool(getattr(runtime_args, "mixed_bit_eval_argmax", False))

    pos = float(epoch) + min(1.0, max(0.0, float(batch_fraction)))
    if pos < float(search_start):
        return {
            "phase": "warmup",
            "gate_active": False,
            "use_hard": warmup_hard,
            "use_gumbel": use_gumbel and warmup_hard,
            "eval_use_argmax": eval_argmax_cfg or warmup_hard,
            "tau": tau_start,
            "bit_weight": 0.0,
            "entropy_weight": 0.0,
            "should_freeze": False,
        }
    if pos >= float(freeze_epoch):
        return {
            "phase": "frozen",
            "gate_active": False,
            "use_hard": True,
            "use_gumbel": False,
            "eval_use_argmax": True,
            "tau": tau_end,
            "bit_weight": 0.0,
            "entropy_weight": 0.0,
            "should_freeze": True,
        }

    # Zero-cheating single-path Gumbel-ST mode from step 0 of search
    if use_gumbel and hard_start <= search_start:
        span = max(1e-6, float(freeze_epoch - search_start))
        prog = (pos - float(search_start)) / span
        ramp_prog = (pos - float(search_start)) / ramp_epochs
        ent_prog = (
            0.0
            if pos < ent_start
            else (pos - ent_start) / max(1e-6, float(freeze_epoch) - ent_start)
        )
        return {
            "phase": "gumbel_st_hard",
            "gate_active": True,
            "use_hard": True,
            "use_gumbel": True,
            "use_hard_budget": bool(getattr(runtime_args, "mixed_bit_hard_budget", False)),
            "eval_use_argmax": True,
            "tau": _anneal_value(tau_start, tau_end, prog, mode=tau_mode),
            "bit_weight": _anneal_value(0.0, max_bit_weight, ramp_prog, mode="linear"),
            "entropy_weight": _anneal_value(0.0, ent_max, ent_prog, mode="linear"),
            "should_freeze": False,
        }

    # Pure smooth continuous mode when hard_start >= freeze_epoch
    if hard_start >= freeze_epoch:
        span = max(1e-6, float(freeze_epoch - search_start))
        prog = (pos - float(search_start)) / span
        ramp_prog = (pos - float(search_start)) / ramp_epochs
        ent_prog = (
            0.0
            if pos < ent_start
            else (pos - ent_start) / max(1e-6, float(freeze_epoch) - ent_start)
        )
        return {
            "phase": "soft",
            "gate_active": True,
            "use_hard": False,
            "use_gumbel": use_gumbel,
            "use_hard_budget": False,
            "eval_use_argmax": eval_argmax_cfg,
            "tau": _anneal_value(tau_start, tau_end, prog, mode=tau_mode),
            "bit_weight": _anneal_value(0.0, max_bit_weight, ramp_prog, mode="linear"),
            "entropy_weight": _anneal_value(0.0, ent_max, ent_prog, mode="linear"),
            "should_freeze": False,
        }

    if pos < float(hard_start):
        soft_span = max(1e-6, float(hard_start - search_start))
        soft_prog = (pos - float(search_start)) / soft_span
        ramp_prog = (pos - float(search_start)) / ramp_epochs
        return {
            "phase": "soft",
            "gate_active": True,
            "use_hard": False,
            "use_gumbel": use_gumbel,
            "use_hard_budget": False,
            "eval_use_argmax": eval_argmax_cfg,
            "tau": _anneal_value(tau_start, tau_mid, soft_prog, mode=tau_mode),
            "bit_weight": _anneal_value(0.0, max_bit_weight, ramp_prog, mode="linear"),
            "entropy_weight": _anneal_value(0.0, ent_max, soft_prog, mode="linear"),
            "should_freeze": False,
        }

    hard_span = max(1e-6, float(freeze_epoch - hard_start))
    hard_prog = (pos - float(hard_start)) / hard_span
    return {
        "phase": "st_hard",
        "gate_active": True,
        "use_hard": True,
        "use_gumbel": use_gumbel,
        "use_hard_budget": bool(getattr(runtime_args, "mixed_bit_hard_budget", True)),
        "eval_use_argmax": True,
        "tau": _anneal_value(tau_mid, tau_end, hard_prog, mode=tau_mode),
        "bit_weight": max_bit_weight,
        "entropy_weight": ent_max,
        "should_freeze": False,
    }


def mixed_bit_schedule_for_epoch(
    epoch: int, runtime_args: SimpleNamespace
) -> Dict[str, object]:
    return mixed_bit_schedule_for_step(epoch, 0.0, runtime_args)


def apply_mixed_bit_schedule_to_model(
    model: nn.Module,
    gate_active: bool,
    tau: float,
    use_hard: bool,
    eval_use_argmax: bool = False,
    use_gumbel: bool = False,
) -> None:
    root = maybe_unwrap_ddp(model)
    for mod in root.modules():
        if isinstance(mod, MultiBitGatedQuantizer):
            mod.gate_active = bool(gate_active)
            mod.tau = float(tau)
            mod.use_hard = bool(use_hard)
            mod.use_gumbel = bool(use_gumbel)
            mod.eval_use_argmax = bool(eval_use_argmax)


def update_model_gate_tau(model: nn.Module, tau: float) -> None:
    root = maybe_unwrap_ddp(model)
    ftau = float(tau)
    for mod in root.modules():
        if isinstance(mod, MultiBitGatedQuantizer):
            mod.tau = ftau


def set_gate_optimizer_lr_scale(optimizer: torch.optim.Optimizer, gate_lr_scale: float) -> None:
    for group in optimizer.param_groups:
        if group.get("is_mixed_bit_gate", False):
            group["lr_scale"] = float(gate_lr_scale)
            if float(gate_lr_scale) == 0.0:
                group["lr"] = 0.0


def _op96_expected_bits_tensors(
    owners_map: Dict[str, nn.Module],
    block_ops: Sequence[Dict[str, Any]],
    tau: float,
    use_hard: bool,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, float], torch.Tensor]:
    """Compute differentiable soft & budget expected bit tensors, exact hard floats, and mean normalized entropy."""
    first_owner = next(iter(owners_map.values()))
    device = first_owner.mixed_bit_alpha.device
    inv_tau = 1.0 / max(float(tau), 1e-4)

    eff_cache: Dict[Tuple[float, ...], Tuple[torch.Tensor, torch.Tensor]] = {}
    soft_bits: Dict[str, torch.Tensor] = {}
    soft_bits_sq: Dict[str, torch.Tensor] = {}
    budget_bits: Dict[str, torch.Tensor] = {}
    budget_bits_sq: Dict[str, torch.Tensor] = {}
    hard_bits: Dict[str, float] = {}
    ent_sum = torch.zeros((), device=device, dtype=torch.float32)

    for name, owner in owners_map.items():
        eff_tuple = tuple(getattr(owner, "_mixed_bit_effective_bits", EFFECTIVE_BITS))
        cached = eff_cache.get(eff_tuple)
        if cached is None:
            eff_t = torch.tensor(eff_tuple, device=device, dtype=torch.float32)
            eff_sq_t = eff_t * eff_t
            cached = (eff_t, eff_sq_t)
            eff_cache[eff_tuple] = cached
        eff_t, eff_sq_t = cached
        alpha = owner.mixed_bit_alpha
        y_soft = F.softmax(alpha * inv_tau, dim=0)
        sb = (y_soft * eff_t).sum()
        sb_sq = (y_soft * eff_sq_t).sum()
        soft_bits[name] = sb
        soft_bits_sq[name] = sb_sq

        # Normalized Shannon entropy in [0, 1]
        log_k = math.log(max(2, len(eff_tuple)))
        ent_g = -(y_soft * torch.log(y_soft.clamp_min(1e-8))).sum() / log_k
        ent_sum = ent_sum + ent_g

        hard_idx = int(alpha.detach().argmax().item())
        hard_bits[name] = float(eff_tuple[hard_idx])
        if use_hard:
            y_hard = F.one_hot(alpha.detach().argmax(), num_classes=len(eff_tuple)).to(dtype=y_soft.dtype)
            bp = (y_hard - y_soft).detach() + y_soft
            budget_bits[name] = (bp * eff_t).sum()
            budget_bits_sq[name] = (bp * eff_sq_t).sum()
        else:
            budget_bits[name] = sb
            budget_bits_sq[name] = sb_sq

    mean_norm_ent = ent_sum / float(max(1, len(owners_map)))

    def aggregate(
        bits_dict: Dict[str, torch.Tensor], bits_sq_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        lin_bitops = torch.zeros((), device=device, dtype=torch.float32)
        mm_bitops = torch.zeros((), device=device, dtype=torch.float32)
        w_num = torch.zeros((), device=device, dtype=torch.float32)
        a_mac_num = torch.zeros((), device=device, dtype=torch.float32)
        a_lin_num = torch.zeros((), device=device, dtype=torch.float32)
        lin_macs_total = 0.0
        mm_macs_total = 0.0
        w_den = 0.0
        a_mac_den = 0.0
        a_lin_den = 0.0

        for blk in block_ops:
            mm_macs = float(blk["attn_mm_macs"])
            ops = blk["ops"]
            mm_gate = blk.get("attn_mm_a_gate_name", ops["qkv"]["a_gate_name"])
            b_mm_a = bits_dict[mm_gate]
            # Exact E[b_a^2] instead of (E[b_a])^2 (eliminates Jensen underestimation gap)
            mm_bitops = mm_bitops + mm_macs * bits_sq_dict[mm_gate]
            mm_macs_total += mm_macs
            a_mac_num = a_mac_num + mm_macs * b_mm_a
            a_mac_den += mm_macs
            for info in ops.values():
                p = float(info["params"])
                m = float(info["macs"])
                bw = bits_dict[info["w_gate_name"]]
                ba = bits_dict[info["a_gate_name"]]
                lin_bitops = lin_bitops + m * bw * ba
                lin_macs_total += m
                w_num = w_num + p * bw
                w_den += p
                a_mac_num = a_mac_num + m * ba
                a_mac_den += m
                a_lin_num = a_lin_num + p * ba
                a_lin_den += p

        w2a2_lin = max(1e-8, 4.0 * lin_macs_total)
        w2a2_full = max(1e-8, 4.0 * (lin_macs_total + mm_macs_total))
        return {
            "full_bitops_ratio": (lin_bitops + mm_bitops) / w2a2_full,
            "lin_bitops_ratio": lin_bitops / w2a2_lin,
            "w_avg": w_num / max(1e-8, w_den),
            "a_avg_mac": a_mac_num / max(1e-8, a_mac_den),
            "a_avg_lin": a_lin_num / max(1e-8, a_lin_den),
        }

    soft_agg = aggregate(soft_bits, soft_bits_sq)
    budget_agg = aggregate(budget_bits, budget_bits_sq) if use_hard else soft_agg
    hard_metrics = evaluate_op96_bits_metrics(block_ops, hard_bits)
    return soft_agg, budget_agg, hard_metrics, mean_norm_ent


def compute_mixed_bit_budget_loss_detailed(
    model: nn.Module,
    runtime_args: SimpleNamespace,
    tau: float,
    bit_weight: float,
    use_hard: bool = False,
    entropy_weight: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    owners = iter_gate_owners(model)
    if not owners:
        zero = torch.zeros((), device="cuda" if torch.cuda.is_available() else "cpu")
        return zero, {"soft_mean_bits": 0.0, "hard_mean_bits": 0.0}

    if is_op96_model(model):
        root = maybe_unwrap_ddp(model)
        block_ops = getattr(root, "_mixed_bit_block_ops", None) or getattr(runtime_args, "_mixed_bit_block_ops", None)
        owners_map = dict(owners)
        soft_agg, budget_agg, hard_m, mean_ent = _op96_expected_bits_tensors(
            owners_map, block_ops, tau=tau, use_hard=use_hard
        )

        target_bitops = float(getattr(runtime_args, "mixed_bit_target_bitops", 1.0))
        target_wbits = float(getattr(runtime_args, "mixed_bit_target_wbits", getattr(runtime_args, "mixed_bit_target_bits", 2.0)))
        target_abits = float(getattr(runtime_args, "mixed_bit_target_abits", getattr(runtime_args, "mixed_bit_target_bits", 2.0)))
        margin = float(getattr(runtime_args, "mixed_bit_budget_margin", 0.003))
        floor_bitops = float(getattr(runtime_args, "mixed_bit_budget_floor_bitops", 0.0))
        floor_bits = float(getattr(runtime_args, "mixed_bit_budget_floor_bits", 0.0))

        eff_t_bitops = max(1e-4, target_bitops - margin)
        eff_t_w = max(1e-4, target_wbits * (1.0 - margin))
        enforce_a_cap = target_abits > 0.0
        eff_t_a = max(1e-4, target_abits * (1.0 - margin)) if enforce_a_cap else 0.0
        budget_mode = str(getattr(runtime_args, "mixed_bit_budget_mode", "quad")).strip().lower()

        def _quad_penalty(agg: Dict[str, torch.Tensor]) -> torch.Tensor:
            r_full = F.relu((agg["full_bitops_ratio"] - eff_t_bitops) / eff_t_bitops)
            r_lin = F.relu((agg["lin_bitops_ratio"] - eff_t_bitops) / eff_t_bitops)
            r_w = F.relu((agg["w_avg"] - eff_t_w) / eff_t_w)
            sq_sum = r_full * r_full + r_lin * r_lin + r_w * r_w
            if enforce_a_cap:
                r_amac = F.relu((agg["a_avg_mac"] - eff_t_a) / eff_t_a)
                r_alin = F.relu((agg["a_avg_lin"] - eff_t_a) / eff_t_a)
                sq_sum = sq_sum + r_amac * r_amac + r_alin * r_alin
            pen = 50.0 * sq_sum
            if floor_bitops > 0.0:
                r_lo = F.relu((floor_bitops - agg["full_bitops_ratio"]) / floor_bitops)
                pen = pen + 25.0 * (r_lo * r_lo)
            if floor_bits > 0.0:
                rw_lo = F.relu((floor_bits - agg["w_avg"]) / floor_bits)
                ra_lo = F.relu((floor_bits - agg["a_avg_mac"]) / floor_bits) if enforce_a_cap else torch.zeros_like(rw_lo)
                pen = pen + 25.0 * (rw_lo * rw_lo + ra_lo * ra_lo)
            return pen

        dual_state = getattr(runtime_args, "_mixed_bit_dual_state", None)
        if not isinstance(dual_state, dict):
            dual_state = {"full": 0.0, "lin": 0.0, "w": 0.0, "a_mac": 0.0, "a_lin": 0.0}
            runtime_args._mixed_bit_dual_state = dual_state

        if float(bit_weight) <= 0.0:
            budget_loss = torch.zeros_like(soft_agg["full_bitops_ratio"])
        elif budget_mode == "primal_dual":
            rho = float(getattr(runtime_args, "mixed_bit_dual_rho", 20.0))
            g_full = (soft_agg["full_bitops_ratio"] - eff_t_bitops) / eff_t_bitops
            g_lin = (soft_agg["lin_bitops_ratio"] - eff_t_bitops) / eff_t_bitops
            g_w = (soft_agg["w_avg"] - eff_t_w) / eff_t_w
            pd = (
                float(dual_state["full"]) * g_full + 0.5 * rho * F.relu(g_full).pow(2)
                + float(dual_state["lin"]) * g_lin + 0.5 * rho * F.relu(g_lin).pow(2)
                + float(dual_state["w"]) * g_w + 0.5 * rho * F.relu(g_w).pow(2)
            )
            if enforce_a_cap:
                g_amac = (soft_agg["a_avg_mac"] - eff_t_a) / eff_t_a
                g_alin = (soft_agg["a_avg_lin"] - eff_t_a) / eff_t_a
                pd = (
                    pd
                    + float(dual_state["a_mac"]) * g_amac + 0.5 * rho * F.relu(g_amac).pow(2)
                    + float(dual_state["a_lin"]) * g_alin + 0.5 * rho * F.relu(g_alin).pow(2)
                )
            if floor_bitops > 0.0:
                r_lo = F.relu((floor_bitops - soft_agg["full_bitops_ratio"]) / floor_bitops)
                pd = pd + 0.5 * rho * (r_lo * r_lo)
            budget_loss = float(bit_weight) * pd
        elif use_hard:
            budget_loss = float(bit_weight) * (0.5 * _quad_penalty(budget_agg) + 0.5 * _quad_penalty(soft_agg))
        else:
            budget_loss = float(bit_weight) * _quad_penalty(soft_agg)

        ent_w = (
            float(getattr(runtime_args, "_mixed_bit_active_entropy_weight", 0.0))
            if entropy_weight is None
            else float(entropy_weight)
        )
        ent_loss = ent_w * mean_ent if ent_w > 0.0 else torch.zeros_like(budget_loss)
        total_loss = budget_loss + ent_loss

        soft_w = float(soft_agg["w_avg"].detach().item())
        soft_amac = float(soft_agg["a_avg_mac"].detach().item())
        metrics = {
            "soft_full_bitops_ratio": float(soft_agg["full_bitops_ratio"].detach().item()),
            "hard_full_bitops_ratio": float(hard_m["full_bitops_ratio"]),
            "soft_lin_bitops_ratio": float(soft_agg["lin_bitops_ratio"].detach().item()),
            "hard_lin_bitops_ratio": float(hard_m["lin_bitops_ratio"]),
            "soft_w_avg": soft_w,
            "hard_w_avg": float(hard_m["w_avg"]),
            "soft_a_avg_mac": soft_amac,
            "hard_a_avg_mac": float(hard_m["a_avg_mac"]),
            "soft_a_avg_lin": float(soft_agg["a_avg_lin"].detach().item()),
            "hard_a_avg_lin": float(hard_m["a_avg_lin"]),
            "soft_mean_bits": 0.5 * (soft_w + soft_amac),
            "hard_mean_bits": float(hard_m["mean_bits"]),
            "gate_entropy": float(mean_ent.detach().item()),
            "budget_loss": float(budget_loss.detach().item()),
            "entropy_loss": float(ent_loss.detach().item()),
            "lam_full": float(dual_state["full"]),
            "lam_lin": float(dual_state["lin"]),
            "lam_w": float(dual_state["w"]),
        }
        return total_loss, metrics

    # Legacy submodule 24-dim path
    device = owners[0][1].mixed_bit_alpha.device
    eff_bits_tuple = tuple(getattr(owners[0][1], "_mixed_bit_effective_bits", EFFECTIVE_BITS))
    eff_bits = torch.tensor(eff_bits_tuple, device=device, dtype=torch.float32)
    soft_num = torch.zeros((), device=device, dtype=torch.float32)
    budget_num = torch.zeros((), device=device, dtype=torch.float32)
    hard_num = 0.0
    denom = 0.0
    inv_tau = 1.0 / max(float(tau), 1e-4)

    for _name, owner in owners:
        w = float(getattr(owner, "_mixed_bit_param_weight", 1.0))
        alpha = owner.mixed_bit_alpha
        y_soft = F.softmax(alpha * inv_tau, dim=0)
        soft_num = soft_num + w * (y_soft * eff_bits).sum()
        hard_idx = int(alpha.detach().argmax().item())
        hard_num += w * float(eff_bits_tuple[hard_idx])
        if use_hard:
            y_hard = F.one_hot(alpha.detach().argmax(), num_classes=len(eff_bits_tuple)).to(dtype=y_soft.dtype)
            budget_probs = (y_hard - y_soft).detach() + y_soft
        else:
            budget_probs = y_soft
        budget_num = budget_num + w * (budget_probs * eff_bits).sum()
        denom += w

    soft_mean_bits = soft_num / max(denom, 1.0)
    budget_mean_bits = budget_num / max(denom, 1.0)
    hard_mean_bits = hard_num / max(denom, 1.0)

    target_bits = float(getattr(runtime_args, "mixed_bit_target_bits", 2.0))
    tol = float(getattr(runtime_args, "mixed_bit_budget_tol", 0.015))
    if float(bit_weight) <= 0.0:
        loss = torch.zeros_like(budget_mean_bits)
    else:
        excess = F.relu(torch.abs(budget_mean_bits - target_bits) - tol)
        loss = float(bit_weight) * (excess ** 2)
    return loss, {
        "soft_mean_bits": float(soft_mean_bits.detach().item()),
        "hard_mean_bits": float(hard_mean_bits),
    }


def compute_mixed_bit_budget_loss(
    model: nn.Module,
    runtime_args: SimpleNamespace,
    tau: float,
    bit_weight: float,
    use_hard: bool = False,
) -> Tuple[torch.Tensor, float, float]:
    loss, metrics = compute_mixed_bit_budget_loss_detailed(
        model, runtime_args, tau=tau, bit_weight=bit_weight, use_hard=use_hard
    )
    return loss, float(metrics["soft_mean_bits"]), float(metrics["hard_mean_bits"])


@torch.no_grad()
def update_mixed_bit_dual_multipliers(
    model: nn.Module,
    runtime_args: SimpleNamespace,
    tau: float,
) -> Dict[str, float]:
    """Online Primal-Dual ascent step aligning BOTH expected and discrete argmax BitOPs to strict targets."""
    budget_mode = str(getattr(runtime_args, "mixed_bit_budget_mode", "quad")).strip().lower()
    if budget_mode != "primal_dual" or not is_op96_model(model):
        return {}
    owners = iter_gate_owners(model)
    if not owners:
        return {}
    root = maybe_unwrap_ddp(model)
    block_ops = getattr(root, "_mixed_bit_block_ops", None) or getattr(runtime_args, "_mixed_bit_block_ops", None)
    soft_agg, _, hard_m, _ = _op96_expected_bits_tensors(dict(owners), block_ops, tau=tau, use_hard=False)

    target_bitops = float(getattr(runtime_args, "mixed_bit_target_bitops", 1.0))
    target_wbits = float(getattr(runtime_args, "mixed_bit_target_wbits", getattr(runtime_args, "mixed_bit_target_bits", 2.0)))
    target_abits = float(getattr(runtime_args, "mixed_bit_target_abits", getattr(runtime_args, "mixed_bit_target_bits", 2.0)))
    margin = float(getattr(runtime_args, "mixed_bit_budget_margin", 0.002))
    eff_t_bitops = max(1e-4, target_bitops - margin)
    eff_t_w = max(1e-4, target_wbits * (1.0 - margin))
    enforce_a_cap = target_abits > 0.0
    eff_t_a = max(1e-4, target_abits * (1.0 - margin)) if enforce_a_cap else 0.0

    dual_lr = float(getattr(runtime_args, "mixed_bit_dual_lr", 0.05))
    dual_max = float(getattr(runtime_args, "mixed_bit_dual_max", 30.0))

    dual = getattr(runtime_args, "_mixed_bit_dual_state", None)
    if not isinstance(dual, dict):
        dual = {"full": 0.0, "lin": 0.0, "w": 0.0, "a_mac": 0.0, "a_lin": 0.0}
        runtime_args._mixed_bit_dual_state = dual

    v_full = 0.5 * ((float(soft_agg["full_bitops_ratio"].item()) - eff_t_bitops) / eff_t_bitops) + 0.5 * (
        (float(hard_m["full_bitops_ratio"]) - eff_t_bitops) / eff_t_bitops
    )
    v_lin = 0.5 * ((float(soft_agg["lin_bitops_ratio"].item()) - eff_t_bitops) / eff_t_bitops) + 0.5 * (
        (float(hard_m["lin_bitops_ratio"]) - eff_t_bitops) / eff_t_bitops
    )
    v_w = 0.5 * ((float(soft_agg["w_avg"].item()) - eff_t_w) / eff_t_w) + 0.5 * (
        (float(hard_m["w_avg"]) - eff_t_w) / eff_t_w
    )
    dual["full"] = min(dual_max, max(0.0, float(dual["full"]) + dual_lr * v_full))
    dual["lin"] = min(dual_max, max(0.0, float(dual["lin"]) + dual_lr * v_lin))
    dual["w"] = min(dual_max, max(0.0, float(dual["w"]) + dual_lr * v_w))
    if enforce_a_cap:
        v_amac = 0.5 * ((float(soft_agg["a_avg_mac"].item()) - eff_t_a) / eff_t_a) + 0.5 * (
            (float(hard_m["a_avg_mac"]) - eff_t_a) / eff_t_a
        )
        v_alin = 0.5 * ((float(soft_agg["a_avg_lin"].item()) - eff_t_a) / eff_t_a) + 0.5 * (
            (float(hard_m["a_avg_lin"]) - eff_t_a) / eff_t_a
        )
        dual["a_mac"] = min(dual_max, max(0.0, float(dual["a_mac"]) + dual_lr * v_amac))
        dual["a_lin"] = min(dual_max, max(0.0, float(dual["a_lin"]) + dual_lr * v_alin))
    else:
        dual["a_mac"] = 0.0
        dual["a_lin"] = 0.0
    return dict(dual)


def _exact_budget_round_choices(
    alphas: Sequence[torch.Tensor],
    weights: Sequence[float],
    target_bits: float,
    tol_low: float = 0.02,
    tol_high: float = 0.015,
    effective_bits: Sequence[float] = EFFECTIVE_BITS,
) -> List[int]:
    choices = [int(a.detach().argmax().item()) for a in alphas]
    total_w = max(1e-8, sum(weights))

    def mean_bits(ch: Sequence[int]) -> float:
        return sum(w * effective_bits[c] for w, c in zip(weights, ch)) / total_w

    cur = mean_bits(choices)
    max_iters = len(choices) * 2
    iters = 0
    while (cur > target_bits + tol_high or cur < target_bits - tol_low) and iters < max_iters:
        iters += 1
        need_lower = cur > target_bits + tol_high
        best_move = None
        for idx, (alpha, cur_c) in enumerate(zip(alphas, choices)):
            vals = alpha.detach().cpu().tolist()
            if need_lower and cur_c > 0:
                cand_c = cur_c - 1
            elif (not need_lower) and cur_c < len(effective_bits) - 1:
                cand_c = cur_c + 1
            else:
                continue
            logit_penalty = float(vals[cur_c] - vals[cand_c])
            new_mean = cur + (weights[idx] * (effective_bits[cand_c] - effective_bits[cur_c])) / total_w
            overshoots = (new_mean < target_bits - tol_low) if need_lower else (new_mean > target_bits + tol_high)
            dist_to_target = abs(new_mean - target_bits)
            score = (1 if overshoots else 0, logit_penalty, dist_to_target)
            if best_move is None or score < best_move[0]:
                best_move = (score, idx, cand_c)
        if best_move is None:
            break
        _, move_idx, move_c = best_move
        choices[move_idx] = move_c
        cur = mean_bits(choices)
    return choices


def _exact_triple_budget_round_choices(
    owners: Sequence[Tuple[str, nn.Module]],
    block_ops: Sequence[Dict[str, Any]],
    target_bitops: float = 1.0,
    target_wbits: float = 2.0,
    target_abits: float = 2.0,
    eps: float = 1e-9,
) -> Tuple[List[int], Dict[str, float]]:
    """Project 96-dim gate choices onto the strict feasible set:
    FullBitOPs <= target_bitops, LinearBitOPs <= target_bitops,
    W_avg <= target_wbits, A_avg_mac <= target_abits, A_avg_lin <= target_abits,
    then greedily utilize remaining slack with the most preferred feasible upgrades.
    """
    names = [name for name, _ in owners]
    alpha_vals = [owner.mixed_bit_alpha.detach().cpu().tolist() for _, owner in owners]
    eff_lists = [tuple(getattr(owner, "_mixed_bit_effective_bits", EFFECTIVE_BITS)) for _, owner in owners]
    choices = [int(max(range(len(vals)), key=lambda i: vals[i])) for vals in alpha_vals]

    def eval_choices(ch: Sequence[int]) -> Dict[str, float]:
        bits_map = {n: float(eff_lists[i][ch[i]]) for i, n in enumerate(names)}
        return evaluate_op96_bits_metrics(block_ops, bits_map)

    enforce_a_cap = float(target_abits) > 0.0

    def total_violation(m: Dict[str, float]) -> float:
        v = (
            max(0.0, (m["full_bitops_ratio"] - (target_bitops - eps)) / max(target_bitops, 1e-6))
            + max(0.0, (m["lin_bitops_ratio"] - (target_bitops - eps)) / max(target_bitops, 1e-6))
            + max(0.0, (m["w_avg"] - (target_wbits - eps)) / max(target_wbits, 1e-6))
        )
        if enforce_a_cap:
            v += max(0.0, (m["a_avg_mac"] - (target_abits - eps)) / max(target_abits, 1e-6))
            v += max(0.0, (m["a_avg_lin"] - (target_abits - eps)) / max(target_abits, 1e-6))
        return v

    def is_feasible(m: Dict[str, float]) -> bool:
        ok = (
            m["full_bitops_ratio"] <= target_bitops - eps
            and m["lin_bitops_ratio"] <= target_bitops - eps
            and m["w_avg"] <= target_wbits - eps
        )
        if enforce_a_cap:
            ok = ok and m["a_avg_mac"] <= target_abits - eps and m["a_avg_lin"] <= target_abits - eps
        return ok

    cur_m = eval_choices(choices)
    cur_viol = total_violation(cur_m)

    max_iters = len(choices) * 4
    iters = 0
    while cur_viol > 0.0 and iters < max_iters:
        iters += 1
        best_move = None
        for idx, cur_c in enumerate(choices):
            if cur_c <= 0:
                continue
            cand_c = cur_c - 1
            choices[idx] = cand_c
            cand_m = eval_choices(choices)
            cand_viol = total_violation(cand_m)
            choices[idx] = cur_c

            viol_drop = cur_viol - cand_viol
            if viol_drop <= 1e-12:
                continue
            logit_drop = float(alpha_vals[idx][cur_c] - alpha_vals[idx][cand_c])
            score = (
                0 if logit_drop <= 0.0 else 1,
                logit_drop / viol_drop if logit_drop > 0.0 else logit_drop,
                -viol_drop,
            )
            if best_move is None or score < best_move[0]:
                best_move = (score, idx, cand_c, cand_m, cand_viol)
        if best_move is None:
            break
        _, move_idx, move_c, cur_m, cur_viol = best_move
        choices[move_idx] = move_c

    iters = 0
    while is_feasible(cur_m) and iters < max_iters:
        iters += 1
        best_up = None
        for idx, cur_c in enumerate(choices):
            if cur_c + 1 >= len(eff_lists[idx]):
                continue
            cand_c = cur_c + 1
            choices[idx] = cand_c
            cand_m = eval_choices(choices)
            choices[idx] = cur_c
            if not is_feasible(cand_m):
                continue
            pref = float(alpha_vals[idx][cand_c] - alpha_vals[idx][cur_c])
            score = (-pref, cand_m["full_bitops_ratio"] - cur_m["full_bitops_ratio"])
            if best_up is None or score < best_up[0]:
                best_up = (score, idx, cand_c, cand_m)
        if best_up is None:
            break
        _, up_idx, up_c, cur_m = best_up
        choices[up_idx] = up_c

    return choices, cur_m


def _apply_frozen_choices_to_model(model: nn.Module, choice_map: Dict[str, int], disable_grads: bool) -> None:
    root = maybe_unwrap_ddp(model)
    for _name, owner in iter_gate_owners(root):
        if disable_grads:
            owner.mixed_bit_alpha.requires_grad_(False)
    for mod in root.modules():
        if isinstance(mod, MultiBitGatedQuantizer):
            owner_name = str(getattr(mod._gate_owner, "_mixed_bit_module_name", mod.module_name))
            if owner_name not in choice_map:
                continue
            chosen = int(choice_map[owner_name])
            mod.frozen_idx = chosen
            mod.gate_active = False
            mod.use_hard = True
            if disable_grads:
                for b_idx, branch in enumerate(mod.branches):
                    if b_idx != chosen:
                        for p in branch.parameters():
                            p.requires_grad_(False)


def freeze_mixed_bit_gate(
    model: nn.Module,
    runtime_args: SimpleNamespace,
    model_ema: Optional[nn.Module] = None,
    output_dir: Optional[object] = None,
) -> Tuple[float, Dict[str, int]]:
    owners = iter_gate_owners(model)
    if not owners:
        return 0.0, {}

    op96 = is_op96_model(model)
    root = maybe_unwrap_ddp(model)
    block_ops = getattr(root, "_mixed_bit_block_ops", None) or getattr(runtime_args, "_mixed_bit_block_ops", None)

    if op96:
        target_bitops = float(getattr(runtime_args, "mixed_bit_target_bitops", 1.0))
        target_wbits = float(getattr(runtime_args, "mixed_bit_target_wbits", getattr(runtime_args, "mixed_bit_target_bits", 2.0)))
        target_abits = float(getattr(runtime_args, "mixed_bit_target_abits", getattr(runtime_args, "mixed_bit_target_bits", 2.0)))
        if bool(getattr(runtime_args, "local_rank", 0) == 0):
            choices_list, _ = _exact_triple_budget_round_choices(
                owners,
                block_ops,
                target_bitops=target_bitops,
                target_wbits=target_wbits,
                target_abits=target_abits,
            )
        else:
            choices_list = [0] * len(owners)
    else:
        alphas = [owner.mixed_bit_alpha for _, owner in owners]
        weights = [float(getattr(owner, "_mixed_bit_param_weight", 1.0)) for _, owner in owners]
        eff_bits = tuple(getattr(owners[0][1], "_mixed_bit_effective_bits", EFFECTIVE_BITS))
        target_bits = float(getattr(runtime_args, "mixed_bit_target_bits", 2.0))
        if bool(getattr(runtime_args, "local_rank", 0) == 0):
            choices_list = _exact_budget_round_choices(alphas, weights, target_bits, effective_bits=eff_bits)
        else:
            choices_list = [0] * len(owners)

    if bool(getattr(runtime_args, "distributed", False)) and dist.is_initialized():
        choice_tensor = torch.tensor(choices_list, dtype=torch.long, device=owners[0][1].mixed_bit_alpha.device)
        dist.broadcast(choice_tensor, src=0)
        choices_list = choice_tensor.cpu().tolist()

    choice_map = {name: int(c) for (name, _), c in zip(owners, choices_list)}
    _apply_frozen_choices_to_model(model, choice_map, disable_grads=True)
    if model_ema is not None:
        _apply_frozen_choices_to_model(model_ema, choice_map, disable_grads=False)

    if op96:
        bits_eff_map = {}
        bits_int_map = {}
        bits_label_map = {}
        w_counts: Dict[str, int] = {}
        a_counts: Dict[str, int] = {}
        n_changed = 0
        for (name, owner), c in zip(owners, choices_list):
            cb = tuple(getattr(owner, "_mixed_bit_candidate_bits", CANDIDATE_BITS))
            eb = tuple(getattr(owner, "_mixed_bit_effective_bits", EFFECTIVE_BITS))
            lb = tuple(getattr(owner, "_mixed_bit_labels", BIT_LABELS))
            if int(owner.mixed_bit_alpha.detach().argmax().item()) != int(c):
                n_changed += 1
            bits_int_map[name] = int(cb[c])
            bits_eff_map[name] = float(eb[c])
            bits_label_map[name] = str(lb[c])
            if getattr(owner, "_mixed_bit_role", "weight") == "weight":
                w_counts[lb[c]] = w_counts.get(lb[c], 0) + 1
            else:
                a_counts[lb[c]] = a_counts.get(lb[c], 0) + 1
        frozen_metrics = evaluate_op96_bits_metrics(block_ops, bits_eff_map)
        frozen_metrics["projection_adjusted_gates"] = n_changed
        hard_mean = float(frozen_metrics["mean_bits"])
        runtime_args._mixed_bit_frozen_metrics = frozen_metrics
        if output_dir is not None and bool(getattr(runtime_args, "local_rank", 0) == 0):
            out_path = Path(str(output_dir)) / "frozen_op_bit_profile.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            profile_payload = {
                "granularity": get_mixed_bit_granularity(model),
                "num_gates": len(owners),
                "projection_adjusted_gates": n_changed,
                "metrics": frozen_metrics,
                "w_counts": w_counts,
                "a_counts": a_counts,
                "bits": bits_int_map,
                "labels": bits_label_map,
                "alphas": {
                    name: [round(float(v), 5) for v in owner.mixed_bit_alpha.detach().cpu().tolist()]
                    for name, owner in owners
                },
            }
            out_path.write_text(json.dumps(profile_payload, indent=2, sort_keys=True), encoding="utf-8")
    else:
        weights = [float(getattr(owner, "_mixed_bit_param_weight", 1.0)) for _, owner in owners]
        eff_bits = tuple(getattr(owners[0][1], "_mixed_bit_effective_bits", EFFECTIVE_BITS))
        total_w = max(1e-8, sum(weights))
        hard_mean = sum(w * eff_bits[c] for w, c in zip(weights, choices_list)) / total_w

    runtime_args._mixed_bit_frozen = True
    runtime_args._mixed_bit_frozen_choices = choice_map
    return hard_mean, choice_map


def summarize_mixed_bit_gate(model: nn.Module, tau: float) -> Dict[str, object]:
    owners = iter_gate_owners(model)
    if not owners:
        return {}
    root = maybe_unwrap_ddp(model)

    frozen_by_owner: Dict[str, int] = {}
    for mod in root.modules():
        if isinstance(mod, MultiBitGatedQuantizer) and mod.frozen_idx is not None:
            oname = str(getattr(mod._gate_owner, "_mixed_bit_module_name", mod.module_name))
            frozen_by_owner[oname] = int(mod.frozen_idx)

    if is_op96_model(model):
        block_ops = getattr(root, "_mixed_bit_block_ops", None)
        inv_tau = 1.0 / max(float(tau), 1e-4)
        soft_bits_f: Dict[str, float] = {}
        soft_bits_sq_f: Dict[str, float] = {}
        hard_bits_f: Dict[str, float] = {}
        hard_labels: Dict[str, str] = {}
        w_counts: Dict[str, int] = {}
        a_counts: Dict[str, int] = {}
        all_counts: Dict[str, int] = {}
        ent_vals: List[float] = []
        margins: List[float] = []

        for name, owner in owners:
            eff_bits = tuple(getattr(owner, "_mixed_bit_effective_bits", EFFECTIVE_BITS))
            labels = tuple(getattr(owner, "_mixed_bit_labels", BIT_LABELS))
            alpha = owner.mixed_bit_alpha.detach()
            probs = F.softmax(alpha * inv_tau, dim=0)
            log_k = math.log(max(2, len(eff_bits)))
            ent_vals.append(float((-(probs * torch.log(probs.clamp_min(1e-8))).sum() / log_k).item()))
            sv = sorted(alpha.cpu().tolist(), reverse=True)
            margins.append(float(sv[0] - sv[1]) if len(sv) >= 2 else 0.0)
            hard_idx = frozen_by_owner.get(name, int(alpha.argmax().item()))
            if name in frozen_by_owner:
                soft_bits_f[name] = float(eff_bits[hard_idx])
                soft_bits_sq_f[name] = float(eff_bits[hard_idx]) ** 2
            else:
                soft_bits_f[name] = sum(float(probs[i].item()) * float(eff_bits[i]) for i in range(len(eff_bits)))
                soft_bits_sq_f[name] = sum(float(probs[i].item()) * (float(eff_bits[i]) ** 2) for i in range(len(eff_bits)))
            hard_bits_f[name] = float(eff_bits[hard_idx])
            lbl = str(labels[hard_idx])
            hard_labels[name] = lbl
            all_counts[lbl] = all_counts.get(lbl, 0) + 1
            if getattr(owner, "_mixed_bit_role", "weight") == "weight":
                w_counts[lbl] = w_counts.get(lbl, 0) + 1
            else:
                a_counts[lbl] = a_counts.get(lbl, 0) + 1

        soft_m = evaluate_op96_bits_metrics(block_ops, soft_bits_f, bits_sq_by_gate=soft_bits_sq_f)
        hard_m = evaluate_op96_bits_metrics(block_ops, hard_bits_f)
        margins_sorted = sorted(margins)
        med_margin = margins_sorted[len(margins_sorted) // 2] if margins_sorted else 0.0
        mean_ent = sum(ent_vals) / max(1, len(ent_vals))
        gran = get_mixed_bit_granularity(model)
        blk_tokens = []
        attn_mm_counts: Dict[str, int] = {}
        for blk in block_ops:
            b_idx = blk["block_idx"]
            bn = blk["block_name"]
            parts = []
            for op in ("qkv", "proj", "fc1", "fc2"):
                parts.append(f"{op}:{hard_labels[f'{bn}.{op}_w']}/{hard_labels[f'{bn}.{op}_a']}")
                if op == "qkv" and gran == "op108":
                    mm_lbl = hard_labels[f"{bn}.attn_mm_a"]
                    parts.append(f"mm:{mm_lbl}")
                    attn_mm_counts[mm_lbl] = attn_mm_counts.get(mm_lbl, 0) + 1
            blk_tokens.append(f"b{b_idx}[" + ",".join(parts) + "]")
        return {
            "granularity": gran,
            "num_gates": len(owners),
            "attn_mm_a_counts": attn_mm_counts,
            "soft_mean_bits": soft_m["mean_bits"],
            "hard_mean_bits": hard_m["mean_bits"],
            "soft_full_bitops_ratio": soft_m["full_bitops_ratio"],
            "hard_full_bitops_ratio": hard_m["full_bitops_ratio"],
            "soft_lin_bitops_ratio": soft_m["lin_bitops_ratio"],
            "hard_lin_bitops_ratio": hard_m["lin_bitops_ratio"],
            "soft_w_avg": soft_m["w_avg"],
            "hard_w_avg": hard_m["w_avg"],
            "soft_a_avg_mac": soft_m["a_avg_mac"],
            "hard_a_avg_mac": hard_m["a_avg_mac"],
            "soft_a_avg_lin": soft_m["a_avg_lin"],
            "hard_a_avg_lin": hard_m["a_avg_lin"],
            "gate_entropy": mean_ent,
            "med_margin": med_margin,
            "counts": all_counts,
            "w_counts": w_counts,
            "a_counts": a_counts,
            "profile": ";".join(blk_tokens),
        }

    eff_bits = tuple(getattr(owners[0][1], "_mixed_bit_effective_bits", EFFECTIVE_BITS))
    labels = tuple(getattr(owners[0][1], "_mixed_bit_labels", BIT_LABELS))
    inv_tau = 1.0 / max(float(tau), 1e-4)
    soft_sum = 0.0
    hard_sum = 0.0
    denom = 0.0
    counts = {lbl: 0 for lbl in labels}
    tokens = []
    for name, owner in owners:
        w = float(getattr(owner, "_mixed_bit_param_weight", 1.0))
        alpha = owner.mixed_bit_alpha.detach()
        probs = F.softmax(alpha * inv_tau, dim=0)
        hard_idx = frozen_by_owner.get(name, int(alpha.argmax().item()))
        soft_sum += w * sum(float(probs[i].item()) * eff_bits[i] for i in range(len(eff_bits)))
        hard_sum += w * eff_bits[hard_idx]
        denom += w
        label = labels[hard_idx]
        counts[label] += 1
        short = name.replace("blocks.", "b").replace(".attn", "A").replace(".mlp", "M")
        tokens.append(f"{short}:{label}")
    return {
        "granularity": "submodule",
        "soft_mean_bits": soft_sum / max(denom, 1.0),
        "hard_mean_bits": hard_sum / max(denom, 1.0),
        "counts": counts,
        "profile": ",".join(tokens),
    }


def enforce_frozen_mixed_bit_grad(model: nn.Module) -> None:
    root = maybe_unwrap_ddp(model)
    for _name, owner in iter_gate_owners(root):
        owner.mixed_bit_alpha.requires_grad_(False)
    for mod in root.modules():
        if isinstance(mod, MultiBitGatedQuantizer) and mod.frozen_idx is not None:
            chosen = int(mod.frozen_idx)
            for b_idx, branch in enumerate(mod.branches):
                if b_idx != chosen:
                    for p in branch.parameters():
                        p.requires_grad_(False)
