#!/usr/bin/env python3
"""10-minute diagnostic probe for Op108 SEEQ-IQP (W in {1,2,3}, A in {2,3}).

Tests on real server checkpoints:
  1. FP32-Static (pretrained FP32 weights + W2A2 LSQ init, reproducing Mix-OFQ static prior)
  2. SEEQ-Ep25 (linyichen uniform W2A2 + SEEQ r=0.40 checkpoint-25, right past phase transition)
  3. SEEQ-Ep299-projfix (linyichen 300ep projfix W2A2 + SEEQ checkpoint-299)

Key scientific checks:
  - G2 ∩ G3 = ∅ artifact: how often does switching W2 -> W3 HURT KL (c_{i,3} > 0)?
  - LSQ scale mismatch on A2 -> A3: compare naive_keep_s vs range_match vs reinit_lsq
  - Exact 0-1 MILP (scipy.optimize.milp) with strict FullBitOPs <= 1.00x, LinBitOPs <= 1.00x, W_avg <= 2.00
  - Additivity check: predicted additive ΔKL vs actual simultaneous joint ΔKL & Top-1
  - Cross-checkpoint Spearman rank correlations & solved topology overlap
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import spearmanr

REPO_ROOT = Path("/home_ext/quyanyi/tiger/resume_repos/QATs")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "third_party/OFQ"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import src.deit_vision_transformer  # noqa: F401
from timm.models import create_model
import qat_launch as ql


N_TOKENS = 198
EMBED_DIM = 192
N_BLOCKS = 12

W_SLOTS = ("qkv_w", "proj_w", "fc1_w", "fc2_w")
A_SLOTS = ("qkv_a", "attn_mm_a", "proj_a", "fc1_a", "fc2_a")
W_CANDS = (1, 2, 3)
A_CANDS = (2, 3)

OP_PARAMS = {"qkv": 3 * EMBED_DIM * EMBED_DIM, "proj": 1 * EMBED_DIM * EMBED_DIM, "fc1": 4 * EMBED_DIM * EMBED_DIM, "fc2": 4 * EMBED_DIM * EMBED_DIM}
OP_MACS = {k: N_TOKENS * v for k, v in OP_PARAMS.items()}
ATTN_MM_SINGLE_MACS = N_TOKENS * N_TOKENS * EMBED_DIM  # QK^T = N^2 d, Attn@V = N^2 d


def build_qat_model(pretrained_path: str = "", load_ckpt: str = "") -> nn.Module:
    m = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
    if pretrained_path:
        sd = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd.get("state_dict", sd))
        m.load_state_dict(sd, strict=True)
    qmodules = [f"blocks.{i}.attn" for i in range(N_BLOCKS)] + [f"blocks.{i}.mlp" for i in range(N_BLOCKS)]
    args = SimpleNamespace(
        model_type="deit", quantized=True, qmodules=qmodules,
        wq_enable=True, aq_enable=True, wq_bitw=2, aq_bitw=2,
        wq_mode="statsq", aq_mode="lsq", wq_asym=False, wq_per_channel=True,
        wq_clip_learnable=True, aq_per_channel=True, aq_clip_learnable=True,
        apply_q_attn_dropout=False, act_layer="gelu", qk_reparam=True, qk_reparam_type=0,
        boundaryRange=0.005, pretrained_initialized=bool(pretrained_path),
        replace_ln_by_bn=False, local_rank=0, depth_weight_bit_profile=(), depth_act_bit_profile=(),
    )
    qm = ql.get_ofq_qat_model(m, args)
    if load_ckpt:
        # First initialize LSQ .s buffers with a dummy forward on GPU so state_dict keys match
        qm = qm.cuda().eval()
        with torch.no_grad():
            qm(torch.zeros(2, 3, 224, 224, device="cuda"))
        sd = torch.load(load_ckpt, map_location="cpu", weights_only=False)
        st = sd.get("state_dict", sd)
        st = {k[7:] if k.startswith("module.") else k: v for k, v in st.items()}
        missing, unexpected = qm.load_state_dict(st, strict=False)
        print(f"  Loaded {Path(load_ckpt).name}: epoch={sd.get('epoch')} metric={sd.get('metric')} missing={len(missing)} unexpected={len(unexpected)}")
    return qm.cuda().eval()


def build_teacher(ckpt_path: str) -> nn.Module:
    t = create_model("deit_tiny_distilled_patch16_224", num_classes=1000, drop_rate=0.0, pretrained=False, qqkkvv=False)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd.get("state_dict", sd))
    t.load_state_dict(sd, strict=True)
    return t.cuda().eval()


def load_cal_batches(data_root: str, split: str, n_samples: int, batch_size: int, seed: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    tf = transforms.Compose([
        transforms.Resize(248, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    ds = datasets.ImageFolder(str(Path(data_root) / split), transform=tf)
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False).tolist()
    loader = DataLoader(Subset(ds, idx), batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    batches = [(x.cuda(non_blocking=True), y.cuda(non_blocking=True)) for x, y in loader]
    return batches


def get_op108_quantizers(model: nn.Module, b: int, slot: str) -> List[nn.Module]:
    blk = model.blocks[b]
    if slot == "qkv_w":
        return [blk.attn.qk_quant, blk.attn.v_quant]
    if slot == "proj_w":
        return [blk.attn.proj.statsq_fn]
    if slot == "fc1_w":
        return [blk.mlp.fc1.statsq_fn]
    if slot == "fc2_w":
        return [blk.mlp.fc2.statsq_fn]
    if slot == "qkv_a":
        return [blk.attn.quant_x_4_qkv.input_quant_fn]
    if slot == "attn_mm_a":
        return [blk.attn.quan_a_qkx_fn, blk.attn.quan_a_v_fn, blk.attn.quan_a_softmax_fn]
    if slot == "proj_a":
        return [blk.attn.proj.input_quant_fn]
    if slot == "fc1_a":
        return [blk.mlp.fc1.input_quant_fn]
    if slot == "fc2_a":
        return [blk.mlp.fc2.input_quant_fn]
    raise KeyError(slot)


def set_lsq_bit(q: nn.Module, new_bit: int, mode: str = "range_match") -> Dict[str, Any]:
    """Mutate an LsqQuantizer / LsqQuantizer4v bit in-place and return backup state for exact restore."""
    backup = {
        "bit": q.bit,
        "thd_neg": q.thd_neg,
        "thd_pos": q.thd_pos,
        "initialized_alpha": q.initialized_alpha,
        "s": q.s.data.clone() if q.s is not None else None,
    }
    old_pos = float(q.thd_pos)
    old_neg = float(q.thd_neg)
    q.bit = int(new_bit)
    if q.all_positive:
        q.thd_neg = 0
        q.thd_pos = 1 if new_bit == 1 else (2 ** new_bit - 1)
    else:
        if new_bit == 1:
            q.thd_neg, q.thd_pos = -1, 1
        else:
            q.thd_neg = -(2 ** (new_bit - 1))
            q.thd_pos = (2 ** (new_bit - 1)) - 1

    if mode == "range_match" and q.s is not None:
        # Preserve exact clip range: unsigned [0, thd_pos*s], signed [-|thd_neg|*s, ...]
        if q.all_positive:
            ratio = old_pos / float(q.thd_pos)
        else:
            ratio = abs(old_neg) / float(abs(q.thd_neg))
        q.s.data.mul_(ratio)
    elif mode == "reinit_lsq":
        q.initialized_alpha = False
    elif mode == "naive_keep_s":
        pass
    else:
        raise ValueError(mode)
    return backup


def restore_lsq(q: nn.Module, backup: Dict[str, Any]) -> None:
    q.bit = backup["bit"]
    q.thd_neg = backup["thd_neg"]
    q.thd_pos = backup["thd_pos"]
    q.initialized_alpha = backup["initialized_alpha"]
    if backup["s"] is not None:
        if q.s is None or q.s.shape != backup["s"].shape:
            q.s = nn.Parameter(backup["s"].clone())
        else:
            q.s.data.copy_(backup["s"])



def extract_logits(out):
    if isinstance(out, tuple):
        first = out[0]
        if isinstance(first, tuple):
            return 0.5 * (first[0] + first[1])
        return first
    return out

@torch.no_grad()
def eval_kl_and_acc(
    model: nn.Module,
    batches: List[Tuple[torch.Tensor, torch.Tensor]],
    teacher_probs: List[torch.Tensor],
) -> Tuple[float, float]:
    kl_sum = 0.0
    correct = 0
    total = 0
    for (x, y), t_prob in zip(batches, teacher_probs):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
            logits = extract_logits(out)
        log_p = F.log_softmax(logits.float(), dim=-1)
        # Forward KL: sum_c p_T * (log p_T - log p_S)
        kl = F.kl_div(log_p, t_prob, reduction="batchmean")
        bs = x.size(0)
        kl_sum += float(kl.item()) * bs
        correct += int((logits.argmax(dim=-1) == y).sum().item())
        total += bs
    return kl_sum / max(1, total), 100.0 * correct / max(1, total)


def solve_op108_milp(
    c_w: Dict[str, Dict[int, float]],
    c_a: Dict[str, Dict[int, float]],
    max_full_bitops_ratio: float = 1.0,
    max_lin_bitops_ratio: float = 1.0,
    max_w_avg: float = 2.0,
) -> Dict[str, Any]:
    """Exact 0-1 MILP for Op108 (W in {1,2,3}, A in {2,3}) with exact bilinear linearization."""
    # Variable indexing:
    # u[b, op, k] for b in 0..11, op in (qkv,proj,fc1,fc2), k in 0..2 -> 48*3 = 144 binary vars
    # v[b, aslot, r] for b in 0..11, aslot in A_SLOTS, r in 0..1 -> 60*2 = 120 binary vars
    # z_lin[b, op, k, r] for 48 ops * 3 * 2 = 288 continuous vars in [0, 1]
    # z_qk[b, r1, r2] for 12 blocks * 2 * 2 = 48 continuous vars in [0, 1] (qkv_a * attn_mm_a)
    ops = ("qkv", "proj", "fc1", "fc2")
    idx_u = {}
    idx_v = {}
    idx_zl = {}
    idx_zq = {}
    cur = 0
    for b in range(N_BLOCKS):
        for op in ops:
            for k, wb in enumerate(W_CANDS):
                idx_u[(b, op, wb)] = cur; cur += 1
    n_u = cur
    for b in range(N_BLOCKS):
        for sl in A_SLOTS:
            for r, ab in enumerate(A_CANDS):
                idx_v[(b, sl, ab)] = cur; cur += 1
    n_uv = cur
    for b in range(N_BLOCKS):
        for op in ops:
            for wb in W_CANDS:
                for ab in A_CANDS:
                    idx_zl[(b, op, wb, ab)] = cur; cur += 1
    for b in range(N_BLOCKS):
        for a1 in A_CANDS:
            for a2 in A_CANDS:
                idx_zq[(b, a1, a2)] = cur; cur += 1
    n_vars = cur

    c_obj = np.zeros(n_vars, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int32)
    integrality[:n_uv] = 1
    for b in range(N_BLOCKS):
        for op in ops:
            key = f"blocks.{b}.{op}_w"
            for wb in W_CANDS:
                c_obj[idx_u[(b, op, wb)]] = float(c_w[key][wb])
        for sl in A_SLOTS:
            key = f"blocks.{b}.{sl}"
            for ab in A_CANDS:
                c_obj[idx_v[(b, sl, ab)]] = float(c_a[key][ab])

    rows_A = []
    lb_list = []
    ub_list = []

    def add_row(entries: List[Tuple[int, float]], lb: float, ub: float):
        row = np.zeros(n_vars, dtype=np.float64)
        for j, val in entries:
            row[j] += val
        rows_A.append(row)
        lb_list.append(lb)
        ub_list.append(ub)

    # One-hot constraints
    for b in range(N_BLOCKS):
        for op in ops:
            add_row([(idx_u[(b, op, wb)], 1.0) for wb in W_CANDS], 1.0, 1.0)
        for sl in A_SLOTS:
            add_row([(idx_v[(b, sl, ab)], 1.0) for ab in A_CANDS], 1.0, 1.0)

    # Bilinear McCormick exact constraints for z_lin = u * v
    for b in range(N_BLOCKS):
        for op in ops:
            asl = f"{op}_a"
            for wb in W_CANDS:
                iu = idx_u[(b, op, wb)]
                for ab in A_CANDS:
                    iv = idx_v[(b, asl, ab)]
                    iz = idx_zl[(b, op, wb, ab)]
                    add_row([(iz, 1.0), (iu, -1.0)], -np.inf, 0.0)
                    add_row([(iz, 1.0), (iv, -1.0)], -np.inf, 0.0)
                    add_row([(iz, 1.0), (iu, -1.0), (iv, -1.0)], -1.0, np.inf)

    # Bilinear exact constraints for z_qk = v_qkv_a * v_attn_mm_a
    for b in range(N_BLOCKS):
        for a1 in A_CANDS:
            iv1 = idx_v[(b, "qkv_a", a1)]
            for a2 in A_CANDS:
                iv2 = idx_v[(b, "attn_mm_a", a2)]
                iz = idx_zq[(b, a1, a2)]
                add_row([(iz, 1.0), (iv1, -1.0)], -np.inf, 0.0)
                add_row([(iz, 1.0), (iv2, -1.0)], -np.inf, 0.0)
                add_row([(iz, 1.0), (iv1, -1.0), (iv2, -1.0)], -1.0, np.inf)

    # Budget constraints
    w2a2_lin_bitops = 4.0 * N_BLOCKS * sum(OP_MACS.values())
    w2a2_full_bitops = 4.0 * N_BLOCKS * (sum(OP_MACS.values()) + 2.0 * ATTN_MM_SINGLE_MACS)
    total_w_params = float(N_BLOCKS * sum(OP_PARAMS.values()))

    # 1. Linear BitOPs <= max_lin_bitops_ratio * W2A2
    lin_entries = []
    for b in range(N_BLOCKS):
        for op in ops:
            m = float(OP_MACS[op])
            for wb in W_CANDS:
                for ab in A_CANDS:
                    lin_entries.append((idx_zl[(b, op, wb, ab)], m * wb * ab))
    add_row(lin_entries, -np.inf, max_lin_bitops_ratio * w2a2_lin_bitops)

    # 2. Full-Block BitOPs <= max_full_bitops_ratio * W2A2
    full_entries = list(lin_entries)
    for b in range(N_BLOCKS):
        for a1 in A_CANDS:
            for a2 in A_CANDS:
                full_entries.append((idx_zq[(b, a1, a2)], float(ATTN_MM_SINGLE_MACS) * a1 * a2))
        for a2 in A_CANDS:
            full_entries.append((idx_v[(b, "attn_mm_a", a2)], float(ATTN_MM_SINGLE_MACS) * (a2 * a2)))
    add_row(full_entries, -np.inf, max_full_bitops_ratio * w2a2_full_bitops)

    # 3. Weight AvgBit <= max_w_avg
    w_entries = []
    for b in range(N_BLOCKS):
        for op in ops:
            p = float(OP_PARAMS[op])
            for wb in W_CANDS:
                w_entries.append((idx_u[(b, op, wb)], p * wb))
    add_row(w_entries, -np.inf, max_w_avg * total_w_params)

    A_mat = np.vstack(rows_A)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(A_mat, lb_list, ub_list),
    )
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")

    x = res.x
    bits = {}
    for b in range(N_BLOCKS):
        for op in ops:
            chosen_w = max(W_CANDS, key=lambda wb: x[idx_u[(b, op, wb)]])
            bits[f"blocks.{b}.{op}_w"] = int(chosen_w)
        for sl in A_SLOTS:
            chosen_a = max(A_CANDS, key=lambda ab: x[idx_v[(b, sl, ab)]])
            bits[f"blocks.{b}.{sl}"] = int(chosen_a)

    metrics = evaluate_op108_metrics(bits)
    return {
        "bits": bits,
        "predicted_delta_kl": float(res.fun),
        "metrics": metrics,
        "status": int(res.status),
    }


def evaluate_op108_metrics(bits: Dict[str, int]) -> Dict[str, float]:
    lin_bo = 0.0
    mm_bo = 0.0
    w_num = 0.0
    a_mac_num = 0.0
    a_lin_num = 0.0
    lin_mac_tot = float(N_BLOCKS * sum(OP_MACS.values()))
    mm_mac_tot = float(N_BLOCKS * 2 * ATTN_MM_SINGLE_MACS)
    w_den = float(N_BLOCKS * sum(OP_PARAMS.values()))

    for b in range(N_BLOCKS):
        bn = f"blocks.{b}"
        aq = bits[f"{bn}.qkv_a"]
        am = bits[f"{bn}.attn_mm_a"]
        mm_bo += ATTN_MM_SINGLE_MACS * (aq * am + am * am)
        a_mac_num += ATTN_MM_SINGLE_MACS * (0.5 * (aq + am) + am)
        for op in ("qkv", "proj", "fc1", "fc2"):
            bw = bits[f"{bn}.{op}_w"]
            ba = bits[f"{bn}.{op}_a"]
            lin_bo += OP_MACS[op] * bw * ba
            w_num += OP_PARAMS[op] * bw
            a_mac_num += OP_MACS[op] * ba
            a_lin_num += OP_PARAMS[op] * ba

    return {
        "full_bitops_ratio": (lin_bo + mm_bo) / (4.0 * (lin_mac_tot + mm_mac_tot)),
        "lin_bitops_ratio": lin_bo / (4.0 * lin_mac_tot),
        "w_avg": w_num / w_den,
        "a_avg_mac": a_mac_num / (lin_mac_tot + mm_mac_tot),
        "a_avg_lin": a_lin_num / w_den,
    }


def probe_checkpoint(
    tag: str,
    model: nn.Module,
    cal_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    cal_t_probs: List[torch.Tensor],
    val_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    val_t_probs: List[torch.Tensor],
    act_mode: str = "range_match",
) -> Dict[str, Any]:
    t0 = time.time()
    base_kl, base_acc = eval_kl_and_acc(model, cal_batches, cal_t_probs)
    val_base_kl, val_base_acc = eval_kl_and_acc(model, val_batches, val_t_probs)
    print(f"\n================ PROBE [{tag}] (act_mode={act_mode}) ================")
    print(f"  Baseline W2A2: cal_KL={base_kl:.5f} cal_Acc={base_acc:.2f}% | val_KL={val_base_kl:.5f} val_Acc={val_base_acc:.2f}%")

    c_w: Dict[str, Dict[int, float]] = {}
    c_a: Dict[str, Dict[int, float]] = {}

    # 1. Measure 48 weight nodes (W=1, W=3)
    for b in range(N_BLOCKS):
        for slot in W_SLOTS:
            key = f"blocks.{b}.{slot}"
            qs = get_op108_quantizers(model, b, slot)
            c_w[key] = {2: 0.0}
            for wb in (1, 3):
                for q in qs:
                    q.num_bits = wb
                kl, _ = eval_kl_and_acc(model, cal_batches, cal_t_probs)
                c_w[key][wb] = kl - base_kl
                for q in qs:
                    q.num_bits = 2

    # 2. Measure 60 activation nodes (A=3)
    for b in range(N_BLOCKS):
        for slot in A_SLOTS:
            key = f"blocks.{b}.{slot}"
            qs = get_op108_quantizers(model, b, slot)
            c_a[key] = {2: 0.0}
            backups = [set_lsq_bit(q, 3, mode=act_mode) for q in qs]
            if act_mode == "reinit_lsq":
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        model(cal_batches[0][0])
            kl, _ = eval_kl_and_acc(model, cal_batches, cal_t_probs)
            c_a[key][3] = kl - base_kl
            for q, bk in zip(qs, backups):
                restore_lsq(q, bk)

    # Diagnostics on G2 ∩ G3 = ∅ and LSQ scale effects!
    w1_vals = [c_w[k][1] for k in sorted(c_w)]
    w3_vals = [c_w[k][3] for k in sorted(c_w)]
    a3_vals = [c_a[k][3] for k in sorted(c_a)]
    w3_worse = sum(1 for v in w3_vals if v > 0)
    a3_worse = sum(1 for v in a3_vals if v > 0)
    print(f"  [Diag] W2->W1 ΔKL: min={min(w1_vals):+.4f} med={np.median(w1_vals):+.4f} max={max(w1_vals):+.4f} (neg/better: {sum(v<0 for v in w1_vals)}/48)")
    print(f"  [Diag] W2->W3 ΔKL: min={min(w3_vals):+.4f} med={np.median(w3_vals):+.4f} max={max(w3_vals):+.4f} (WORSE c>0: {w3_worse}/48 !!)")
    print(f"  [Diag] A2->A3 ΔKL: min={min(a3_vals):+.4f} med={np.median(a3_vals):+.4f} max={max(a3_vals):+.4f} (WORSE c>0: {a3_worse}/60)")

    # Breakdown by slot type
    print("  [Slot Mean ΔKL]:")
    for sl in W_SLOTS:
        v1 = np.mean([c_w[f"blocks.{b}.{sl}"][1] for b in range(N_BLOCKS)])
        v3 = np.mean([c_w[f"blocks.{b}.{sl}"][3] for b in range(N_BLOCKS)])
        print(f"    {sl:10s}: W1={v1:+.5f}, W3={v3:+.5f}")
    for sl in A_SLOTS:
        v3 = np.mean([c_a[f"blocks.{b}.{sl}"][3] for b in range(N_BLOCKS)])
        print(f"    {sl:10s}: A3={v3:+.5f}")

    # Solve exact 0-1 MILP
    sol = solve_op108_milp(c_w, c_a, max_full_bitops_ratio=1.0, max_lin_bitops_ratio=1.0, max_w_avg=2.0)
    bits = sol["bits"]
    w_cnt = {1: 0, 2: 0, 3: 0}
    a_cnt = {2: 0, 3: 0}
    for k, v in bits.items():
        if k.endswith("_w"):
            w_cnt[v] += 1
        else:
            a_cnt[v] += 1

    # Apply ALL 108 chosen bits simultaneously and test ACTUAL joint KL & Acc!
    act_backups = []
    for b in range(N_BLOCKS):
        for slot in W_SLOTS:
            wb = bits[f"blocks.{b}.{slot}"]
            for q in get_op108_quantizers(model, b, slot):
                q.num_bits = wb
        for slot in A_SLOTS:
            ab = bits[f"blocks.{b}.{slot}"]
            if ab != 2:
                for q in get_op108_quantizers(model, b, slot):
                    act_backups.append((q, set_lsq_bit(q, ab, mode=act_mode)))
    if act_mode == "reinit_lsq":
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model(cal_batches[0][0])

    joint_cal_kl, joint_cal_acc = eval_kl_and_acc(model, cal_batches, cal_t_probs)
    joint_val_kl, joint_val_acc = eval_kl_and_acc(model, val_batches, val_t_probs)

    # Restore model to clean W2A2
    for b in range(N_BLOCKS):
        for slot in W_SLOTS:
            for q in get_op108_quantizers(model, b, slot):
                q.num_bits = 2
    for q, bk in act_backups:
        restore_lsq(q, bk)

    print(f"  [MILP Solved] FullBitOPs={sol['metrics']['full_bitops_ratio']:.4f}x Lin={sol['metrics']['lin_bitops_ratio']:.4f}x W_avg={sol['metrics']['w_avg']:.4f} A_mac={sol['metrics']['a_avg_mac']:.4f}")
    print(f"  [Counts] W={w_cnt} | A={a_cnt}")
    print(f"  [Additivity Check] Predicted ΔKL={sol['predicted_delta_kl']:+.5f} | ACTUAL Joint cal ΔKL={joint_cal_kl - base_kl:+.5f} (cal Acc: {base_acc:.2f}% -> {joint_cal_acc:.2f}%) | val ΔKL={joint_val_kl - val_base_kl:+.5f} (val Acc: {val_base_acc:.2f}% -> {joint_val_acc:.2f}%)")
    print("  Block | qkv(W/A)  attnMM_A  proj(W/A)  fc1(W/A)  fc2(W/A)")
    for b in range(N_BLOCKS):
        bn = f"blocks.{b}"
        print(f"    b{b:2d} |   {bits[f'{bn}.qkv_w']}/{bits[f'{bn}.qkv_a']}       A{bits[f'{bn}.attn_mm_a']}       {bits[f'{bn}.proj_w']}/{bits[f'{bn}.proj_a']}       {bits[f'{bn}.fc1_w']}/{bits[f'{bn}.fc1_a']}       {bits[f'{bn}.fc2_w']}/{bits[f'{bn}.fc2_a']}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")

    return {
        "tag": tag,
        "act_mode": act_mode,
        "base_cal_kl": base_kl,
        "base_cal_acc": base_acc,
        "base_val_kl": val_base_kl,
        "base_val_acc": val_base_acc,
        "joint_cal_kl": joint_cal_kl,
        "joint_cal_acc": joint_cal_acc,
        "joint_val_kl": joint_val_kl,
        "joint_val_acc": joint_val_acc,
        "predicted_delta_kl": sol["predicted_delta_kl"],
        "w3_worse_count": w3_worse,
        "a3_worse_count": a3_worse,
        "w_counts": w_cnt,
        "a_counts": a_cnt,
        "metrics": sol["metrics"],
        "bits": bits,
        "c_w": c_w,
        "c_a": c_a,
    }


def main():
    teacher_path = "/home_ext/quyanyi/qat_weights/deit_tiny_distilled_patch16_224-b40b3cf7.pth"
    data_root = "/datadisk2/linyichen/OFQ/ImageNet-1K"
    out_dir = Path("/datadisk2/quyanyi/qat_runs/seeq_iqp_probe_20261228")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading calibration (1024 train) and eval (1024 val) batches + FP32 teacher...")
    cal_batches = load_cal_batches(data_root, "train", n_samples=1024, batch_size=128, seed=42)
    val_batches = load_cal_batches(data_root, "val", n_samples=1024, batch_size=128, seed=123)
    teacher = build_teacher(teacher_path)
    cal_t_probs, val_t_probs = [], []
    with torch.no_grad():
        for x, _ in cal_batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = teacher(x)
                logits = extract_logits(out)
            cal_t_probs.append(F.softmax(logits.float(), dim=-1))
        for x, _ in val_batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = teacher(x)
                logits = extract_logits(out)
            val_t_probs.append(F.softmax(logits.float(), dim=-1))
    del teacher
    torch.cuda.empty_cache()

    results = {}

    # 1. FP32-Static (W2A2 init from pretrained FP32)
    m_fp = build_qat_model(pretrained_path=teacher_path)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            m_fp(cal_batches[0][0])  # setup_alpha
    results["FP32_range"] = probe_checkpoint("FP32-Static", m_fp, cal_batches, cal_t_probs, val_batches, val_t_probs, act_mode="range_match")
    del m_fp; torch.cuda.empty_cache()

    # 2. SEEQ-Ep25 (compare naive_keep_s vs range_match vs reinit_lsq!)
    ep25_ckpt = "/datadisk2/linyichen/OFQ/outputs/stage2_scope/train/ofq_deit_t_w2a2_e50_seeq_all_ratio04_seed2026_4gpu_bs140/checkpoint-25.pth.tar"
    m_25 = build_qat_model(load_ckpt=ep25_ckpt)
    results["Ep25_range"] = probe_checkpoint("SEEQ-Ep25", m_25, cal_batches, cal_t_probs, val_batches, val_t_probs, act_mode="range_match")
    results["Ep25_naive"] = probe_checkpoint("SEEQ-Ep25", m_25, cal_batches, cal_t_probs, val_batches, val_t_probs, act_mode="naive_keep_s")
    results["Ep25_reinit"] = probe_checkpoint("SEEQ-Ep25", m_25, cal_batches, cal_t_probs, val_batches, val_t_probs, act_mode="reinit_lsq")
    del m_25; torch.cuda.empty_cache()

    # 3. SEEQ-Ep299-projfix
    ep299_ckpt = "/datadisk2/linyichen/OFQ/outputs/300轮全周期/deit-t/2bit-ratio搜索/ofq_deitt_w2a2_seeq_all_r040_projfix_e300cd10_4gpu_bs140_s42_190_20261213/checkpoint-299.pth.tar"
    m_299 = build_qat_model(load_ckpt=ep299_ckpt)
    results["Ep299_range"] = probe_checkpoint("SEEQ-Ep299-projfix", m_299, cal_batches, cal_t_probs, val_batches, val_t_probs, act_mode="range_match")
    del m_299; torch.cuda.empty_cache()

    # Cross-checkpoint correlation & overlap analysis
    print("\n================ CROSS-CHECKPOINT CORRELATION & OVERLAP ================")
    w_keys = sorted(results["FP32_range"]["c_w"].keys())
    a_keys = sorted(results["FP32_range"]["c_a"].keys())
    pairs = [("FP32_range", "Ep25_range"), ("FP32_range", "Ep299_range"), ("Ep25_range", "Ep299_range")]
    for k1, k2 in pairs:
        r1, r2 = results[k1], results[k2]
        rho_w1 = spearmanr([r1["c_w"][k][1] for k in w_keys], [r2["c_w"][k][1] for k in w_keys]).statistic
        rho_w3 = spearmanr([r1["c_w"][k][3] for k in w_keys], [r2["c_w"][k][3] for k in w_keys]).statistic
        rho_a3 = spearmanr([r1["c_a"][k][3] for k in a_keys], [r2["c_a"][k][3] for k in a_keys]).statistic
        exact_match = sum(1 for k in r1["bits"] if r1["bits"][k] == r2["bits"][k])
        w_match = sum(1 for k in w_keys if r1["bits"][k] == r2["bits"][k])
        a_match = sum(1 for k in a_keys if r1["bits"][k] == r2["bits"][k])
        print(f"  {k1:12s} vs {k2:12s}: Spearman(W1={rho_w1:+.3f}, W3={rho_w3:+.3f}, A3={rho_a3:+.3f}) | BitMatch={exact_match}/108 (W:{w_match}/48, A:{a_match}/60)")

    # Save full probe outputs
    (out_dir / "probe_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full diagnostic JSON to {out_dir / 'probe_summary.json'}")


if __name__ == "__main__":
    main()
