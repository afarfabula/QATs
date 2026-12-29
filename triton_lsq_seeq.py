"""Exact-math fused Triton kernels for LearnableBias + LsqQuantizer(+4v) + SEEQ + LearnableBias.

Design invariants (zero computation-graph drift):
1. All internal arithmetic (bias add, div by clamped scale, clamp, round-half-to-even via rintf,
   SEEQ Bernoulli mask, scale mul, post-bias add, and STE gradients) runs in FP32.
2. clip(alpha, eps) uses exact OFQ STE semantics: forward max(alpha, eps), backward d_clip/d_alpha = 1.
3. clamp(u, thd_neg, thd_pos) backward uses exact PyTorch boundary semantics: (u >= neg) & (u <= pos).
4. SEEQ stochastic mask uses stateless counter-based Philox RNG (tl.rand(seed, idx)) so backward
   recomputes (u, uc, q) in registers with ZERO mask/u/uc/q tensor allocation in HBM.
5. Output dtype defaults to match unmodified PyTorch eager semantics (FP32 when bias/scale is FP32,
   or explicit out_dtype=bf16 when testing bandwidth-optimal BF16 I/O).
6. Supports:
   - LsqQuantizer (S_MODE=0: per-channel along row_mod = N or N*H)
   - LsqQuantizer4v (S_MODE=1: per-channel along col = C)
   - per-tensor (S_MODE=2: single scalar s)
   - bit==0 / bit>=2 standard & subgrid rounding (ROUND_MODE=0)
   - bit==1 signed binary & subgrid rounding (ROUND_MODE=1)
   - high_div=None (FP bypass, SEEQ direct) or int >= 1 (staircase)
   - Optional fused pre-bias (move_b4) & post-bias (move_aft) with optional bias_row_mod (for qkx!)
   - Exact forward_detached_scale semantics (skip ds when s_requires_grad=False).
"""

from __future__ import annotations

import math
import types
from typing import Optional, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_subgrid_scalar(x, div: tl.constexpr, is_binary: tl.constexpr):
    if div == 0:
        # div == 0 encodes high_div=None (FP bypass)
        return x
    if is_binary:
        if div == 1:
            return tl.where(x >= 0.0, 1.0, -1.0)
        else:
            fdiv = div * 1.0
            return tl.div_rn(tl.extra.cuda.libdevice.rint(x * fdiv - 0.5) + 0.5, fdiv)
    else:
        if div == 1:
            return tl.extra.cuda.libdevice.rint(x)
        else:
            fdiv = div * 1.0
            return tl.div_rn(tl.extra.cuda.libdevice.rint(x * fdiv), fdiv)


@triton.jit
def _lsq_seeq_fwd_kernel(
    x_ptr, b4_ptr, s_ptr, aft_ptr, y_ptr,
    n_rows, n_cols, s_mod, bias_row_mod,
    thd_neg, thd_pos, eps, prob, seed,
    HAS_B4: tl.constexpr,
    HAS_AFT: tl.constexpr,
    S_MODE: tl.constexpr,      # 0: row % s_mod, 1: col, 2: scalar s[0]
    HIGH_DIV: tl.constexpr,    # 0 means None (FP bypass)
    LOW_DIV: tl.constexpr,
    IS_BINARY: tl.constexpr,
    USE_SEEQ: tl.constexpr,    # True when training & enabled & high_div != low_div
    BLOCK_C: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid_r = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    col_mask = cols < n_cols

    if S_MODE == 1:
        s_col = tl.load(s_ptr + cols, mask=col_mask, other=1.0).to(tl.float32)
        s_col = tl.maximum(s_col, eps)
    elif S_MODE == 2:
        s_scalar = tl.maximum(tl.load(s_ptr).to(tl.float32), eps)

    r_start = pid_r * ROWS_PER_PROG
    for dr in tl.static_range(0, ROWS_PER_PROG):
        row = r_start + dr
        if row < n_rows:
            row_off = row * n_cols
            idx = row_off + cols
            x = tl.load(x_ptr + idx, mask=col_mask, other=0.0).to(tl.float32)

            if HAS_B4 or HAS_AFT:
                b_col = (row % bias_row_mod) * n_cols + cols
            if HAS_B4:
                b4 = tl.load(b4_ptr + b_col, mask=col_mask, other=0.0).to(tl.float32)
                x = x + b4

            if S_MODE == 0:
                s = tl.maximum(tl.load(s_ptr + (row % s_mod)).to(tl.float32), eps)
            elif S_MODE == 1:
                s = s_col
            else:
                s = s_scalar

            u = tl.div_rn(x, s)
            uc = tl.minimum(tl.maximum(u, thd_neg), thd_pos)
            q_lo = _round_subgrid_scalar(uc, LOW_DIV, IS_BINARY)
            if USE_SEEQ:
                q_hi = _round_subgrid_scalar(uc, HIGH_DIV, IS_BINARY)
                rnd = tl.rand(seed, idx)
                q = tl.where(rnd < prob, q_hi, q_lo)
            else:
                q = q_lo

            y = q * s
            if HAS_AFT:
                aft = tl.load(aft_ptr + b_col, mask=col_mask, other=0.0).to(tl.float32)
                y = y + aft

            tl.store(y_ptr + idx, y.to(y_ptr.dtype.element_ty), mask=col_mask)


@triton.jit
def _lsq_seeq_bwd_dx_ds_kernel(
    dy_ptr, x_ptr, b4_ptr, s_ptr, dx_ptr, ds_ptr,
    n_rows, n_cols, s_mod, bias_row_mod,
    thd_neg, thd_pos, eps, prob, seed, s_grad_scale,
    HAS_B4: tl.constexpr,
    NEED_DS: tl.constexpr,
    S_MODE: tl.constexpr,      # 0: row % s_mod, 1: col, 2: scalar s[0]
    HIGH_DIV: tl.constexpr,
    LOW_DIV: tl.constexpr,
    IS_BINARY: tl.constexpr,
    USE_SEEQ: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    pid_r = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    col_mask = cols < n_cols

    if S_MODE == 1:
        s_col = tl.maximum(tl.load(s_ptr + cols, mask=col_mask, other=1.0).to(tl.float32), eps)
        if NEED_DS:
            ds_acc_col = tl.zeros([BLOCK_C], dtype=tl.float32)
    elif S_MODE == 2:
        s_scalar = tl.maximum(tl.load(s_ptr).to(tl.float32), eps)
        if NEED_DS:
            ds_acc_scalar = 0.0

    r_start = pid_r * ROWS_PER_PROG
    for dr in tl.static_range(0, ROWS_PER_PROG):
        row = r_start + dr
        if row < n_rows:
            idx = row * n_cols + cols
            dy = tl.load(dy_ptr + idx, mask=col_mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + idx, mask=col_mask, other=0.0).to(tl.float32)
            if HAS_B4:
                b_col = (row % bias_row_mod) * n_cols + cols
                x = x + tl.load(b4_ptr + b_col, mask=col_mask, other=0.0).to(tl.float32)

            if S_MODE == 0:
                s_idx = row % s_mod
                s = tl.maximum(tl.load(s_ptr + s_idx).to(tl.float32), eps)
            elif S_MODE == 1:
                s = s_col
            else:
                s = s_scalar

            u = tl.div_rn(x, s)
            in_range = (u >= thd_neg) & (u <= thd_pos)
            dx = tl.where(in_range, dy, 0.0)
            tl.store(dx_ptr + idx, dx.to(dx_ptr.dtype.element_ty), mask=col_mask)

            if NEED_DS:
                uc = tl.minimum(tl.maximum(u, thd_neg), thd_pos)
                q_lo = _round_subgrid_scalar(uc, LOW_DIV, IS_BINARY)
                if USE_SEEQ:
                    q_hi = _round_subgrid_scalar(uc, HIGH_DIV, IS_BINARY)
                    rnd = tl.rand(seed, idx)
                    q = tl.where(rnd < prob, q_hi, q_lo)
                else:
                    q = q_lo
                ds_elem = dy * tl.where(in_range, q - u, q)
                ds_elem = tl.where(col_mask, ds_elem, 0.0)
                if S_MODE == 0:
                    tl.atomic_add(ds_ptr + s_idx, tl.sum(ds_elem, axis=0) * s_grad_scale)
                elif S_MODE == 1:
                    ds_acc_col += ds_elem
                else:
                    ds_acc_scalar += tl.sum(ds_elem, axis=0)

    if NEED_DS:
        if S_MODE == 1:
            tl.atomic_add(ds_ptr + cols, ds_acc_col * s_grad_scale, mask=col_mask)
        elif S_MODE == 2:
            tl.atomic_add(ds_ptr, ds_acc_scalar * s_grad_scale)


@triton.jit
def _lsq_seeq_bwd_fast_s0_kernel(
    dy_ptr, x_ptr, b4_ptr, s_ptr, dx_ptr, ds_part_ptr,
    n_rows, n_cols, s_mod, bias_row_mod,
    thd_neg, thd_pos, eps, prob, seed, s_grad_scale,
    n_groups,
    HAS_B4: tl.constexpr,
    NEED_DS: tl.constexpr,
    HIGH_DIV: tl.constexpr,
    LOW_DIV: tl.constexpr,
    IS_BINARY: tl.constexpr,
    USE_SEEQ: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Deterministic, contention-free backward for S_MODE=0 (most common: fc1/fc2/proj/qkv/qkx/softmax).
    Grid: (n_groups, s_mod). Each CTA owns 1 channel s_idx and sums over a slice of outer batches!
    For B=128, H=1..3, total outer batches = n_rows // s_mod (128 or 384).
    """
    pid_g = tl.program_id(0)
    s_idx = tl.program_id(1)
    cols = tl.arange(0, BLOCK_C)
    col_mask = cols < n_cols

    s = tl.maximum(tl.load(s_ptr + s_idx).to(tl.float32), eps)
    total_outer = n_rows // s_mod
    per_g = (total_outer + n_groups - 1) // n_groups
    o_start = pid_g * per_g
    o_end = tl.minimum(o_start + per_g, total_outer)

    ds_acc = 0.0
    for o in range(o_start, o_end):
        row = o * s_mod + s_idx
        idx = row * n_cols + cols
        dy = tl.load(dy_ptr + idx, mask=col_mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + idx, mask=col_mask, other=0.0).to(tl.float32)
        if HAS_B4:
            b_col = (row % bias_row_mod) * n_cols + cols
            x = x + tl.load(b4_ptr + b_col, mask=col_mask, other=0.0).to(tl.float32)

        u = x / s
        in_range = (u >= thd_neg) & (u <= thd_pos)
        dx = tl.where(in_range, dy, 0.0)
        tl.store(dx_ptr + idx, dx.to(dx_ptr.dtype.element_ty), mask=col_mask)

        if NEED_DS:
            uc = tl.minimum(tl.maximum(u, thd_neg), thd_pos)
            q_lo = _round_subgrid_scalar(uc, LOW_DIV, IS_BINARY)
            if USE_SEEQ:
                q_hi = _round_subgrid_scalar(uc, HIGH_DIV, IS_BINARY)
                rnd = tl.rand(seed, idx)
                q = tl.where(rnd < prob, q_hi, q_lo)
            else:
                q = q_lo
            ds_elem = dy * tl.where(in_range, q - u, q)
            ds_elem = tl.where(col_mask, ds_elem, 0.0)
            ds_acc += tl.sum(ds_elem, axis=0)

    if NEED_DS:
        tl.store(ds_part_ptr + pid_g * s_mod + s_idx, ds_acc * s_grad_scale)


@triton.jit
def _reduce_bias_kernel(
    dx_ptr, dy_ptr, db4_part_ptr, daft_part_ptr,
    n_rows, n_cols, bias_row_mod, n_splits,
    NEED_DB4: tl.constexpr,
    NEED_DAFT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Deterministic partial reduction for LearnableBias grads over rows (supporting bias_row_mod > 1)."""
    pid_s = tl.program_id(0)
    b_r = tl.program_id(1)
    cols = tl.arange(0, BLOCK_C)
    col_mask = cols < n_cols

    total_outer = n_rows // bias_row_mod
    per_s = (total_outer + n_splits - 1) // n_splits
    o_start = pid_s * per_s
    o_end = tl.minimum(o_start + per_s, total_outer)

    acc_b4 = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc_aft = tl.zeros([BLOCK_C], dtype=tl.float32)
    for o in range(o_start, o_end):
        row = o * bias_row_mod + b_r
        idx = row * n_cols + cols
        if NEED_DB4:
            acc_b4 += tl.load(dx_ptr + idx, mask=col_mask, other=0.0).to(tl.float32)
        if NEED_DAFT:
            acc_aft += tl.load(dy_ptr + idx, mask=col_mask, other=0.0).to(tl.float32)

    out_off = (pid_s * bias_row_mod + b_r) * n_cols + cols
    if NEED_DB4:
        tl.store(db4_part_ptr + out_off, acc_b4, mask=col_mask)
    if NEED_DAFT:
        tl.store(daft_part_ptr + out_off, acc_aft, mask=col_mask)


_SEED_COUNTER = 0


def _next_philox_seed(x: torch.Tensor) -> int:
    global _SEED_COUNTER
    _SEED_COUNTER += 1
    # Zero-sync deterministic int32 Philox seed for stateless RNG recompute in backward.
    # Mix device index so DDP ranks use independent reproducible streams.
    dev_idx = 0 if x.device.index is None else int(x.device.index)
    base = (int(torch.initial_seed()) ^ (dev_idx * 1000003)) & 0xFFFFFFFF
    return int(((base ^ (_SEED_COUNTER * 2654435761)) * 2246822519) & 0x7FFFFFFF)

def _choose_block_c(n_cols: int) -> Tuple[int, int]:
    block_c = triton.next_power_of_2(n_cols)
    if block_c <= 256:
        return block_c, 4
    elif block_c <= 1024:
        return block_c, 4
    return block_c, 8


class _TritonLsqSeeqFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        s: torch.Tensor,
        b4: Optional[torch.Tensor],
        aft: Optional[torch.Tensor],
        s_mode: int,
        bias_row_mod: int,
        thd_neg: float,
        thd_pos: float,
        eps: float,
        s_grad_scale: float,
        high_div: int,
        low_div: int,
        is_binary: bool,
        use_seeq: bool,
        prob: float,
        out_dtype: torch.dtype,
    ):
        orig_shape = x.shape
        x_c = x.contiguous()
        n_cols = orig_shape[-1]
        n_rows = x_c.numel() // n_cols
        s_mod = s.numel() if s_mode == 0 else 1

        has_b4 = b4 is not None
        has_aft = aft is not None
        b4_c = b4.contiguous() if has_b4 else s
        aft_c = aft.contiguous() if has_aft else s
        s_c = s.contiguous()

        # Zero-sync deterministic int32 Philox seed for stateless RNG recompute in backward
        seed = _next_philox_seed(x_c) if use_seeq else 0

        y = torch.empty(orig_shape, device=x_c.device, dtype=out_dtype)
        block_c, num_warps = _choose_block_c(n_cols)
        rows_per_prog = 4 if n_cols <= 256 else 1
        grid = (triton.cdiv(n_rows, rows_per_prog),)
        _lsq_seeq_fwd_kernel[grid](
            x_c, b4_c, s_c, aft_c, y,
            n_rows, n_cols, s_mod, bias_row_mod,
            float(thd_neg), float(thd_pos), float(eps), float(prob), seed,
            HAS_B4=has_b4,
            HAS_AFT=has_aft,
            S_MODE=s_mode,
            HIGH_DIV=int(high_div),
            LOW_DIV=int(low_div),
            IS_BINARY=bool(is_binary),
            USE_SEEQ=bool(use_seeq),
            BLOCK_C=block_c,
            ROWS_PER_PROG=rows_per_prog,
            num_warps=num_warps,
        )

        # Save ONLY (x_c, s_c, b4_c) — zero u/uc/q/mask saved!
        ctx.save_for_backward(x_c, s_c, b4_c if has_b4 else None)
        ctx.orig_shape = orig_shape
        ctx.n_rows = n_rows
        ctx.n_cols = n_cols
        ctx.s_mod = s_mod
        ctx.bias_row_mod = bias_row_mod
        ctx.s_mode = s_mode
        ctx.thd_neg = float(thd_neg)
        ctx.thd_pos = float(thd_pos)
        ctx.eps = float(eps)
        ctx.s_grad_scale = float(s_grad_scale)
        ctx.high_div = int(high_div)
        ctx.low_div = int(low_div)
        ctx.is_binary = bool(is_binary)
        ctx.use_seeq = bool(use_seeq)
        ctx.prob = float(prob)
        ctx.seed = seed
        ctx.has_b4 = has_b4
        ctx.has_aft = has_aft
        ctx.b4_shape = b4.shape if has_b4 else None
        ctx.aft_shape = aft.shape if has_aft else None
        ctx.b4_dtype = b4.dtype if has_b4 else None
        ctx.aft_dtype = aft.dtype if has_aft else None
        ctx.s_shape = s.shape
        ctx.s_dtype = s.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, s_c, b4_saved = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_ds = ctx.needs_input_grad[1]
        need_db4 = ctx.has_b4 and ctx.needs_input_grad[2]
        need_daft = ctx.has_aft and ctx.needs_input_grad[3]

        dx = torch.empty(ctx.orig_shape, device=x_c.device, dtype=x_c.dtype)
        b4_ptr = b4_saved if ctx.has_b4 else s_c
        block_c, num_warps = _choose_block_c(ctx.n_cols)

        if ctx.s_mode == 0 and (ctx.n_rows % ctx.s_mod == 0):
            total_outer = ctx.n_rows // ctx.s_mod
            n_groups = min(32, total_outer)
            if need_ds:
                ds_part = torch.empty((n_groups, ctx.s_mod), device=x_c.device, dtype=torch.float32)
            else:
                ds_part = s_c
            _lsq_seeq_bwd_fast_s0_kernel[(n_groups, ctx.s_mod)](
                dy_c, x_c, b4_ptr, s_c, dx, ds_part,
                ctx.n_rows, ctx.n_cols, ctx.s_mod, ctx.bias_row_mod,
                ctx.thd_neg, ctx.thd_pos, ctx.eps, ctx.prob, ctx.seed, ctx.s_grad_scale,
                n_groups,
                HAS_B4=ctx.has_b4,
                NEED_DS=need_ds,
                HIGH_DIV=ctx.high_div,
                LOW_DIV=ctx.low_div,
                IS_BINARY=ctx.is_binary,
                USE_SEEQ=ctx.use_seeq,
                BLOCK_C=block_c,
                num_warps=num_warps,
            )
            ds = ds_part.sum(dim=0).view(ctx.s_shape).to(ctx.s_dtype) if need_ds else None
        else:
            ds_buf = torch.zeros(ctx.s_shape, device=x_c.device, dtype=torch.float32) if need_ds else s_c
            rows_per_prog = 4 if ctx.n_cols <= 256 else 1
            grid = (triton.cdiv(ctx.n_rows, rows_per_prog),)
            _lsq_seeq_bwd_dx_ds_kernel[grid](
                dy_c, x_c, b4_ptr, s_c, dx, ds_buf,
                ctx.n_rows, ctx.n_cols, ctx.s_mod, ctx.bias_row_mod,
                ctx.thd_neg, ctx.thd_pos, ctx.eps, ctx.prob, ctx.seed, ctx.s_grad_scale,
                HAS_B4=ctx.has_b4,
                NEED_DS=need_ds,
                S_MODE=ctx.s_mode,
                HIGH_DIV=ctx.high_div,
                LOW_DIV=ctx.low_div,
                IS_BINARY=ctx.is_binary,
                USE_SEEQ=ctx.use_seeq,
                BLOCK_C=block_c,
                ROWS_PER_PROG=rows_per_prog,
                num_warps=num_warps,
            )
            ds = ds_buf.to(ctx.s_dtype) if need_ds else None

        db4 = None
        daft = None
        if need_db4 or need_daft:
            if ctx.n_rows % ctx.bias_row_mod == 0:
                total_outer = ctx.n_rows // ctx.bias_row_mod
                n_splits = min(32, total_outer)
                db4_part = torch.empty((n_splits, ctx.bias_row_mod, ctx.n_cols), device=x_c.device, dtype=torch.float32) if need_db4 else dx
                daft_part = torch.empty((n_splits, ctx.bias_row_mod, ctx.n_cols), device=x_c.device, dtype=torch.float32) if need_daft else dy_c
                _reduce_bias_kernel[(n_splits, ctx.bias_row_mod)](
                    dx, dy_c, db4_part, daft_part,
                    ctx.n_rows, ctx.n_cols, ctx.bias_row_mod, n_splits,
                    NEED_DB4=need_db4,
                    NEED_DAFT=need_daft,
                    BLOCK_C=block_c,
                    num_warps=num_warps,
                )
                if need_db4:
                    db4 = db4_part.sum(dim=0).view(ctx.b4_shape).to(ctx.b4_dtype)
                if need_daft:
                    daft = daft_part.sum(dim=0).view(ctx.aft_shape).to(ctx.aft_dtype)
            else:
                if need_db4:
                    db4 = dx.float().sum(dim=tuple(range(dx.ndim - 1))).view(ctx.b4_shape).to(ctx.b4_dtype)
                if need_daft:
                    daft = dy_c.float().sum(dim=tuple(range(dy_c.ndim - 1))).view(ctx.aft_shape).to(ctx.aft_dtype)

        return (
            dx if need_dx else None,
            ds,
            db4,
            daft,
            None, None, None, None, None, None, None, None, None, None, None, None,
        )


def fused_bias_lsq_seeq_bias(
    x: torch.Tensor,
    s: torch.Tensor,
    b4: Optional[torch.Tensor] = None,
    aft: Optional[torch.Tensor] = None,
    *,
    per_channel: bool = True,
    s_per_col: bool = False,
    bias_row_mod: int = 1,
    thd_neg: float = -2.0,
    thd_pos: float = 1.0,
    eps: float = 1e-5,
    is_binary: bool = False,
    training: bool = True,
    curriculum_enabled: bool = False,
    high_div: Optional[int] = 1,
    low_div: int = 1,
    prob: float = 0.0,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if not per_channel:
        s_mode = 2
        s_grad_scale = 1.0 / ((thd_pos * x.numel()) ** 0.5)
    elif s_per_col:
        s_mode = 1
        outer = x.numel() // x.shape[-1]
        s_grad_scale = 1.0 / ((thd_pos * outer) ** 0.5)
    else:
        s_mode = 0
        # LsqQuantizer: dim=-2 is channel; reduce over all dims except -2
        ch = x.shape[-2]
        outer_inner = x.numel() // ch
        s_grad_scale = 1.0 / ((thd_pos * outer_inner) ** 0.5)

    if not training or not curriculum_enabled:
        eff_high, eff_low, eff_prob, use_seeq = 1, 1, 0.0, False
    elif prob <= 0.0 or high_div == low_div:
        eff_high, eff_low, eff_prob, use_seeq = int(low_div), int(low_div), 0.0, False
    elif prob >= 1.0:
        hd = 0 if high_div is None else int(high_div)
        eff_high, eff_low, eff_prob, use_seeq = hd, hd, 0.0, False
    else:
        hd = 0 if high_div is None else int(high_div)
        eff_high, eff_low, eff_prob, use_seeq = hd, int(low_div), float(prob), True

    if out_dtype is None:
        # Strict dtype match with PyTorch eager promotion rules
        out_dtype = torch.promote_types(x.dtype, s.dtype)
        if b4 is not None:
            out_dtype = torch.promote_types(out_dtype, b4.dtype)
        if aft is not None:
            out_dtype = torch.promote_types(out_dtype, aft.dtype)

    return _TritonLsqSeeqFn.apply(
        x, s, b4, aft,
        s_mode, bias_row_mod, thd_neg, thd_pos, eps, s_grad_scale,
        eff_high, eff_low, is_binary, use_seeq, eff_prob, out_dtype,
    )


def patch_model_triton_lsq_seeq(model: nn.Module, *, out_dtype: Optional[torch.dtype] = None) -> dict:
    """In-place opt-in patch of QLinear, LSQ_input, QAttention_qkreparam (qkx, v, softmax) to fused Triton kernels.
    ZERO changes to state_dict keys, parameter shapes, or computation graph math!
    Note: forward hooks attached directly to fused leaf modules (move_b4/input_quant_fn/move_aft) will not fire;
    callers should guard diagnostic hook modes (act_bin_margin_weight > 0, attention_quant_weight > 0).
    """
    from src.quantization.modules.qlinear import QLinear, LSQ_input
    from src.quantization.modules.attention import QAttention_qkreparam
    from src.quantization.quantizer.lsq import LsqQuantizer, LsqQuantizer4v

    stats = {"qlinear": 0, "lsq_input": 0, "qattn_qkreparam": 0, "softmax_lsq": 0}

    def _call_quant_with_bias(qmod, x, b4=None, aft=None, bias_row_mod=1, s_per_col=False):
        if bool(getattr(qmod, "activation_quant_bypass", False)):
            out = x + b4 if b4 is not None else x
            return out + aft if aft is not None else out
        if not qmod.initialized_alpha:
            if b4 is not None:
                if bias_row_mod == 1:
                    xin = x + b4
                else:
                    xin = (x.reshape(x.shape[0], -1, bias_row_mod * x.shape[-1]) + b4).reshape_as(x)
            else:
                xin = x
            qmod.init_from(xin)
        # Support forward_detached_scale (which sets qmod.__dict__['s'] = detached tensor)
        s_param = qmod.__dict__.get("s", qmod.s)
        is_bin = (int(qmod.bit) == 1) and (not bool(qmod.all_positive))
        return fused_bias_lsq_seeq_bias(
            x, s_param, b4, aft,
            per_channel=bool(qmod.per_channel),
            s_per_col=s_per_col,
            bias_row_mod=bias_row_mod,
            thd_neg=float(qmod.thd_neg),
            thd_pos=float(qmod.thd_pos),
            eps=1e-5,
            is_binary=is_bin,
            training=bool(qmod.training),
            curriculum_enabled=bool(getattr(qmod, "_curriculum_enabled", False)),
            high_div=getattr(qmod, "_curriculum_high_div", 1),
            low_div=int(getattr(qmod, "_curriculum_low_div", 1)),
            prob=float(getattr(qmod, "_curriculum_high_prob", 0.0)),
            out_dtype=out_dtype,
        )

    for name, mod in model.named_modules():
        if isinstance(mod, LSQ_input) and isinstance(mod.input_quant_fn, LsqQuantizer):
            def _lsq_input_fwd(self, input):
                return _call_quant_with_bias(
                    self.input_quant_fn, input,
                    b4=self.move_b4.bias, aft=self.move_aft.bias,
                    bias_row_mod=1, s_per_col=False,
                )
            mod.forward = types.MethodType(_lsq_input_fwd, mod)
            stats["lsq_input"] += 1

        elif isinstance(mod, QLinear) and isinstance(mod.input_quant_fn, LsqQuantizer):
            def _qlinear_fwd(self, input):
                if self.weight_quant_method == "statsq":
                    weight = self.statsq_fn(self.weight)
                elif self.weight_quant_method == "lsq":
                    weight = self.lsqw_fn(self.weight)
                else:
                    raise ValueError(f"Unknown quant_method: {self.weight_quant_method}")
                input = _call_quant_with_bias(
                    self.input_quant_fn, input,
                    b4=self.move_b4.bias, aft=self.move_aft.bias,
                    bias_row_mod=1, s_per_col=False,
                )
                out = nn.functional.linear(input, weight)
                if self.bias is not None:
                    out = out + self.bias
                return out
            mod.forward = types.MethodType(_qlinear_fwd, mod)
            stats["qlinear"] += 1

        elif isinstance(mod, QAttention_qkreparam):
            from src.quantization.modules.attention import (
                maybe_renormalize_post_quant_attention,
                select_attention_heads,
            )
            def _qattn_fwd(self, x):
                B, N, C = x.shape
                quant_x = self.quant_x_4_qkv(x)
                quant_v_weight = self.v_quant(self.v.weight)
                v_out = nn.functional.linear(quant_x, quant_v_weight) + self.v.bias
                # Fused move_v_b4 + quan_a_v_fn + move_v_aft (s_per_col=True)
                if isinstance(self.quan_a_v_fn, LsqQuantizer4v):
                    v_out = _call_quant_with_bias(
                        self.quan_a_v_fn, v_out,
                        b4=self.move_v_b4.bias, aft=self.move_v_aft.bias,
                        bias_row_mod=1, s_per_col=True,
                    )
                else:
                    v_out = self.move_v_aft(self.quan_a_v_fn(self.move_v_b4(v_out)))
                v = v_out.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

                mq = self.q.weight.reshape(self.num_heads, self.q.out_features // self.num_heads, self.q.in_features)
                mk = self.k.weight.reshape(self.num_heads, self.k.out_features // self.num_heads, self.k.in_features)
                mqk = mq.transpose(-2, -1).contiguous() @ mk
                mqk = mqk.reshape(self.num_heads * self.q.out_features, self.q.in_features)
                mqk_q = self.qk_quant(mqk).reshape(self.num_heads, self.q.in_features, self.q.in_features)

                qkx = torch.einsum("HDC, BCN -> BHDN", mqk_q, quant_x.transpose(-2, -1).contiguous())
                qkx = qkx.permute(0, 3, 1, 2).reshape(B, N * self.num_heads, C)
                # Fused move_qkx_b4 + quan_a_qkx_fn + move_qkx_aft (bias_row_mod=num_heads)
                if isinstance(self.quan_a_qkx_fn, LsqQuantizer):
                    quant_qkx = _call_quant_with_bias(
                        self.quan_a_qkx_fn, qkx,
                        b4=self.move_qkx_b4.bias, aft=self.move_qkx_aft.bias,
                        bias_row_mod=self.num_heads, s_per_col=False,
                    )
                else:
                    qkx = self.move_qkx_b4(qkx.reshape(B, N, self.num_heads * C)).reshape(B, N * self.num_heads, C)
                    quant_qkx = self.move_qkx_aft(self.quan_a_qkx_fn(qkx).reshape(B, N, self.num_heads * C)).reshape(B, N * self.num_heads, C)
                quant_qkx = quant_qkx.reshape(B, N, self.num_heads, -1).permute(0, 2, 3, 1)

                xqkx = torch.einsum("BNC,BHCD -> BHND", quant_x, quant_qkx)
                attn_prob = nn.functional.softmax(xqkx * self.scale, dim=-1)
                attn_prob_pre_quant = attn_prob if self.capture_attn_quant_output else None

                if not bool(getattr(self, "attention_softmax_fp", False)) and isinstance(self.quan_a_softmax_fn, LsqQuantizer):
                    attn_prob = _call_quant_with_bias(
                        self.quan_a_softmax_fn, attn_prob,
                        b4=None, aft=None,
                        bias_row_mod=1, s_per_col=False,
                    )
                elif not bool(getattr(self, "attention_softmax_fp", False)):
                    attn_prob = self.quan_a_softmax_fn(attn_prob)

                attn_prob = maybe_renormalize_post_quant_attention(self, attn_prob)
                collected_attn = select_attention_heads(attn_prob, self) if self.collect_attention else None
                attn_prob = self.attn_drop(attn_prob)

                attn_output = attn_prob @ v
                if self.capture_attn_quant_output and attn_prob_pre_quant is not None:
                    self._last_attn_quant_output_pair = (attn_prob_pre_quant @ v, attn_output)
                x = attn_output.transpose(1, 2).reshape(B, N, C)
                x = self.proj(x)
                x = self.proj_drop(x)
                return x, collected_attn
            mod.forward = types.MethodType(_qattn_fwd, mod)
            stats["qattn_qkreparam"] += 1
            if isinstance(mod.quan_a_softmax_fn, LsqQuantizer):
                stats["softmax_lsq"] += 1

    return stats
