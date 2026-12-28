"""Training-only rounding curricula on the existing OFQ scale and clip range."""

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn


VALID_MODES = {"none", "direct", "staircase", "staircase_fp_mix"}
VALID_SCOPES = {"act", "weight", "all"}
VALID_GRANULARITIES = {"epoch", "step"}


def _validate_divisor(div: Optional[int]) -> None:
    if not isinstance(div, int) or isinstance(div, bool) or div < 1:
        raise ValueError(f"sub-grid divisor must be a positive integer, got {div!r}")


def _validate_subgrid_stages(stages: Sequence[Optional[int]]) -> None:
    if len(stages) < 2 or stages[-1] != 1:
        raise ValueError("sub-grid stages require at least two entries and must end at 1")
    previous = None
    for index, div in enumerate(stages):
        if index == 0 and div is None:
            continue
        _validate_divisor(div)
        if previous is not None and div > previous:
            raise ValueError("sub-grid stage divisors must be non-increasing")
        previous = div


def parse_subgrid_stages(raw: str) -> Tuple[Optional[int], ...]:
    """Parse divisors, with an optional continuous stage at the start."""
    tokens = [token.strip().lower() for token in raw.split(",")]
    stages = tuple(None if token in {"fp", "none", "inf"} else int(token) for token in tokens)
    _validate_subgrid_stages(stages)
    return stages


@dataclass(frozen=True)
class RoundCurriculumState:
    """Rounding grids and high-grid probability at one training position."""

    enabled: bool
    mode: str
    stage_index: int
    high_div: Optional[int]
    low_div: int
    high_prob: float
    progress: float


def compute_round_curriculum_state(
    epoch: int,
    total_epochs: int,
    mode: str,
    init_prob: float = 0.99,
    final_prob: float = 0.0,
    end_epoch_ratio: float = 0.4,
    stages: Sequence[Optional[int]] = (None, 4, 2, 1),
    batch_fraction: float = 0.0,
) -> RoundCurriculumState:
    """Resolve a zero-based epoch and optional batch position to a rounding policy."""
    if mode not in VALID_MODES:
        raise ValueError(f"invalid round curriculum mode: {mode!r}")
    if not 0.0 <= init_prob <= 1.0 or not 0.0 <= final_prob <= 1.0:
        raise ValueError("round curriculum probabilities must be in [0, 1]")
    if not total_epochs > 0:
        raise ValueError("total_epochs must be positive")
    if not 0.0 < end_epoch_ratio <= 1.0:
        raise ValueError("round curriculum end_epoch_ratio must be in (0, 1]")
    if not 0.0 <= batch_fraction <= 1.0:
        raise ValueError("batch_fraction must be in [0, 1]")
    if mode.startswith("staircase"):
        _validate_subgrid_stages(stages)

    end_epoch = max(1, int(total_epochs * end_epoch_ratio))
    raw_pos = float(epoch) + float(batch_fraction)
    progress = min(1.0, max(0.0, raw_pos / float(end_epoch)))
    if mode == "none" or raw_pos >= end_epoch:
        return RoundCurriculumState(False, mode, -1, 1, 1, 0.0, 1.0)

    if mode in {"direct", "staircase_fp_mix"}:
        cosine = 0.5 * (1.0 - math.cos(math.pi * progress))
        prob = init_prob + (final_prob - init_prob) * cosine
        if mode == "direct":
            return RoundCurriculumState(prob > 0.0, mode, 0, None, 1, prob, progress)
        discrete_stages = [div for div in stages if div is not None]
        index = min(len(discrete_stages) - 1, int(progress * len(discrete_stages)))
        return RoundCurriculumState(True, mode, index, None, discrete_stages[index], prob, progress)

    num_segments = len(stages) - 1
    scaled = progress * num_segments
    index = min(num_segments - 1, int(math.floor(scaled)))
    position = min(1.0, max(0.0, scaled - index))
    cosine = 0.5 * (1.0 - math.cos(math.pi * position))
    # The outgoing low grid is the incoming high grid at each internal boundary.
    start = init_prob if index == 0 else 1.0
    end = final_prob if index == num_segments - 1 else 0.0
    prob = start + (end - start) * cosine
    return RoundCurriculumState(True, mode, index, stages[index], int(stages[index + 1]), prob, progress)


def _lsq_subgrid_round_pass(x: torch.Tensor, div: Optional[int]) -> torch.Tensor:
    if div is None:
        return x
    if div == 1:
        rounded = x.round()
    else:
        fdiv = float(div)
        rounded = torch.round(x * fdiv) / fdiv
    return (rounded - x).detach() + x


def _lsq_binary_subgrid_round_pass(x: torch.Tensor, div: Optional[int]) -> torch.Tensor:
    """Signed 1-bit binary quantization on [-1, 1] with STE and optional sub-grid/FP bypass."""
    if div is None:
        return x
    if div == 1:
        rounded = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    else:
        fdiv = float(div)
        rounded = (torch.round(x * fdiv - 0.5) + 0.5) / fdiv
    return (rounded - x).detach() + x


def _statsq_subgrid_round(
    cliped_weights: torch.Tensor, n: float, div: Optional[int], is_ternary: bool = False
) -> torch.Tensor:
    if div is None:
        return cliped_weights
    if is_ternary:
        fdiv = float(div)
        return torch.round(cliped_weights * fdiv) / fdiv
    eff_n = n * float(div)
    bound = max(1.0, eff_n)
    q_int = torch.round(cliped_weights * eff_n - 0.5).clamp(-bound, bound - 1.0)
    return (q_int + 0.5) / eff_n


def _statsq_cga_subgrid_round_b4(b4_round: torch.Tensor, div: Optional[int]) -> torch.Tensor:
    if div is None:
        return b4_round
    if div == 1:
        return torch.round(b4_round)
    fdiv = float(div)
    return (torch.round((b4_round + 0.5) * fdiv - 0.5) + 0.5) / fdiv - 0.5


class SubgridCurriculumMixin:
    curriculum_scope = "act"

    def _init_curriculum_state(self):
        # Host-side state avoids device synchronization and checkpoint keys.
        self._curriculum_enabled = False
        self._curriculum_high_div = 1
        self._curriculum_low_div = 1
        self._curriculum_high_prob = 0.0

    def set_round_curriculum_state(
        self, enabled: bool, high_div: Optional[int] = 1, low_div: int = 1, high_prob: float = 0.0
    ) -> None:
        if high_div is not None:
            _validate_divisor(high_div)
        _validate_divisor(low_div)
        if not 0.0 <= high_prob <= 1.0:
            raise ValueError("high_prob must be in [0, 1]")
        self._curriculum_enabled = bool(enabled)
        self._curriculum_high_div = high_div
        self._curriculum_low_div = low_div
        self._curriculum_high_prob = float(high_prob)

    def _round_with_curriculum(self, x, round_fn, **kwargs):
        if not self.training or not getattr(self, "_curriculum_enabled", False):
            return round_fn(x, div=1, **kwargs)
        prob = self._curriculum_high_prob
        high_div = self._curriculum_high_div
        low_div = self._curriculum_low_div
        if prob <= 0.0 or high_div == low_div:
            return round_fn(x, div=low_div, **kwargs)
        if prob >= 1.0:
            return round_fn(x, div=high_div, **kwargs)
        high = round_fn(x, div=high_div, **kwargs)
        low = round_fn(x, div=low_div, **kwargs)
        mask = torch.rand(x.shape, device=x.device, dtype=torch.float32) < prob
        return torch.where(mask, high, low)

    def _lsq_round_with_curriculum(self, x: torch.Tensor) -> torch.Tensor:
        return self._round_with_curriculum(x, _lsq_subgrid_round_pass)

    def _lsq_binary_with_curriculum(self, x: torch.Tensor) -> torch.Tensor:
        return self._round_with_curriculum(x, _lsq_binary_subgrid_round_pass)

    def _statsq_quant_with_curriculum(
        self, cliped_weights: torch.Tensor, n: float, is_ternary: bool = False
    ) -> torch.Tensor:
        return self._round_with_curriculum(cliped_weights, _statsq_subgrid_round, n=n, is_ternary=is_ternary)

    def _statsq_cga_round_b4_with_curriculum(self, b4_round: torch.Tensor) -> torch.Tensor:
        return self._round_with_curriculum(b4_round, _statsq_cga_subgrid_round_b4)


class SubgridCurriculumWeightMixin(SubgridCurriculumMixin):
    curriculum_scope = "weight"


def set_model_round_curriculum_state(model: nn.Module, state: RoundCurriculumState, scope: str = "all") -> int:
    """Apply the state to matching quantizers and reset quantizers outside the scope."""
    if scope not in VALID_SCOPES:
        raise ValueError(f"invalid round curriculum scope: {scope!r}")
    if isinstance(model, nn.parallel.DistributedDataParallel):
        model = model.module
    matched_count = 0
    for module in model.modules():
        setter = getattr(module, "set_round_curriculum_state", None)
        if setter is None:
            continue
        if scope == "all" or getattr(module, "curriculum_scope", None) == scope:
            setter(enabled=state.enabled, high_div=state.high_div, low_div=state.low_div, high_prob=state.high_prob)
            matched_count += 1
        else:
            setter(enabled=False, high_div=1, low_div=1, high_prob=0.0)
    return matched_count


def disable_model_round_curriculum(model: nn.Module) -> int:
    return set_model_round_curriculum_state(model, RoundCurriculumState(False, "none", -1, 1, 1, 0.0, 1.0))


def parse_bit_end_ratios(raw: object) -> Dict[int, float]:
    """Parse per-bit end_epoch_ratio mapping like '3:0.15,2:0.30,1:0.45,T:0.45'."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        result: Dict[int, float] = {}
        for k, v in raw.items():
            bit = 0 if str(k).strip().lower() in {"t", "ternary", "1.58", "1.6"} else int(k)
            ratio = float(v)
            if not 0.0 < ratio <= 1.0:
                raise ValueError(f"bit end_epoch_ratio must be in (0, 1], got {bit}:{ratio}")
            result[bit] = ratio
        return result
    text = str(raw).strip()
    if not text or text.lower() in {"none", "null", "off"}:
        return {}
    result = {}
    for entry in text.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(f"invalid bit ratio entry (expected bit:ratio): {entry!r}")
        k_raw, v_raw = entry.split(":", 1)
        k_tok = k_raw.strip().lower()
        bit = 0 if k_tok in {"t", "ternary", "1.58", "1.6"} else int(k_tok)
        ratio = float(v_raw.strip())
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"bit end_epoch_ratio must be in (0, 1], got {entry!r}")
        result[bit] = ratio
    return result


def _quantizer_bit_width(module: nn.Module) -> Optional[int]:
    if hasattr(module, "bit"):
        return int(getattr(module, "bit"))
    if hasattr(module, "num_bits"):
        return int(getattr(module, "num_bits"))
    return None


def set_model_round_curriculum_by_bit(
    model: nn.Module,
    epoch: int,
    total_epochs: int,
    *,
    mode: str,
    init_prob: float = 0.99,
    final_prob: float = 0.0,
    default_end_epoch_ratio: float = 0.4,
    bit_end_ratios: Dict[int, float],
    stages: Sequence[Optional[int]] = (None, 4, 2, 1),
    scope: str = "all",
    batch_fraction: float = 0.0,
) -> Tuple[int, Dict[int, Tuple[int, RoundCurriculumState]]]:
    """Apply bit-aware (Anchor-First) rounding curriculum per quantizer bit-width."""
    if scope not in VALID_SCOPES:
        raise ValueError(f"invalid round curriculum scope: {scope!r}")
    if isinstance(model, nn.parallel.DistributedDataParallel):
        model = model.module
    fastest_ratio = min(bit_end_ratios.values()) if bit_end_ratios else default_end_epoch_ratio
    state_cache: Dict[float, RoundCurriculumState] = {}
    per_bit_counts: Dict[int, int] = {}
    per_bit_states: Dict[int, RoundCurriculumState] = {}
    matched_count = 0
    for module in model.modules():
        setter = getattr(module, "set_round_curriculum_state", None)
        if setter is None:
            continue
        if scope == "all" or getattr(module, "curriculum_scope", None) == scope:
            bit = _quantizer_bit_width(module)
            if bit is not None and bit in bit_end_ratios:
                ratio = bit_end_ratios[bit]
            elif bit is not None and bit >= 8 and bit_end_ratios:
                ratio = fastest_ratio
            else:
                ratio = default_end_epoch_ratio
            state = state_cache.get(ratio)
            if state is None:
                state = compute_round_curriculum_state(
                    epoch,
                    total_epochs,
                    mode=mode,
                    init_prob=init_prob,
                    final_prob=final_prob,
                    end_epoch_ratio=ratio,
                    stages=stages,
                    batch_fraction=batch_fraction,
                )
                state_cache[ratio] = state
            setter(enabled=state.enabled, high_div=state.high_div, low_div=state.low_div, high_prob=state.high_prob)
            matched_count += 1
            key = -1 if bit is None else bit
            per_bit_counts[key] = per_bit_counts.get(key, 0) + 1
            per_bit_states[key] = state
        else:
            setter(enabled=False, high_div=1, low_div=1, high_prob=0.0)
    summary = {b: (per_bit_counts[b], per_bit_states[b]) for b in sorted(per_bit_counts)}
    return matched_count, summary
