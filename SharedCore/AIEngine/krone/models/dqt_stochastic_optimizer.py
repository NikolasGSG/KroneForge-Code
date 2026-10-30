"""Direct Quantized Training (DQT) Stochastic Optimizer for BitNet b1.58.

Implements shadow-weight-free Direct Quantized Training (DQT) using
Straight-Through Estimation (STE) and 8-bit stochastic rounding for low-memory
continual adaptation without storing full FP32 master weights.
"""

from __future__ import annotations

import asyncio
import math
import random
from dataclasses import dataclass, field
from typing import Final, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class DqtOptimizerConfig:
    """Hyperparameters for DQT Stochastic Optimizer."""

    learning_rate: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.01
    clip_grad_norm: float = 1.0
    stochastic_rounding_seed: Optional[int] = 42
    ste_threshold: float = 1.2
    eps: float = 1e-8


@dataclass
class QuantizedMomentumState:
    """8-bit quantized first and second moments with dynamic block scaling."""

    m_int8: List[List[int]]
    v_int8: List[List[int]]
    m_scale: float
    v_scale: float
    step_count: int = 0


class DqtStochasticOptimizer:
    """Shadow-weight-free optimizer updating low-bit weights directly via stochastic rounding."""

    def __init__(self, config: Optional[DqtOptimizerConfig] = None) -> None:
        self.config: Final[DqtOptimizerConfig] = config or DqtOptimizerConfig()
        self._rng: random.Random = random.Random(self.config.stochastic_rounding_seed)
        self._states: dict[str, QuantizedMomentumState] = {}

    @staticmethod
    def stochastic_round(value: float, rng: random.Random) -> int:
        """Applies unbiased stochastic rounding: E[round(x)] = x."""
        floor_val = math.floor(value)
        fractional_part = value - floor_val

        if rng.random() < fractional_part:
            return floor_val + 1
        return floor_val

    def quantize_gradients_ste(
        self,
        gradients: Sequence[Sequence[float]],
        weights: Sequence[Sequence[int]],
    ) -> List[List[float]]:
        """Applies Straight-Through Estimator (STE) gradient gating.

        Gradients pass through unchanged where |w| <= threshold; zeroed elsewhere.
        """
        ste_thresh = self.config.ste_threshold
        clipped_grads: List[List[float]] = []

        for g_row, w_row in zip(gradients, weights):
            row_out: List[float] = []
            for g, w in zip(g_row, w_row):
                if abs(float(w)) <= ste_thresh:
                    row_out.append(g)
                else:
                    row_out.append(0.0)
            clipped_grads.append(row_out)

        return clipped_grads

    def _init_or_get_state(
        self,
        param_name: str,
        rows: int,
        cols: int,
    ) -> QuantizedMomentumState:
        if param_name not in self._states:
            self._states[param_name] = QuantizedMomentumState(
                m_int8=[[0] * cols for _ in range(rows)],
                v_int8=[[0] * cols for _ in range(rows)],
                m_scale=1.0,
                v_scale=1.0,
                step_count=0,
            )
        return self._states[param_name]

    async def step(
        self,
        param_name: str,
        weights: Sequence[Sequence[int]],  # Ternary weights in {-1, 0, +1}
        gradients: Sequence[Sequence[float]],
        scales: Sequence[float],
    ) -> Tuple[List[List[int]], List[float]]:
        """Asynchronously performs a DQT optimization step directly on low-bit weights."""
        return await asyncio.to_thread(
            self._step_sync,
            param_name,
            weights,
            gradients,
            scales,
        )

    def _step_sync(
        self,
        param_name: str,
        weights: Sequence[Sequence[int]],
        gradients: Sequence[Sequence[float]],
        scales: Sequence[float],
    ) -> Tuple[List[List[int]], List[float]]:
        rows = len(weights)
        if rows == 0:
            return [], list(scales)
        cols = len(weights[0])
        if cols == 0:
            return [], list(scales)

        state = self._init_or_get_state(param_name, rows, cols)
        state.step_count += 1
        t = state.step_count

        b1 = self.config.beta1
        b2 = self.config.beta2
        lr = self.config.learning_rate
        eps = self.config.eps
        decay = self.config.weight_decay

        # Bias correction factors
        bias_correction1 = 1.0 - (b1 ** t)
        bias_correction2 = 1.0 - (b2 ** t)

        # Apply STE gating to gradients
        g_ste = self.quantize_gradients_ste(gradients, weights)

        # Dequantize previous momentum states
        m_deq = [
            [float(val) * state.m_scale for val in row] for row in state.m_int8
        ]
        v_deq = [
            [float(val) * state.v_scale for val in row] for row in state.v_int8
        ]

        updated_weights: List[List[int]] = []
        new_m: List[List[float]] = []
        new_v: List[List[float]] = []

        max_abs_m = 1e-6
        max_abs_v = 1e-6

        for r in range(rows):
            w_row = weights[r]
            g_row = g_ste[r]
            m_row = m_deq[r]
            v_row = v_deq[r]
            row_updated_w: List[int] = []
            row_new_m: List[float] = []
            row_new_v: List[float] = []

            for c in range(cols):
                w = float(w_row[c])
                g = g_row[c] + decay * w

                # Momentum updates
                m_t = b1 * m_row[c] + (1.0 - b1) * g
                v_t = b2 * v_row[c] + (1.0 - b2) * (g ** 2)

                row_new_m.append(m_t)
                row_new_v.append(v_t)

                if abs(m_t) > max_abs_m:
                    max_abs_m = abs(m_t)
                if abs(v_t) > max_abs_v:
                    max_abs_v = abs(v_t)

                m_hat = m_t / bias_correction1
                v_hat = v_t / bias_correction2

                # Continuous update delta
                delta = -lr * m_hat / (math.sqrt(v_hat) + eps)
                tentative_w = w + delta

                # Stochastic rounding directly to discrete ternary states {-1, 0, +1}
                stochastic_target = self.stochastic_round(tentative_w, self._rng)
                w_clamped = max(-1, min(1, stochastic_target))
                row_updated_w.append(w_clamped)

            updated_weights.append(row_updated_w)
            new_m.append(row_new_m)
            new_v.append(row_new_v)

        # Quantize new momentum states back to 8-bit integers [-127, 127]
        state.m_scale = max_abs_m / 127.0
        state.v_scale = max_abs_v / 127.0
        inv_m_scale = 1.0 / max(state.m_scale, 1e-9)
        inv_v_scale = 1.0 / max(state.v_scale, 1e-9)

        for r in range(rows):
            for c in range(cols):
                state.m_int8[r][c] = max(
                    -127, min(127, round(new_m[r][c] * inv_m_scale))
                )
                state.v_int8[r][c] = max(
                    -127, min(127, round(new_v[r][c] * inv_v_scale))
                )

        # Recalculate row scales gamma_r = mean(|W_r|)
        updated_scales: List[float] = []
        for r in range(rows):
            row_sum = sum(abs(val) for val in updated_weights[r])
            gamma = float(row_sum) / float(max(cols, 1))
            updated_scales.append(max(gamma, 1e-4))

        return updated_weights, updated_scales
