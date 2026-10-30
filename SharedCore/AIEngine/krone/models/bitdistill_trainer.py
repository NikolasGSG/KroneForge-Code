"""BitDistill Distillation Pipeline for BitNet b1.58.

Implements Sub-Layer Normalization (SubLN), multi-head attention distillation,
and continual pre-training to compress full-precision specialist models into
1.58-bit GGUF ternary weights.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Final, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class BitDistillConfig:
    """Hyperparameters for BitDistill distillation training."""

    d_model: int = 512
    num_heads: int = 8
    vocab_size: int = 32000
    learning_rate: float = 1e-4
    alpha_ce: float = 0.5
    beta_kd: float = 0.3
    gamma_attn: float = 0.2
    temperature: float = 2.0
    weight_decay: float = 0.01
    eps: float = 1e-5


@dataclass(frozen=True)
class DistillationMetrics:
    """Metrics tracking distillation convergence."""

    step: int
    loss_total: float
    loss_ce: float
    loss_kd: float
    loss_attn: float
    sparsity_ratio: float


@dataclass(frozen=True)
class GgufTensorDescriptor:
    """Binary descriptor for an exported GGUF tensor."""

    name: str
    shape: Tuple[int, ...]
    data_type: str  # 'I2_S' for 1.58-bit ternary
    packed_bytes: bytes
    scale: float


class BitDistillTrainer:
    """Distillation pipeline compressing full-precision teachers into BitNet b1.58."""

    def __init__(self, config: Optional[BitDistillConfig] = None) -> None:
        self.config: Final[BitDistillConfig] = config or BitDistillConfig()

    @staticmethod
    def apply_subln(x: Sequence[float], sublayer_out: Sequence[float]) -> List[float]:
        """Applies Sub-Layer Normalization (SubLN): LayerNorm(x + sublayer(LayerNorm(x)))."""
        dim = len(x)
        if dim == 0:
            return []

        # Residual add
        res = [a + b for a, b in zip(x, sublayer_out)]

        # Post-sublayer normalization
        mean = sum(res) / float(dim)
        variance = sum((v - mean) ** 2 for v in res) / float(dim)
        std = math.sqrt(variance + 1e-5)

        return [(v - mean) / std for v in res]

    def compute_attention_distillation_loss(
        self,
        teacher_attn_probs: Sequence[Sequence[Sequence[float]]],  # [heads, seq, seq]
        student_attn_probs: Sequence[Sequence[Sequence[float]]],  # [heads, seq, seq]
    ) -> float:
        """Computes Kullback-Leibler divergence between teacher and student attention distributions."""
        num_heads = len(teacher_attn_probs)
        if num_heads == 0:
            return 0.0

        total_kl = 0.0
        eps = self.config.eps

        for h in range(num_heads):
            t_head = teacher_attn_probs[h]
            s_head = student_attn_probs[h]
            seq_len = len(t_head)

            for i in range(seq_len):
                t_row = t_head[i]
                s_row = s_head[i]
                for p_t, p_s in zip(t_row, s_row):
                    p_t_clamped = max(p_t, eps)
                    p_s_clamped = max(p_s, eps)
                    total_kl += p_t_clamped * math.log(p_t_clamped / p_s_clamped)

        total_elements = float(num_heads * max(len(teacher_attn_probs[0]), 1))
        return total_kl / total_elements

    def quantize_to_ternary(
        self,
        weights: Sequence[Sequence[float]],
    ) -> Tuple[List[List[int]], float]:
        """Quantizes continuous weights into BitNet ternary weights in {-1, 0, +1} with scale gamma."""
        rows = len(weights)
        if rows == 0:
            return [], 1.0
        cols = len(weights[0])
        if cols == 0:
            return [], 1.0

        total_abs = sum(abs(w) for row in weights for w in row)
        count = float(rows * cols)
        gamma = max(total_abs / count, 1e-6)

        ternary_matrix: List[List[int]] = []
        for row in weights:
            ternary_row: List[int] = []
            for w in row:
                scaled = w / gamma
                # Clip(Round(w / gamma), -1, +1)
                rounded = round(scaled)
                ternary_val = max(-1, min(1, int(rounded)))
                ternary_row.append(ternary_val)
            ternary_matrix.append(ternary_row)

        return ternary_matrix, gamma

    def export_gguf_i2s(
        self,
        tensor_name: str,
        ternary_weights: Sequence[Sequence[int]],
        scale: float,
    ) -> GgufTensorDescriptor:
        """Packs ternary weights into 2-bit I2_S format and returns a GgufTensorDescriptor."""
        rows = len(ternary_weights)
        cols = len(ternary_weights[0]) if rows > 0 else 0

        stride = (cols + 3) // 4
        byte_buffer = bytearray(rows * stride)

        for r, row in enumerate(ternary_weights):
            row_offset = r * stride
            for c, w in enumerate(row):
                # 0b00: 0, 0b01: +1, 0b10: -1
                if w == 1:
                    code = 0b01
                elif w == -1:
                    code = 0b10
                else:
                    code = 0b00

                byte_idx = row_offset + (c // 4)
                bit_shift = (c % 4) * 2
                byte_buffer[byte_idx] |= (code << bit_shift)

        return GgufTensorDescriptor(
            name=tensor_name,
            shape=(rows, cols),
            data_type="I2_S",
            packed_bytes=bytes(byte_buffer),
            scale=scale,
        )

    async def train_step(
        self,
        step: int,
        student_logits: Sequence[float],
        teacher_logits: Sequence[float],
        target_labels: Sequence[int],
        student_attn: Sequence[Sequence[Sequence[float]]],
        teacher_attn: Sequence[Sequence[Sequence[float]]],
        student_weights: Sequence[Sequence[float]],
    ) -> DistillationMetrics:
        """Asynchronously executes a distillation training step across logits and attention."""
        return await asyncio.to_thread(
            self._train_step_sync,
            step,
            student_logits,
            teacher_logits,
            target_labels,
            student_attn,
            teacher_attn,
            student_weights,
        )

    def _train_step_sync(
        self,
        step: int,
        student_logits: Sequence[float],
        teacher_logits: Sequence[float],
        target_labels: Sequence[int],
        student_attn: Sequence[Sequence[Sequence[float]]],
        teacher_attn: Sequence[Sequence[Sequence[float]]],
        student_weights: Sequence[Sequence[float]],
    ) -> DistillationMetrics:
        temp = self.config.temperature

        # 1. Softmax with temperature for KD loss
        max_s = max(student_logits) if student_logits else 0.0
        exp_s = [math.exp((l - max_s) / temp) for l in student_logits]
        sum_exp_s = sum(exp_s) or 1.0
        p_s = [val / sum_exp_s for val in exp_s]

        max_t = max(teacher_logits) if teacher_logits else 0.0
        exp_t = [math.exp((l - max_t) / temp) for l in teacher_logits]
        sum_exp_t = sum(exp_t) or 1.0
        p_t = [val / sum_exp_t for val in exp_t]

        # KL Divergence for KD loss
        loss_kd = sum(
            t * math.log(max(t, 1e-9) / max(s, 1e-9))
            for t, s in zip(p_t, p_s)
        ) * (temp ** 2)

        # 2. Hard Cross-Entropy Loss
        loss_ce = 0.0
        if target_labels and student_logits:
            target_idx = target_labels[0] % len(student_logits)
            loss_ce = -math.log(max(p_s[target_idx], 1e-9))

        # 3. Attention Distillation Loss
        loss_attn = self.compute_attention_distillation_loss(
            teacher_attn, student_attn
        )

        # Combined Loss
        loss_total = (
            self.config.alpha_ce * loss_ce
            + self.config.beta_kd * loss_kd
            + self.config.gamma_attn * loss_attn
        )

        # Compute weight sparsity (fraction of zeros)
        ternary_matrix, _ = self.quantize_to_ternary(student_weights)
        total_w = sum(len(row) for row in ternary_matrix)
        zero_w = sum(1 for row in ternary_matrix for val in row if val == 0)
        sparsity = float(zero_w) / float(max(total_w, 1))

        return DistillationMetrics(
            step=step,
            loss_total=loss_total,
            loss_ce=loss_ce,
            loss_kd=loss_kd,
            loss_attn=loss_attn,
            sparsity_ratio=sparsity,
        )
