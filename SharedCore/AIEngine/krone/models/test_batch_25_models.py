"""Unit tests for Batch 25 BLT and BitNet models."""

import asyncio
import math
import pytest
from krone.models.blt_global_latent_model import (
    BltGlobalLatentModel,
    BltGlobalModelConfig,
    PatchComplexityMetrics,
)
from krone.models.bitdistill_trainer import (
    BitDistillTrainer,
    BitDistillConfig,
    DistillationMetrics,
    GgufTensorDescriptor,
)
from krone.models.dqt_stochastic_optimizer import (
    DqtStochasticOptimizer,
    DqtOptimizerConfig,
)


@pytest.mark.asyncio
async def test_blt_global_model_adaptive_scheduling() -> None:
    config = BltGlobalModelConfig(
        d_model=64,
        num_heads=4,
        num_layers=8,
        min_layers_per_patch=2,
        high_entropy_threshold=3.0,
        low_entropy_threshold=1.5,
    )
    model = BltGlobalLatentModel(config)

    entropies = [1.0, 2.2, 4.0]
    lengths = [4, 8, 16]

    allocations = model.compute_patch_allocation(entropies, lengths)
    assert len(allocations) == 3
    assert allocations[0].allocated_layers == 2  # <= low_entropy
    assert allocations[2].allocated_layers == 8  # >= high_entropy
    assert 2 <= allocations[1].allocated_layers <= 8

    # Test forward pass
    patch_embeds = [[0.1] * 64 for _ in range(3)]
    h_out, metrics = await model.forward_latent_patches(
        patch_embeds, entropies, lengths
    )
    assert len(h_out) == 3
    assert len(h_out[0]) == 64
    assert len(metrics) == 3


def test_blt_block_causal_mask() -> None:
    model = BltGlobalLatentModel(BltGlobalModelConfig())
    mask = model.construct_block_causal_mask(num_patches=4, document_boundaries=[2])

    # Doc 0: patches 0, 1
    # Doc 1: patches 2, 3
    assert mask[0][0] == 0.0
    assert mask[0][1] == -math.inf  # future patch
    assert mask[1][0] == 0.0        # past patch in same doc
    assert mask[2][1] == -math.inf  # cross-document boundary blocked!
    assert mask[2][2] == 0.0
    assert mask[3][2] == 0.0


@pytest.mark.asyncio
async def test_bitdistill_trainer() -> None:
    config = BitDistillConfig(d_model=32, num_heads=2)
    trainer = BitDistillTrainer(config)

    # Test SubLN
    x = [1.0, 2.0, 3.0, 4.0]
    sub_out = [0.1, -0.1, 0.2, -0.2]
    normed = trainer.apply_subln(x, sub_out)
    assert len(normed) == 4
    mean = sum(normed) / 4.0
    assert abs(mean) < 1e-4

    # Test ternary quantization
    weights = [
        [0.8, -0.7, 0.05, 0.9],
        [-0.1, 0.0, -0.85, 0.75],
    ]
    ternary, gamma = trainer.quantize_to_ternary(weights)
    assert len(ternary) == 2
    assert len(ternary[0]) == 4
    for row in ternary:
        for val in row:
            assert val in (-1, 0, 1)

    # Test GGUF export
    desc = trainer.export_gguf_i2s("layers.0.weight", ternary, gamma)
    assert desc.data_type == "I2_S"
    assert desc.shape == (2, 4)
    assert len(desc.packed_bytes) == 2 * 1  # 4 cols = 1 byte per row

    # Test training step
    student_logits = [2.0, 1.0, 0.1]
    teacher_logits = [2.5, 0.9, 0.0]
    student_attn = [[[0.5, 0.5], [0.5, 0.5]]]
    teacher_attn = [[[0.6, 0.4], [0.4, 0.6]]]

    metrics = await trainer.train_step(
        step=1,
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        target_labels=[0],
        student_attn=student_attn,
        teacher_attn=teacher_attn,
        student_weights=weights,
    )
    assert metrics.step == 1
    assert metrics.loss_total > 0.0


@pytest.mark.asyncio
async def test_dqt_stochastic_optimizer() -> None:
    config = DqtOptimizerConfig(learning_rate=0.01)
    optimizer = DqtStochasticOptimizer(config)

    weights = [
        [1, 0, -1],
        [0, 1, 0],
    ]
    gradients = [
        [0.5, -0.2, 0.1],
        [-0.4, 0.3, -0.1],
    ]
    scales = [1.0, 1.0]

    updated_w, updated_scales = await optimizer.step(
        "model.layer1.weight",
        weights,
        gradients,
        scales,
    )
    assert len(updated_w) == 2
    assert len(updated_w[0]) == 3
    for row in updated_w:
        for val in row:
            assert val in (-1, 0, 1)
    assert len(updated_scales) == 2
    assert updated_scales[0] > 0.0
