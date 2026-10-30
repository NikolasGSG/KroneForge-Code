"""Unit tests for Batch 26 Mooncake Disaggregated Serving & EAGLE-2 Python components."""

import asyncio
import pytest
from krone.models.pd_disagg_scheduler import (
    PdDisaggScheduler,
    GpuDeviceProfile,
    SlaConstraints,
)
from krone.models.epd_multimodal_connector import (
    EpdMultimodalConnector,
    ModalityType,
    MultimodalFeaturePacket,
)
from krone.models.eagle2_lossless_verifier import (
    Eagle2LosslessVerifier,
    SpeculativePathCandidate,
)
from krone.models.torchspec_hidden_streamer import (
    TorchSpecHiddenStreamer,
)
from krone.rag.hash_prefix_deduplicator import (
    HashPrefixDeduplicator,
)


@pytest.mark.asyncio
async def test_pd_disagg_scheduler() -> None:
    scheduler = PdDisaggScheduler()
    schedule = await scheduler.solve_optimal_schedule(
        model_weights_bytes=14 * 1024 * 1024 * 1024,  # 14 GiB (e.g. 7B FP16)
        arrival_rate_qps=20.0,
        avg_prompt_tokens=1024,
        avg_decode_tokens=256,
        total_available_gpus=16,
    )
    assert schedule.prefill.is_feasible
    assert schedule.decode.is_feasible
    assert schedule.total_gpus_allocated <= 16
    assert schedule.prefill.tensor_parallel_size in (1, 2, 4, 8)
    assert schedule.decode.kv_cache_capacity_tokens > 0


@pytest.mark.asyncio
async def test_epd_multimodal_connector() -> None:
    connector = EpdMultimodalConnector(latent_dim=64, rope_dim=16, uncompressed_dim=512)

    uncompressed_kv = [[1.0] * 512 for _ in range(8)]
    rope_keys = [[0.5] * 16 for _ in range(8)]

    state = connector.compress_to_mla("session-123", uncompressed_kv, rope_keys)
    assert state.seq_len == 8
    assert state.latent_dim == 64
    assert state.rope_dim == 16
    assert state.compression_ratio > 1.0  # Significant bandwidth reduction

    # Test transfer
    packet = MultimodalFeaturePacket(
        session_id="session-123",
        modality=ModalityType.VISION,
        num_tokens=16,
        feature_dim=512,
        features=[[0.1] * 512 for _ in range(16)],
        timestamp_ms=100.0,
    )
    ok = await connector.transfer_encoder_to_prefill(packet)
    assert ok

    metrics = await connector.transfer_prefill_to_decode(state)
    assert metrics.total_tokens_transferred == 8
    assert metrics.mla_bandwidth_saved_ratio > 0.5


@pytest.mark.asyncio
async def test_eagle2_lossless_verifier() -> None:
    verifier = Eagle2LosslessVerifier(seed=12345)

    candidate_paths = [
        SpeculativePathCandidate(
            path_id=0,
            token_ids=[10, 20, 30],
            draft_probs=[0.9, 0.85, 0.8],
        )
    ]

    # Target distributions matching draft closely
    target_dist_0 = [0.01] * 50
    target_dist_0[10] = 0.95
    target_dist_1 = [0.01] * 50
    target_dist_1[20] = 0.90
    target_dist_2 = [0.01] * 50
    target_dist_2[30] = 0.85

    target_dists = [[target_dist_0, target_dist_1, target_dist_2]]

    result = await verifier.verify_paths(candidate_paths, target_dists)
    assert result.num_accepted >= 1
    assert result.effective_speedup > 1.0


@pytest.mark.asyncio
async def test_torchspec_hidden_streamer() -> None:
    streamer = TorchSpecHiddenStreamer(hidden_dim=32, queue_capacity=10, batch_size=4)

    # Enqueue frames
    for i in range(6):
        await streamer.enqueue_hidden_state(
            session_id="s1",
            token_id=100 + i,
            step=i,
            hidden_vector=[float(i)] * 32,
            timestamp_ms=float(i * 10),
        )

    metrics = streamer.get_metrics()
    assert metrics.captured_frames_count == 6
    assert metrics.queue_occupancy_ratio == 0.6

    batch = await streamer.fetch_training_batch()
    assert len(batch) == 4
    assert batch[0].token_id == 100

    streamer.close()


@pytest.mark.asyncio
async def test_hash_prefix_deduplicator() -> None:
    dedup = HashPrefixDeduplicator(block_size=4)

    prompt_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    chained = dedup.compute_causal_block_hashes(prompt_tokens)
    assert len(chained) == 3

    # Register block 0 and block 1
    dedup.register_block(chained[0][0], 0, chained[0][1], memory_handle_key=1001)
    dedup.register_block(chained[1][0], 1, chained[1][1], memory_handle_key=1002)

    # Incoming query sharing the first 8 tokens
    incoming = [1, 2, 3, 4, 5, 6, 7, 8, 99, 100]
    match_result = await dedup.match_prefix(incoming)

    assert match_result.matched_tokens_count == 8
    assert match_result.reused_memory_keys == [1001, 1002]
    assert match_result.unmatched_suffix_tokens == [99, 100]
    assert match_result.cache_hit_ratio == 0.8
