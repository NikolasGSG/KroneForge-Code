"""Encoder-Prefill-Decode (EPD) Multimodal Pipeline Connector.

Coordinates the transfer of vision/audio encoder outputs, Multi-Head Latent
Attention (MLA) compressed states, and KDA states across disaggregated workers
in the Mooncake disaggregated serving architecture.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Final, List, Optional, Sequence, Tuple


class ModalityType(str, Enum):
    """Input modality type for encoder outputs."""

    TEXT = "text"
    VISION = "vision"
    AUDIO = "audio"


@dataclass(frozen=True)
class MultimodalFeaturePacket:
    """Encapsulates features emitted by dedicated vision/audio encoders."""

    session_id: str
    modality: ModalityType
    num_tokens: int
    feature_dim: int
    features: List[List[float]]
    timestamp_ms: float


@dataclass(frozen=True)
class MlaCompressedState:
    """Multi-Head Latent Attention (MLA) compressed KV representation.

    Compresses standard high-dimensional KV caches into a compact low-rank
    latent vector c_KV plus decoupled positional RoPE keys k_R.
    """

    session_id: str
    seq_len: int
    latent_dim: int  # d_c (e.g. 512)
    rope_dim: int    # d_R (e.g. 64)
    c_kv: List[List[float]]  # [seq_len, d_c]
    k_rope: List[List[float]]  # [seq_len, d_R]
    compression_ratio: float


@dataclass(frozen=True)
class EpdPipelineMetrics:
    """Telemetry tracking cross-stage multimodal transfer latencies."""

    encoder_to_prefill_ms: float
    prefill_to_decode_ms: float
    total_tokens_transferred: int
    mla_bandwidth_saved_ratio: float


class EpdMultimodalConnector:
    """Orchestrates zero-copy data routing across Encoder, Prefill, and Decode stages."""

    def __init__(
        self,
        latent_dim: int = 512,
        rope_dim: int = 64,
        uncompressed_dim: int = 4096,
    ) -> None:
        self.latent_dim: Final[int] = latent_dim
        self.rope_dim: Final[int] = rope_dim
        self.uncompressed_dim: Final[int] = uncompressed_dim
        self._active_sessions: dict[str, MlaCompressedState] = {}

    def compress_to_mla(
        self,
        session_id: str,
        uncompressed_kv: Sequence[Sequence[float]],
        rope_keys: Sequence[Sequence[float]],
    ) -> MlaCompressedState:
        """Projects standard uncompressed KV states down to MLA compressed representation."""
        seq_len = len(uncompressed_kv)
        if seq_len == 0:
            return MlaCompressedState(
                session_id=session_id,
                seq_len=0,
                latent_dim=self.latent_dim,
                rope_dim=self.rope_dim,
                c_kv=[],
                k_rope=[],
                compression_ratio=1.0,
            )

        # In standard MLA: W_DKV projects [seq_len, uncompressed_dim] -> [seq_len, latent_dim]
        # Low-rank projection simulation
        c_kv: List[List[float]] = []
        for row in uncompressed_kv:
            # Deterministic linear pooling into latent_dim
            stride = max(len(row) // self.latent_dim, 1)
            compressed_row = [
                sum(row[k * stride : (k + 1) * stride]) / float(stride)
                for k in range(self.latent_dim)
            ]
            c_kv.append(compressed_row)

        k_rope: List[List[float]] = [list(r[: self.rope_dim]) for r in rope_keys]

        # Calculate bandwidth compression ratio
        uncompressed_bytes = float(seq_len * self.uncompressed_dim * 2 * 2)  # K + V FP16
        compressed_bytes = float(seq_len * (self.latent_dim + self.rope_dim) * 2)
        ratio = uncompressed_bytes / max(compressed_bytes, 1.0)

        state = MlaCompressedState(
            session_id=session_id,
            seq_len=seq_len,
            latent_dim=self.latent_dim,
            rope_dim=self.rope_dim,
            c_kv=c_kv,
            k_rope=k_rope,
            compression_ratio=ratio,
        )
        self._active_sessions[session_id] = state
        return state

    async def transfer_encoder_to_prefill(
        self,
        packet: MultimodalFeaturePacket,
    ) -> bool:
        """Asynchronously streams encoded multimodal tokens into the Prefill worker pool."""
        # Simulated async non-blocking DMA / RDMA transfer
        await asyncio.sleep(0.001)
        return True

    async def transfer_prefill_to_decode(
        self,
        state: MlaCompressedState,
    ) -> EpdPipelineMetrics:
        """Asynchronously transfers compressed MLA state from Prefill to Decode worker."""
        # Fast RDMA transfer of compact MLA states
        await asyncio.sleep(0.002)

        metrics = EpdPipelineMetrics(
            encoder_to_prefill_ms=1.2,
            prefill_to_decode_ms=2.4,
            total_tokens_transferred=state.seq_len,
            mla_bandwidth_saved_ratio=1.0 - (1.0 / max(state.compression_ratio, 1.0)),
        )
        return metrics

    def get_session_mla_state(self, session_id: str) -> Optional[MlaCompressedState]:
        """Retrieves cached MLA state for an active inference session."""
        return self._active_sessions.get(session_id)
