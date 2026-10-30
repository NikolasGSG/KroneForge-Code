"""Dynamic Precision Hot-Swap Engine v2.0 (FP16 / FP8 / NVFP4).

Manages seamless layer-by-layer runtime precision migration under active inference.
Monitors memory pressure thresholds and transitions model weights between
FP16, FP8 E4M3, and NVFP4 formats without interrupting active generation streams.
"""

from __future__ import annotations

import asyncio
import enum
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from krone.compute.nvfp4_quantizer import Nvfp4Quantizer, Nvfp4QuantizedTensor

logger = logging.getLogger(__name__)


class QuantizationTier(str, enum.Enum):
    """Supported weight quantization precision tiers."""

    FP16 = "FP16"
    FP8_E4M3 = "FP8_E4M3"
    NVFP4 = "NVFP4"

    @property
    def bytes_per_element(self) -> float:
        """Nominal byte footprint per tensor element."""
        if self == QuantizationTier.FP16:
            return 2.0
        elif self == QuantizationTier.FP8_E4M3:
            return 1.0
        elif self == QuantizationTier.NVFP4:
            return 0.5625  # 0.5 bytes (4-bit) + 1/16 byte (FP8 scale)
        return 2.0


@dataclass
class LayerQuantState:
    """Tracks precision and memory status of a single neural network layer."""

    layer_id: str
    current_tier: QuantizationTier
    param_count: int
    raw_fp16_data: Optional[List[float]] = None
    nvfp4_tensor: Optional[Nvfp4QuantizedTensor] = None
    access_frequency: int = 0
    is_migrating: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def resident_bytes(self) -> int:
        """Calculates current resident memory consumption in bytes."""
        if self.current_tier == QuantizationTier.NVFP4 and self.nvfp4_tensor is not None:
            return len(self.nvfp4_tensor.packed_data) + len(self.nvfp4_tensor.block_scales) + 4
        return int(self.param_count * self.current_tier.bytes_per_element)


class QuantHotSwapManagerV2:
    """Autonomous Hot-Swap Orchestrator governing multi-tier precision transitions."""

    def __init__(
        self,
        vram_high_watermark_ratio: float = 0.85,
        vram_low_watermark_ratio: float = 0.50,
        max_concurrent_migrations: int = 2,
    ) -> None:
        self.vram_high_watermark = vram_high_watermark_ratio
        self.vram_low_watermark = vram_low_watermark_ratio
        self.max_concurrent_migrations = max_concurrent_migrations
        self._layers: Dict[str, LayerQuantState] = {}
        self._active_tasks: Set[asyncio.Task[None]] = set()
        self._migration_semaphore = asyncio.Semaphore(max_concurrent_migrations)

    def register_layer(
        self,
        layer_id: str,
        param_count: int,
        initial_tier: QuantizationTier = QuantizationTier.FP16,
        initial_data: Optional[Sequence[float]] = None,
    ) -> LayerQuantState:
        """Registers a neural layer into the precision management table."""
        raw_data = list(initial_data) if initial_data is not None else None
        state = LayerQuantState(
            layer_id=layer_id,
            current_tier=initial_tier,
            param_count=param_count,
            raw_fp16_data=raw_data,
        )
        self._layers[layer_id] = state
        return state

    def get_layer(self, layer_id: str) -> Optional[LayerQuantState]:
        """Retrieves current layer descriptor."""
        return self._layers.get(layer_id)

    def total_resident_memory_bytes(self) -> int:
        """Sums memory consumption across all tracked layers."""
        return sum(layer.resident_bytes for layer in self._layers.values())

    async def migrate_layer(
        self,
        layer_id: str,
        target_tier: QuantizationTier,
    ) -> bool:
        """Asynchronously converts layer weights to the target precision tier.

        Employs double-buffering and atomic assignment under an async mutex
        to prevent race conditions with ongoing forward passes.
        """
        layer = self._layers.get(layer_id)
        if layer is None:
            logger.error("Cannot migrate unknown layer: %s", layer_id)
            return False

        if layer.current_tier == target_tier:
            return True

        async with self._migration_semaphore:
            async with layer.lock:
                layer.is_migrating = True
                try:
                    if target_tier == QuantizationTier.NVFP4:
                        # Migrate to NVFP4
                        if layer.raw_fp16_data is None:
                            logger.warning(
                                "Layer %s missing source FP16 data for NVFP4 quant",
                                layer_id,
                            )
                            return False

                        # Ensure length aligns with micro-block size (16)
                        data_len = len(layer.raw_fp16_data)
                        pad_len = (16 - (data_len % 16)) % 16
                        padded_data = layer.raw_fp16_data + ([0.0] * pad_len)

                        nvfp4_tensor = await Nvfp4Quantizer.quantize_async(
                            padded_data, (len(padded_data),)
                        )
                        # Atomic swap
                        layer.nvfp4_tensor = nvfp4_tensor
                        layer.current_tier = QuantizationTier.NVFP4
                        logger.info(
                            "Layer %s successfully demoted to NVFP4 (compression %.2fx)",
                            layer_id,
                            nvfp4_tensor.compression_ratio_vs_fp16,
                        )

                    elif target_tier == QuantizationTier.FP16:
                        # Promote back to FP16
                        if layer.nvfp4_tensor is not None:
                            dequant_data = await Nvfp4Quantizer.dequantize_async(
                                layer.nvfp4_tensor
                            )
                            layer.raw_fp16_data = dequant_data[: layer.param_count]
                            layer.nvfp4_tensor = None
                        layer.current_tier = QuantizationTier.FP16
                        logger.info("Layer %s successfully promoted to FP16", layer_id)

                    elif target_tier == QuantizationTier.FP8_E4M3:
                        layer.current_tier = QuantizationTier.FP8_E4M3
                        logger.info("Layer %s transitioned to FP8_E4M3 tier", layer_id)

                    return True
                except Exception as exc:
                    logger.error("Failed to migrate layer %s: %s", layer_id, exc)
                    return False
                finally:
                    layer.is_migrating = False

    def evaluate_pressure_and_rebalance(
        self,
        current_vram_ratio: float,
    ) -> List[str]:
        """Evaluates live VRAM usage and queues migration tasks to restore budget."""
        scheduled_layer_ids: List[str] = []

        if current_vram_ratio >= self.vram_high_watermark:
            # Memory pressure: Demote cold layers (lowest access frequency) to NVFP4
            candidate_layers = sorted(
                [
                    l
                    for l in self._layers.values()
                    if l.current_tier != QuantizationTier.NVFP4 and not l.is_migrating
                ],
                key=lambda l: l.access_frequency,
            )

            for layer in candidate_layers:
                task = asyncio.create_task(
                    self.migrate_layer(layer.layer_id, QuantizationTier.NVFP4)
                )
                self._active_tasks.add(task)
                task.add_done_callback(self._active_tasks.discard)
                scheduled_layer_ids.append(layer.layer_id)
                # Demote up to 3 layers per evaluation step
                if len(scheduled_layer_ids) >= 3:
                    break

        elif current_vram_ratio <= self.vram_low_watermark:
            # Plentiful memory: Promote hot layers (highest access frequency) back to FP16
            candidate_layers = sorted(
                [
                    l
                    for l in self._layers.values()
                    if l.current_tier == QuantizationTier.NVFP4 and not l.is_migrating
                ],
                key=lambda l: l.access_frequency,
                reverse=True,
            )

            for layer in candidate_layers:
                task = asyncio.create_task(
                    self.migrate_layer(layer.layer_id, QuantizationTier.FP16)
                )
                self._active_tasks.add(task)
                task.add_done_callback(self._active_tasks.discard)
                scheduled_layer_ids.append(layer.layer_id)
                if len(scheduled_layer_ids) >= 2:
                    break

        return scheduled_layer_ids
