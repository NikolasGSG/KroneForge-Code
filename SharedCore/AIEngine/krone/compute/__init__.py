"""KroneForge Compute Expansion Package (Hopper & Blackwell NVFP4 / FlashAttention-3)."""

from krone.compute.nvfp4_quantizer import Nvfp4Quantizer, Nvfp4QuantizedTensor
from krone.compute.quant_hot_swap_v2 import QuantHotSwapManagerV2, QuantizationTier, LayerQuantState
from krone.compute.fp8_nvfp4_kv_pager import PagedKvBlockManager, KvBlockFormat, CachePageDescriptor
from krone.compute.fa3_flash_decoding_splitk import FlashDecodingSplitKEngine, SplitKAttentionConfig
from krone.compute.numerical_roofline_profiler import NumericalRooflineProfiler, HardwareRooflineCeilings

__all__ = [
    "Nvfp4Quantizer",
    "Nvfp4QuantizedTensor",
    "QuantHotSwapManagerV2",
    "QuantizationTier",
    "LayerQuantState",
    "PagedKvBlockManager",
    "KvBlockFormat",
    "CachePageDescriptor",
    "FlashDecodingSplitKEngine",
    "SplitKAttentionConfig",
    "NumericalRooflineProfiler",
    "HardwareRooflineCeilings",
]
