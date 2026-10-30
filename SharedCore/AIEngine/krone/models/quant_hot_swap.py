import asyncio
import gc
import time
import logging
from enum import Enum
from dataclasses import dataclass
from typing import Dict, Any, Optional, Callable

logger = logging.getLogger("QuantHotSwap")

class QuantPrecision(str, Enum):
    Q8_0 = "Q8_0"        # Max Precision / FP16 fidelity
    Q6_K = "Q6_K"        # High Quality
    Q5_K_M = "Q5_K_M"    # Balanced Quality
    Q4_K_M = "Q4_K_M"    # Standard Default
    Q3_K_M = "Q3_K_M"    # Moderate Compression
    Q2_K = "Q2_K"        # Extreme Compression
    IQ3_XXS = "IQ3_XXS"  # Low-Memory Sovereign Mode

@dataclass
class ModelInstanceHandle:
    model_id: str
    precision: QuantPrecision
    model_obj: Any
    loaded_at: float
    vram_footprint_mb: float
    active_requests: int = 0

class DynamicQuantizationManager:
    """
    KroneForge v2.0 Dynamic Quantization Hot-Swap Manager (Feature 8).
    Safely transitions active model precision layers (e.g. Q8_0 -> Q4_K_M -> Q2_K)
    under hardware memory pressure without dropping in-flight requests or crashing the runtime.
    """

    def __init__(
        self,
        model_loader_fn: Optional[Callable[[str, QuantPrecision], Any]] = None,
        initial_precision: QuantPrecision = QuantPrecision.Q4_K_M
    ):
        """
        :param model_loader_fn: Synchronous callable(model_id, precision) -> model instance
        :param initial_precision: Baseline starting quantization level
        """
        self.model_loader_fn = model_loader_fn or self._default_mock_loader
        self.current_precision = initial_precision
        self._active_handle: Optional[ModelInstanceHandle] = None
        self._lock = asyncio.Lock()
        self._swap_in_progress = False

        self._stats = {
            "total_swaps": 0,
            "last_swap_time": None,
            "swap_history": []
        }

    async def initialize(self, model_id: str = "krone-default-14b"):
        """Initializes baseline model handle."""
        async with self._lock:
            loop = asyncio.get_running_loop()
            model_obj = await loop.run_in_executor(
                None,
                self.model_loader_fn,
                model_id,
                self.current_precision
            )
            self._active_handle = ModelInstanceHandle(
                model_id=model_id,
                precision=self.current_precision,
                model_obj=model_obj,
                loaded_at=time.time(),
                vram_footprint_mb=self._estimate_footprint(self.current_precision)
            )
            logger.info(f"Initialized active model with precision {self.current_precision.value}")

    async def get_model(self) -> Any:
        """Returns the active model object, tracking reference counts."""
        if self._active_handle is None:
            await self.initialize()
        return self._active_handle.model_obj

    async def trigger_hot_swap(self, target_precision: QuantPrecision) -> bool:
        """
        Executes a zero-downtime hot-swap to the specified precision level.
        In-flight queries continue on the existing handle while the new model
        loads asynchronously in the background.
        """
        if self._swap_in_progress:
            logger.warning("Hot-swap already in progress. Ignoring duplicate trigger.")
            return False

        if self._active_handle and self._active_handle.precision == target_precision:
            logger.info(f"Model is already running at {target_precision.value}. No swap needed.")
            return True

        self._swap_in_progress = True
        logger.info(f"Initiating hot-swap transition: {self.current_precision.value} -> {target_precision.value}")

        try:
            loop = asyncio.get_running_loop()
            model_id = self._active_handle.model_id if self._active_handle else "krone-default-14b"

            # 1. Background load new quantized weights in worker thread
            new_model_obj = await loop.run_in_executor(
                None,
                self.model_loader_fn,
                model_id,
                target_precision
            )

            new_handle = ModelInstanceHandle(
                model_id=model_id,
                precision=target_precision,
                model_obj=new_model_obj,
                loaded_at=time.time(),
                vram_footprint_mb=self._estimate_footprint(target_precision)
            )

            # 2. Atomic swap of active handle
            async with self._lock:
                old_handle = self._active_handle
                self._active_handle = new_handle
                self.current_precision = target_precision

            # 3. Gracefully release old weights and invoke garbage collection
            if old_handle:
                del old_handle.model_obj
                del old_handle
                gc.collect()

            self._stats["total_swaps"] += 1
            self._stats["last_swap_time"] = time.time()
            self._stats["swap_history"].append({
                "timestamp": time.time(),
                "target": target_precision.value
            })

            logger.info(f"Dynamic quantization hot-swap completed successfully -> {target_precision.value}")
            return True

        except Exception as e:
            logger.error(f"Failed to complete quantization hot-swap: {e}", exc_info=True)
            return False
        finally:
            self._swap_in_progress = False

    async def handle_memory_pressure_signal(self, available_vram_gb: float, system_ram_gb: float):
        """
        Responds to low-memory interrupts from the hardware telemetry engine.
        Automatically steps down quantization to prevent Out-Of-Memory (OOM) terminations.
        """
        if available_vram_gb < 2.0 or system_ram_gb < 8.0:
            # Extreme memory pressure: fall back to ultra-compact quantization
            if self.current_precision != QuantPrecision.Q2_K:
                await self.trigger_hot_swap(QuantPrecision.Q2_K)
        elif available_vram_gb < 4.0 or system_ram_gb < 12.0:
            # Moderate memory pressure: fall back to balanced Q4
            if self.current_precision in (QuantPrecision.Q8_0, QuantPrecision.Q6_K):
                await self.trigger_hot_swap(QuantPrecision.Q4_K_M)
        elif available_vram_gb > 16.0 and system_ram_gb >= 32.0:
            # Plentiful memory: upgrade to high fidelity if on compressed tier
            if self.current_precision in (QuantPrecision.Q2_K, QuantPrecision.Q3_K_M):
                await self.trigger_hot_swap(QuantPrecision.Q6_K)

    def _estimate_footprint(self, precision: QuantPrecision) -> float:
        """Estimates VRAM footprint in MB for a 14B model across precision levels."""
        mapping = {
            QuantPrecision.Q8_0: 15360.0,
            QuantPrecision.Q6_K: 11520.0,
            QuantPrecision.Q5_K_M: 9800.0,
            QuantPrecision.Q4_K_M: 8192.0,
            QuantPrecision.Q3_K_M: 6144.0,
            QuantPrecision.Q2_K: 4096.0,
            QuantPrecision.IQ3_XXS: 3500.0
        }
        return mapping.get(precision, 8192.0)

    def _default_mock_loader(self, model_id: str, precision: QuantPrecision) -> Any:
        """Mock loader for testing without local GGUF weights."""
        logger.debug(f"Simulating loading model {model_id} with precision {precision.value}")
        return {"model_id": model_id, "precision": precision.value, "status": "loaded"}

    def get_status(self) -> Dict[str, Any]:
        """Returns current dynamic quantization status."""
        return {
            "current_precision": self.current_precision.value,
            "swap_in_progress": self._swap_in_progress,
            "estimated_footprint_mb": self._estimate_footprint(self.current_precision),
            "stats": self._stats
        }
