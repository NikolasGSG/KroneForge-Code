"""
KroneForge v2.0 - Dynamic Local & Cloud Model Registry with Auto-Fallback
Feature Reference: Feature 88 (Dynamic Local & Cloud Model Registry with Auto-Fallback)

Provides unified model discovery, dynamic multi-provider routing (GGUF, vLLM, Ollama,
Cloud APIs), circuit breaker health tracking, and automated tiered fallback resolution.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("krone.models.model_registry")


class ModelProvider(str, Enum):
    LOCAL_GGUF = "local_gguf"
    LOCAL_VLLM = "local_vllm"
    OLLAMA = "ollama"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GOOGLE_GEMINI = "google_gemini"
    DEEPSEEK = "deepseek"


class ModelHealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    OFFLINE = "offline"


@dataclass
class ModelDescriptor:
    model_id: str
    display_name: str
    provider: ModelProvider
    context_window_tokens: int
    capabilities: List[str] = field(default_factory=lambda: ["chat", "code"])
    priority: int = 100  # Higher is prioritized first
    is_local: bool = True
    input_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0
    health_status: ModelHealthStatus = ModelHealthStatus.HEALTHY
    consecutive_failures: int = 0
    latency_p95_ms: float = 250.0
    last_health_check: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


class DynamicModelRegistry:
    """
    Dynamic model registry managing tiered routing, automated fallback
    when local inference faces hardware memory pressure, and provider circuit breakers.
    """

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 60.0) -> None:
        self._models: Dict[str, ModelDescriptor] = {}
        self._fallback_chains: Dict[str, List[str]] = {}
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._lock = asyncio.Lock()
        self._register_default_catalog()

    def _register_default_catalog(self) -> None:
        """Initializes default local and cloud model descriptors."""
        defaults = [
            ModelDescriptor(
                model_id="krone-coder-14b-q4",
                display_name="Krone Coder 14B Q4_K_M",
                provider=ModelProvider.LOCAL_GGUF,
                context_window_tokens=32_768,
                capabilities=["chat", "code", "tools"],
                priority=100,
                is_local=True,
            ),
            ModelDescriptor(
                model_id="krone-coder-7b-q4",
                display_name="Krone Coder 7B Fast Fallback",
                provider=ModelProvider.LOCAL_GGUF,
                context_window_tokens=16_384,
                capabilities=["chat", "code"],
                priority=80,
                is_local=True,
            ),
            ModelDescriptor(
                model_id="claude-3-7-sonnet",
                display_name="Anthropic Claude 3.7 Sonnet Cloud",
                provider=ModelProvider.ANTHROPIC,
                context_window_tokens=200_000,
                capabilities=["chat", "code", "tools", "reasoning"],
                priority=50,
                is_local=False,
                input_cost_per_million=3.0,
                output_cost_per_million=15.0,
            ),
            ModelDescriptor(
                model_id="gemini-2.5-pro",
                display_name="Google Gemini 2.5 Pro Cloud",
                provider=ModelProvider.GOOGLE_GEMINI,
                context_window_tokens=1_000_000,
                capabilities=["chat", "code", "tools", "vision"],
                priority=40,
                is_local=False,
                input_cost_per_million=1.25,
                output_cost_per_million=5.0,
            ),
        ]

        for m in defaults:
            self._models[m.model_id] = m

        # Default fallback: 14B local -> 7B local -> Claude Cloud -> Gemini Cloud
        self._fallback_chains["default"] = [
            "krone-coder-14b-q4",
            "krone-coder-7b-q4",
            "claude-3-7-sonnet",
            "gemini-2.5-pro",
        ]

    async def register_model(self, descriptor: ModelDescriptor) -> None:
        async with self._lock:
            self._models[descriptor.model_id] = descriptor
            logger.info("Registered model: %s (%s)", descriptor.model_id, descriptor.provider.value)

    async def get_model(self, model_id: str) -> Optional[ModelDescriptor]:
        async with self._lock:
            return self._models.get(model_id)

    async def list_models(
        self,
        capability: Optional[str] = None,
        only_healthy: bool = True,
    ) -> List[ModelDescriptor]:
        """Lists registered models filtered by capability and health."""
        async with self._lock:
            now = time.time()
            res: List[ModelDescriptor] = []
            for m in self._models.values():
                # Auto-heal cooled down models
                if m.health_status == ModelHealthStatus.OFFLINE:
                    if (now - m.last_health_check) > self.cooldown_seconds:
                        m.health_status = ModelHealthStatus.DEGRADED
                        m.consecutive_failures = 0

                if only_healthy and m.health_status == ModelHealthStatus.OFFLINE:
                    continue
                if capability and capability not in m.capabilities:
                    continue
                res.append(m)

            res.sort(key=lambda x: x.priority, reverse=True)
            return res

    async def resolve_active_model(
        self,
        requested_model_id: Optional[str] = None,
        required_capability: str = "code",
    ) -> ModelDescriptor:
        """
        Resolves the best available model, traversing fallback chains
        if the primary requested model is degraded or offline.
        """
        async with self._lock:
            # 1. Try requested model if healthy
            if requested_model_id and requested_model_id in self._models:
                target = self._models[requested_model_id]
                if target.health_status != ModelHealthStatus.OFFLINE:
                    return target

            # 2. Traverse fallback chain
            chain = self._fallback_chains.get("default", [])
            for mid in chain:
                cand = self._models.get(mid)
                if cand and cand.health_status != ModelHealthStatus.OFFLINE:
                    if required_capability in cand.capabilities:
                        logger.info("Auto-fallback selected model '%s' for capability '%s'", mid, required_capability)
                        return cand

            # 3. Last-resort fallback to any registered model
            for m in self._models.values():
                if m.health_status != ModelHealthStatus.OFFLINE:
                    return m

            raise RuntimeError("No operational models available in registry.")

    async def record_invocation_result(
        self,
        model_id: str,
        success: bool,
        latency_ms: float = 0.0,
    ) -> None:
        """Updates health status and circuit breaker counters."""
        async with self._lock:
            m = self._models.get(model_id)
            if not m:
                return

            m.last_health_check = time.time()
            if success:
                m.consecutive_failures = 0
                m.health_status = ModelHealthStatus.HEALTHY
                m.latency_p95_ms = (m.latency_p95_ms * 0.9) + (latency_ms * 0.1)
            else:
                m.consecutive_failures += 1
                if m.consecutive_failures >= self.failure_threshold:
                    m.health_status = ModelHealthStatus.OFFLINE
                    logger.warning("Circuit breaker tripped: Model '%s' marked OFFLINE", model_id)
                else:
                    m.health_status = ModelHealthStatus.DEGRADED
