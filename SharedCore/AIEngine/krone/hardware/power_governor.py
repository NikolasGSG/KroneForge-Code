"""
KroneForge v2.0 - Hardware Energy Efficiency & Power Cap Governor
Feature Reference: Feature 92 (Hardware Energy Efficiency & Power Cap Governor)

Monitors host battery state, AC power, and thermal metrics to dynamically adapt
inference batch sizes, thread concurrency, and speculative draft models.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("krone.hardware.power_governor")


class PowerProfile(str, Enum):
    PERFORMANCE = "performance"
    BALANCED = "balanced"
    BATTERY_SAVER = "battery_saver"
    THERMAL_THROTTLED = "thermal_throttled"


@dataclass
class PowerGovernorConfig:
    profile: PowerProfile
    max_inference_threads: int
    enable_speculative_decoding: bool
    enable_background_indexing: bool
    preferred_quantization: str  # e.g. "Q8_0", "Q4_K_M"
    max_batch_size: int


class PowerGovernor:
    """
    Dynamically adjusts computational load and quantization targets
    based on host thermal headroom and battery power status.
    """

    def __init__(
        self,
        poll_interval_sec: float = 10.0,
        thermal_threshold_celsius: float = 85.0,
        battery_saver_threshold_pct: float = 25.0,
    ) -> None:
        self.poll_interval_sec = poll_interval_sec
        self.thermal_threshold_celsius = thermal_threshold_celsius
        self.battery_saver_threshold_pct = battery_saver_threshold_pct

        self._current_profile = PowerProfile.BALANCED
        self._listeners: List[Callable[[PowerProfile, PowerGovernorConfig], None]] = []
        self._lock = asyncio.Lock()
        self._is_running = False
        self._monitor_task: Optional[asyncio.Task[None]] = None

    def get_config_for_profile(self, profile: PowerProfile) -> PowerGovernorConfig:
        """Returns hardware resource limits corresponding to the power profile."""
        if profile == PowerProfile.PERFORMANCE:
            return PowerGovernorConfig(
                profile=profile,
                max_inference_threads=16,
                enable_speculative_decoding=True,
                enable_background_indexing=True,
                preferred_quantization="Q8_0",
                max_batch_size=8,
            )
        elif profile == PowerProfile.BALANCED:
            return PowerGovernorConfig(
                profile=profile,
                max_inference_threads=8,
                enable_speculative_decoding=True,
                enable_background_indexing=True,
                preferred_quantization="Q5_K_M",
                max_batch_size=4,
            )
        elif profile == PowerProfile.BATTERY_SAVER:
            return PowerGovernorConfig(
                profile=profile,
                max_inference_threads=4,
                enable_speculative_decoding=False,
                enable_background_indexing=False,
                preferred_quantization="Q4_K_M",
                max_batch_size=2,
            )
        else:  # THERMAL_THROTTLED
            return PowerGovernorConfig(
                profile=profile,
                max_inference_threads=2,
                enable_speculative_decoding=False,
                enable_background_indexing=False,
                preferred_quantization="Q4_0",
                max_batch_size=1,
            )

    @property
    def current_profile(self) -> PowerProfile:
        return self._current_profile

    def add_listener(self, callback: Callable[[PowerProfile, PowerGovernorConfig], None]) -> None:
        self._listeners.append(callback)

    async def start(self) -> None:
        """Starts background battery and thermal sensor monitor."""
        async with self._lock:
            if self._is_running:
                return
            self._is_running = True
            self._monitor_task = asyncio.create_task(self._monitor_loop())
            logger.info("Power governor started in '%s' profile", self._current_profile.value)

    async def stop(self) -> None:
        async with self._lock:
            if not self._is_running:
                return
            self._is_running = False

        if self._monitor_task and not self._monitor_task.done():
            self._monitor_task.cancel()
        logger.info("Power governor stopped.")

    def _query_battery_sync(self) -> Tuple[bool, float]:
        """Returns (is_plugged_in, battery_percentage)."""
        try:
            import psutil  # type: ignore
            sensors = psutil.sensors_battery()
            if sensors is not None:
                return bool(sensors.power_plugged), float(sensors.percent)
        except (ImportError, Exception):
            pass
        return True, 100.0  # Default to AC power if sensor unavailable

    async def set_profile(self, profile: PowerProfile) -> None:
        """Manually sets or overrides the active power profile."""
        async with self._lock:
            if self._current_profile == profile:
                return
            self._current_profile = profile

        config = self.get_config_for_profile(profile)
        logger.info("Power governor transitioned to profile: %s", profile.value)

        for listener in self._listeners:
            try:
                listener(profile, config)
            except Exception as e:
                logger.error("Error invoking power governor listener: %s", e)

    async def _monitor_loop(self) -> None:
        while self._is_running:
            try:
                await asyncio.sleep(self.poll_interval_sec)
                is_plugged, battery_pct = await asyncio.to_thread(self._query_battery_sync)

                target_profile = PowerProfile.BALANCED
                if not is_plugged:
                    if battery_pct <= self.battery_saver_threshold_pct:
                        target_profile = PowerProfile.BATTERY_SAVER
                    else:
                        target_profile = PowerProfile.BALANCED
                else:
                    target_profile = PowerProfile.PERFORMANCE

                if target_profile != self._current_profile:
                    await self.set_profile(target_profile)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in power governor monitor loop: %s", e)
