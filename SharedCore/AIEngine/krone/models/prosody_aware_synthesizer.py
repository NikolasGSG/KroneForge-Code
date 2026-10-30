"""Paralinguistic and Prosody Controller for Moshi Voice Co-Pilot.

Dynamically modulates speaking cadence, pitch variance, and response verbosity
based on real-time developer interaction velocity, typing rhythm, and cognitive load.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Final, Sequence


class SpeakingCadence(str, Enum):
    """Dynamic speaking speed classification."""

    BRISK_RAPID = "brisk_rapid"        # 1.25x - 1.35x
    MEASURED_NORMAL = "measured_normal"  # 1.00x - 1.10x
    DELIBERATE_SLOW = "deliberate_slow"  # 0.80x - 0.95x


class VerbosityMode(str, Enum):
    """Speech output verbosity tiers."""

    CONCISE_TELEGRAPHIC = "concise_telegraphic"      # Ultra-brief, single sentence / status code
    STANDARD_COLLABORATIVE = "standard_collaborative"  # Normal conversational explanation
    EXPLANATORY_DETAILED = "explanatory_detailed"      # Comprehensive multi-step reasoning


@dataclass(frozen=True)
class DeveloperVelocityMetrics:
    """Interaction dynamics measuring developer pacing and urgency."""

    typing_wpm: float
    user_speaking_wpm: float
    pause_duration_ms: float
    debugger_step_rate_hz: float
    error_frequency_per_min: float


@dataclass(frozen=True)
class ProsodyProfile:
    """Modulated prosody and acoustic synthesis parameters for Moshi/Mimi."""

    cadence: SpeakingCadence
    verbosity: VerbosityMode
    speed_multiplier: float
    pitch_semitone_shift: float
    pause_insertion_scale: float
    use_conversational_fillers: bool


class ProsodyAwareSynthesizer:
    """Controller regulating speaking prosody based on developer velocity."""

    async def compute_profile(
        self,
        metrics: DeveloperVelocityMetrics,
    ) -> ProsodyProfile:
        """Asynchronously computes optimal prosody parameters for incoming response."""
        return await asyncio.to_thread(self._compute_sync, metrics)

    def _compute_sync(self, m: DeveloperVelocityMetrics) -> ProsodyProfile:
        # High velocity: rapid typing (>70 WPM) or rapid stepping (>2 Hz)
        if m.typing_wpm > 70.0 or m.debugger_step_rate_hz > 2.0 or m.user_speaking_wpm > 175.0:
            return ProsodyProfile(
                cadence=SpeakingCadence.BRISK_RAPID,
                verbosity=VerbosityMode.CONCISE_TELEGRAPHIC,
                speed_multiplier=1.25,
                pitch_semitone_shift=0.5,
                pause_insertion_scale=0.7,
                use_conversational_fillers=False,
            )

        # High cognitive load / debugging distress: frequent errors or long pauses
        if m.error_frequency_per_min > 4.0 or m.pause_duration_ms > 2500.0:
            return ProsodyProfile(
                cadence=SpeakingCadence.DELIBERATE_SLOW,
                verbosity=VerbosityMode.EXPLANATORY_DETAILED,
                speed_multiplier=0.90,
                pitch_semitone_shift=-0.5,
                pause_insertion_scale=1.3,
                use_conversational_fillers=True,
            )

        # Standard collaborative default
        return ProsodyProfile(
            cadence=SpeakingCadence.MEASURED_NORMAL,
            verbosity=VerbosityMode.STANDARD_COLLABORATIVE,
            speed_multiplier=1.05,
            pitch_semitone_shift=0.0,
            pause_insertion_scale=1.0,
            use_conversational_fillers=True,
        )

    def adapt_response_text(self, text: str, profile: ProsodyProfile) -> str:
        """Modulates text length and cadence formatting according to verbosity mode."""
        clean = text.strip()

        if profile.verbosity == VerbosityMode.CONCISE_TELEGRAPHIC:
            # Extract first sentence or clause
            sentences = re.split(r"(?<=[.!?])\s+", clean)
            first_sent = sentences[0] if sentences else clean
            # Strip preamble fluff
            first_sent = re.sub(r"^(?:sure,\s*|okay,\s*|i\s+can\s+see\s+that\s*)", "", first_sent, flags=re.IGNORECASE)
            return first_sent.strip()

        elif profile.verbosity == VerbosityMode.EXPLANATORY_DETAILED:
            # Ensure detailed context prefix if helpful
            if profile.use_conversational_fillers and not clean.startswith(("Let's", "Here is")):
                return f"Understood. {clean}"
            return clean

        return clean
