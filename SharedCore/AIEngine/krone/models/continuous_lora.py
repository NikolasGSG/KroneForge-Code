"""
Continuous LoRA Learning Daemon for KroneForge.
Captures Direct Preference Optimization (DPO) interaction pairs into a persistent dataset
and schedules background fine-tuning updates without buffer loss on failure.
"""

import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from config import settings

logger = logging.getLogger(__name__)


class ContinuousLearningDaemon:
    """
    Direct Preference Optimization (DPO) interaction capture and LoRA adaptation daemon.
    Formats accepted and rejected agent turns into persistent JSONL training pairs
    and schedules background micro-batch model adaptations.
    """

    _instance: Optional["ContinuousLearningDaemon"] = None

    def __init__(self, dataset_path: Optional[str] = None):
        if dataset_path:
            self.dataset_path = Path(dataset_path).resolve()
        else:
            self.dataset_path = (Path(settings.WORKSPACE_ROOT) / ".krone" / "data" / "continuous_lora.jsonl").resolve()

        self.is_training = False
        self.buffer: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

        self.enable_micro_batching = bool(getattr(settings, "ENABLE_MICRO_BATCHING", False))

        # Ensure target directory exists
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_instance(cls) -> "ContinuousLearningDaemon":
        if cls._instance is None:
            cls._instance = ContinuousLearningDaemon()
        return cls._instance

    def capture_interaction(
        self,
        system_prompt: str,
        user_prompt: str,
        chosen_response: str,
        rejected_response: str,
    ) -> None:
        """
        Captures a DPO pair (chosen vs. rejected response) and flushes immediately to disk.
        """
        pair = {
            "system": system_prompt,
            "prompt": user_prompt,
            "chosen": chosen_response,
            "rejected": rejected_response,
            "timestamp": time.time(),
        }

        with self._lock:
            self.buffer.append(pair)

            try:
                self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.dataset_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(pair) + "\n")
                logger.info("Captured interaction pair into DPO dataset: %s", self.dataset_path)
            except Exception as e:
                logger.error("Failed to append DPO pair to %s: %s", self.dataset_path, e, exc_info=True)

            if len(self.buffer) >= 10:
                self._trigger_micro_batch()

    def _trigger_micro_batch(self) -> None:
        """Triggers background micro-batch LoRA updates if enabled and script is present."""
        if self.is_training or not self.enable_micro_batching:
            return

        self.is_training = True

        def _train_thread():
            logger.info("[LoRA Daemon] Initiating continuous learning micro-batch...")
            script_path = (Path(__file__).resolve().parent.parent / "scripts" / "lora_finetune.py").resolve()

            if not script_path.is_file():
                logger.warning("[LoRA Daemon] Backend script %s not found. Skipping micro-batch.", script_path)
                self.is_training = False
                return

            try:
                subprocess.run([sys.executable, str(script_path)], check=True, timeout=300)
                with self._lock:
                    # Clear buffer ONLY after verified successful execution
                    self.buffer.clear()
                logger.info("[LoRA Daemon] Micro-batch complete. Model adapted.")
            except subprocess.TimeoutExpired:
                logger.warning("[LoRA Daemon] Micro-batch timed out. Retaining buffer for next cycle.")
            except Exception as e:
                logger.error("[LoRA Daemon] Error during micro-batch: %s. Retaining buffer.", e)
            finally:
                self.is_training = False

        threading.Thread(target=_train_thread, daemon=True).start()


if __name__ == "__main__":
    daemon = ContinuousLearningDaemon.get_instance()
    daemon.capture_interaction(
        "You are an expert coder.",
        "Write a python loop",
        "for i in range(10): print(i)",
        "loop i from 1 to 10 { print i }",
    )
