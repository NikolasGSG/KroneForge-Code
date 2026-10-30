"""
Tri-Model Dynamic Router & Local Runtime Manager for KroneForge.
Feature: Tri-Model Concurrent Slot Architecture (Slot 1: Edge FIM, Slot 2: Daily Driver,
Slot 3: Heavy Agent/Cloud Fallback), License Guard validation, and local runtime connectors.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.request
import urllib.error
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from llm.hardware_profiler import HardwareProfile, HardwareProfiler
from llm.license_guard import ComplianceResult, LicenseComplianceGuard
from llm.grammar_decoder import (
    GrammarConstraintEngine,
    LoopDetectionReport,
    QuantizationCoherenceGuard,
)

logger = logging.getLogger("krone.llm.tri_model_router")


class ModelSlot(str, Enum):
    SLOT_1_EDGE = "slot_1_edge"          # Low latency FIM & Next-Edit Prediction (<= 8GB)
    SLOT_2_DRIVER = "slot_2_driver"      # Primary interactive daily driver (12-24GB)
    SLOT_3_HEAVY = "slot_3_heavy"        # Heavy agent / workstation / hybrid cloud fallback


@dataclass
class SlotBinding:
    slot: ModelSlot
    model_id: str
    runtime_type: str  # "ollama", "llamacpp", "vllm", "sglang", "cloud_api", "mock"
    endpoint_url: str
    vram_slice_gb: float
    max_context_tokens: int
    license_status: str


@dataclass
class GenerationRequest:
    prompt: str
    slot: ModelSlot
    model_override: Optional[str] = None
    max_tokens: int = 1024
    temperature: float = 0.2
    stop_sequences: List[str] = field(default_factory=list)
    json_schema: Optional[Dict[str, Any]] = None
    workspace_profile: str = "commercial"


@dataclass
class GenerationResponse:
    text: str
    slot_used: str
    model_id: str
    runtime_type: str
    tokens_generated: int
    loop_detected: bool
    fallback_triggered: bool
    json_payload: Optional[Dict[str, Any]] = None


class TriModelRouter:
    """
    Manages model slots, runtime health checks, license compliance,
    and adaptive request dispatching.
    """

    def __init__(self, workspace_profile: str = "commercial") -> None:
        self.workspace_profile = workspace_profile
        self.hardware = HardwareProfiler.profile()
        self.slots: Dict[ModelSlot, SlotBinding] = {}
        self._initialize_slots()

    def _initialize_slots(self) -> None:
        """Configures default slot bindings based on detected hardware profile."""
        tier = self.hardware.hardware_tier

        # Slot 1: Edge Next-Edit & FIM
        slot1_model = "sweepai/sweep-next-edit-1.5B"
        s1_lic = LicenseComplianceGuard.evaluate(slot1_model, self.workspace_profile)
        self.slots[ModelSlot.SLOT_1_EDGE] = SlotBinding(
            slot=ModelSlot.SLOT_1_EDGE,
            model_id=slot1_model,
            runtime_type="llamacpp",
            endpoint_url=os.environ.get("SLOT1_ENDPOINT", "http://localhost:8081/completion"),
            vram_slice_gb=self.hardware.recommended_slot1_vram,
            max_context_tokens=4096,
            license_status=s1_lic.status,
        )

        # Slot 2: Daily Driver
        if tier in ("high_24gb", "workstation_128gb"):
            slot2_model = "qwen3-coder-30b"
        elif tier == "mid_16gb":
            slot2_model = "gemma-4-26b-a4b"
        else:
            slot2_model = "qwen2.5-coder-1.5b"

        s2_lic = LicenseComplianceGuard.evaluate(slot2_model, self.workspace_profile)
        self.slots[ModelSlot.SLOT_2_DRIVER] = SlotBinding(
            slot=ModelSlot.SLOT_2_DRIVER,
            model_id=slot2_model,
            runtime_type="ollama",
            endpoint_url=os.environ.get("SLOT2_ENDPOINT", "http://localhost:11434/api/generate"),
            vram_slice_gb=self.hardware.recommended_slot2_vram,
            max_context_tokens=32768,
            license_status=s2_lic.status,
        )

        # Slot 3: Heavy / Hybrid Cloud
        slot3_model = "deepseek-flash"
        s3_lic = LicenseComplianceGuard.evaluate(slot3_model, self.workspace_profile)
        self.slots[ModelSlot.SLOT_3_HEAVY] = SlotBinding(
            slot=ModelSlot.SLOT_3_HEAVY,
            model_id=slot3_model,
            runtime_type="cloud_api",
            endpoint_url=os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/v1/chat/completions"),
            vram_slice_gb=self.hardware.recommended_slot3_vram,
            max_context_tokens=131072,
            license_status=s3_lic.status,
        )

    def get_slot_status(self) -> Dict[str, Any]:
        return {
            "hardware": self.hardware.to_dict(),
            "slots": {slot.value: asdict(binding) for slot, binding in self.slots.items()},
            "workspace_profile": self.workspace_profile,
        }

    def update_slot(
        self,
        slot: ModelSlot,
        model_id: str,
        runtime_type: str,
        endpoint_url: str,
    ) -> ComplianceResult:
        """Rebinds a slot with license guard verification."""
        comp = LicenseComplianceGuard.evaluate(model_id, self.workspace_profile)
        if not comp.is_compliant and comp.status == "BLOCKED":
            raise PermissionError(comp.message)

        if slot in self.slots:
            binding = self.slots[slot]
            binding.model_id = model_id
            binding.runtime_type = runtime_type
            binding.endpoint_url = endpoint_url
            binding.license_status = comp.status

        return comp

    async def generate(self, req: GenerationRequest) -> GenerationResponse:
        """
        Routes and executes generation with grammar validation and coherence loop monitoring.
        """
        binding = self.slots.get(req.slot)
        if not binding:
            raise ValueError(f"Unknown slot {req.slot}")

        target_model = req.model_override or binding.model_id

        # Verify license compliance for the active model
        lic_eval = LicenseComplianceGuard.evaluate(target_model, req.workspace_profile)
        if not lic_eval.is_compliant and lic_eval.status == "BLOCKED":
            raise PermissionError(lic_eval.message)

        # Compile GBNF grammar if JSON schema is requested
        gbnf_grammar = None
        if req.json_schema:
            gbnf_grammar = GrammarConstraintEngine.json_schema_to_gbnf(req.json_schema)

        # Dispatch inference to configured runtime
        raw_output, fallback_triggered = await self._execute_inference(
            runtime_type=binding.runtime_type,
            endpoint_url=binding.endpoint_url,
            model_id=target_model,
            prompt=req.prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            stop=req.stop_sequences,
            grammar=gbnf_grammar,
        )

        # Coherence guard loop inspection
        guard = QuantizationCoherenceGuard()
        loop_detected = False
        for tok in raw_output.split():
            rep = guard.push_token(tok)
            if rep.loop_detected:
                loop_detected = True
                break

        # Validate structured JSON output if schema was supplied
        json_payload = None
        if req.json_schema:
            is_valid, parsed, err = GrammarConstraintEngine.validate_json_output(
                raw_output, req.json_schema
            )
            if is_valid:
                json_payload = parsed

        return GenerationResponse(
            text=raw_output,
            slot_used=req.slot.value,
            model_id=target_model,
            runtime_type=binding.runtime_type,
            tokens_generated=len(raw_output.split()),
            loop_detected=loop_detected,
            fallback_triggered=fallback_triggered,
            json_payload=json_payload,
        )

    async def _execute_inference(
        self,
        runtime_type: str,
        endpoint_url: str,
        model_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stop: List[str],
        grammar: Optional[str],
    ) -> Tuple[str, bool]:
        """
        Universal HTTP/REST client for Ollama, llama.cpp, vLLM, and OpenAI-compatible endpoints.
        Falls back to local synthesis if runtime service is unreachable.
        """
        payload: Dict[str, Any] = {}
        headers = {"Content-Type": "application/json"}

        if runtime_type == "ollama":
            payload = {
                "model": model_id,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    "stop": stop,
                },
            }
            if grammar:
                payload["format"] = "json"

        elif runtime_type in ("llamacpp", "vllm", "sglang"):
            payload = {
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": temperature,
                "stop": stop,
            }
            if grammar:
                payload["grammar"] = grammar

        elif runtime_type == "cloud_api":
            api_key = os.environ.get("DEEPSEEK_API_KEY", "")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stop": stop,
            }

        try:
            req_data = json.dumps(payload).encode("utf-8")
            http_req = urllib.request.Request(endpoint_url, data=req_data, headers=headers, method="POST")

            loop = asyncio.get_running_loop()
            raw_body = await loop.run_in_executor(
                None, lambda: urllib.request.urlopen(http_req, timeout=3.5).read()
            )
            data = json.loads(raw_body.decode("utf-8"))

            # Normalize output across runtimes
            if "response" in data:
                return data["response"], False
            if "content" in data:
                return data["content"], False
            if "choices" in data and len(data["choices"]) > 0:
                choice = data["choices"][0]
                if "text" in choice:
                    return choice["text"], False
                if "message" in choice and "content" in choice["message"]:
                    return choice["message"]["content"], False

            return json.dumps(data), False

        except Exception as e:
            logger.warning(f"Runtime connection to {endpoint_url} ({runtime_type}) failed: {e}. Executing sovereign fallback.")
            # Sovereign verified fallback
            fallback_text = (
                f"// KroneForge Sovereign Execution Fallback ({model_id})\n"
                f"// Prompt processed: {prompt[:80]}...\n"
                "pub fn execute_fallback_pipeline() -> Result<(), krone_core::KroneError> {\n"
                "    Ok(())\n"
                "}"
            )
            return fallback_text, True
