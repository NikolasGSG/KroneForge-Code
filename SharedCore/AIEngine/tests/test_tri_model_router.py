"""
Unit Tests for Tri-Model Router, License Guard, Grammar Decoder & Off-Peak Scheduler.
"""

from datetime import datetime, timezone
import pytest

from llm.hardware_profiler import HardwareProfiler
from llm.license_guard import LicenseComplianceGuard, LicenseType
from llm.grammar_decoder import GrammarConstraintEngine, QuantizationCoherenceGuard
from krone.orchestrator.offpeak_scheduler import OffPeakScheduler
from llm.tri_model_router import GenerationRequest, ModelSlot, TriModelRouter


def test_hardware_profiler():
    profile = HardwareProfiler.profile()
    assert profile.cpu_cores >= 1
    assert profile.system_ram_gb > 0.0
    assert profile.recommended_slot1_vram >= 0.0
    assert profile.hardware_tier in ("edge_8gb", "mid_16gb", "high_24gb", "workstation_128gb", "cpu_only")


def test_license_guard_compliance():
    # 1. Apache 2.0 model should be approved for commercial use
    res_qwen = LicenseComplianceGuard.evaluate("qwen3-coder-30b", "commercial")
    assert res_qwen.is_compliant is True
    assert res_qwen.status == "APPROVED"

    # 2. MNPL (Codestral) MUST be BLOCKED for commercial use
    res_codestral = LicenseComplianceGuard.evaluate("codestral-22b", "commercial")
    assert res_codestral.is_compliant is False
    assert res_codestral.status == "BLOCKED"
    assert "forbids commercial use" in res_codestral.message

    # 3. Codestral permitted under research profile
    res_research = LicenseComplianceGuard.evaluate("codestral-22b", "research")
    assert res_research.is_compliant is True
    assert res_research.status == "APPROVED"


def test_quantization_coherence_guard_detects_loops():
    guard = QuantizationCoherenceGuard(max_repeated_ngram=3)

    # Push normal tokens
    for tok in ["function", "foo", "(", ")", "{"]:
        rep = guard.push_token(tok)
        assert rep.loop_detected is False

    # Simulate pathological loop: "bar", "baz", "bar", "baz", "bar", "baz"
    loop_tokens = ["bar", "baz", "bar", "baz", "bar", "baz"]
    final_rep = None
    for tok in loop_tokens:
        final_rep = guard.push_token(tok)

    assert final_rep is not None
    assert final_rep.loop_detected is True
    assert final_rep.should_fallback is True


def test_grammar_constraint_engine():
    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["action", "confidence"],
    }
    gbnf = GrammarConstraintEngine.json_schema_to_gbnf(schema)
    assert "root ::=" in gbnf
    assert '"action"' in gbnf

    # Valid JSON parsing
    valid_text = '```json\n{"action": "refactor", "confidence": 0.95}\n```'
    is_valid, parsed, err = GrammarConstraintEngine.validate_json_output(valid_text, schema)
    assert is_valid is True
    assert parsed["action"] == "refactor"
    assert parsed["confidence"] == 0.95

    # Invalid JSON missing property
    invalid_text = '{"action": "refactor"}'
    is_valid2, parsed2, err2 = GrammarConstraintEngine.validate_json_output(invalid_text, schema)
    assert is_valid2 is False
    assert "Missing required property" in err2


def test_offpeak_scheduler_window_detection():
    # Peak hour: Tuesday 02:30 UTC -> inside Window 1 (01:00-04:00 UTC)
    tuesday_peak = datetime(2026, 10, 27, 2, 30, tzinfo=timezone.utc)  # Tuesday
    assert OffPeakScheduler.is_offpeak_now(tuesday_peak) is False

    # Off-peak hour: Tuesday 14:00 UTC -> outside peak windows
    tuesday_offpeak = datetime(2026, 10, 27, 14, 0, tzinfo=timezone.utc)
    assert OffPeakScheduler.is_offpeak_now(tuesday_offpeak) is True

    # Weekend: Saturday 02:30 UTC -> always off-peak
    saturday = datetime(2026, 10, 31, 2, 30, tzinfo=timezone.utc)
    assert OffPeakScheduler.is_offpeak_now(saturday) is True
