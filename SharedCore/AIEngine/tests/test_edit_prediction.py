"""
Comprehensive unit tests for Next-Edit Prediction, FIM, and Tab-to-Jump navigation.
"""

import pytest

from krone.ide.edit_prediction import (
    EditRingBuffer,
    EditEvent,
    NextEditPredictionEngine,
    PredictionFormat,
    PredictionLocation,
    TabToJumpIndicator,
)
from krone.ide.edit_prediction_cli import compute_kept_rate
from routers.prediction_router import (
    record_edit,
    predict_next_edit,
    evaluate_kept_rate_endpoint,
    RecordEditRequest,
    PredictNextEditRequest,
    EvaluateKeptRateRequest,
)


def test_edit_ring_buffer():
    buf = EditRingBuffer(capacity=5)
    assert len(buf) == 0

    for i in range(7):
        buf.push(
            EditEvent(
                file_path=f"file_{i}.py",
                line_number=i,
                before_text=f"line {i}",
                after_text=f"line {i} modified",
                timestamp=1000.0 + i,
            )
        )

    # Capacity clamped to 5
    assert len(buf) == 5
    recent = buf.get_recent(3)
    assert len(recent) == 3
    assert recent[-1].file_path == "file_6.py"


def test_prediction_prompt_formatters():
    engine = NextEditPredictionEngine()
    engine.record_edit("app.py", 10, "x = 1", "x = 2")

    prefix = "def calculate():\n    x = 2\n"
    suffix = "    return x\n"

    # 1. Sweep format
    prompt_sweep = engine.build_prompt(
        format_type=PredictionFormat.SWEEP,
        file_path="app.py",
        prefix=prefix,
        suffix=suffix,
        cursor_line=2,
    )
    assert "<|file_sep|>" in prompt_sweep
    assert "app.py" in prompt_sweep
    assert "=======" in prompt_sweep

    # 2. Zeta2 format
    prompt_zeta2 = engine.build_prompt(
        format_type=PredictionFormat.ZETA2,
        file_path="app.py",
        prefix=prefix,
        suffix=suffix,
        cursor_line=2,
    )
    assert "<|editable_region_start|>" in prompt_zeta2
    assert "Recent Trajectory:" in prompt_zeta2

    # 3. Codestral format
    prompt_codestral = engine.build_prompt(
        format_type=PredictionFormat.CODESTRAL,
        file_path="app.py",
        prefix=prefix,
        suffix=suffix,
        cursor_line=2,
    )
    assert "[PREFIX]" in prompt_codestral
    assert "[SUFFIX]" in prompt_codestral

    # 4. Qwen format
    prompt_qwen = engine.build_prompt(
        format_type=PredictionFormat.QWEN,
        file_path="app.py",
        prefix=prefix,
        suffix=suffix,
        cursor_line=2,
    )
    assert "<|fim_prefix|>" in prompt_qwen

    # 5. GLM format
    prompt_glm = engine.build_prompt(
        format_type=PredictionFormat.GLM,
        file_path="app.py",
        prefix=prefix,
        suffix=suffix,
        cursor_line=2,
    )
    assert "[gMASK]" in prompt_glm


def test_suppression_and_tab_to_jump():
    engine = NextEditPredictionEngine()

    # Suppression checks
    assert engine.should_suppress_prediction(showing_completions=True, in_leading_whitespace=False) is True
    assert engine.should_suppress_prediction(showing_completions=False, in_leading_whitespace=True) is True
    assert engine.should_suppress_prediction(showing_completions=False, in_leading_whitespace=False) is False

    # Tab to Jump local distance (>= 5 lines)
    jump_same_file = engine.evaluate_tab_to_jump(
        current_file="src/main.rs",
        current_line=10,
        predicted_target_file="src/main.rs",
        predicted_target_line=45,
    )
    assert jump_same_file.should_jump is True
    assert jump_same_file.line_distance == 35
    assert "Line 45" in jump_same_file.indicator_label

    # Tab to Jump short distance (< 5 lines, not jumping)
    jump_short = engine.evaluate_tab_to_jump(
        current_file="src/main.rs",
        current_line=10,
        predicted_target_file="src/main.rs",
        predicted_target_line=12,
    )
    assert jump_short.should_jump is False

    # Tab to Jump cross file
    jump_cross = engine.evaluate_tab_to_jump(
        current_file="src/main.rs",
        current_line=10,
        predicted_target_file="src/utils.rs",
        predicted_target_line=88,
    )
    assert jump_cross.should_jump is True
    assert "utils.rs:88" in jump_cross.indicator_label


def test_compute_kept_rate():
    # 1. Exact match
    metrics = compute_kept_rate("const result = 42;", "const result = 42;")
    assert metrics.is_fully_accepted is True
    assert metrics.char_kept_rate == 1.0

    # 2. Partial match
    metrics_part = compute_kept_rate(
        "def process(x: int) -> int:\n    return x * 2",
        "def process(x: int) -> int:\n    return x + 1",
    )
    assert metrics_part.is_fully_accepted is False
    assert 0.0 < metrics_part.char_kept_rate < 1.0
    assert metrics_part.accepted_chars > 0

    # 3. Empty suggestion
    metrics_empty = compute_kept_rate("", "")
    assert metrics_empty.is_fully_accepted is True
    assert metrics_empty.char_kept_rate == 1.0


def test_prediction_api_endpoints():
    # 1. Record edit event
    rec_res = record_edit(
        RecordEditRequest(
            file_path="test.py",
            line_number=5,
            before_text="a = 1",
            after_text="a = 2",
        )
    )
    assert rec_res["status"] == "recorded"

    # 2. Predict next edit
    pred_res = predict_next_edit(
        PredictNextEditRequest(
            file_path="test.py",
            prefix_code="def run():\n    a = 2\n",
            suffix_code="    return a\n",
            cursor_line=6,
            cursor_col=4,
            format="sweep",
            target_jump_file="test.py",
            target_jump_line=50,
        )
    )
    assert pred_res.format_used == "sweep"
    assert pred_res.should_jump is True
    assert "50" in pred_res.jump_label

    # 3. Evaluate kept rate
    eval_res = evaluate_kept_rate_endpoint(
        EvaluateKeptRateRequest(
            suggested_text="println!(\"Hello World\");",
            accepted_text="println!(\"Hello World\");",
        )
    )
    assert eval_res["is_fully_accepted"] is True
    assert eval_res["char_kept_rate"] == 1.0
