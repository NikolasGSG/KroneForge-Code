"""Integration and unit tests for Batch 31: Speech-to-Speech Co-Pilot & Deictic Grounding."""

from __future__ import annotations

import pytest

from krone.models.moshi_dialogue_coordinator import (
    DialogueSessionConfig,
    DialogueTurn,
    DialogueTurnState,
    MoshiDialogueCoordinator,
    SpokenIntent,
)
from krone.vision.multimodal_intent_grounder import (
    GroundedIntentResult,
    GroundedReferent,
    MultimodalContextSnapshot,
    MultimodalIntentGrounder,
    ReferentDomain,
)
from krone.specialists.proactive_workflow_observer import (
    AutomationKind,
    ProactiveAutomationProposal,
    ProactiveWorkflowObserver,
)
from krone.vision.screen_delta_tracker import FrameDeltaRecord
from krone.specialists.voice_driven_dap_controller import (
    DapActionType,
    DapVoiceCommand,
    VoiceDrivenDapController,
)
from krone.models.prosody_aware_synthesizer import (
    DeveloperVelocityMetrics,
    ProsodyAwareSynthesizer,
    ProsodyProfile,
    SpeakingCadence,
    VerbosityMode,
)


@pytest.mark.asyncio
async def test_moshi_dialogue_coordinator_turn_and_intent_extraction() -> None:
    """Verifies full-duplex turn processing, inner-monologue intent parsing, and barge-in handling."""
    coordinator = MoshiDialogueCoordinator(DialogueSessionConfig(session_id="test_session"))

    user_text = "Can you run cargo test and check the flamegraph?"
    monologue = [
        "User wants verification. ",
        '<tool_call name="cargo_test">{"package": "krone_core"}</tool_call>',
        " Also need to inspect flamegraph for any hot spots.",
    ]
    copilot_speech = "Running cargo test on krone_core now, then opening the flamegraph view."

    turn: DialogueTurn = await coordinator.process_dialogue_turn(
        user_transcript=user_text,
        monologue_stream=monologue,
        copilot_response=copilot_speech,
    )

    assert turn.turn_id == 1
    assert len(turn.dispatched_intents) >= 2
    tool_names = [i.target_tool for i in turn.dispatched_intents]
    assert "cargo_test" in tool_names
    assert "profiler_view" in tool_names

    # Check history retention
    history = coordinator.get_history()
    assert len(history) == 1
    assert history[0].user_speech_transcript == user_text

    # Test barge-in interrupt handling
    barge_result = coordinator.handle_user_barge_in(timestamp_ms=1050)
    assert barge_result["barge_in_handled"] is True
    assert coordinator.current_state == DialogueTurnState.INTERRUPTED


@pytest.mark.asyncio
async def test_multimodal_intent_grounder_deictic_resolution() -> None:
    """Verifies cross-modal deictic reference resolution across code AST symbols and sheet cells."""
    grounder = MultimodalIntentGrounder()

    context = MultimodalContextSnapshot(
        active_symbols=[{"name": "calculate_quarterly_runrate", "kind": "function"}],
        active_cells=[{"address": "C12", "sheet": "RevenueModel", "value": "1250000.0"}],
        cursor_hover_target="symbol:calculate_quarterly_runrate",
    )

    command = "Please refactor this function to match that cell value."
    result: GroundedIntentResult = await grounder.ground_spoken_intent(command, context)

    assert result.is_fully_resolved is True
    assert len(result.referents) == 2

    sym_ref = next(r for r in result.referents if r.domain == ReferentDomain.CODE_SYMBOL)
    assert sym_ref.canonical_id == "symbol:calculate_quarterly_runrate"
    assert sym_ref.source_modality == "ecpg_ast"

    cell_ref = next(r for r in result.referents if r.domain == ReferentDomain.SHEET_CELL)
    assert cell_ref.canonical_id == "cell:RevenueModel!C12"
    assert cell_ref.source_modality == "ironcalc_grid"

    assert "`symbol:calculate_quarterly_runrate`" in result.grounded_command
    assert "`cell:RevenueModel!C12`" in result.grounded_command


@pytest.mark.asyncio
async def test_proactive_workflow_observer_repetitive_transclusion() -> None:
    """Verifies screen delta analysis and one-click automation proposal synthesis."""
    observer = ProactiveWorkflowObserver(min_repetitions_to_trigger=3)

    delta = FrameDeltaRecord(
        has_changed=True,
        changed_ratio=0.08,
        dirty_rects=[(0.1, 0.1, 0.4, 0.4)],
        frame_index=1,
        prev_hash="a" * 64,
        curr_hash="b" * 64,
    )

    # Simulate copy-paste cycles between Sheets and Docs
    proposal: ProactiveAutomationProposal | None = None
    for _ in range(3):
        await observer.observe_frame_delta(delta, "sheets", "copy")
        proposal = await observer.observe_frame_delta(delta, "docs", "paste")

    assert proposal is not None
    assert proposal.automation_kind == AutomationKind.CROSS_SUITE_SYNC
    assert proposal.confidence >= 0.85
    assert proposal.detected_repetitions >= 3
    assert "sync_sheets_table" in proposal.executable_script


@pytest.mark.asyncio
async def test_voice_driven_dap_controller_time_travel_and_stepping() -> None:
    """Verifies spoken voice debugging command translation, reverse execution, and watchpoints."""
    controller = VoiceDrivenDapController()

    # 1. Reverse step (rr time-travel)
    cmd_reverse: DapVoiceCommand = await controller.parse_command("reverse step please")
    assert cmd_reverse.action_type == DapActionType.REVERSE_STEP
    assert cmd_reverse.is_time_travel is True
    assert cmd_reverse.dap_method == "reverseContinue"

    # 2. Watchpoint setting
    cmd_watch: DapVoiceCommand = await controller.parse_command("set watchpoint on token_entropy")
    assert cmd_watch.action_type == DapActionType.SET_WATCHPOINT
    assert cmd_watch.arguments.get("variable") == "token_entropy"
    assert cmd_watch.is_time_travel is True

    # 3. Step over forward
    cmd_next: DapVoiceCommand = await controller.parse_command("step over")
    assert cmd_next.action_type == DapActionType.STEP_OVER
    assert cmd_next.dap_method == "next"

    # 4. Terminate session (requires confirmation)
    cmd_kill: DapVoiceCommand = await controller.parse_command("terminate session")
    assert cmd_kill.action_type == DapActionType.TERMINATE
    assert cmd_kill.requires_confirmation is True

    exec_result = await controller.execute_command(cmd_kill)
    assert exec_result["executed"] is False
    assert exec_result["status"] == "confirmation_required"


@pytest.mark.asyncio
async def test_prosody_aware_synthesizer_cadence_modulation() -> None:
    """Verifies adaptive prosody parameter computation based on developer interaction speed."""
    synthesizer = ProsodyAwareSynthesizer()

    # High velocity scenario (speed typing & fast stepping)
    high_vel = DeveloperVelocityMetrics(
        typing_wpm=85.0,
        user_speaking_wpm=180.0,
        pause_duration_ms=400.0,
        debugger_step_rate_hz=2.5,
        error_frequency_per_min=0.5,
    )
    profile_fast: ProsodyProfile = await synthesizer.compute_profile(high_vel)
    assert profile_fast.cadence == SpeakingCadence.BRISK_RAPID
    assert profile_fast.verbosity == VerbosityMode.CONCISE_TELEGRAPHIC
    assert profile_fast.speed_multiplier >= 1.20

    text = "Sure, the memory corruption occurred at address 0x5000 because of an out-of-bounds write."
    adapted_fast = synthesizer.adapt_response_text(text, profile_fast)
    assert not adapted_fast.startswith("Sure,")

    # High cognitive load scenario (frequent errors & long pauses)
    distress = DeveloperVelocityMetrics(
        typing_wpm=20.0,
        user_speaking_wpm=110.0,
        pause_duration_ms=3000.0,
        debugger_step_rate_hz=0.2,
        error_frequency_per_min=6.0,
    )
    profile_slow: ProsodyProfile = await synthesizer.compute_profile(distress)
    assert profile_slow.cadence == SpeakingCadence.DELIBERATE_SLOW
    assert profile_slow.verbosity == VerbosityMode.EXPLANATORY_DETAILED
    assert profile_slow.speed_multiplier <= 0.95
