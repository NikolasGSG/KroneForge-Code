"""
Unit Tests for Four-Mode Workflow System, Swarm Dispatcher, and Session RL.
"""

import pytest

from krone.orchestrator.modes import (
    CustomModeConfig,
    ModeManager,
    ToolPermission,
    WorkflowModeType,
)
from krone.orchestrator.swarm_dispatcher import (
    DAGNode,
    SwarmDAG,
    SwarmDispatcher,
    TaskState,
)
from krone.memory.session_rl import (
    AdaptedSessionParameters,
    FeedbackEventType,
    SessionRLTracker,
)
from routers.workflow_router import (
    get_current_mode,
    switch_mode,
    list_modes,
    register_custom_mode,
    decompose_swarm_task,
    record_session_feedback,
    get_session_rl_parameters,
    SwitchModeRequest,
    RegisterCustomModeRequest,
    DecomposeTaskRequest,
    RecordFeedbackRequest,
)


def test_modes_switching_and_tool_permissions():
    mgr = ModeManager()

    # 1. Default AGENT mode
    assert mgr.current_mode == WorkflowModeType.AGENT
    assert mgr.check_tool_permission("write_file") == ToolPermission.ALLOWED
    assert mgr.check_tool_permission("read_file") == ToolPermission.ALLOWED

    # 2. Switch to ASK mode (Strict read-only)
    state_ask = mgr.switch_mode(WorkflowModeType.ASK)
    assert state_ask.is_read_only is True
    assert mgr.check_tool_permission("write_file") == ToolPermission.BLOCKED
    assert mgr.check_tool_permission("git_commit") == ToolPermission.BLOCKED
    assert mgr.check_tool_permission("read_file") == ToolPermission.ALLOWED
    assert "ASK MODE" in mgr.get_system_prompt()

    # 3. Switch to MANUAL mode (Writes require confirmation)
    state_manual = mgr.switch_mode(WorkflowModeType.MANUAL)
    assert state_manual.requires_approval_for_writes is True
    assert mgr.check_tool_permission("write_file") == ToolPermission.REQUIRES_APPROVAL
    assert mgr.check_tool_permission("read_file") == ToolPermission.ALLOWED

    # 4. Custom Mode Studio
    custom_cfg = CustomModeConfig(
        mode_id="refactor_specialist",
        name="Refactor Specialist",
        description="Focused exclusively on AST refactoring and AST queries",
        system_prompt="You are a refactoring specialist. Only use AST tools.",
        allowed_tools=["ast_chunk_file", "call_graph_query", "virtual_stage_file_edit"],
        requires_approval_tools=["virtual_stage_file_edit"],
    )
    mgr.register_custom_mode(custom_cfg)
    mgr.switch_mode(WorkflowModeType.CUSTOM, custom_id="refactor_specialist")

    assert mgr.check_tool_permission("ast_chunk_file") == ToolPermission.ALLOWED
    assert mgr.check_tool_permission("virtual_stage_file_edit") == ToolPermission.REQUIRES_APPROVAL
    assert mgr.check_tool_permission("delete_file") == ToolPermission.BLOCKED


def test_swarm_dispatcher_dag_topological_batches():
    # Construct a 4-node dependency pipeline:
    # validate_cart & charge_payment (leafs, batch 0)
    # -> checkout_flow (depends on validate_cart & charge_payment, batch 1)
    # -> send_receipt (depends on checkout_flow, batch 2)
    symbols = [
        {
            "symbol": "validate_cart",
            "file_path": "src/cart.rs",
            "callees": [],
        },
        {
            "symbol": "charge_payment",
            "file_path": "src/billing.rs",
            "callees": [],
        },
        {
            "symbol": "checkout_flow",
            "file_path": "src/checkout.rs",
            "callees": ["validate_cart", "charge_payment"],
        },
        {
            "symbol": "send_receipt",
            "file_path": "src/notifications.rs",
            "callees": ["checkout_flow"],
        },
    ]

    dag = SwarmDispatcher.decompose_from_lsp_graph("Refactor e-commerce pipeline", symbols)
    assert len(dag.nodes) == 4
    assert len(dag.execution_batches) == 3

    # Batch 0 must have exactly the 2 leaf nodes
    b0_symbols = {dag.nodes[tid].symbol for tid in dag.execution_batches[0]}
    assert b0_symbols == {"validate_cart", "charge_payment"}

    # Batch 1 must have checkout_flow
    b1_symbols = {dag.nodes[tid].symbol for tid in dag.execution_batches[1]}
    assert b1_symbols == {"checkout_flow"}

    # Batch 2 must have send_receipt
    b2_symbols = {dag.nodes[tid].symbol for tid in dag.execution_batches[2]}
    assert b2_symbols == {"send_receipt"}

    # Execute DAG with test runner
    dispatcher = SwarmDispatcher()
    executed_order: list[str] = []

    def dummy_runner(node: DAGNode):
        executed_order.append(node.symbol)
        return {"status": "ok", "symbol": node.symbol}

    result = dispatcher.execute_dag_batch_sync(dag, dummy_runner)
    assert result["all_passed"] is True
    assert result["completed"] == 4
    assert result["failed"] == 0

    # Verify execution order: leaves before checkout_flow, and checkout_flow before send_receipt
    assert executed_order.index("validate_cart") < executed_order.index("checkout_flow")
    assert executed_order.index("charge_payment") < executed_order.index("checkout_flow")
    assert executed_order.index("checkout_flow") < executed_order.index("send_receipt")


def test_session_rl_adaptation():
    tracker = SessionRLTracker(session_id="test_session_rl")

    # 1. High acceptance feedback: developer accepts completions
    for _ in range(5):
        tracker.record_feedback(
            event_type=FeedbackEventType.SUGGESTION_ACCEPTED,
            kept_rate=1.0,
            file_path="src/main.rs",
        )

    params_high = tracker.get_adapted_parameters()
    assert params_high.overall_kept_rate == 1.0
    assert params_high.suggested_temperature <= 0.20
    assert params_high.dense_vector_weight >= 0.50

    # 2. Frequent rejects & manual reverts: developer rejects suggestions
    for _ in range(8):
        tracker.record_feedback(
            event_type=FeedbackEventType.MANUAL_REVERT,
            kept_rate=0.0,
            file_path="src/main.rs",
        )

    params_low = tracker.get_adapted_parameters()
    assert params_low.overall_kept_rate < 0.50
    # Low kept rate + reverts bias weights heavily toward grounded LSP call-graph and BM25 symbols
    assert params_low.lsp_graph_weight > 0.20
    assert params_low.suggested_temperature >= 0.20


def test_workflow_router_endpoints():
    # 1. Get current mode
    curr = get_current_mode()
    assert "state" in curr
    assert "system_prompt" in curr

    # 2. Switch mode
    switched = switch_mode(SwitchModeRequest(mode="ask"))
    assert switched["state"]["current_mode"] == "ask"
    assert switched["state"]["is_read_only"] is True

    # 3. Register custom mode
    custom_reg = register_custom_mode(
        RegisterCustomModeRequest(
            mode_id="qa_tester",
            name="QA Tester",
            description="Testing specialist",
            system_prompt="Generate exhaustive unit tests.",
            model_slot="slot1_edge",
            allowed_tools=["read_file", "write_file"],
        )
    )
    assert custom_reg["status"] == "registered"

    # 4. Decompose swarm task
    dag_res = decompose_swarm_task(
        DecomposeTaskRequest(
            task_description="Test swarm decomposition",
            symbols=[
                {"symbol": "alpha", "file_path": "a.rs", "callees": []},
                {"symbol": "beta", "file_path": "b.rs", "callees": ["alpha"]},
            ],
        )
    )
    assert dag_res["total_nodes"] == 2
    assert len(dag_res["execution_batches"]) == 2

    # 5. Session RL feedback endpoint
    fb_res = record_session_feedback(
        RecordFeedbackRequest(
            event_type="SUGGESTION_ACCEPTED",
            kept_rate=0.95,
            file_path="src/lib.rs",
        )
    )
    assert fb_res["overall_kept_rate"] >= 0.90

    params = get_session_rl_parameters()
    assert params["total_events"] >= 1
