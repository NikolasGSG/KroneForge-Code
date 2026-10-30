"""
Unit Tests for Priompt Priority Prompt Compiler & Binary-Search Token Pruner.
"""

from krone.prompt_compiler.compiler import PriomptCompiler
from krone.prompt_compiler.nodes import PromptNode, PromptNodeKind
from krone.prompt_compiler.pruner import BinarySearchTokenPruner
from krone.prompt_compiler.token_estimator import estimate_tokens
from krone.memory.prompt_memory_bridge import PromptMemoryBridge


def test_token_estimator():
    count_empty = estimate_tokens("")
    assert count_empty == 0

    text = "fn calculate_total(a: i32, b: i32) -> i32 { a + b }"
    count = estimate_tokens(text)
    assert count > 5
    assert count < len(text)


def test_binary_search_pruning_protects_mandatory():
    compiler = PriomptCompiler()
    compiler.add_user_query("Refactor the database pool connection", priority=100.0, is_mandatory=True)
    compiler.add_cursor_context("src/db.rs", 42, "pub fn get_pool() -> &Pool { ... }", priority=95.0, is_mandatory=True)
    compiler.add_rules(["Do not use unwrap() in production code", "Always log query duration"], priority=90.0)
    compiler.add_terminal_output("LONG LOG " * 500, priority=20.0)  # ~1500 tokens
    compiler.add_conversation_history([{"role": "user", "content": "hello"} for _ in range(50)], priority=15.0)

    # Tight budget: 150 tokens
    compiled = compiler.compile(token_budget=150)

    # Mandatory nodes MUST be kept
    kept_kinds = [n["kind"] for n in compiled.kept_nodes]
    assert PromptNodeKind.UserQuery.value in kept_kinds
    assert PromptNodeKind.ActiveCursorExcerpt.value in kept_kinds

    # Low priority nodes MUST be pruned
    pruned_kinds = [n["kind"] for n in compiled.pruned_nodes]
    assert PromptNodeKind.TerminalOutput.value in pruned_kinds
    assert compiled.total_tokens <= 150 or compiled.total_tokens == sum(
        n["token_count"] for n in compiled.kept_nodes if n.get("is_mandatory")
    )


def test_compiler_output_structure():
    compiler = PriomptCompiler()
    compiler.add_system_instruction("You are KroneForge AI.", priority=85.0)
    compiler.add_rules(["Rule 1: Always write tests"], priority=90.0)
    compiler.add_user_query("Fix the bug", priority=100.0)

    compiled = compiler.compile(token_budget=2000)

    assert "You are KroneForge AI." in compiled.system_prompt
    assert "Rule 1: Always write tests" in compiled.system_prompt
    assert "Fix the bug" in compiled.user_prompt
    assert len(compiled.messages) == 2
    assert compiled.messages[0]["role"] == "system"
    assert compiled.messages[1]["role"] == "user"
    assert compiled.budget_headroom > 0
    assert compiled.budget_utilization_percent > 0.0


def test_memory_bridge_recency_ramp():
    compiler = PriomptCompiler()
    bridge = PromptMemoryBridge()

    turns = [
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "turn 2"},
        {"role": "user", "content": "turn 3"},
    ]
    bridge.attach_conversation_history(compiler, turns, base_priority=20.0)

    # Verify recency priority ramp
    history_nodes = [n for n in compiler.nodes if n.kind == PromptNodeKind.ConversationHistory]
    assert len(history_nodes) == 3
    assert history_nodes[0].priority < history_nodes[1].priority < history_nodes[2].priority
