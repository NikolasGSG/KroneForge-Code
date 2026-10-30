"""
Quantization Coherence Guard & Grammar-Constrained Decoding Engine.
Feature: Detects repetitive token loops on quantized models and generates
GBNF / JSON-Schema grammar constraints for local LLM runtimes.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.llm.grammar_decoder")


@dataclass
class LoopDetectionReport:
    loop_detected: bool
    repeated_pattern: Optional[str]
    repeat_count: int
    should_fallback: bool
    fallback_model_recommendation: Optional[str]


class QuantizationCoherenceGuard:
    """
    Monitors generation streams for repetitive token loops, syntax breakdown,
    or entropy collapse common in aggressively quantized (e.g. Q4_K_M) local models.
    """

    def __init__(
        self,
        max_repeated_ngram: int = 4,
        max_single_token_repeat: int = 6,
    ) -> None:
        self.max_repeated_ngram = max_repeated_ngram
        self.max_single_token_repeat = max_single_token_repeat
        self.tokens_buffer: List[str] = []

    def push_token(self, token: str) -> LoopDetectionReport:
        """Pushes a token and checks for pathological repetitive loops."""
        self.tokens_buffer.append(token)

        # 1. Check for single token repeating consecutively
        if len(self.tokens_buffer) >= self.max_single_token_repeat:
            recent_single = self.tokens_buffer[-self.max_single_token_repeat :]
            if all(t == recent_single[0] for t in recent_single):
                return LoopDetectionReport(
                    loop_detected=True,
                    repeated_pattern=recent_single[0],
                    repeat_count=self.max_single_token_repeat,
                    should_fallback=True,
                    fallback_model_recommendation="deepseek-flash",
                )

        # 2. Check for n-gram repeating loops (e.g., 3-gram to 8-gram cycles)
        buf_len = len(self.tokens_buffer)
        for n in range(2, 9):
            if buf_len >= n * self.max_repeated_ngram:
                pattern = self.tokens_buffer[-n:]
                matches = 0
                for cycle in range(1, self.max_repeated_ngram + 1):
                    start = buf_len - (cycle * n)
                    end = start + n
                    if self.tokens_buffer[start:end] == pattern:
                        matches += 1
                    else:
                        break

                if matches >= self.max_repeated_ngram:
                    pattern_str = "".join(pattern)
                    return LoopDetectionReport(
                        loop_detected=True,
                        repeated_pattern=pattern_str,
                        repeat_count=matches,
                        should_fallback=True,
                        fallback_model_recommendation="qwen3-coder-30b",
                    )

        return LoopDetectionReport(
            loop_detected=False,
            repeated_pattern=None,
            repeat_count=0,
            should_fallback=False,
            fallback_model_recommendation=None,
        )

    def reset(self) -> None:
        self.tokens_buffer.clear()


class GrammarConstraintEngine:
    """
    Generates GBNF grammar definitions from JSON Schemas to enforce
    well-formed structured output and tool call invocations in local runtimes.
    """

    @classmethod
    def json_schema_to_gbnf(cls, schema: Dict[str, Any]) -> str:
        """
        Translates a basic JSON schema into a strict GBNF grammar string for llama-server.
        """
        properties = schema.get("properties", {})
        required = set(schema.get("required", properties.keys()))

        lines = [
            "root ::= object",
            'object ::= "{" ws ( member ("," ws member)* )? "}"',
            'ws ::= [ \\t\\n]*',
            'string ::= "\\"" ([^"\\\\\\r\\n] | "\\\\" ["\\\\/bfnrt])* "\\""',
            'number ::= ("-"? [0-9]+ ("." [0-9]+)?)',
            'boolean ::= "true" | "false"',
            'null ::= "null"',
        ]

        member_rules = []
        for prop_name, prop_spec in properties.items():
            prop_type = prop_spec.get("type", "string")
            type_rule = "string"
            if prop_type in ("integer", "number"):
                type_rule = "number"
            elif prop_type == "boolean":
                type_rule = "boolean"

            rule_name = f'"{prop_name}"'
            member_rules.append(f'("{prop_name}" ws ":" ws {type_rule})')

        if member_rules:
            lines.append("member ::= " + " | ".join(member_rules))
        else:
            lines.append('member ::= string ws ":" ws string')

        return "\n".join(lines)

    @classmethod
    def validate_json_output(cls, raw_output: str, schema: Optional[Dict[str, Any]] = None) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """Parses output string, extracting JSON if surrounded by markdown fences."""
        clean = raw_output.strip()
        if "```json" in clean:
            match = re.search(r"```json\s*(.*?)\s*```", clean, re.DOTALL)
            if match:
                clean = match.group(1).strip()
        elif "```" in clean:
            match = re.search(r"```\s*(.*?)\s*```", clean, re.DOTALL)
            if match:
                clean = match.group(1).strip()

        try:
            parsed = json.loads(clean)
            if schema and "required" in schema:
                for req in schema["required"]:
                    if req not in parsed:
                        return False, None, f"Missing required property: '{req}'"
            return True, parsed, None
        except Exception as e:
            return False, None, f"JSON parse error: {str(e)}"
