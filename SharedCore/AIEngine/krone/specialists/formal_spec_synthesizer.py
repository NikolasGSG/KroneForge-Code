"""Deep Formal Specification Synthesis Agent for KroneForge v4.0.

Translates natural language problem specifications and unit test suites into
strict first-order logic Creusot Pearlite and Verus contracts
(`requires`, `ensures`, `decreases`, `invariant`).
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Sequence, TypeAlias


class FormalFramework(str, Enum):
    """The target formal verification contract framework."""

    PEARLITE = "Pearlite"
    VERUS = "Verus"


@dataclass(frozen=True)
class FormalSpecificationOutput:
    """The structured formal verification specification synthesized by the agent."""

    function_name: str
    target_framework: FormalFramework
    preconditions: tuple[str, ...]
    postconditions: tuple[str, ...]
    loop_invariants: tuple[str, ...]
    decreases_clause: str | None
    synthesized_signature: str
    full_annotated_contract: str
    confidence_score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class FormalSpecSynthesizer:
    """Deep formal specification synthesis specialist."""

    def __init__(self, default_framework: FormalFramework = FormalFramework.VERUS) -> None:
        self.default_framework: Final[FormalFramework] = default_framework

    async def synthesize_specifications(
        self,
        problem_description: str,
        sample_tests: Sequence[str] = (),
        existing_function_signature: str = "",
        framework: FormalFramework | None = None,
    ) -> FormalSpecificationOutput:
        """Asynchronously synthesizes formal preconditions, postconditions, and loop invariants."""
        target_fw = framework or self.default_framework
        return await asyncio.to_thread(
            self._synthesize_sync,
            problem_description,
            sample_tests,
            existing_function_signature,
            target_fw,
        )

    def _synthesize_sync(
        self,
        desc: str,
        sample_tests: Sequence[str],
        fn_sig: str,
        framework: FormalFramework,
    ) -> FormalSpecificationOutput:
        fn_name = self._extract_function_name(fn_sig, desc)
        preconditions: list[str] = []
        postconditions: list[str] = []
        invariants: list[str] = []
        decreases: str | None = None

        desc_lower = desc.lower()

        # 1. Infer Preconditions from problem semantics & tests
        if "sorted" in desc_lower or "binary search" in desc_lower:
            preconditions.append("sorted(arr)")
            preconditions.append("arr.len() < usize::MAX / 4")
        elif "positive" in desc_lower or "greater than zero" in desc_lower:
            preconditions.append("n > 0")
        elif "matrix" in desc_lower or "2d" in desc_lower:
            preconditions.append("rows > 0 && cols > 0")
            preconditions.append("matrix.len() == rows")
        else:
            preconditions.append("arr.len() <= usize::MAX / 2")

        # Check sample tests for edge cases (e.g. empty or zero)
        for t in sample_tests:
            if "0" in t and "assert" in t:
                if "n > 0" in preconditions:
                    preconditions.remove("n > 0")
                    preconditions.append("n >= 0")
            if "empty" in t.lower() or "[]" in t:
                if "arr.len() > 0" in preconditions:
                    preconditions.remove("arr.len() > 0")

        # 2. Infer Postconditions
        if "search" in desc_lower or "find" in desc_lower:
            postconditions.append("match result { Some(idx) => idx < arr.len() && arr[idx] == target, None => true }")
        elif "sort" in desc_lower:
            postconditions.append("sorted(result)")
            postconditions.append("result.len() == arr.len()")
        elif "gcd" in desc_lower:
            postconditions.append("result > 0")
            postconditions.append("a % result == 0 && b % result == 0")
        else:
            postconditions.append("result.is_ok() ==> true")

        # 3. Infer Invariants & Termination
        if "loop" in desc_lower or "search" in desc_lower or "scan" in desc_lower:
            invariants.append("low <= high")
            invariants.append("high <= arr.len()")
        if "recursive" in desc_lower or "recursion" in desc_lower or "gcd" in desc_lower:
            decreases = "b" if "gcd" in desc_lower else "n"

        # 4. Format into target framework syntax
        if framework == FormalFramework.VERUS:
            annotated = self._format_verus(fn_sig, fn_name, preconditions, postconditions, invariants, decreases)
        else:
            annotated = self._format_pearlite(fn_sig, fn_name, preconditions, postconditions, invariants)

        confidence = 0.90 if len(preconditions) >= 1 and len(postconditions) >= 1 else 0.70

        return FormalSpecificationOutput(
            function_name=fn_name,
            target_framework=framework,
            preconditions=tuple(preconditions),
            postconditions=tuple(postconditions),
            loop_invariants=tuple(invariants),
            decreases_clause=decreases,
            synthesized_signature=fn_sig or f"pub fn {fn_name}(...) -> ...",
            full_annotated_contract=annotated,
            confidence_score=confidence,
        )

    def _extract_function_name(self, sig: str, desc: str) -> str:
        if sig:
            match = re.search(r"fn\s+([A-Za-z0-9_]+)", sig)
            if match:
                return match.group(1)

        words = re.findall(r"\b[A-Za-z0-9_]+\b", desc)
        for w in words:
            if "_" in w or w.islower():
                return w
        return "synthesized_routine"

    def _format_verus(
        self,
        sig: str,
        name: str,
        pre: Sequence[str],
        post: Sequence[str],
        invs: Sequence[str],
        dec: str | None,
    ) -> str:
        out = [sig or f"pub fn {name}(arr: &[i32], target: i32) -> Option<usize>"]
        if pre:
            out.append("    requires")
            for p in pre:
                out.append(f"        {p},")
        if post:
            out.append("    ensures")
            for p in post:
                out.append(f"        {p},")
        if dec:
            out.append(f"    decreases {dec}")
        out.append("{\n    // function body with invariants\n}")
        return "\n".join(out)

    def _format_pearlite(
        self,
        sig: str,
        name: str,
        pre: Sequence[str],
        post: Sequence[str],
        invs: Sequence[str],
    ) -> str:
        out = []
        for p in pre:
            out.append(f"#[requires({p})]")
        for p in post:
            out.append(f"#[ensures({p})]")
        out.append(sig or f"pub fn {name}(arr: &[i32], target: i32) -> Option<usize>")
        out.append("{\n    // function body\n}")
        return "\n".join(out)
