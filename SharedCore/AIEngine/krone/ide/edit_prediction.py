"""
Next-Edit Prediction & Tab-to-Jump Engine.
Feature: Multi-format prompt synthesis (Sweep Next-Edit, Zeta 2, Codestral, Qwen FIM, GLM),
recent edit ring buffer, multi-line rewrite windows, and Tab-to-Jump navigation.
"""

from __future__ import annotations

import collections
from dataclasses import asdict, dataclass, field
from enum import Enum
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.ide.edit_prediction")


class PredictionFormat(str, Enum):
    SWEEP = "sweep"            # <|file_sep|>, original/..., current/..., updated/...
    ZETA2 = "zeta2"            # Zed Zeta 2 / 2.1 rewrite format
    CODESTRAL = "codestral"    # [SUFFIX]suffix[PREFIX]prefix
    QWEN = "qwen"              # <|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>
    GLM = "glm"                # [gMASK]<sop>...


class PredictionLocation(str, Enum):
    AT_CURSOR = "at_cursor"
    ABOVE_CURSOR = "above_cursor"
    BELOW_CURSOR = "below_cursor"
    REWRITE_WINDOW = "rewrite_window"
    TAB_TO_JUMP = "tab_to_jump"


@dataclass
class EditEvent:
    file_path: str
    line_number: int
    before_text: str
    after_text: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EditRingBuffer:
    """Fixed-capacity rolling ring buffer storing developer's recent edits."""

    def __init__(self, capacity: int = 20) -> None:
        self.capacity = capacity
        self.buffer: collections.deque[EditEvent] = collections.deque(maxlen=capacity)

    def push(self, event: EditEvent) -> None:
        self.buffer.append(event)

    def append(self, event: EditEvent) -> None:
        self.buffer.append(event)

    def __len__(self) -> int:
        return len(self.buffer)

    def get_recent(self, limit: int = 5) -> List[EditEvent]:
        items = list(self.buffer)
        return items[-limit:]

    def clear(self) -> None:
        self.buffer.clear()


@dataclass
class TabToJumpIndicator:
    should_jump: bool
    target_file: str
    target_line: int
    line_distance: int
    indicator_label: str  # e.g., "Tab to jump -> L45"


@dataclass
class NextEditSuggestion:
    format_used: str
    location: PredictionLocation
    suggested_text: str
    rewrite_start_line: int
    rewrite_end_line: int
    tab_to_jump: TabToJumpIndicator
    confidence: float
    latency_ms: float


class NextEditPredictionEngine:
    """
    Synthesizes next-edit predictions across sweep, zeta2, codestral, and FIM formats,
    incorporating recent cursor trajectory and emitting Tab-to-Jump triggers.
    """

    def __init__(self, ring_buffer_capacity: int = 20) -> None:
        self.ring_buffer = EditRingBuffer(capacity=ring_buffer_capacity)
        self.debounce_ms = 75

    def record_edit(self, file_path: str, line_number: int, before: str, after: str) -> None:
        self.ring_buffer.push(EditEvent(
            file_path=file_path,
            line_number=line_number,
            before_text=before,
            after_text=after,
        ))

    def should_suppress_prediction(
        self,
        showing_completions: bool,
        in_leading_whitespace: bool,
    ) -> bool:
        """LSP Conflict Guard: Avoid collision when native LSP completion popup is visible."""
        return showing_completions or in_leading_whitespace

    # --- Prompt Formatters ---

    @classmethod
    def format_sweep_prompt(
        cls,
        file_path: str,
        original_window: str,
        current_window: str,
        related_files: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """
        Sweep Next-Edit rewrite format:
        <|file_sep|>related.rs
        ...
        <|file_sep|>target.rs
        <<<<<<< original
        ...
        =======
        ... (current)
        >>>>>>> updated
        """
        parts = []
        if related_files:
            for rf in related_files:
                parts.append(f"<|file_sep|>{rf.get('path', 'related.rs')}\n{rf.get('content', '')}")

        target_block = (
            f"<|file_sep|>{file_path}\n"
            f"<<<<<<< original\n{original_window}\n"
            f"=======\n{current_window}\n"
            f">>>>>>> updated\n"
        )
        parts.append(target_block)
        return "\n".join(parts)

    @classmethod
    def format_zeta2_prompt(
        cls,
        file_path: str,
        prefix: str,
        suffix: str,
        recent_diffs: List[str],
    ) -> str:
        """Zed Zeta 2 / 2.1 rewrite format with recent trajectory."""
        diff_context = "\n".join(recent_diffs)
        return (
            f"// Path: {file_path}\n"
            f"// Recent Trajectory:\n{diff_context}\n"
            f"// File Prefix:\n{prefix}\n"
            f"<|editable_region_start|>\n"
            f"// File Suffix:\n{suffix}"
        )

    @classmethod
    def format_codestral_prompt(cls, prefix: str, suffix: str) -> str:
        """Mistral Codestral format: [SUFFIX]suffix[PREFIX]prefix"""
        return f"[SUFFIX]{suffix}[PREFIX]{prefix}"

    @classmethod
    def format_qwen_fim_prompt(cls, prefix: str, suffix: str) -> str:
        """Qwen / StarCoder standard FIM: <|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>"""
        return f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>"

    @classmethod
    def format_glm_prompt(cls, prefix: str, suffix: str) -> str:
        """GLM code completion format."""
        return f"[gMASK]<sop>{prefix}<MASK>{suffix}"

    def build_prompt(
        self,
        format_type: PredictionFormat,
        file_path: str,
        prefix: str,
        suffix: str,
        cursor_line: int,
        window_size: int = 20,
    ) -> str:
        """Dispatches to the requested model prompt layout."""
        if format_type == PredictionFormat.SWEEP:
            # Construct original vs current windows from prefix/suffix
            lines = (prefix + suffix).splitlines()
            start = max(0, cursor_line - (window_size // 2))
            end = min(len(lines), cursor_line + (window_size // 2))
            current_window = "\n".join(lines[start:end])
            return self.format_sweep_prompt(file_path, current_window, current_window)

        elif format_type == PredictionFormat.ZETA2:
            recent_edits = [
                f"{e.file_path}:L{e.line_number} '{e.before_text.strip()}' -> '{e.after_text.strip()}'"
                for e in self.ring_buffer.get_recent(3)
            ]
            return self.format_zeta2_prompt(file_path, prefix, suffix, recent_edits)

        elif format_type == PredictionFormat.CODESTRAL:
            return self.format_codestral_prompt(prefix, suffix)

        elif format_type == PredictionFormat.GLM:
            return self.format_glm_prompt(prefix, suffix)

        else:
            return self.format_qwen_fim_prompt(prefix, suffix)

    def evaluate_tab_to_jump(
        self,
        current_file: str,
        current_line: int,
        predicted_target_file: str,
        predicted_target_line: int,
    ) -> TabToJumpIndicator:
        """
        Determines whether a prediction requires navigation jumping across distant code regions.
        """
        is_different_file = current_file != predicted_target_file
        line_distance = abs(current_line - predicted_target_line)

        should_jump = is_different_file or line_distance >= 5

        if should_jump:
            if is_different_file:
                label = f"Tab to Jump -> {predicted_target_file}:{predicted_target_line}"
            else:
                label = f"Tab to Jump -> Line {predicted_target_line} ({line_distance} lines)"
        else:
            label = "Inline"

        return TabToJumpIndicator(
            should_jump=should_jump,
            target_file=predicted_target_file,
            target_line=predicted_target_line,
            line_distance=line_distance,
            indicator_label=label,
        )
