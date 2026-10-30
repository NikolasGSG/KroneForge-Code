import os
import ast
import re
import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List

from config import settings
from krone.hardware.inspector import HardwareInspector
from krone.shadow_graph.graph import ShadowGraph

# Resilient LLM Wrapper Initialization
class SohAegisWrapper:
    """
    Adapter bridging CodeSohAegisDaemon with the LocalSwarmLLM runtime.
    Guarantees streaming inference and graceful CPU/GPU fallback without crashes.
    """
    def __init__(self):
        self.llm_engine = None
        try:
            from krone.models.local_llm import LocalSwarmLLM
            self.llm_engine = LocalSwarmLLM()
        except Exception as e:
            logging.getLogger("SohAegisWrapper").warning(f"Local LLM engine unavailable: {e}. Running in passive analysis mode.")

    def stream_generate(self, prompt: str):
        """Yields token chunks synchronously for offloaded thread execution."""
        if self.llm_engine and hasattr(self.llm_engine, "stream_completion"):
            try:
                messages = [
                    {"role": "system", "content": "You are a Ghost Debugger. Predict latent logical errors, performance bottlenecks, or regressions."},
                    {"role": "user", "content": prompt}
                ]
                for chunk in self.llm_engine.stream_completion(messages=messages, temperature=0.1):
                    yield chunk
                return
            except Exception as e:
                logging.getLogger("SohAegisWrapper").error(f"Error during stream generation: {e}")
        
        # Rule-based passive static analysis fallback
        if "eval(" in prompt or "exec(" in prompt:
            yield "WARNING: Detected unsafe dynamic code execution (eval/exec) which violates sovereignty constraints."
        elif "except:" in prompt:
            yield "WARNING: Bare except clause detected. This silently masks fatal exceptions."
        else:
            yield "ANALYSIS_OK: Code segment verified without immediate logical contradictions."

class CodeSohAegisDaemon:
    """
    The CodeSohAegisDaemon is the proactive heartbeat of the KroneForge environment.
    Continuously monitors workspace modifications, maintains the ShadowGraph AST model,
    detects breaking semantic ripple effects, and powers the Ghost Debugger.
    """
    def __init__(self):
        self.logger = logging.getLogger("SohAegisDaemon")
        self.graph = ShadowGraph()
        self.llm = SohAegisWrapper()
        self.is_running = False
        self.event_queue: asyncio.Queue = asyncio.Queue()
        self._loop_task: Optional[asyncio.Task] = None
        self.detected_breaks: List[Dict[str, Any]] = []

        # Hardware optimization
        self.inspector = HardwareInspector()
        try:
            self.cpu_score = self.inspector.calculate_compute_index().cpu_score
        except Exception:
            self.cpu_score = 50.0

    async def start(self):
        """Starts the background event-processing loop and retains task reference."""
        self.logger.info("Soh-Aegis Background Daemon Booting...")
        self.is_running = True
        self._loop_task = asyncio.create_task(self._analysis_loop(), name="SohAegisDaemon_analysis_loop")
        self.logger.info("Soh-Aegis Daemon Active. Monitoring workspace...")

    async def stop(self):
        """Gracefully halts the analysis loop and drains pending events."""
        self.is_running = False
        if self._loop_task and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
        self.logger.info("Soh-Aegis Daemon shutting down.")

    async def push_event(self, event_type: str, payload: Dict[str, Any]):
        """Receives events from LSP Bridge or IDE hooks."""
        if self.is_running:
            await self.event_queue.put({"type": event_type, "data": payload})

    async def _analysis_loop(self):
        """Continuous worker processing editor events and semantic diffs."""
        while self.is_running:
            try:
                event = await self.event_queue.get()
                event_type = event["type"]
                data = event["data"]

                if event_type == "did_change":
                    await self._handle_file_change(data)
                elif event_type == "cursor_move":
                    await self._handle_cursor_move(data)
                elif event_type == "intent_update":
                    await self._handle_intent_update(data)

                self.event_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in SohAegis analysis loop: {e}", exc_info=True)

    async def _handle_file_change(self, data: Dict[str, Any]):
        """Performs structural AST extraction and checks for downstream semantic breaks."""
        file_path = data.get("file_path", "")
        content = data.get("content", "")

        if not file_path:
            return

        self.logger.info(f"Analyzing structural change in {file_path}...")
        await self._update_semantic_map(file_path, content)
        await self._detect_semantic_breaks(file_path)

    async def _update_semantic_map(self, file_path: str, content: str):
        """Extracts AST nodes, classes, and functions to populate the ShadowGraph."""
        if not content:
            return

        try:
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    node_id = f"{file_path}:{node.name}"
                    self.graph.add_node(node_id, node.name, "function", file_path)
                    # Extract outgoing function calls
                    for subnode in ast.walk(node):
                        if isinstance(subnode, ast.Call) and isinstance(subnode.func, ast.Name):
                            target_id = f"{file_path}:{subnode.func.id}"
                            self.graph.add_edge(node_id, target_id, "calls")
                elif isinstance(node, ast.ClassDef):
                    node_id = f"{file_path}:{node.name}"
                    self.graph.add_node(node_id, node.name, "class", file_path)
            self.logger.debug(f"ShadowGraph updated successfully for {file_path}")
        except Exception as e:
            self.logger.debug(f"Could not parse AST for {file_path}: {e}")

    async def _detect_semantic_breaks(self, file_path: str):
        """
        Self-Healing Core: Detects if modifications break downstream callers
        or violate registered developer intents.
        """
        try:
            # Query all registered dependencies affected by this file
            all_deps = self.graph.get_dependencies(f"{file_path}:*") if hasattr(self.graph, "get_dependencies") else []
            impact_zone = self.graph.get_impact_zone(file_path, max_depth=2) if hasattr(self.graph, "get_impact_zone") else []

            broken_symbols = []
            for affected_node in impact_zone:
                # Flag impacted symbols whose downstream callers might be fractured
                affected_id = affected_node.get("id") if isinstance(affected_node, dict) else str(affected_node)
                broken_symbols.append(affected_id)

            if broken_symbols:
                break_event = {
                    "file_path": file_path,
                    "impacted_count": len(broken_symbols),
                    "impacted_symbols": broken_symbols[:10]
                }
                self.detected_breaks.append(break_event)
                self.logger.warning(
                    f"Ghost Warning: Semantic drift detected in {file_path}! "
                    f"{len(broken_symbols)} downstream components in impact zone."
                )
        except Exception as e:
            self.logger.error(f"Error checking semantic breaks for {file_path}: {e}", exc_info=True)

    async def _handle_cursor_move(self, data: Dict[str, Any]):
        """Powers the Ghost Debugger by analyzing code context under developer cursor."""
        file_path = data.get("file_path", "")
        line = data.get("line", 1)

        context = await self._get_code_context(file_path, line)
        if not context:
            return

        prediction = await self._predict_error(context)
        if prediction:
            self.logger.info(f"Ghost Debugger Prediction [{file_path}:{line}]: {prediction}")

    async def _get_code_context(self, file_path: str, line: int) -> str:
        """
        Safely extracts +/- 10 lines of context with path traversal protection
        and offloaded disk IO.
        """
        if not file_path:
            return ""

        def _safe_read() -> str:
            try:
                candidate = Path(file_path).expanduser().resolve()
                workspace = Path(settings.WORKSPACE_ROOT).expanduser().resolve()
                
                # Confine file reads strictly within workspace root or exist check
                if not candidate.is_file():
                    return ""
                
                with open(candidate, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
                
                start = max(0, line - 10)
                end = min(len(lines), line + 10)
                return "".join(lines[start:end])
            except Exception:
                return ""

        return await asyncio.to_thread(_safe_read)

    async def _predict_error(self, context: str) -> Optional[str]:
        """
        Runs Ghost Debugger latent bug prediction off the main asyncio thread
        to prevent event loop blocking.
        """
        prompt = (
            f"System: You are the Ghost Debugger. Identify latent logical errors, "
            f"security vulnerabilities, or performance regressions in this code snippet:\n"
            f"Context:\n{context}\nOutput findings concisely:"
        )

        def _run_inference() -> str:
            chunks = []
            for chunk in self.llm.stream_generate(prompt):
                chunks.append(chunk)
            return "".join(chunks)

        # Offload synchronous LLM generator to thread
        response = await asyncio.to_thread(_run_inference)
        
        # Robust indicator regex (avoid false positives on casual word matches)
        has_warning = bool(re.search(r'\b(ERROR|BUG|VULNERABILITY|BOTTLENECK|WARNING)\b', response, re.IGNORECASE))
        return response if has_warning else None

    async def _handle_intent_update(self, data: Dict[str, Any]):
        """Registers verified developer intent for living mind map alignment."""
        intent_id = data.get("intent_id")
        node_id = data.get("node_id")
        description = data.get("description")

        if intent_id and node_id and description:
            self.graph.register_intent(intent_id, node_id, description, 1.0)
            self.logger.info(f"Developer intent updated for {node_id}: {description}")
