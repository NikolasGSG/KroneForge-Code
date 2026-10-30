"""
ReAct Cognitive Reasoning Engine for KroneForge.
Features static AST validation, secure restricted Python sandbox execution,
sliding-window memory compression, and fault-tolerant XML response parsing.
"""

import ast
import asyncio
import io
import json
import logging
import multiprocessing
import queue
import re
import sys
import traceback
from typing import Any, Dict, Generator, List, Optional

from krone.models.local_llm import LocalSwarmLLM
from krone.tools.filesystem import FileSystemTools

logger = logging.getLogger(__name__)

BANNED_MODULES = {
    "os", "sys", "subprocess", "shutil", "socket", "pty", "posix", "nt",
    "importlib", "ctypes", "multiprocessing", "threading", "signal", "tempfile"
}

BANNED_BUILTINS = {
    "eval", "exec", "compile", "open", "__import__", "breakpoint", "input"
}

ALLOWED_MODULES = {
    "math": __import__("math"),
    "json": __import__("json"),
    "re": __import__("re"),
    "datetime": __import__("datetime"),
    "itertools": __import__("itertools"),
    "collections": __import__("collections"),
}


def _validate_safe_ast(code: str) -> Optional[str]:
    """
    Performs static AST validation. Rejects dangerous system calls, arbitrary file I/O,
    reflection escapes, and unauthorized imports.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError before execution: {e}"

    for node in ast.walk(tree):
        # 1. Reject banned imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in BANNED_MODULES:
                    return f"Security Violation: Import of '{alias.name}' is strictly disallowed in sandbox."
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_pkg = node.module.split(".")[0]
                if root_pkg in BANNED_MODULES:
                    return f"Security Violation: Import from '{node.module}' is strictly disallowed in sandbox."

        # 2. Reject banned builtin calls
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_BUILTINS:
                return f"Security Violation: Call to restricted builtin '{node.func.id}()' is disallowed."

        # 3. Reject dunder attribute exploration (__subclasses__, __globals__, etc.)
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return f"Security Violation: Access to dunder attribute '{node.attr}' is disallowed."

    return None


def _sandbox_worker(code: str, result_queue: multiprocessing.Queue) -> None:
    """Executes validated code in an isolated process with restricted globals."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    redirected_out = sys.stdout = io.StringIO()
    redirected_err = sys.stderr = io.StringIO()

    try:
        # Build restricted builtins
        safe_builtins = {
            k: v for k, v in __builtins__.__dict__.items()
            if k not in BANNED_BUILTINS and not k.startswith("__")
        } if hasattr(__builtins__, "__dict__") else {
            k: v for k, v in __builtins__.items()
            if k not in BANNED_BUILTINS and not k.startswith("__")
        }

        exec_globals = {
            "__builtins__": safe_builtins,
            **ALLOWED_MODULES,
        }

        exec(code, exec_globals)
        out_str = redirected_out.getvalue()
        err_str = redirected_err.getvalue()
        combined = f"{out_str}\n{err_str}".strip() if err_str else out_str
        result_queue.put({"success": True, "output": combined})
    except Exception:
        result_queue.put({"success": False, "output": traceback.format_exc()})
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


class KroneEngine:
    """
    Native ReAct Reasoning Engine.
    Executes sandboxed Python logic with AST validation, context sliding, and streaming thought emission.
    """

    def __init__(self, target_directory: Optional[str] = None, stream_callback=None):
        self.llm = LocalSwarmLLM.get_instance()
        self.fs_tools = FileSystemTools(target_directory)
        self.target_directory = target_directory
        self.stream_callback = stream_callback
        self.max_iterations = 15
        self.sandbox_timeout = 8.0  # seconds

    def _parse_xml_block(self, tag: str, text: str) -> Optional[str]:
        """Fault-tolerant XML tag extractor handling missing closures and hallucinated code fences."""
        cleaned_text = re.sub(r"```[a-zA-Z0-9]*\n(.*?)\n```", r"\1", text, flags=re.DOTALL)
        open_pattern = re.compile(rf"<{tag}[^>]*>", re.IGNORECASE)
        open_match = open_pattern.search(cleaned_text)

        if not open_match:
            return None

        start_idx = open_match.end()
        close_pattern = re.compile(rf"</{tag}\s*>", re.IGNORECASE)
        close_match = close_pattern.search(cleaned_text, start_idx)

        if close_match:
            return cleaned_text[start_idx:close_match.start()].strip()
        return cleaned_text[start_idx:].strip()

    def _compress_history(self, turns: List[Dict[str, Any]]) -> str:
        """Condenses older interaction history to prevent context window overflow."""
        raw_text = "\n".join([f"{t['role'].upper()}: {t.get('content', '')[:300]}..." for t in turns])
        prompt = [
            {
                "role": "system",
                "content": "You are a memory compression module. Summarize key discoveries, tools used, and files modified concisely.",
            },
            {"role": "user", "content": raw_text},
        ]
        summary = self.llm.chat_completion(prompt, temperature=0.1)
        return summary.strip()

    def _truncate_output(self, output: str, max_chars: int = 4000) -> str:
        """Truncates excessive output to preserve context budget."""
        if len(output) <= max_chars:
            return output
        half = max_chars // 2
        return output[:half] + f"\n... [TRUNCATED {len(output)-max_chars} CHARACTERS] ...\n" + output[-half:]

    def execute_python_sandbox(self, code: str) -> str:
        """Runs static AST validation, then executes code inside restricted worker with strict timeout."""
        # 1. AST Security Audit
        ast_violation = _validate_safe_ast(code)
        if ast_violation:
            return f"Security / Syntax Check Failed:\n{ast_violation}\nModify your code."

        # 2. Worker Execution
        q = multiprocessing.Queue()
        p = multiprocessing.Process(target=_sandbox_worker, args=(code, q))
        p.start()
        p.join(self.sandbox_timeout)

        if p.is_alive():
            p.terminate()
            p.join(timeout=1.0)
            q.close()
            return f"Runtime Error: Sandbox execution exceeded strict {self.sandbox_timeout}s timeout."

        try:
            result = q.get_nowait()
            q.close()
            output = self._truncate_output(result["output"])
            return f"Execution successful.\nStdout:\n{output}" if result["success"] else f"Runtime error in sandbox:\n{output}"
        except queue.Empty:
            q.close()
            return "Runtime Error: Sandbox terminated without returning state."

    def stream_run(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> Generator[Dict[str, Any], None, None]:
        history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        for iteration in range(self.max_iterations):
            yield {"type": "status", "message": f"Thinking (Iteration {iteration + 1})...", "progress": 50}

            # Cognitive compression on deep histories
            if len(history) > 12:
                to_compress = history[2:-6]
                yield {"type": "status", "message": "Compressing older history...", "progress": 52}
                compressed_text = self._compress_history(to_compress)

                new_history = [history[0], history[1]]
                new_history.append({"role": "system", "content": f"<memory_summary>\n{compressed_text}\n</memory_summary>"})
                new_history.extend(history[-6:])
                history = new_history

            full_response = ""
            emitted_thought_len = 0

            for chunk in self.llm.stream_completion(history, temperature=temperature):
                full_response += chunk
                start_tag = "<thought>"
                end_tag = "</thought>"

                if start_tag in full_response:
                    start_idx = full_response.find(start_tag) + len(start_tag)
                    end_idx = full_response.find(end_tag, start_idx)

                    current_thought = full_response[start_idx:end_idx] if end_idx != -1 else full_response[start_idx:]
                    if len(current_thought) > emitted_thought_len:
                        new_text = current_thought[emitted_thought_len:]
                        yield {"type": "thought_stream", "content": new_text}
                        emitted_thought_len = len(current_thought)

            python_code = self._parse_xml_block("python", full_response)
            tool_call_json = self._parse_xml_block("tool_call", full_response)

            if python_code:
                yield {"type": "status", "message": "Executing Sandbox Code...", "progress": 60}
                result = self.execute_python_sandbox(python_code)
                history.append({"role": "assistant", "content": full_response})
                history.append({"role": "user", "content": f"<tool_result>\n{result}\n</tool_result>"})
                continue

            if tool_call_json:
                try:
                    tool_data = json.loads(tool_call_json)
                    tool_name = tool_data.get("name")
                    tool_args = tool_data.get("args", {})
                    yield {"type": "tool_call", "name": tool_name, "message": f"Using Tool: {tool_name}", "progress": 70}

                    result = self.fs_tools.execute_tool(tool_name, tool_args)
                    result = self._truncate_output(result)
                    history.append({"role": "assistant", "content": full_response})
                    history.append({"role": "user", "content": f"<tool_result>\n{result}\n</tool_result>"})
                except json.JSONDecodeError as e:
                    history.append({"role": "assistant", "content": full_response})
                    history.append({"role": "user", "content": f"<tool_result>\nJSON parsing error: {e}. Fix JSON inside <tool_call>.\n</tool_result>"})
                continue

            final_answer = self._parse_xml_block("final_answer", full_response)
            if final_answer:
                yield {"type": "content", "content": final_answer}
                return

            yield {"type": "content", "content": full_response}
            return

        yield {"type": "content", "content": "Error: Max iterations reached without final resolution."}

    def run(self, system_prompt: str, user_prompt: str) -> str:
        final = ""
        for chunk in self.stream_run(system_prompt, user_prompt):
            if chunk.get("type") == "content":
                final = chunk.get("content", "")
        return final

    async def run_async(self, system_prompt: str, user_prompt: str) -> str:
        return await asyncio.to_thread(self.run, system_prompt, user_prompt)
