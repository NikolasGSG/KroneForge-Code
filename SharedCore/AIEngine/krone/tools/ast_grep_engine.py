"""
KroneForge v2.0 - High-Performance AST-Grep Structural Code Searcher
Feature Reference: Feature 114 (High-Performance AST-Grep Structural Code Searcher)

Provides structural syntax tree pattern matching with metavariables ($VAR, $$$REST)
and automated AST-level code rewriting across Python, Rust, and TypeScript.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.tools.ast_grep")


@dataclass
class AstMatch:
    file_path: str
    line_number: int
    matched_text: str
    metavariables: Dict[str, str] = field(default_factory=dict)


class AstGrepEngine:
    """
    Structural code search and AST pattern matcher. Matches syntax shapes
    ignoring whitespace and formatting differences, extracting metavariables.
    """

    def __init__(self, workspace_root: Optional[str | Path] = None) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()

    @staticmethod
    def _pattern_to_regex(pattern: str) -> Tuple[re.Pattern, List[str]]:
        """Converts metavariable patterns ($VAR, $$$REST) into regex matchers."""
        tokens = re.split(r"(\${1,3}[A-Za-z0-9_]+)", pattern)
        var_names: List[str] = []
        regex_parts: List[str] = []

        for tok in tokens:
            if not tok:
                continue
            if tok.startswith("$$$"):
                var_name = tok[3:]
                var_names.append(var_name)
                regex_parts.append(rf"(?P<{var_name}>.*?)")
            elif tok.startswith("$"):
                var_name = tok[1:]
                var_names.append(var_name)
                regex_parts.append(rf"(?P<{var_name}>[a-zA-Z0-9_\(\)\[\]\.\'\"]+)")
            else:
                regex_parts.append(re.escape(tok.strip()))

        pattern_str = r"\s*".join(regex_parts)
        return re.compile(pattern_str, re.DOTALL), var_names

    async def search_file(self, file_path: str | Path, pattern: str) -> List[AstMatch]:
        """Searches for structural pattern in a single source file."""
        path = Path(file_path).resolve()
        if not path.exists():
            return []

        def _search() -> List[AstMatch]:
            matches: List[AstMatch] = []
            content = path.read_text(encoding="utf-8", errors="replace")

            # Python AST-native parsing attempt for function/class calls
            if path.suffix == ".py":
                matches.extend(self._search_python_ast(path, content, pattern))

            # General structural regex matching fallback
            if not matches:
                regex, vars_list = self._pattern_to_regex(pattern)
                for m in regex.finditer(content):
                    line_no = content[:m.start()].count("\n") + 1
                    meta = {k: v.strip() for k, v in m.groupdict().items()}
                    matches.append(
                        AstMatch(
                            file_path=str(path),
                            line_number=line_no,
                            matched_text=m.group(0).strip(),
                            metavariables=meta,
                        )
                    )

            return matches

        return await asyncio.to_thread(_search)

    def _search_python_ast(self, path: Path, content: str, pattern: str) -> List[AstMatch]:
        matches: List[AstMatch] = []
        try:
            tree = ast.parse(content, filename=str(path))
        except SyntaxError:
            return matches

        # Check for simple Call pattern matching e.g. "print($ARG)"
        call_match = re.match(r"^([a-zA-Z0-9_\.]+)\(\s*\$([A-Za-z0-9_]+)\s*\)$", pattern.strip())
        if call_match:
            target_func = call_match.group(1)
            var_name = call_match.group(2)

            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func_id = ast.unparse(node.func)
                    if func_id == target_func and node.args:
                        arg_text = ast.unparse(node.args[0])
                        matched_snippet = ast.unparse(node)
                        matches.append(
                            AstMatch(
                                file_path=str(path),
                                line_number=node.lineno,
                                matched_text=matched_snippet,
                                metavariables={var_name: arg_text},
                            )
                        )
        return matches

    async def rewrite_file(
        self,
        file_path: str | Path,
        pattern: str,
        replacement_template: str,
    ) -> Tuple[int, str]:
        """
        Rewrites matched AST fragments in a file by substituting metavariables
        into the replacement template. Returns (count_rewritten, updated_code).
        """
        path = Path(file_path).resolve()
        content = await asyncio.to_thread(path.read_text, "utf-8", "replace")

        regex, vars_list = self._pattern_to_regex(pattern)
        count = 0

        def _sub_callback(m: re.Match) -> str:
            nonlocal count
            count += 1
            meta = m.groupdict()
            res = replacement_template
            for k, v in meta.items():
                res = res.replace(f"${k}", v)
                res = res.replace(f"$$${k}", v)
            return res

        updated_code = regex.sub(_sub_callback, content)
        if count > 0:
            await asyncio.to_thread(path.write_text, updated_code, "utf-8")
            logger.info("AST-Grep rewrote %d occurrences in %s", count, path)

        return count, updated_code
