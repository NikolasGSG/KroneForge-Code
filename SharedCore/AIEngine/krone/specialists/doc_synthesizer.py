"""
KroneForge v2.0 - Autonomous Architecture Decision Record (ADR) & Markdown Doc Synthesizer
Feature Reference: Feature 78 (Autonomous Architecture Decision Record (ADR) & Markdown Doc Synthesizer)

Provides automated generation of MADR-compliant Architecture Decision Records,
AST-driven API references for Python and Rust, and Mermaid architectural diagrams.
"""

from __future__ import annotations

import ast
import asyncio
import datetime
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("krone.specialists.doc_synthesizer")


class ADRStatus(str, Enum):
    PROPOSED = "Proposed"
    ACCEPTED = "Accepted"
    REJECTED = "Rejected"
    DEPRECATED = "Deprecated"
    SUPERSEDED = "Superseded"


@dataclass
class ConsideredOption:
    name: str
    description: str
    pros: List[str] = field(default_factory=list)
    cons: List[str] = field(default_factory=list)


@dataclass
class ADRSpecification:
    number: int
    title: str
    status: ADRStatus
    context_and_problem: str
    decision_drivers: List[str]
    considered_options: List[ConsideredOption]
    decision_outcome: str
    positive_consequences: List[str] = field(default_factory=list)
    negative_consequences: List[str] = field(default_factory=list)
    authors: List[str] = field(default_factory=lambda: ["KroneForge Architecture Council"])


@dataclass
class ExtractedFunction:
    name: str
    args: List[str]
    return_type: Optional[str]
    docstring: Optional[str]


@dataclass
class ExtractedClass:
    name: str
    bases: List[str]
    methods: List[ExtractedFunction]
    docstring: Optional[str]


@dataclass
class ModuleDocInfo:
    file_path: str
    module_docstring: Optional[str]
    classes: List[ExtractedClass]
    functions: List[ExtractedFunction]


class DocSynthesizer:
    """
    Autonomous documentation generator synthesizing MADRs,
    API reference docs from source code ASTs, and architecture diagrams.
    """

    def __init__(self, docs_root: Optional[str | Path] = None) -> None:
        self._docs_root = Path(docs_root or Path.cwd() / "docs").resolve()

    async def generate_adr(self, spec: ADRSpecification) -> Path:
        """Generates a MADR-compliant Markdown ADR document and writes to disk."""
        target_dir = self._docs_root / "adr"

        def _write() -> Path:
            target_dir.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^a-z0-9]+", "-", spec.title.lower()).strip("-")
            filename = f"{spec.number:04d}-{slug}.md"
            file_path = target_dir / filename

            today = datetime.date.today().isoformat()
            drivers_md = "\n".join(f"* {d}" for d in spec.decision_drivers)

            options_md_parts: List[str] = []
            for opt in spec.considered_options:
                pros_md = "\n".join(f"  * Good, because {p}" for p in opt.pros)
                cons_md = "\n".join(f"  * Bad, because {c}" for c in opt.cons)
                opt_chunk = f"### {opt.name}\n\n{opt.description}\n\n* Pros:\n{pros_md}\n* Cons:\n{cons_md}"
                options_md_parts.append(opt_chunk)

            options_md = "\n\n".join(options_md_parts)
            pos_md = "\n".join(f"* {p}" for p in spec.positive_consequences)
            neg_md = "\n".join(f"* {n}" for n in spec.negative_consequences)

            content = f"""# {spec.number}. {spec.title}

* **Status**: {spec.status.value}
* **Date**: {today}
* **Authors**: {', '.join(spec.authors)}

## Context and Problem Statement

{spec.context_and_problem}

## Decision Drivers

{drivers_md}

## Considered Options

{options_md}

## Decision Outcome

Chosen option: **{spec.decision_outcome}**

### Positive Consequences

{pos_md}

### Negative Consequences / Trade-offs

{neg_md}
"""
            file_path.write_text(content, encoding="utf-8")
            logger.info("Generated ADR %04d at %s", spec.number, file_path)
            return file_path

        return await asyncio.to_thread(_write)

    async def document_python_module(self, py_path: str | Path) -> ModuleDocInfo:
        """Parses a Python file with ast and extracts full API documentation metadata."""
        path = Path(py_path).resolve()

        def _parse() -> ModuleDocInfo:
            code = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(code, filename=str(path))

            mod_doc = ast.get_docstring(tree)
            classes: List[ExtractedClass] = []
            functions: List[ExtractedFunction] = []

            for node in tree.body:
                if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                    functions.append(self._parse_function_node(node))
                elif isinstance(node, ast.ClassDef):
                    classes.append(self._parse_class_node(node))

            return ModuleDocInfo(
                file_path=str(path),
                module_docstring=mod_doc,
                classes=classes,
                functions=functions,
            )

        return await asyncio.to_thread(_parse)

    def _parse_function_node(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ExtractedFunction:
        arg_names: List[str] = []
        for arg in node.args.args:
            name = arg.arg
            if arg.annotation:
                ann = ast.unparse(arg.annotation)
                name = f"{name}: {ann}"
            arg_names.append(name)

        ret_type = ast.unparse(node.returns) if node.returns else None
        doc = ast.get_docstring(node)
        return ExtractedFunction(
            name=node.name,
            args=arg_names,
            return_type=ret_type,
            docstring=doc,
        )

    def _parse_class_node(self, node: ast.ClassDef) -> ExtractedClass:
        bases = [ast.unparse(b) for b in node.bases]
        methods: List[ExtractedFunction] = []
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.append(self._parse_function_node(item))

        doc = ast.get_docstring(node)
        return ExtractedClass(
            name=node.name,
            bases=bases,
            methods=methods,
            docstring=doc,
        )

    async def generate_markdown_api_reference(self, module_info: ModuleDocInfo) -> str:
        """Formats extracted Python AST metadata into GitHub-flavored Markdown API reference."""
        def _format() -> str:
            lines: List[str] = []
            filename = Path(module_info.file_path).name
            lines.append(f"# API Reference: `{filename}`\n")

            if module_info.module_docstring:
                lines.append(f"{module_info.module_docstring}\n")

            if module_info.classes:
                lines.append("## Classes\n")
                for cls in module_info.classes:
                    base_str = f"({', '.join(cls.bases)})" if cls.bases else ""
                    lines.append(f"### `class {cls.name}{base_str}`\n")
                    if cls.docstring:
                        lines.append(f"> {cls.docstring}\n")

                    if cls.methods:
                        lines.append("#### Methods\n")
                        for m in cls.methods:
                            ret = f" -> {m.return_type}" if m.return_type else ""
                            lines.append(f"- **`{m.name}({', '.join(m.args)}){ret}`**")
                            if m.docstring:
                                lines.append(f"  \n  {m.docstring}\n")
                        lines.append("")

            if module_info.functions:
                lines.append("## Top-Level Functions\n")
                for fn in module_info.functions:
                    ret = f" -> {fn.return_type}" if fn.return_type else ""
                    lines.append(f"### `def {fn.name}({', '.join(fn.args)}){ret}`\n")
                    if fn.docstring:
                        lines.append(f"{fn.docstring}\n")

            return "\n".join(lines)

        return await asyncio.to_thread(_format)

    def synthesize_mermaid_c4(
        self,
        system_name: str,
        components: List[Dict[str, str]],
        relations: List[Dict[str, str]],
    ) -> str:
        """Synthesizes a Mermaid architecture diagram string."""
        lines = [
            "```mermaid",
            "graph TD",
            f'    subgraph "{system_name}"',
        ]
        for comp in components:
            cid = comp["id"]
            cname = comp["name"]
            cdesc = comp.get("desc", "")
            lines.append(f'        {cid}["{cname}<br/>({cdesc})"]')

        lines.append("    end")

        for rel in relations:
            src = rel["from"]
            dst = rel["to"]
            label = rel.get("label", "interacts with")
            lines.append(f"    {src} -->|{label}| {dst}")

        lines.append("```")
        return "\n".join(lines)
