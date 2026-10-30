"""
Shadow Context Vector Daemon & GraphRAG Engine for KroneForge.
Continuously watches the workspace filesystem, chunks code across Python/TS/Rust/Svelte,
and updates workspace-scoped ChromaDB embeddings and NetworkX dependency graphs.
"""

import ast
import hashlib
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Set

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
    HAS_ML = True
except ImportError:
    chromadb = None
    SentenceTransformer = None
    HAS_ML = False

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    nx = None
    HAS_NETWORKX = False

logger = logging.getLogger(__name__)


class VectorDaemonHandler(FileSystemEventHandler):
    """Watches file modification events and queues matching code files for indexing."""

    def __init__(self, daemon: "ShadowContextDaemon"):
        self.daemon = daemon

    def on_modified(self, event):
        if not event.is_directory and event.src_path.endswith((".py", ".js", ".svelte", ".ts", ".tsx", ".rs")):
            self.daemon.queue_file(event.src_path)

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith((".py", ".js", ".svelte", ".ts", ".tsx", ".rs")):
            self.daemon.queue_file(event.src_path)


class ShadowContextDaemon:
    """
    Background daemon providing 0-latency omniscience of the workspace codebase.
    Constructs per-workspace ChromaDB embeddings and GraphRAG dependency graphs.
    """

    def __init__(self, workspace_path: str):
        self.workspace_path = str(Path(workspace_path).resolve())
        # Workspace-scoped database path preventing cross-workspace embedding collisions
        self.db_path = str(Path(self.workspace_path) / ".krone" / "chroma_db")
        workspace_hash = hashlib.sha256(self.workspace_path.encode()).hexdigest()[:12]
        self.collection_name = f"shadow_{workspace_hash}"

        self.queue: Set[str] = set()
        self.lock = threading.Lock()

        self.client = None
        self.collection = None
        self.embedder = None
        self.enabled = HAS_ML

        if HAS_NETWORKX:
            self.knowledge_graph = nx.DiGraph()
        else:
            self.knowledge_graph = None

        if not self.enabled:
            logger.info("ChromaDB or SentenceTransformers missing; ShadowContext indexing running in minimal mode.")

        self.observer: Optional[Observer] = None
        self.worker_thread: Optional[threading.Thread] = None
        self.running = False

    def _lazy_init_db(self) -> None:
        if not self.client and self.enabled:
            logger.info("[ShadowContext] Lazy loading embedding model for workspace %s...", self.workspace_path)
            try:
                Path(self.db_path).mkdir(parents=True, exist_ok=True)
                self.client = chromadb.PersistentClient(path=self.db_path)
                self.collection = self.client.get_or_create_collection(name=self.collection_name)
                self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception as e:
                logger.error("[ShadowContext] Failed to initialize ChromaDB or embedder: %s", e)
                self.enabled = False

    def queue_file(self, path: str) -> None:
        with self.lock:
            self.queue.add(path)

    def _worker_loop(self) -> None:
        while self.running:
            files_to_process: List[str] = []
            with self.lock:
                files_to_process = list(self.queue)
                self.queue.clear()

            for file_path in files_to_process:
                if not self.running:
                    break
                self._process_file(file_path)

            time.sleep(2)  # 2s Debounce interval

    def _ast_chunk_python(self, file_path: str, content: str) -> List[str]:
        chunks: List[str] = []
        try:
            tree = ast.parse(content)
            lines = content.split("\n")

            # GraphRAG dependency mapping
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self._add_graph_edge(file_path, alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        self._add_graph_edge(file_path, node.module)

            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    start = max(0, node.lineno - 1)
                    end = getattr(node, "end_lineno", len(lines))
                    chunk = "\n".join(lines[start:end])
                    chunks.append(f"{node.name} ({file_path}):\n{chunk}")
        except Exception:
            pass

        return chunks if chunks else [content[i : i + 1000] for i in range(0, len(content), 1000)]

    def _add_graph_edge(self, source_file: str, target_module: str) -> None:
        if self.knowledge_graph is not None:
            rel_source = os.path.relpath(source_file, self.workspace_path).replace("\\", "/")
            self.knowledge_graph.add_edge(rel_source, target_module)

    def _ast_chunk_treesitter(self, file_path: str, content: str) -> List[str]:
        """Chunks multi-language files with tree-sitter where available, falling back to line chunking."""
        try:
            import tree_sitter_languages

            ext = os.path.splitext(file_path)[1].lower()
            lang_map = {".rs": "rust", ".ts": "typescript", ".js": "javascript", ".svelte": "typescript"}
            if ext in lang_map:
                parser = tree_sitter_languages.get_parser(lang_map[ext])
                tree = parser.parse(content.encode("utf-8"))

                chunks = []
                for child in tree.root_node.children:
                    if child.type in ("function_item", "function_declaration", "class_declaration", "method_definition"):
                        text_slice = content[child.start_byte : child.end_byte]
                        chunks.append(f"Definition in {os.path.basename(file_path)}:\n{text_slice}")
                if chunks:
                    return chunks
        except Exception:
            pass

        return [content[i : i + 1000] for i in range(0, len(content), 1000)]

    def _process_file(self, file_path: str) -> None:
        if not self.enabled or not os.path.isfile(file_path):
            return

        self._lazy_init_db()
        if not self.collection or not self.embedder:
            return

        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

            if file_path.endswith(".py"):
                chunks = self._ast_chunk_python(file_path, content)
            elif file_path.endswith((".rs", ".ts", ".tsx", ".js", ".svelte")):
                chunks = self._ast_chunk_treesitter(file_path, content)
            else:
                chunks = [content[i : i + 1000] for i in range(0, len(content), 1000)]

            # Clean previous embeddings for this file
            try:
                self.collection.delete(where={"source": file_path})
            except Exception:
                pass

            if chunks:
                embeddings = self.embedder.encode(chunks).tolist()
                ids = [f"{hashlib.md5(file_path.encode()).hexdigest()}_{i}" for i in range(len(chunks))]
                metadatas = [{"source": file_path} for _ in chunks]

                self.collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    documents=chunks,
                    metadatas=metadatas,
                )
                logger.info("[ShadowContext] Updated memory for %s (%d chunks)", os.path.basename(file_path), len(chunks))
        except Exception as e:
            logger.error("[ShadowContext] Failed to index %s: %s", file_path, e)

    def start(self) -> None:
        if not self.workspace_path or not os.path.isdir(self.workspace_path):
            return

        self.running = True
        self.observer = Observer()
        event_handler = VectorDaemonHandler(self)
        self.observer.schedule(event_handler, self.workspace_path, recursive=True)
        self.observer.start()

        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
        logger.info("[ShadowContext] Daemon started watching workspace: %s", self.workspace_path)

    def stop(self) -> None:
        self.running = False
        if self.observer:
            try:
                self.observer.stop()
                self.observer.join(timeout=2.0)
            except Exception:
                pass
        if self.worker_thread:
            try:
                self.worker_thread.join(timeout=2.0)
            except Exception:
                pass
        logger.info("[ShadowContext] Daemon stopped for workspace: %s", self.workspace_path)

    def get_context_for_prompt(self, query: str, n_results: int = 3) -> str:
        """Retrieves hybrid vector + GraphRAG structural dependency context."""
        if not self.enabled:
            return ""

        self._lazy_init_db()
        if not self.collection or not self.embedder:
            return ""

        try:
            query_embedding = self.embedder.encode([query]).tolist()
            results = self.collection.query(query_embeddings=query_embedding, n_results=n_results)

            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]

            if not docs:
                return ""

            context = "--- INSTANT SHADOW CONTEXT & KNOWLEDGE GRAPH ---\n"
            graph_context: Set[str] = set()

            for doc, meta in zip(docs, metas):
                source = meta.get("source", "unknown")
                rel_source = os.path.relpath(source, self.workspace_path).replace("\\", "/")
                context += f"File: {rel_source}\n```\n{doc}\n```\n\n"

                if self.knowledge_graph is not None and rel_source in self.knowledge_graph:
                    neighbors = list(self.knowledge_graph.successors(rel_source))
                    graph_context.update(neighbors)

            if graph_context:
                context += "--- STRUCTURAL DEPENDENCIES (GraphRAG) ---\n"
                context += "Dependencies: " + ", ".join(sorted(graph_context)) + "\n\n"

            return context
        except Exception as e:
            logger.error("[ShadowContext] Retrieval error: %s", e)
            return ""
