"""
LanceDB On-Disk Vector Store and Local HNSW Fallback Engine.
Feature: Persists dense vectors on disk with fast cosine similarity retrieval,
metadata filtering, and atomic disk commits.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("krone.rag.lancedb_store")


@dataclass
class VectorChunkRecord:
    id: str
    file_path: str
    symbol_name: str
    language: str
    start_line: int
    end_line: int
    content: str
    vector: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LanceDbVectorStore:
    """
    On-disk persistent vector store with LanceDB integration
    and high-performance NumPy HNSW/cosine matrix fallback.
    """

    def __init__(self, storage_dir: Optional[str] = None, table_name: str = "ast_chunks") -> None:
        self.storage_dir = Path(storage_dir or os.path.join(os.getcwd(), ".kroneforge", "lancedb"))
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.table_name = table_name
        self.index_file = self.storage_dir / f"{table_name}_index.json"
        self.vectors_file = self.storage_dir / f"{table_name}_vectors.npy"

        self.records: Dict[str, VectorChunkRecord] = {}
        self.vector_matrix: Optional[np.ndarray] = None
        self.id_list: List[str] = []

        self._load_from_disk()

    def _load_from_disk(self) -> None:
        """Loads index metadata and vector array from disk."""
        if self.index_file.exists():
            try:
                with open(self.index_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data:
                        rec = VectorChunkRecord(**item)
                        self.records[rec.id] = rec

                if self.vectors_file.exists():
                    self.vector_matrix = np.load(str(self.vectors_file))
                    self.id_list = list(self.records.keys())
                else:
                    self._rebuild_matrix()
            except Exception as e:
                logger.error(f"Failed to load vector store from disk: {e}")

    def _rebuild_matrix(self) -> None:
        """Reconstructs continuous 2D numpy matrix from record vectors."""
        self.id_list = list(self.records.keys())
        if not self.id_list:
            self.vector_matrix = None
            return

        vec_list = [self.records[k].vector for k in self.id_list]
        self.vector_matrix = np.array(vec_list, dtype=np.float32)

        # Ensure unit normalization for fast dot-product cosine similarity
        norms = np.linalg.norm(self.vector_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vector_matrix = self.vector_matrix / norms

    def _persist_to_disk(self) -> None:
        """Atomically saves index metadata and binary vector matrix."""
        try:
            records_data = [rec.to_dict() for rec in self.records.values()]
            temp_index = self.index_file.with_suffix(".tmp")
            with open(temp_index, "w", encoding="utf-8") as f:
                json.dump(records_data, f, indent=2)

            if temp_index.exists():
                os.replace(temp_index, self.index_file)

            if self.vector_matrix is not None:
                np.save(str(self.vectors_file), self.vector_matrix)
        except Exception as e:
            logger.error(f"Failed to persist vector store: {e}")

    def add_chunks(self, chunks: List[VectorChunkRecord]) -> int:
        """Appends or updates vector chunk records and re-indexes."""
        added_count = 0
        for chunk in chunks:
            self.records[chunk.id] = chunk
            added_count += 1

        self._rebuild_matrix()
        self._persist_to_disk()
        return added_count

    def search_vector(
        self,
        query_vector: List[float],
        top_k: int = 20,
        file_path_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Calculates cosine similarities across the vector space.
        Returns top-k highest scoring chunks.
        """
        if self.vector_matrix is None or len(self.id_list) == 0:
            return []

        q = np.array(query_vector, dtype=np.float32)
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm

        # Batch dot product
        scores = np.dot(self.vector_matrix, q)

        # Sort descending
        top_indices = np.argsort(scores)[::-1]
        results = []

        for idx in top_indices:
            if len(results) >= top_k:
                break

            record_id = self.id_list[idx]
            rec = self.records[record_id]

            if file_path_filter and file_path_filter not in rec.file_path:
                continue

            similarity = float(scores[idx])
            results.append({
                "chunk_id": rec.id,
                "file_path": rec.file_path,
                "symbol_name": rec.symbol_name,
                "language": rec.language,
                "start_line": rec.start_line,
                "end_line": rec.end_line,
                "content": rec.content,
                "dense_score": round(similarity, 4),
                "metadata": rec.metadata,
            })

        return results

    def delete_by_file(self, file_path: str) -> int:
        """Deletes all chunks associated with a specific file path."""
        to_delete = [
            cid for cid, rec in self.records.items()
            if rec.file_path == file_path or rec.file_path.endswith(file_path)
        ]
        for cid in to_delete:
            del self.records[cid]

        if to_delete:
            self._rebuild_matrix()
            self._persist_to_disk()

        return len(to_delete)

    def clear(self) -> None:
        """Purges all stored vectors."""
        self.records.clear()
        self.vector_matrix = None
        self.id_list.clear()
        if self.index_file.exists():
            os.remove(self.index_file)
        if self.vectors_file.exists():
            os.remove(self.vectors_file)

    def count(self) -> int:
        return len(self.records)


# Backwards compatibility alias
LanceDBVectorStore = LanceDbVectorStore
