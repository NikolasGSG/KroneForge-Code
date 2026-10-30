import os
import asyncio
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from config import settings

logger = logging.getLogger("OmniSearch")

try:
    import chromadb
    _HAS_CHROMADB = True
except ImportError:
    chromadb = None
    _HAS_CHROMADB = False
    logger.warning("chromadb not installed. Cross-vertical OmniSearch will return empty sets.")

class OmniSearch:
    """
    Universal Semantic Search (OmniSearch) Aggregator.
    Queries vector stores across all configured verticals (Code, Finance, Legal, etc.)
    with client connection caching and async thread-pool offloading.
    """
    
    def __init__(self):
        self.base_path = Path(settings.WORKSPACE_ROOT)
        self.verticals = settings.VERTICALS_LIST
        self._clients: Dict[str, Any] = {}

    def _resolve_db_path(self, vertical: str) -> Optional[Path]:
        """Resolves the ChromaDB directory for a vertical with standardized fallbacks."""
        # Check standard vertical location
        candidate = self.base_path / vertical / ".krone" / "chroma_db"
        if candidate.is_dir():
            return candidate

        # Check alternative vertical core path
        candidate_alt = self.base_path / vertical / "core" / "ai-engine" / "chroma_db"
        if candidate_alt.is_dir():
            return candidate_alt

        # Fallback to shared knowledge base
        shared_candidate = self.base_path / ".krone" / "data" / "chroma_db"
        if shared_candidate.is_dir():
            return shared_candidate

        return None

    def _get_client_for_path(self, path: Path):
        """Retrieves or caches a PersistentClient for the given directory path."""
        path_str = str(path.resolve())
        if path_str not in self._clients and _HAS_CHROMADB and chromadb is not None:
            try:
                self._clients[path_str] = chromadb.PersistentClient(path=path_str)
            except Exception as e:
                logger.error(f"Failed to create ChromaDB client for {path_str}: {e}")
                return None
        return self._clients.get(path_str)

    async def search_all(self, query: str, limit_per_vertical: int = 3) -> Dict[str, List[Dict[str, Any]]]:
        """
        Executes parallel semantic searches across all verticals.
        """
        if not query or not query.strip():
            logger.warning("Empty search query provided to OmniSearch.")
            return {v: [] for v in self.verticals}

        if not _HAS_CHROMADB:
            logger.error("ChromaDB is not installed. OmniSearch is unavailable.")
            return {v: [] for v in self.verticals}

        async def _query_single_vertical(vertical: str) -> tuple:
            db_path = self._resolve_db_path(vertical)
            if not db_path:
                logger.debug(f"No ChromaDB index found for vertical: '{vertical}'")
                return (vertical, [])

            client = self._get_client_for_path(db_path)
            if not client:
                return (vertical, [])

            def _sync_query():
                try:
                    collection = client.get_collection("knowledge_base")
                except Exception:
                    try:
                        collection = client.get_collection("krone_knowledge_base")
                    except Exception:
                        return []

                try:
                    res = collection.query(query_texts=[query], n_results=limit_per_vertical)
                    vertical_results = []
                    if res and res.get('documents') and len(res['documents']) > 0:
                        for i, doc in enumerate(res['documents'][0]):
                            source = f"{vertical}_doc_{i}"
                            if res.get('metadatas') and len(res['metadatas'][0]) > i:
                                source = res['metadatas'][0][i].get('source', source)
                            
                            score = 1.0
                            if res.get('distances') and len(res['distances'][0]) > i:
                                score = res['distances'][0][i]
                                
                            vertical_results.append({
                                "source": source,
                                "content": doc,
                                "score": score
                            })
                    return vertical_results
                except Exception as e:
                    logger.error(f"Error querying collection for vertical {vertical}: {e}")
                    return []

            try:
                results = await asyncio.to_thread(_sync_query)
                return (vertical, results)
            except Exception as e:
                logger.error(f"ChromaDB search worker failed for {vertical}: {e}")
                return (vertical, [])

        tasks = [_query_single_vertical(v) for v in self.verticals]
        gathered = await asyncio.gather(*tasks, return_exceptions=True)

        final_results = {}
        for item in gathered:
            if isinstance(item, tuple) and len(item) == 2:
                final_results[item[0]] = item[1]
        return final_results

# Global singleton instance
omni_search_engine = OmniSearch()
