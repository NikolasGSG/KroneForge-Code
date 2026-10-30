import os
import uuid
from typing import List, Dict, Any

try:
    import chromadb
    from chromadb.config import Settings
    from chromadb.utils import embedding_functions
except ImportError:
    raise EnvironmentError("ChromaDB is strictly required for AAA-Enterprise local RAG. Mock fallbacks are prohibited.")

try:
    import sentence_transformers
except ImportError:
    raise EnvironmentError("sentence-transformers is strictly required for 100% local, offline embeddings. No remote API fallbacks allowed.")

class EpisodicMemoryStore:
    """
    Manages long-term memories using ChromaDB as the underlying vector store.
    It runs entirely locally, meaning data never leaves the user's machine.
    """
    _instance = None

    def __init__(self):
        db_path = os.path.join(os.getcwd(), "data", "chroma_db")
        os.makedirs(db_path, exist_ok=True)
        
        try:
            self.client = chromadb.PersistentClient(path=db_path)
            # Enforce strictly local embeddings to prevent remote API leaks
            self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-large-en-v1.5")
            self.collection = self.client.get_or_create_collection(
                name="episodic_memory", 
                embedding_function=self.embedding_fn
            )
        except Exception as e:
            self.client = None
            self.collection = None
            raise EnvironmentError(f"[Memory Store] Failed to initialize local ChromaDB and Embeddings: {e}")

    @classmethod
    def get_instance(cls) -> 'EpisodicMemoryStore':
        if cls._instance is None:
            cls._instance = EpisodicMemoryStore()
        return cls._instance

    def store_memory(self, content: str, metadata: Dict[str, Any] = None):
        if not self.collection:
            return
            
        memory_id = str(uuid.uuid4())
        
        # We strictly enforce our local sentence-transformer embedding function
        # to ensure 100% zero-knowledge offline processing.
        self.collection.add(
            documents=[content],
            metadatas=[metadata or {"type": "general"}],
            ids=[memory_id]
        )
        print(f"[Memory Store] Stored episodic node: {memory_id}")

    def query_memories(self, query_text: str, n_results: int = 5) -> List[Dict[str, Any]]:
        if not self.collection:
            return []
            
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        
        formatted_results = []
        if results and results.get('documents'):
            for i in range(len(results['documents'][0])):
                formatted_results.append({
                    "id": results['ids'][0][i],
                    "content": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i] if results.get('metadatas') else {},
                    "distance": results['distances'][0][i] if results.get('distances') else 0.0
                })
                
        return formatted_results

if __name__ == "__main__":
    store = EpisodicMemoryStore()
    store.store_memory("The Coder agent prefers using abstract base classes.", {"type": "preference"})
    res = store.query_memories("What does the Coder agent prefer?")
    print(res)


