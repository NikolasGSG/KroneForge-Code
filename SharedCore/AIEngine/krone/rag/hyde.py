from typing import List, Dict, Any
from krone.models.local_llm import LocalSwarmLLM
from krone.rag.episodic_store import EpisodicMemoryStore

class HydeEngine:
    """
    Implements Hypothetical Document Embeddings (HyDE).
    Instead of searching the vector database with a short user query (which often fails 
    to hit exact keyword/semantic overlap), the LLM generates a 'fake' hypothetical 
    response to the query first. We then embed that full, rich response and use it 
    to search the DB, massively improving retrieval accuracy.
    """
    def __init__(self):
        self.llm = LocalSwarmLLM.get_instance()
        self.store = EpisodicMemoryStore.get_instance()

    def _generate_hypothetical_document(self, query: str) -> str:
        messages = [
            {"role": "system", "content": "You are a highly capable AI assistant. Please write a detailed, factual passage that answers the user's question. Do not include introductory or concluding remarks, just the factual content."},
            {"role": "user", "content": query}
        ]
        # We use a higher temperature here to encourage expansive, rich vocabulary 
        # that will hit more vectors in the database.
        response = self.llm.chat_completion(messages, temperature=0.6)
        return response

    def retrieve_with_hyde(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """
        Executes the full HyDE pipeline:
        1. Generate fake doc
        2. Query DB with fake doc
        """
        print(f"[HyDE] Generating hypothetical document for query: '{query}'")
        hypo_doc = self._generate_hypothetical_document(query)
        print(f"[HyDE] Generated hypothetical text of length {len(hypo_doc)}. Searching vector store...")
        
        # Search the database using the rich hypothetical document rather than the raw query
        results = self.store.query_memories(hypo_doc, n_results=n_results)
        return results

if __name__ == "__main__":
    hyde = HydeEngine()
    res = hyde.retrieve_with_hyde("How does the Council handle infinite debate loops?")
    print(res)


