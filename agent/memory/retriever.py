from typing import List, Dict, Any
from agent.memory.vector_store import VectorMemoryStore


class MemoryRetriever:
    def __init__(self, vector_store: VectorMemoryStore):
        self.vector_store = vector_store
    
    def remember(self, query: str, n_results: int = 3) -> str:
        results = self.vector_store.query(query, n_results=n_results)
        if not results:
            return ""
        
        context_parts = []
        for r in results:
            doc = r["document"]
            meta = r["metadata"]
            source = meta.get("source", "unknown")
            context_parts.append(f"[{source}] {doc}")
        
        return "\n---\n".join(context_parts)
    
    def store_interaction(self, user_input: str, agent_response: str, metadata: Dict[str, Any] = None):
        meta = metadata or {}
        self.vector_store.add(
            text=f"User: {user_input}\nAgent: {agent_response}",
            metadata={**meta, "type": "interaction"},
        )
    
    def store_code_snippet(self, code: str, description: str, source: str = "unknown"):
        self.vector_store.add(
            text=f"Description: {description}\nCode:\n{code}",
            metadata={"type": "code", "source": source},
        )