import hashlib
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.api.types import EmbeddingFunction
from agent.memory.embeddings import LocalEmbeddingFunction


class VectorMemoryStore:
    def __init__(
        self,
        collection_name: str = "repomind",
        persist_directory: Optional[str] = None,
        embedding_function: Optional[EmbeddingFunction] = None,
    ):
        self.ef = embedding_function or LocalEmbeddingFunction()
        self.client = chromadb.Client(
            ChromaSettings(
                persist_directory=persist_directory or ".chroma",
                is_persistent=True,
            )
        )
        self.collection = self.client.get_or_create_collection(
            collection_name,
            embedding_function=self.ef,
        )
    
    def _generate_id(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()
    
    def add(self, text: str, metadata: Optional[Dict[str, Any]] = None, document_id: Optional[str] = None) -> str:
        doc_id = document_id or self._generate_id(text)
        self.collection.add(
            ids=[doc_id],
            documents=[text],
            metadatas=[metadata or {}],
        )
        return doc_id
    
    def query(self, query_text: str, n_results: int = 5) -> List[Dict[str, Any]]:
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
        )
        
        output = []
        for i in range(len(results["ids"][0])):
            output.append({
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if results["distances"] else None,
            })
        return output
    
    def delete(self, document_id: str) -> bool:
        self.collection.delete(ids=[document_id])
        return True
    
    def count(self) -> int:
        return self.collection.count()