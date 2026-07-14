import hashlib
import numpy as np
from typing import List


class LocalEmbeddingFunction:
    """A simple local embedding function that doesn't require network downloads.
    Uses a hash-based approach for deterministic embeddings.
    Not as accurate as neural embeddings but works offline."""
    
    def __init__(self, dim: int = 384):
        self.dim = dim
    
    def name(self) -> str:
        return "local_hash_embedding"
    
    @property
    def is_legacy(self) -> bool:
        return False
    
    def _text_to_vector(self, text: str) -> List[float]:
        np.random.seed(int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32))
        vec = np.random.randn(self.dim)
        vec = vec / np.linalg.norm(vec)
        return vec.tolist()
    
    def __call__(self, input: List[str]) -> List[List[float]]:
        return [self._text_to_vector(text) for text in input]
    
    def embed_query(self, input: List[str]) -> List[List[float]]:
        return self(input)
    
    def embed_documents(self, input: List[str]) -> List[List[float]]:
        return self(input)