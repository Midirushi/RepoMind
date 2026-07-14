from typing import List, Dict, Any
from collections import deque
from pydantic import BaseModel


class MemoryItem(BaseModel):
    role: str
    content: str
    metadata: Dict[str, Any] = {}


class InMemoryMemory:
    def __init__(self, max_items: int = 100):
        self.short_term: deque[MemoryItem] = deque(maxlen=max_items)
        self.session_data: Dict[str, Any] = {}
    
    def add(self, item: MemoryItem):
        self.short_term.append(item)
    
    def get_recent(self, n: int = 10) -> List[MemoryItem]:
        return list(self.short_term)[-n:]
    
    def get_context_for_llm(self, max_tokens: int = 8000) -> str:
        items = self.get_recent(20)
        context = "\n".join(f"{item.role}: {item.content}" for item in items)
        return context[:max_tokens * 4]
    
    def set_session_data(self, key: str, value: Any):
        self.session_data[key] = value
    
    def get_session_data(self, key: str) -> Any:
        return self.session_data.get(key)
    
    def clear(self):
        self.short_term.clear()
        self.session_data.clear()