import json
import redis
from typing import Optional
from agent.config.settings import settings
from agent.persistence.checkpoint import CheckpointStore, CheckpointData, InMemoryCheckpointStore


class RedisCheckpointStore(CheckpointStore):
    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        try:
            self.client = redis.Redis(host=host, port=port, db=db, decode_responses=True)
            self.client.ping()
            self.available = True
        except Exception:
            self.client = None
            self.available = False
    
    def _key(self, session_id: str, step: int) -> str:
        return f"repomind:checkpoint:{session_id}:{step}"
    
    def _session_key(self, session_id: str) -> str:
        return f"repomind:checkpoints:{session_id}"
    
    def save(self, checkpoint: CheckpointData) -> bool:
        if not self.available:
            return False
        key = self._key(checkpoint.session_id, checkpoint.step)
        self.client.set(key, checkpoint.model_dump_json())
        self.client.sadd(self._session_key(checkpoint.session_id), checkpoint.step)
        return True
    
    def load(self, session_id: str, step: Optional[int] = None) -> Optional[CheckpointData]:
        if not self.available:
            return None
        if step is None:
            steps = self.list_checkpoints(session_id)
            if not steps:
                return None
            step = max(steps)
        key = self._key(session_id, step)
        data = self.client.get(key)
        if data:
            return CheckpointData.model_validate_json(data)
        return None
    
    def list_checkpoints(self, session_id: str) -> list[int]:
        if not self.available:
            return []
        steps = self.client.smembers(self._session_key(session_id))
        return sorted(int(s) for s in steps)
    
    def delete(self, session_id: str) -> bool:
        if not self.available:
            return False
        steps = self.list_checkpoints(session_id)
        for step in steps:
            self.client.delete(self._key(session_id, step))
        self.client.delete(self._session_key(session_id))
        return True


class AutoFallbackStore(CheckpointStore):
    def __init__(self):
        self.redis = RedisCheckpointStore()
        self.memory = InMemoryCheckpointStore()
    
    def save(self, checkpoint: CheckpointData) -> bool:
        if self.redis.available:
            return self.redis.save(checkpoint)
        return self.memory.save(checkpoint)
    
    def load(self, session_id: str, step: Optional[int] = None) -> Optional[CheckpointData]:
        if self.redis.available:
            return self.redis.load(session_id, step)
        return self.memory.load(session_id, step)
    
    def list_checkpoints(self, session_id: str) -> list[int]:
        if self.redis.available:
            return self.redis.list_checkpoints(session_id)
        return self.memory.list_checkpoints(session_id)
    
    def delete(self, session_id: str) -> bool:
        if self.redis.available:
            return self.redis.delete(session_id)
        return self.memory.delete(session_id)