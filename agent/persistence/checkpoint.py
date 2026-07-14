from typing import Dict, Any, Optional
from datetime import datetime, timezone
from pydantic import BaseModel


class CheckpointData(BaseModel):
    session_id: str
    step: int
    state: Dict[str, Any]
    timestamp: str
    
    @classmethod
    def from_context(cls, session_id: str, step: int, state: Dict[str, Any]) -> "CheckpointData":
        return cls(
            session_id=session_id,
            step=step,
            state=state,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )


class CheckpointStore:
    def save(self, checkpoint: CheckpointData) -> bool:
        raise NotImplementedError
    
    def load(self, session_id: str, step: Optional[int] = None) -> Optional[CheckpointData]:
        raise NotImplementedError
    
    def list_checkpoints(self, session_id: str) -> list[int]:
        raise NotImplementedError
    
    def delete(self, session_id: str) -> bool:
        raise NotImplementedError


class InMemoryCheckpointStore(CheckpointStore):
    def __init__(self):
        self._data: Dict[str, Dict[int, CheckpointData]] = {}
    
    def save(self, checkpoint: CheckpointData) -> bool:
        if checkpoint.session_id not in self._data:
            self._data[checkpoint.session_id] = {}
        self._data[checkpoint.session_id][checkpoint.step] = checkpoint
        return True
    
    def load(self, session_id: str, step: Optional[int] = None) -> Optional[CheckpointData]:
        session_data = self._data.get(session_id)
        if not session_data:
            return None
        if step is not None:
            return session_data.get(step)
        # Return latest step
        if session_data:
            latest_step = max(session_data.keys())
            return session_data[latest_step]
        return None
    
    def list_checkpoints(self, session_id: str) -> list[int]:
        return sorted(self._data.get(session_id, {}).keys())
    
    def delete(self, session_id: str) -> bool:
        if session_id in self._data:
            del self._data[session_id]
            return True
        return False