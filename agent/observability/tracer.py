import json
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
from pathlib import Path


class TraceSpan:
    def __init__(self, name: str, parent_id: Optional[str] = None, metadata: Dict[str, Any] = None):
        self.span_id = str(uuid.uuid4())[:8]
        self.name = name
        self.parent_id = parent_id
        self.metadata = metadata or {}
        self.start_time = datetime.now(timezone.utc).isoformat()
        self.end_time: Optional[str] = None
        self.duration_ms: Optional[float] = None
        self.status = "running"
        self.events: List[Dict[str, Any]] = []
    
    def finish(self, status: str = "ok", error: Optional[str] = None):
        self.end_time = datetime.now(timezone.utc).isoformat()
        self.duration_ms = (datetime.fromisoformat(self.end_time) - datetime.fromisoformat(self.start_time)).total_seconds() * 1000
        self.status = status
        if error:
            self.events.append({"type": "error", "message": error, "timestamp": self.end_time})
    
    def add_event(self, event_type: str, data: Dict[str, Any]):
        self.events.append({
            "type": event_type,
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "span_id": self.span_id,
            "name": self.name,
            "parent_id": self.parent_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "metadata": self.metadata,
            "events": self.events,
        }


class TraceLogger:
    def __init__(self, output_dir: str = ".traces"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.current_trace_id: Optional[str] = None
        self.spans: Dict[str, TraceSpan] = {}
        self.span_stack: List[str] = []
    
    def start_trace(self, trace_id: Optional[str] = None) -> str:
        self.current_trace_id = trace_id or str(uuid.uuid4())[:12]
        self.spans = {}
        self.span_stack = []
        return self.current_trace_id
    
    def start_span(self, name: str, metadata: Dict[str, Any] = None) -> str:
        parent_id = self.span_stack[-1] if self.span_stack else None
        span = TraceSpan(name, parent_id, metadata)
        self.spans[span.span_id] = span
        self.span_stack.append(span.span_id)
        return span.span_id
    
    def end_span(self, span_id: str, status: str = "ok", error: Optional[str] = None):
        if span_id in self.spans:
            self.spans[span_id].finish(status, error)
        if span_id in self.span_stack:
            self.span_stack.remove(span_id)
    
    def log_event(self, span_id: str, event_type: str, data: Dict[str, Any]):
        if span_id in self.spans:
            self.spans[span_id].add_event(event_type, data)
    
    def finish_trace(self) -> Path:
        trace_data = {
            "trace_id": self.current_trace_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "spans": [s.to_dict() for s in self.spans.values()],
        }
        
        filepath = self.output_dir / f"trace_{self.current_trace_id}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(trace_data, f, ensure_ascii=False, indent=2)
        
        return filepath
    
    def get_current_span_id(self) -> Optional[str]:
        return self.span_stack[-1] if self.span_stack else None