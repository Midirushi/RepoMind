import tempfile
import json
from pathlib import Path
from agent.observability.tracer import TraceLogger, TraceSpan


def test_trace_span_lifecycle():
    span = TraceSpan("test_operation")
    assert span.status == "running"
    assert span.duration_ms is None
    
    span.finish(status="ok")
    assert span.status == "ok"
    assert span.duration_ms is not None
    assert span.end_time is not None


def test_trace_span_with_error():
    span = TraceSpan("failing_op")
    span.finish(status="error", error="something went wrong")
    assert span.status == "error"
    assert len(span.events) == 1
    assert span.events[0]["type"] == "error"


def test_trace_logger_full_flow():
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = TraceLogger(output_dir=tmpdir)
        trace_id = logger.start_trace()
        assert trace_id is not None
        
        span_id = logger.start_span("intent_classification", {"user_input": "hello"})
        logger.log_event(span_id, "model_call", {"model": "deepseek-chat"})
        logger.end_span(span_id, status="ok")
        
        filepath = logger.finish_trace()
        assert filepath.exists()
        
        with open(filepath) as f:
            data = json.load(f)
        assert data["trace_id"] == trace_id
        assert len(data["spans"]) == 1
        assert data["spans"][0]["name"] == "intent_classification"
        assert len(data["spans"][0]["events"]) == 1


def test_nested_spans():
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = TraceLogger(output_dir=tmpdir)
        logger.start_trace()
        
        parent_id = logger.start_span("parent")
        child_id = logger.start_span("child")
        logger.end_span(child_id)
        logger.end_span(parent_id)
        
        filepath = logger.finish_trace()
        with open(filepath) as f:
            data = json.load(f)
        
        spans = {s["span_id"]: s for s in data["spans"]}
        child = spans[logger.spans[child_id].span_id]
        assert child["parent_id"] == logger.spans[parent_id].span_id