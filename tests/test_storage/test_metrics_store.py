import tempfile
from pathlib import Path
from agent.storage.metrics_store import MetricsStore


def test_create_and_finish_session():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = MetricsStore(db_path=f"{tmpdir}/test.db")
        assert store.create_session("s1", "hello", "CODE_GEN") is True
        
        store.finish_session("s1", "completed", 5, 1200)
        session = store.get_session_history("s1")
        assert session is not None
        assert session["status"] == "completed"
        assert session["total_steps"] == 5


def test_log_execution():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = MetricsStore(db_path=f"{tmpdir}/test.db")
        store.create_session("s1", "test", "CODE_GEN")
        store.log_execution("s1", 0, "read_file", {"path": "/tmp"}, "content", 15.2)
        
        session = store.get_session_history("s1")
        assert session["session_id"] == "s1"


def test_log_evaluation():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = MetricsStore(db_path=f"{tmpdir}/test.db")
        store.create_session("s1", "test", "CODE_GEN")
        store.log_evaluation("s1", {"correctness": 0.9, "completeness": 0.8, "safety": 1.0, "overall": 0.9, "reasoning": "good"})
        
        session = store.get_session_history("s1")
        assert session is not None


def test_list_sessions():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = MetricsStore(db_path=f"{tmpdir}/test.db")
        store.create_session("s1", "hello", "CODE_GEN")
        store.create_session("s2", "world", "DEBUG")
        
        sessions = store.list_sessions(limit=10)
        assert len(sessions) == 2