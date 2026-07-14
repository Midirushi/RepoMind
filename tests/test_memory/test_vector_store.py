import tempfile
import shutil
from agent.memory.vector_store import VectorMemoryStore


def test_vector_store_add_and_query():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorMemoryStore(persist_directory=tmpdir)
        store.add("Python is a programming language", {"source": "docs"})
        store.add("JavaScript runs in browsers", {"source": "docs"})
        store.add("Rust is systems programming", {"source": "docs"})
        
        results = store.query("What language is used for web development?", n_results=2)
        assert len(results) == 2
        assert any("JavaScript" in r["document"] for r in results)


def test_vector_store_delete():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorMemoryStore(persist_directory=tmpdir)
        doc_id = store.add("test content", {"key": "value"}, document_id="test-1")
        assert store.count() == 1
        
        store.delete(doc_id)
        assert store.count() == 0