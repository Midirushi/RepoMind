import tempfile
from agent.memory.vector_store import VectorMemoryStore
from agent.memory.retriever import MemoryRetriever


def test_remember_returns_content():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorMemoryStore(persist_directory=tmpdir)
        retriever = MemoryRetriever(store)
        
        retriever.store_code_snippet(
            code="def quicksort(arr): return sorted(arr)",
            description="A simple quicksort implementation",
            source="user_request",
        )
        retriever.store_code_snippet(
            code="def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)",
            description="Fibonacci sequence",
            source="user_request",
        )
        
        context = retriever.remember("How do I sort an array?", n_results=1)
        assert len(context) > 0
        assert "def " in context


def test_store_interaction():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorMemoryStore(persist_directory=tmpdir)
        retriever = MemoryRetriever(store)
        
        retriever.store_interaction(
            user_input="Write hello world",
            agent_response="print('Hello World')",
        )
        
        results = store.query("hello world program", n_results=1)
        assert len(results) == 1
        assert "Hello World" in results[0]["document"]