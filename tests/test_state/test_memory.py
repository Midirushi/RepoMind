from agent.state.memory import InMemoryMemory, MemoryItem


def test_add_and_get_recent():
    mem = InMemoryMemory()
    mem.add(MemoryItem(role="user", content="hello"))
    mem.add(MemoryItem(role="assistant", content="hi"))
    recent = mem.get_recent(2)
    assert len(recent) == 2
    assert recent[0].content == "hello"


def test_max_items():
    mem = InMemoryMemory(max_items=3)
    for i in range(5):
        mem.add(MemoryItem(role="user", content=str(i)))
    assert len(mem.get_recent(10)) == 3


def test_session_data():
    mem = InMemoryMemory()
    mem.set_session_data("key", "value")
    assert mem.get_session_data("key") == "value"


def test_clear():
    mem = InMemoryMemory()
    mem.add(MemoryItem(role="user", content="x"))
    mem.set_session_data("k", "v")
    mem.clear()
    assert len(mem.get_recent(10)) == 0
    assert mem.get_session_data("k") is None