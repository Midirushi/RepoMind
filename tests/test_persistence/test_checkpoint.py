from agent.persistence.checkpoint import CheckpointData, InMemoryCheckpointStore


def test_checkpoint_data_creation():
    cp = CheckpointData.from_context("s1", 0, {"user_input": "test"})
    assert cp.session_id == "s1"
    assert cp.step == 0
    assert cp.state["user_input"] == "test"
    assert cp.timestamp


def test_in_memory_save_and_load():
    store = InMemoryCheckpointStore()
    cp = CheckpointData.from_context("s1", 0, {"intent": "CODE_GEN"})
    assert store.save(cp) is True
    
    loaded = store.load("s1", 0)
    assert loaded is not None
    assert loaded.step == 0
    assert loaded.state["intent"] == "CODE_GEN"


def test_in_memory_load_latest():
    store = InMemoryCheckpointStore()
    store.save(CheckpointData.from_context("s1", 0, {"step": 0}))
    store.save(CheckpointData.from_context("s1", 1, {"step": 1}))
    store.save(CheckpointData.from_context("s1", 2, {"step": 2}))
    
    loaded = store.load("s1")
    assert loaded.step == 2


def test_in_memory_list_checkpoints():
    store = InMemoryCheckpointStore()
    store.save(CheckpointData.from_context("s1", 0, {}))
    store.save(CheckpointData.from_context("s1", 5, {}))
    store.save(CheckpointData.from_context("s1", 2, {}))
    
    steps = store.list_checkpoints("s1")
    assert steps == [0, 2, 5]


def test_in_memory_delete():
    store = InMemoryCheckpointStore()
    store.save(CheckpointData.from_context("s1", 0, {}))
    assert store.delete("s1") is True
    assert store.load("s1") is None
    assert store.delete("s1") is False