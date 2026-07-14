import pytest
from unittest.mock import MagicMock, patch
from agent.persistence.redis_store import RedisCheckpointStore, AutoFallbackStore
from agent.persistence.checkpoint import CheckpointData


@patch("agent.persistence.redis_store.redis.Redis")
def test_redis_store_save_and_load(mock_redis_class):
    mock_client = MagicMock()
    mock_client.ping.return_value = True
    mock_client.get.return_value = '{"session_id":"s1","step":0,"state":{"x":1},"timestamp":"2024-01-01T00:00:00"}'
    mock_client.smembers.return_value = {"0"}
    mock_redis_class.return_value = mock_client
    
    store = RedisCheckpointStore()
    cp = CheckpointData.from_context("s1", 0, {"x": 1})
    assert store.save(cp) is True
    
    loaded = store.load("s1", 0)
    assert loaded is not None
    assert loaded.step == 0


@patch("agent.persistence.redis_store.redis.Redis")
def test_redis_store_unavailable(mock_redis_class):
    mock_redis_class.side_effect = Exception("Connection refused")
    
    store = RedisCheckpointStore()
    assert store.available is False
    assert store.save(CheckpointData.from_context("s1", 0, {})) is False
    assert store.load("s1") is None


def test_auto_fallback_uses_memory_when_redis_down():
    with patch("agent.persistence.redis_store.redis.Redis") as mock_redis:
        mock_redis.side_effect = Exception("Connection refused")
        store = AutoFallbackStore()
        
        cp = CheckpointData.from_context("s1", 0, {"test": "data"})
        assert store.save(cp) is True
        
        loaded = store.load("s1")
        assert loaded is not None
        assert loaded.state["test"] == "data"