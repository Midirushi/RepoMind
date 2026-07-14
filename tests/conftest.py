import pytest
from unittest.mock import MagicMock


@pytest.fixture
def mock_llm_client():
    return MagicMock()


@pytest.fixture
def mock_tool_registry():
    registry = MagicMock()
    registry.get = MagicMock(return_value=None)
    registry.list_tools = MagicMock(return_value=[])
    return registry