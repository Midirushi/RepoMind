import pytest
from agent.tools.registry import ToolRegistry
from agent.tools.base import BaseTool, ToolResult


class FakeTool(BaseTool):
    name = "fake"
    description = "fake tool"
    parameters_schema = {"type": "object", "properties": {}}
    
    def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=True, output="ok")


def test_register_and_get():
    registry = ToolRegistry()
    tool = FakeTool()
    registry.register(tool)
    assert registry.get("fake") is tool


def test_register_duplicate_raises():
    registry = ToolRegistry()
    registry.register(FakeTool())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(FakeTool())


def test_get_unknown_returns_none():
    registry = ToolRegistry()
    assert registry.get("unknown") is None


def test_list_tools():
    registry = ToolRegistry()
    registry.register(FakeTool())
    assert registry.list_tools() == ["fake"]


def test_execute_with_validation():
    registry = ToolRegistry()
    registry.register(FakeTool())
    result = registry.execute("fake")
    assert result == "ok"


def test_execute_unknown_tool():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="Unknown tool"):
        registry.execute("fake")