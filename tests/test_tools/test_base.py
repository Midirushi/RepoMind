import pytest
from agent.tools.base import BaseTool, ToolResult


class DummyTool(BaseTool):
    name = "dummy"
    description = "A dummy tool"
    parameters_schema = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
    }
    
    def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=True, output=str(kwargs["x"] * 2))


def test_tool_result_model():
    result = ToolResult(success=True, output="hello")
    assert result.success is True
    assert result.output == "hello"
    assert result.error is None


def test_base_tool_execute():
    tool = DummyTool()
    result = tool.execute(x=5)
    assert result.success is True
    assert result.output == "10"


def test_base_tool_validate_params_ok():
    tool = DummyTool()
    assert tool.validate_params(x=5) is True


def test_base_tool_validate_params_fail():
    tool = DummyTool()
    with pytest.raises(ValueError):
        tool.validate_params(y=5)


def test_base_tool_openai_schema():
    tool = DummyTool()
    schema = tool.to_openai_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "dummy"