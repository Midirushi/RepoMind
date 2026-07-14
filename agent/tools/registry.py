from typing import Dict, List
from agent.tools.base import BaseTool


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
    
    def register(self, tool: BaseTool):
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' already registered")
        self._tools[tool.name] = tool
    
    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)
    
    def list_tools(self) -> List[str]:
        return list(self._tools.keys())
    
    def get_openai_tools_schema(self) -> List[dict]:
        return [tool.to_openai_schema() for tool in self._tools.values()]
    
    def execute(self, name: str, **kwargs) -> str:
        tool = self.get(name)
        if not tool:
            raise ValueError(f"Unknown tool: {name}")
        tool.validate_params(**kwargs)
        result = tool.execute(**kwargs)
        if not result.success:
            raise RuntimeError(f"Tool execution failed: {result.error}")
        return result.output