from agent.tools.registry import ToolRegistry
from agent.tools.read_file import ReadFileTool
from agent.tools.grep_search import GrepSearchTool
from agent.tools.apply_patch import ApplyPatchTool
from agent.tools.run_shell import RunShellTool


def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ReadFileTool())
    registry.register(GrepSearchTool())
    registry.register(ApplyPatchTool())
    registry.register(RunShellTool())
    return registry