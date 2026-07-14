import subprocess
from agent.tools.base import BaseTool, ToolResult


class GrepSearchTool(BaseTool):
    name = "grep_search"
    description = "Search for pattern in files using grep"
    parameters_schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex pattern to search"},
            "path": {"type": "string", "description": "Directory to search in", "default": "."},
            "file_pattern": {"type": "string", "description": "File pattern (e.g., '*.py')", "default": "*"},
        },
        "required": ["pattern"],
    }
    
    def execute(self, pattern: str, path: str = ".", file_pattern: str = "*") -> ToolResult:
        try:
            cmd = ["grep", "-rn", "--include", file_pattern, pattern, path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                return ToolResult(success=True, output=result.stdout)
            return ToolResult(success=True, output="No matches found")
        except subprocess.TimeoutExpired:
            return ToolResult(success=False, output="", error="Search timed out")
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))