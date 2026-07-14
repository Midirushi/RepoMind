from pathlib import Path
from agent.tools.base import BaseTool, ToolResult


class ReadFileTool(BaseTool):
    name = "read_file"
    description = "Read file content from the specified path"
    parameters_schema = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Absolute path to the file"},
            "start_line": {"type": "integer", "description": "Start line number", "default": 1},
            "end_line": {"type": "integer", "description": "End line number"},
        },
        "required": ["file_path"],
    }
    
    def execute(self, file_path: str, start_line: int = 1, end_line: int | None = None) -> ToolResult:
        try:
            path = Path(file_path)
            if not path.exists():
                return ToolResult(success=False, output="", error=f"File not found: {file_path}")
            
            with open(path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            
            start_idx = max(0, start_line - 1)
            end_idx = end_line if end_line else len(lines)
            selected = lines[start_idx:end_idx]
            content = "".join(f"{i + start_line}→{line}" for i, line in enumerate(selected))
            
            return ToolResult(success=True, output=content)
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))