from pathlib import Path
from agent.tools.base import BaseTool, ToolResult


class ApplyPatchTool(BaseTool):
    name = "apply_patch"
    description = "Apply code patch using search-replace format"
    parameters_schema = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "File to modify"},
            "old_content": {"type": "string", "description": "Content to replace"},
            "new_content": {"type": "string", "description": "New content"},
        },
        "required": ["file_path", "old_content", "new_content"],
    }
    
    def execute(self, file_path: str, old_content: str, new_content: str) -> ToolResult:
        try:
            path = Path(file_path)
            if not path.exists():
                return ToolResult(success=False, output="", error=f"File not found: {file_path}")
            
            content = path.read_text(encoding="utf-8")
            if old_content not in content:
                return ToolResult(success=False, output="", error="Old content not found in file")
            
            new_file_content = content.replace(old_content, new_content, count=1)
            path.write_text(new_file_content, encoding="utf-8")
            return ToolResult(success=True, output=f"Successfully patched {file_path}")
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))