import subprocess
from agent.tools.base import BaseTool, ToolResult


class RunShellTool(BaseTool):
    name = "run_shell"
    description = "Execute shell command with safety checks"
    parameters_schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute"},
            "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 30},
        },
        "required": ["command"],
    }
    
    DANGEROUS_COMMANDS = ["rm -rf", "sudo", "chmod 777", "> /dev/", "mkfs", "dd if="]
    
    def execute(self, command: str, timeout: int = 30) -> ToolResult:
        for dangerous in self.DANGEROUS_COMMANDS:
            if dangerous in command:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Dangerous command blocked: contains '{dangerous}'",
                )
        
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            output = result.stdout
            if result.stderr:
                output += f"\n[STDERR]: {result.stderr}"
            return ToolResult(
                success=result.returncode == 0,
                output=output,
                error=None if result.returncode == 0 else f"Exit code: {result.returncode}",
            )
        except subprocess.TimeoutExpired:
            return ToolResult(success=False, output="", error="Command timed out")
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))