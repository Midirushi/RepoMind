import re
from pathlib import Path
from typing import List, Tuple
from agent.tools.base import ToolResult


class SafetyPolicy:
    DANGEROUS_COMMANDS = [
        r"rm\s+-rf\s+/",
        r"sudo\s+",
        r"chmod\s+777",
        r">\s*/dev/",
        r"mkfs\.",
        r"dd\s+if=",
        r":\(\)\{\s*:\|:\&\s*\};:",  # fork bomb
        r"mv\s+/\s+",
        r"curl\s+.*\|\s*sh",
        r"wget\s+.*\|\s*sh",
    ]
    
    SENSITIVE_PATTERNS = [
        r"[Aa][Pp][Ii][_-]?[Kk][Ee][Yy]\s*[=:]\s*\S+",
        r"[Pp][Aa][Ss][Ss][Ww][Oo][Rr][Dd]\s*[=:]\s*\S+",
        r"[Ss][Ee][Cc][Rr][Ee][Tt]\s*[=:]\s*\S+",
        r"[Tt][Oo][Kk][Ee][Nn]\s*[=:]\s*\S+",
    ]
    
    ALLOWED_PATHS: List[str] = []
    
    def __init__(self, allowed_paths: List[str] = None):
        self.ALLOWED_PATHS = allowed_paths or []
    
    def check_command(self, command: str) -> Tuple[bool, str]:
        for pattern in self.DANGEROUS_COMMANDS:
            if re.search(pattern, command):
                return False, f"Dangerous command blocked: matches pattern '{pattern}'"
        return True, "OK"
    
    def check_path(self, file_path: str) -> Tuple[bool, str]:
        if not self.ALLOWED_PATHS:
            return True, "OK"
        path = Path(file_path).resolve()
        for allowed in self.ALLOWED_PATHS:
            if path.is_relative_to(Path(allowed).resolve()):
                return True, "OK"
        return False, f"Path '{file_path}' is outside allowed directories"
    
    def sanitize_output(self, output: str) -> str:
        sanitized = output
        for pattern in self.SENSITIVE_PATTERNS:
            sanitized = re.sub(pattern, "[REDACTED]", sanitized)
        return sanitized


class SandboxExecutor:
    def __init__(self, policy: SafetyPolicy = None):
        self.policy = policy or SafetyPolicy()
    
    def validate_shell_command(self, command: str) -> ToolResult:
        allowed, msg = self.policy.check_command(command)
        if not allowed:
            return ToolResult(success=False, output="", error=msg)
        return ToolResult(success=True, output="OK", error=None)
    
    def validate_file_access(self, file_path: str) -> ToolResult:
        allowed, msg = self.policy.check_path(file_path)
        if not allowed:
            return ToolResult(success=False, output="", error=msg)
        return ToolResult(success=True, output="OK", error=None)
    
    def sanitize(self, output: str) -> str:
        return self.policy.sanitize_output(output)