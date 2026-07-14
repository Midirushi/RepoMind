from typing import Callable
from pydantic import BaseModel
from enum import Enum


class AgentState(str, Enum):
    IDLE = "IDLE"
    THINKING = "THINKING"
    ACTING = "ACTING"
    OBSERVING = "OBSERVING"
    REFLECTING = "REFLECTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class AgentContext(BaseModel):
    session_id: str
    user_input: str
    intent: str
    plan: str | None = None
    current_step: int = 0
    max_steps: int = 10
    token_budget: int = 32000
    token_used: int = 0
    tool_history: list = []


class HookResult(BaseModel):
    success: bool
    message: str | None = None
    should_abort: bool = False


Hook = Callable[[AgentContext], HookResult]


def token_budget_check(ctx: AgentContext) -> HookResult:
    if ctx.token_used >= ctx.token_budget:
        return HookResult(
            success=False,
            message=f"Token budget exceeded: {ctx.token_used}/{ctx.token_budget}",
            should_abort=True,
        )
    return HookResult(success=True)


def safety_check(ctx: AgentContext) -> HookResult:
    dangerous_commands = ["rm -rf", "sudo", "chmod 777", "> /dev/"]
    if ctx.tool_history:
        last_action = ctx.tool_history[-1]
        action_str = str(last_action.get("action", {}))
        for cmd in dangerous_commands:
            if cmd in action_str:
                return HookResult(
                    success=False,
                    message=f"Dangerous command blocked: {cmd}",
                    should_abort=True,
                )
    return HookResult(success=True)


def result_sanitization(ctx: AgentContext) -> HookResult:
    if ctx.tool_history:
        last_result = ctx.tool_history[-1]
        sensitive_patterns = ["api_key", "password", "secret"]
        for pattern in sensitive_patterns:
            if pattern in str(last_result.get("observation", "")):
                last_result["observation"] = "[REDACTED]"
    return HookResult(success=True)