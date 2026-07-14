from agent.harness.hooks import (
    AgentContext, token_budget_check, safety_check, result_sanitization,
)


def test_token_budget_ok():
    ctx = AgentContext(session_id="s1", user_input="test", intent="CODE_GEN", token_used=1000)
    result = token_budget_check(ctx)
    assert result.success is True
    assert result.should_abort is False


def test_token_budget_exceeded():
    ctx = AgentContext(session_id="s1", user_input="test", intent="CODE_GEN", token_used=32000, token_budget=32000)
    result = token_budget_check(ctx)
    assert result.success is False
    assert result.should_abort is True


def test_safety_check_clean():
    ctx = AgentContext(session_id="s1", user_input="test", intent="CODE_GEN")
    result = safety_check(ctx)
    assert result.success is True


def test_safety_check_blocks_dangerous():
    ctx = AgentContext(
        session_id="s1", user_input="test", intent="CODE_GEN",
        tool_history=[{"action": {"command": "rm -rf /tmp"}}],
    )
    result = safety_check(ctx)
    assert result.success is False
    assert result.should_abort is True