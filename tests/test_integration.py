from unittest.mock import MagicMock
from agent.intent.router import IntentRouter
from agent.harness.agent_loop import AgentHarness
from agent.harness.hooks import AgentContext, token_budget_check
from agent.tools import create_default_registry


def test_end_to_end_with_mocks():
    mock_client = MagicMock()
    
    # Mock intent classification
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = '{"intent": "CODE_GEN", "confidence": 0.95, "reasoning": "test"}'
    mock_client.chat.completions.create.return_value = mock_response
    
    router = IntentRouter(mock_client)
    intent = router.route("实现快速排序")
    assert intent.value == "CODE_GEN"
    
    # Mock harness execution
    mock_response2 = MagicMock()
    mock_response2.choices = [MagicMock()]
    mock_response2.choices[0].message.content = "TASK_COMPLETE"
    mock_client.chat.completions.create.return_value = mock_response2
    
    tools = create_default_registry()
    harness = AgentHarness(
        llm_client=mock_client,
        tool_registry=tools,
        pre_hooks=[token_budget_check],
    )
    
    ctx = AgentContext(
        session_id="test",
        user_input="实现快速排序",
        intent="CODE_GEN",
    )
    
    result = harness.execute(ctx)
    assert "completed" in result.lower() or "steps" in result.lower()