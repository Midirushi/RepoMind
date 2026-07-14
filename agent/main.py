import os
from openai import OpenAI
from agent.config.settings import settings
from agent.intent.router import IntentRouter
from agent.harness.agent_loop import AgentHarness
from agent.harness.hooks import token_budget_check, safety_check, result_sanitization
from agent.harness.hooks import AgentContext
from agent.tools import create_default_registry


def main():
    llm = OpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
    )
    
    router = IntentRouter(llm, model=settings.deepseek_model)
    tools = create_default_registry()
    
    harness = AgentHarness(
        llm_client=llm,
        tool_registry=tools,
        pre_hooks=[token_budget_check, safety_check],
        post_hooks=[result_sanitization],
    )
    
    user_input = input("Enter your coding task: ")
    intent = router.route(user_input)
    
    ctx = AgentContext(
        session_id="session-001",
        user_input=user_input,
        intent=intent.value,
        token_budget=settings.token_budget,
    )
    
    result = harness.execute(ctx)
    print(result)


if __name__ == "__main__":
    main()