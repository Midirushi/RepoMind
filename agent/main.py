import os
from openai import OpenAI
from agent.config.settings import settings
from agent.intent.router import IntentRouter
from agent.harness.agent_loop import AgentHarness
from agent.harness.hooks import token_budget_check, safety_check, result_sanitization
from agent.harness.hooks import AgentContext
from agent.tools import create_default_registry

SMALL_TALK_PATTERNS = [
    "你是谁", "who are you", "介绍自己", "你的名字",
    "hello", "hi", "你好", "早上好", "下午好",
    "谢谢", "thank you", "bye", "再见",
    "那你人呢", "你在哪", "你在吗", "在不在",
    "你好呀", "嗨", "hey", "你好吗", "how are you",
]


def is_small_talk(user_input: str) -> bool:
    text = user_input.lower()
    return any(pattern in text for pattern in SMALL_TALK_PATTERNS)


def respond_small_talk(user_input: str) -> str:
    return """我是 RepoMind，一个自主编程与调试智能体。

我可以帮助你：
- 📖 读取和搜索代码文件
- ✨ 生成和修改代码
- 🔧 运行命令和测试
- 🐛 调试和修复问题

请输入你的编码任务，我会尽力帮助你！"""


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
    
    if is_small_talk(user_input):
        print(respond_small_talk(user_input))
        return
    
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