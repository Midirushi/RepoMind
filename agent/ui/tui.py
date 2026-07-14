import asyncio
import json
from typing import List, Dict, Any
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.widgets import (
    Header,
    Footer,
    Input,
    Static,
    Button,
    Tree,
    Label,
    ProgressBar,
)
from textual.reactive import reactive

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


class StepNode(Tree.Node):
    def __init__(self, step_num: int, thought: str, action: Dict[str, Any], observation: str):
        super().__init__(f"Step {step_num}")
        self.step_num = step_num
        self.thought = thought
        self.action = action
        self.observation = observation


class RepoMindTUI(App):
    CSS_PATH = "tui.css"
    BINDINGS = [
        ("q", "quit", "退出"),
        ("ctrl+c", "quit", "强制退出"),
        ("enter", "submit", "提交任务"),
        ("r", "reset", "重置"),
    ]

    is_running = reactive(False)
    current_step = reactive(0)
    total_steps = reactive(10)
    session_id = reactive("")
    intent = reactive("")
    history: List[Dict[str, Any]] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Footer()
        with Horizontal():
            with Vertical(id="left_panel", classes="panel"):
                yield Label("📋 会话历史", classes="panel_title")
                yield Tree("会话", id="history_tree")
                yield ProgressBar(id="progress", show_percentage=True)
                yield Label(id="status_label", classes="status")
            with Vertical(id="main_panel", classes="panel"):
                yield Label("🖥️ RepoMind - 代码智能助手", classes="panel_title")
                yield Static(id="output_area", classes="output")
                yield Input(id="input_field", placeholder="输入你的编码任务...")
                yield Button("执行", id="submit_btn", variant="primary")

    async def on_mount(self) -> None:
        self.llm = OpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
        )
        self.router = IntentRouter(self.llm, model=settings.deepseek_model)
        self.tools = create_default_registry()
        self.harness = AgentHarness(
            llm_client=self.llm,
            tool_registry=self.tools,
            pre_hooks=[token_budget_check, safety_check],
            post_hooks=[result_sanitization],
        )
        self.query_one("#status_label", Static).update("就绪")

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "submit_btn":
            await self.submit_task()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        await self.submit_task()

    async def submit_task(self) -> None:
        if self.is_running:
            return

        input_field = self.query_one("#input_field", Input)
        user_input = input_field.value.strip()
        
        if not user_input:
            return

        self.is_running = True
        self.current_step = 0
        self.total_steps = 10
        input_field.disabled = True
        self.query_one("#submit_btn", Button).disabled = True
        self.query_one("#status_label", Static).update("处理中...")

        if is_small_talk(user_input):
            output = respond_small_talk(user_input)
            self.append_output(output)
            self.is_running = False
            input_field.disabled = False
            self.query_one("#submit_btn", Button).disabled = False
            self.query_one("#status_label", Static).update("就绪")
            input_field.clear()
            return

        intent = self.router.route(user_input)
        self.intent = intent.value
        self.session_id = f"session-{asyncio.get_event_loop().time():.0f}"

        ctx = AgentContext(
            session_id=self.session_id,
            user_input=user_input,
            intent=intent.value,
            token_budget=settings.token_budget,
        )

        progress_bar = self.query_one("#progress", ProgressBar)
        progress_bar.total = 10

        async def execute_with_progress():
            step_count = 0
            for result in self.harness.execute_stream(ctx):
                step_count += 1
                self.current_step = step_count
                progress_bar.advance(1)
                
                self.append_output(f"\n{'='*50}")
                self.append_output(f"步骤 {step_count}")
                self.append_output(f"{'='*50}")
                
                if "thought" in result:
                    self.append_output(f"💭 思考: {result['thought']}")
                if "action" in result:
                    action = result["action"]
                    if action.get("tool"):
                        self.append_output(f"📋 动作: {action['tool']}")
                        self.append_output(f"📝 参数: {json.dumps(action.get('args', {}), ensure_ascii=False, indent=2)}")
                    else:
                        self.append_output(f"📋 动作: 无")
                if "observation" in result:
                    obs = result["observation"]
                    if obs:
                        self.append_output(f"👀 观察: {obs[:500]}{'...' if len(obs) > 500 else ''}")

                await asyncio.sleep(0.1)

            self.append_output(f"\n{'='*50}")
            self.append_output(f"任务完成! 共 {step_count} 步")
            self.append_output(f"{'='*50}")

            self.is_running = False
            input_field.disabled = False
            self.query_one("#submit_btn", Button).disabled = False
            self.query_one("#status_label", Static).update("就绪")
            input_field.clear()

        await asyncio.create_task(execute_with_progress())

    def append_output(self, text: str) -> None:
        output_area = self.query_one("#output_area", Static)
        current = output_area.renderable.plain if hasattr(output_area.renderable, 'plain') else str(output_area.renderable)
        output_area.update(current + "\n" + text)

    def action_quit(self) -> None:
        self.exit()

    def action_reset(self) -> None:
        if self.is_running:
            return
        self.query_one("#output_area", Static).update("")
        self.query_one("#input_field", Input).clear()
        self.query_one("#status_label", Static).update("就绪")


def run_tui():
    app = RepoMindTUI()
    app.run()