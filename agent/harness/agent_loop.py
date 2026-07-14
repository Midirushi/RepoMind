import json
import re
from agent.harness.hooks import AgentContext, Hook, AgentState
from agent.tools.registry import ToolRegistry
from openai import OpenAI


class AgentHarness:
    def __init__(
        self,
        llm_client: OpenAI,
        tool_registry: ToolRegistry,
        pre_hooks: list[Hook] | None = None,
        post_hooks: list[Hook] | None = None,
    ):
        self.llm = llm_client
        self.tools = tool_registry
        self.pre_hooks = pre_hooks or []
        self.post_hooks = post_hooks or []
        self.state = AgentState.IDLE
    
    def execute(self, ctx: AgentContext) -> str:
        while ctx.current_step < ctx.max_steps:
            for hook in self.pre_hooks:
                result = hook(ctx)
                if result.should_abort:
                    return f"Aborted: {result.message}"
            
            self.state = AgentState.THINKING
            thought = self._think(ctx)
            
            self.state = AgentState.ACTING
            action = self._parse_action(thought)
            observation = self._act(ctx, action)
            
            self.state = AgentState.OBSERVING
            ctx.tool_history.append({
                "step": ctx.current_step,
                "thought": thought,
                "action": action,
                "observation": observation,
            })
            
            for hook in self.post_hooks:
                hook(ctx)
            
            if self._is_complete(observation):
                break
            
            ctx.current_step += 1
        
        return self._finalize(ctx)
    
    def _think(self, ctx: AgentContext) -> str:
        prompt = self._build_prompt(ctx)
        response = self.llm.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        return response.choices[0].message.content
    
    def _build_prompt(self, ctx: AgentContext) -> str:
        tools_schema = self.tools.get_openai_tools_schema()
        history = "\n".join(
            f"Step {h['step']}: {h['action']} -> {h['observation']}"
            for h in ctx.tool_history
        )
        return f"""Task: {ctx.user_input}
Intent: {ctx.intent}

Available tools: {json.dumps(tools_schema, ensure_ascii=False)}

History:
{history}

Decide the next action. If done, say "TASK_COMPLETE". Otherwise, output JSON with "tool" and "args"."""
    
    def _parse_action(self, thought: str) -> dict:
        if "TASK_COMPLETE" in thought:
            return {"tool": None, "args": {}}
        match = re.search(r'```json\n(.*?)\n```', thought, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        return {"tool": None, "args": {}}
    
    def _act(self, ctx: AgentContext, action: dict) -> str:
        tool_name = action.get("tool")
        if not tool_name:
            return "No action needed"
        tool_args = action.get("args", {})
        tool = self.tools.get(tool_name)
        if not tool:
            return f"Error: Unknown tool '{tool_name}'"
        result = tool.execute(**tool_args)
        return result.output if result.success else f"Error: {result.error}"
    
    def _is_complete(self, observation: str) -> bool:
        markers = ["TASK_COMPLETE", "任务完成", "已完成", "DONE"]
        return any(m in observation for m in markers)
    
    def _finalize(self, ctx: AgentContext) -> str:
        self.state = AgentState.COMPLETED
        return f"Task completed in {ctx.current_step} steps"