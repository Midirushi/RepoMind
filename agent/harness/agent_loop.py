import json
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
        print(f"\n=== Starting task: {ctx.user_input} ===")
        print(f"Intent: {ctx.intent}")
        
        while ctx.current_step < ctx.max_steps:
            for hook in self.pre_hooks:
                result = hook(ctx)
                if result.should_abort:
                    return f"Aborted: {result.message}"
            
            self.state = AgentState.THINKING
            thought = self._think(ctx)
            print(f"\nStep {ctx.current_step}:")
            print(f"  Thought: {thought[:200]}..." if len(thought) > 200 else f"  Thought: {thought}")
            
            self.state = AgentState.ACTING
            action = self._parse_action(thought)
            print(f"  Action: {action}")
            
            observation = self._act(ctx, action)
            print(f"  Observation: {observation[:200]}..." if len(observation) > 200 else f"  Observation: {observation}")
            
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
                print("\n✓ Task marked complete")
                break
            
            ctx.current_step += 1
        
        return self._finalize(ctx)
    
    def _think(self, ctx: AgentContext) -> str:
        tools_schema = self.tools.get_openai_tools_schema()
        
        system_prompt = f"""You are RepoMind, a coding agent. Your task is to complete user requests using available tools.

Available tools:
{json.dumps(tools_schema, ensure_ascii=False, indent=2)}

Task: {ctx.user_input}
Intent: {ctx.intent}

Instructions:
- Analyze the task and choose the appropriate tool
- If the task can be completed without tools, respond directly with the answer
- If you need to use a tool, output JSON format:
  ```json
  {{"tool": "tool_name", "args": {{"param1": "value1"}}}}
  ```
- If the task is complete, output: "TASK_COMPLETE: <summary of what was done>"

Current step: {ctx.current_step}/{ctx.max_steps}"""
        
        messages = [
            {"role": "system", "content": system_prompt},
        ]
        
        if ctx.tool_history:
            for h in ctx.tool_history[-5:]:
                messages.append({"role": "user", "content": f"Action: {h['action']}"})
                messages.append({"role": "assistant", "content": f"Result: {h['observation']}"})
        
        response = self.llm.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            temperature=0.7,
        )
        return response.choices[0].message.content
    
    def _parse_action(self, thought: str) -> dict:
        if "TASK_COMPLETE" in thought:
            return {"tool": None, "args": {}, "complete": True}
        
        import re
        match = re.search(r'```json\n(.*?)\n```', thought, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        
        match = re.search(r'\{.*?"tool":\s*"([^"]+)".*?\}', thought, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        
        return {"tool": None, "args": {}}
    
    def _act(self, ctx: AgentContext, action: dict) -> str:
        if action.get("complete"):
            return "TASK_COMPLETE"
        
        tool_name = action.get("tool")
        if not tool_name:
            return "No action needed"
        
        tool_args = action.get("args", {})
        tool = self.tools.get(tool_name)
        
        if not tool:
            return f"Error: Unknown tool '{tool_name}'. Available: {self.tools.list_tools()}"
        
        try:
            result = tool.execute(**tool_args)
            return result.output if result.success else f"Error: {result.error}"
        except Exception as e:
            return f"Exception: {str(e)}"
    
    def _is_complete(self, observation: str) -> bool:
        markers = ["TASK_COMPLETE", "任务完成", "已完成", "DONE"]
        return any(m in observation for m in markers)
    
    def execute_stream(self, ctx: AgentContext):
        while ctx.current_step < ctx.max_steps:
            for hook in self.pre_hooks:
                result = hook(ctx)
                if result.should_abort:
                    yield {"thought": f"Aborted: {result.message}", "action": {}, "observation": ""}
                    return
            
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
            
            yield {
                "step": ctx.current_step,
                "thought": thought,
                "action": action,
                "observation": observation,
            }
            
            if self._is_complete(observation):
                break
            
            ctx.current_step += 1
    
    def _finalize(self, ctx: AgentContext) -> str:
        self.state = AgentState.COMPLETED
        
        if ctx.tool_history:
            last_observation = ctx.tool_history[-1].get("observation", "")
            if any(m in last_observation for m in ["TASK_COMPLETE", "任务完成"]):
                return f"\n=== Task completed in {ctx.current_step} steps ==="
            else:
                return f"\n=== Task ended after {ctx.current_step} steps ==="
        return f"\n=== Task completed in {ctx.current_step} steps ==="