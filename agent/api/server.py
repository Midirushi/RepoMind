from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os

from openai import OpenAI
from agent.config.settings import settings
from agent.intent.router import IntentRouter
from agent.harness.agent_loop import AgentHarness
from agent.harness.hooks import token_budget_check, safety_check, result_sanitization
from agent.harness.hooks import AgentContext
from agent.tools import create_default_registry
from agent.storage.metrics_store import MetricsStore

app = FastAPI(title="RepoMind API", version="0.1.0")

llm = OpenAI(
    api_key=settings.deepseek_api_key,
    base_url=settings.deepseek_base_url,
)
router = IntentRouter(llm, model=settings.deepseek_model)
tools = create_default_registry()
metrics = MetricsStore()


class TaskRequest(BaseModel):
    user_input: str
    session_id: Optional[str] = None


class TaskResponse(BaseModel):
    session_id: str
    intent: str
    result: str
    steps: int


class SessionHistory(BaseModel):
    session_id: str
    user_input: str
    intent: str
    status: str
    total_steps: int
    created_at: str


@app.post("/api/v1/tasks", response_model=TaskResponse)
def create_task(request: TaskRequest):
    session_id = request.session_id or f"api-{os.urandom(4).hex()}"
    metrics.create_session(session_id, request.user_input, "unknown")
    
    intent = router.route(request.user_input)
    
    harness = AgentHarness(
        llm_client=llm,
        tool_registry=tools,
        pre_hooks=[token_budget_check, safety_check],
        post_hooks=[result_sanitization],
    )
    
    ctx = AgentContext(
        session_id=session_id,
        user_input=request.user_input,
        intent=intent.value,
        token_budget=settings.token_budget,
    )
    
    result = harness.execute(ctx)
    
    metrics.finish_session(session_id, "completed", ctx.current_step, ctx.token_used)
    
    return TaskResponse(
        session_id=session_id,
        intent=intent.value,
        result=result,
        steps=ctx.current_step,
    )


@app.get("/api/v1/sessions", response_model=List[SessionHistory])
def list_sessions(limit: int = 100):
    sessions = metrics.list_sessions(limit=limit)
    return [SessionHistory(**s) for s in sessions]


@app.get("/api/v1/sessions/{session_id}")
def get_session(session_id: str):
    session = metrics.get_session_history(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.get("/health")
def health_check():
    return {"status": "ok", "version": "0.1.0"}