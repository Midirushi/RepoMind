# Code Agent Phase 1 设计文档

> 基于项目经历：Code Agent 自主编程与调试智能体  
> 创建日期：2026-07-14  
> 阶段：Phase 1 - 核心链路 MVP

---

## 1. 概述

### 1.1 目标

实现一个可运行的端到端 Code Agent，支持：
- 用户输入 → 意图识别 → 任务路由 → ReAct 循环执行 → 工具调用 → 结果返回

### 1.2 范围

**Phase 1 包含**：
- Hybrid Intent Router（意图识别与路由）
- Agent Execution Harness（ReAct 循环 + Hooks）
- Tool Registry（工具注册与执行）
- In-Memory State Graph（五态机）

**Phase 1 不包含**（留给后续阶段）：
- Redis Checkpoint 持久化
- VectorDB 长期记忆
- Safety Harness 沙箱隔离
- LLM-as-Judge 评估体系

### 1.3 技术栈

| 组件 | 技术选型 | 说明 |
|---|---|---|
| 编程语言 | Python 3.11+ | AI Agent 生态成熟 |
| LLM API | DeepSeek | 国产、低成本、代码能力强 |
| 状态机 | LangGraph | 专为 Agent 设计 |
| 数据校验 | Pydantic v2 | 类型安全 |
| AST 解析 | tree-sitter | 多语言支持 |

---

## 2. 系统架构

```
用户输入
    ↓
┌─────────────────────────────────────────────────────────────┐
│                  Hybrid Intent Router                        │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │ 规则过滤器   │ → │ SLM 分类器    │ → │ LLM ReAct    │  │
│  │ (高频短指令) │    │ (DeepSeek)    │    │ (复杂推理)    │  │
│  └─────────────┘    └──────────────┘    └──────────────┘  │
│         │                    │                    │         │
│         └────────────────────┴────────────────────┘         │
│                              ▼                              │
│                     CODE_GEN / REFACTOR                     │
│                     DEBUG / EXPLAIN                         │
└──────────────────────┬──────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Agent Execution Harness                         │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  Pre-Hook: Token Budget 检查                         │   │
│  │  ┌─────────────────────────────────────────────┐   │   │
│  │  │  ReAct Loop: Think → Act → Observe          │   │   │
│  │  │  ┌─────────┐    ┌─────────┐    ┌─────────┐ │   │   │
│  │  │  │  Plan   │ → │  Action │ → │ Result  │ │   │   │
│  │  │  └─────────┘    └─────────┘    └─────────┘ │   │   │
│  │  └─────────────────────────────────────────────┘   │   │
│  │  Post-Hook: 结果脱敏 + 状态更新                      │   │
│  └─────────────────────────────────────────────────────┘   │
└──────────────────────┬──────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  Tool Registry                               │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐      │
│  │read_file │ │grep_search│ │apply_patch│ │run_shell │ ... │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘      │
└─────────────────────────────────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              In-Memory State Graph                           │
│         PLANNING → EXECUTING → REFLECTING → RESOLVED/FAILED │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Hybrid Intent Router

### 3.1 设计

Intent Router 负责将用户输入分类为四种意图：

| 意图 | 说明 | 示例 |
|---|---|---|
| CODE_GEN | 创建新代码、添加功能 | "实现一个快速排序" |
| REFACTOR | 重构、优化代码结构 | "把这个函数拆分成多个" |
| DEBUG | 修复 bug、调试错误 | "这个测试为什么失败" |
| EXPLAIN | 理解代码、解释逻辑 | "这个函数做了什么" |

### 3.2 三层过滤流程

```
用户输入
    ↓
┌─────────────────────────────────────┐
│ 1. 规则过滤器（快速匹配高频短指令）   │
│    "解释这个函数" → EXPLAIN          │
│    "修复这个bug" → DEBUG             │
│    匹配成功 → 直接返回                │
└──────────────┬──────────────────────┘
               ↓ 未匹配
┌─────────────────────────────────────┐
│ 2. DeepSeek 分类器（SLM）            │
│    发送用户输入 → 返回意图+置信度     │
│    confidence > 0.85 → 直接返回      │
└──────────────┬──────────────────────┘
               ↓ confidence ≤ 0.85
┌─────────────────────────────────────┐
│ 3. LLM ReAct（复杂推理）             │
│    多轮对话确定用户真实意图           │
│    适合模糊或复杂场景                 │
└─────────────────────────────────────┘
```

### 3.3 代码结构

```
agent/intent/
├── __init__.py
├── router.py           # Hybrid Intent Router 主入口
├── rule_filter.py      # 规则过滤器
├── slm_classifier.py   # SLM 分类器（DeepSeek）
└── llm_react.py        # LLM ReAct 兜底
```

---

## 4. Agent Execution Harness

### 4.1 ReAct 循环

```
Think → Act → Observe → Reflect → Re-Plan（循环）
```

### 4.2 Hook 机制

| Hook 类型 | 执行时机 | 功能 |
|---|---|---|
| Pre-Hook | 每次 Agent 步骤前 | Token Budget 检查、安全校验 |
| Post-Hook | 每次 Agent 步骤后 | 结果脱敏、状态更新 |

### 4.3 Reflection 子循环

对执行结果进行反思：
- 评估步骤是否成功
- 判断是否需要重新规划
- 决定下一步行动

### 4.4 代码结构

```
agent/harness/
├── __init__.py
├── agent_loop.py       # ReAct 循环
├── hooks.py            # Pre/Post Hooks
└── reflection.py       # Reflection 子循环
```

---

## 5. Tool Registry

### 5.1 工具列表（Phase 1）

| 工具 | 功能 | 参数 |
|---|---|---|
| read_file | 读取文件内容 | file_path, start_line, end_line |
| grep_search | 搜索文件内容 | pattern, path, file_pattern |
| apply_patch | 应用代码修改 | file_path, old_content, new_content |
| run_shell | 执行 Shell 命令 | command, timeout |

### 5.2 安全机制

- JSON Schema 参数校验
- 危险命令黑名单（rm -rf, sudo, chmod 777, > /dev/）
- 超时控制（默认 30 秒）

### 5.3 代码结构

```
agent/tools/
├── __init__.py
├── base.py             # 工具基类
├── registry.py         # 工具注册中心
├── read_file.py
├── grep_search.py
├── apply_patch.py
├── run_shell.py
└── ...
```

---

## 6. State Graph

### 6.1 五态机

```
PLANNING → EXECUTING → REFLECTING → RESOLVED / FAILED
```

| 状态 | 说明 | 允许的转换 |
|---|---|---|
| PLANNING | 初始状态，生成执行计划 | → EXECUTING, → FAILED |
| EXECUTING | 执行具体任务步骤 | → REFLECTING, → RESOLVED, → FAILED |
| REFLECTING | 反思执行结果，决定下一步 | → EXECUTING, → PLANNING, → RESOLVED, → FAILED |
| RESOLVED | 任务成功完成 | 终态 |
| FAILED | 任务失败 | 终态 |

### 6.2 状态数据

```python
class AgentStateData(BaseModel):
    session_id: str
    user_input: str
    intent: str
    current_state: AgentStateType
    
    plan: Optional[str]
    steps: List[Dict[str, Any]]
    current_step_index: int
    
    tool_history: List[Dict[str, Any]]
    
    reflection: Optional[str]
    needs_replan: bool
    
    final_output: Optional[str]
    error_message: Optional[str]
    
    token_used: int
    token_budget: int
```

### 6.3 代码结构

```
agent/state/
├── __init__.py
├── graph.py            # State Graph（五态机）
└── memory.py           # 内存级状态管理
```

---

## 7. Memory 简化版

### 7.1 Phase 1 设计

- 滑动窗口（最多 100 条）
- Token 预算控制（32k）
- 会话级数据存储

### 7.2 不包含

- VectorDB 语义召回
- Entity Memory（符号表）
- Episodic Memory（历史轨迹）
- Memory Compaction（摘要）

---

## 8. 项目结构

```
agent/
├── __init__.py
├── main.py                 # 入口文件
│
├── intent/
│   ├── __init__.py
│   ├── router.py
│   ├── rule_filter.py
│   ├── slm_classifier.py
│   └── llm_react.py
│
├── harness/
│   ├── __init__.py
│   ├── agent_loop.py
│   ├── hooks.py
│   └── reflection.py
│
├── tools/
│   ├── __init__.py
│   ├── base.py
│   ├── registry.py
│   ├── read_file.py
│   ├── grep_search.py
│   ├── apply_patch.py
│   ├── run_shell.py
│   └── ...
│
├── state/
│   ├── __init__.py
│   ├── graph.py
│   └── memory.py
│
└── config/
    ├── __init__.py
    └── settings.py
```

---

## 9. 验收标准

### 9.1 Phase 1 完成标准

1. **端到端可运行**：用户输入 → 结果输出完整链路
2. **意图识别准确率** ≥ 90%（基于 DeepSeek）
3. **工具调用成功率** ≥ 95%
4. **状态机稳定运行**：无死锁、无状态漂移
5. **Token 预算控制**：不超过 32k

### 9.2 测试场景

| 场景 | 输入 | 预期输出 |
|---|---|---|
| 代码生成 | "实现快速排序" | 生成代码文件 |
| 代码解释 | "解释这个函数" | 返回解释文本 |
| Bug 修复 | "修复这个测试失败" | 修改代码，测试通过 |
| 重构 | "拆分这个函数" | 生成重构后的代码 |

---

## 10. 风险与依赖

### 10.1 风险

| 风险 | 影响 | 缓解措施 |
|---|---|---|
| DeepSeek API 不稳定 | 意图识别失败 | 增加重试机制 |
| LangGraph 学习曲线 | 开发延迟 | 先完成官方教程 |
| Token 预算超限 | 执行中断 | 加强 Pre-Hook 检查 |

### 10.2 依赖

- Python 3.11+
- DeepSeek API Key
- LangGraph ≥ 0.2.0
- Pydantic ≥ 2.0

---

## 11. 后续阶段规划

### Phase 2（Week 2）

- Redis Checkpoint 持久化
- Chroma 长期记忆
- Safety Harness 完善

### Phase 3（Week 3）

- Observability + Trace Logging
- LLM-as-Judge 评估
- PostgreSQL 持久化
- FastAPI 封装