Code Agent 自主编程与调试智能体

Agent 架构设计与核心开发

2026.05 – 至今

技术栈：(Python / LangGraph / Pydantic / Redis / VectorDB / AST Parser)

- 项目描述：自研面向本地代码仓库的长链路 Code Agent 框架，解决复杂编程任务中上下文溢出、多步推理中断、工具副作用不可控及状态丢失问题；基于 Harness Engineering 思想构建执行管控层，支持代码检索、生成、重构、单元测试自动修复（Self-Debug）的端到端自动化。

- 意图识别与任务路由：设计 Hybrid Intent Router，融合轻量分类模型（SLM）与 LLM ReAct 推理，将用户输入划分为  CODE_GEN  /  REFACTOR  /  DEBUG  /  EXPLAIN  四类意图；前置规则过滤高频短指令，识别准确率达 93%，减少无效 LLM 调用 40%，并为后续 State Graph 入口提供确定性路由。

- Agent Loop 与 Harness 工程化：手写 Agent Execution Harness 而非纯依赖框架封装，在 ReAct 推理循环关键节点注入 Pre/Post Hooks（安全沙箱校验、Token Budget 检查、工具结果脱敏）；实现 Reflection 子循环，对代码编译/测试结果进行自我审视，失败触发 Plan 修正，形成 Think→Act→Observe→Reflect→Re-Plan 双层 Loop，复杂 Bug 修复成功率提升 35%。

- 精细化状态管理（State Management）：基于 State Graph（LangGraph） 建模  PLANNING | EXECUTING | REFLECTING | RESOLVED | FAILED  五态机，定义严格边约束防止状态漂移；每个 Node 执行后序列化 Checkpoint（含当前 Plan、Memory Buffer、Tool Call History）至 Redis，实现 断点恢复（Resume from Checkpoint），进程崩溃或超时后无需从头重跑，恢复耗时 < 200ms。

- 分层记忆体系（Memory Architecture）：短期记忆：滑动窗口 + 重要性评分裁剪，动态淘汰低权重对话，控制 Context 在 32k 以内；长期记忆：Entity Memory（符号表/API 签名）存入 VectorDB 做语义召回，Episodic Memory 记录过往成功修复轨迹，跨会话复用；引入 Memory Compaction 定期摘要冗长执行日志，记忆检索命中率 88%。

- 工具调用与 Safety Harness：统一 Tool Registry 注册  read_file  /  grep_search  /  apply_patch  /  run_shell  /  pytest  等 8 类工具，定义严格 JSON Schema 校验参数；Harness 层实施 Workspace 沙箱隔离 与危险命令黑名单，工具调用失败触发 Exponential Backoff Retry + Fallback Sub-agent，单步工具成功率 96%，零越权文件修改。
- 可观测与评估：落地 Trace Logging（每步 Thought/Tool/Observation 全链路落盘），支持重放调试；基于 LLM-as-Judge 设计 Code Quality / Correctness / Safety 三维度评分，配合 RAGAS 式指标追踪 Agent 迭代表现。