# Huanghe Demo Backend

一个面向地理建模任务的后端项目，采用双服务架构：

- `NestJS`（TypeScript）：提供业务 API、数据管理、文件上传与模型资源接口。
- `FastAPI + LangGraph`（Python，位于 `intelligent-server/`）：提供智能体编排与流式推理能力。

状态所有权固定为：NestJS 独占业务 `Session`，Python Supervisor 独占 `AgentRun` / `agentRunSlots`；Python 只能通过带内部 Token 的 CAS 发布接口写入已验证成果。

## 核心功能

- 任务需求解析：从用户自然语言中提取地理建模任务规范（领域、目标对象、时空范围、分辨率）。
- 模型推荐：基于任务语义检索候选模型，并获取模型详情进行匹配。
- 数据契约生成：根据推荐模型工作流，生成模型输入槽位的准入契约（语义/空间/时间/格式要求）。
- 数据扫描与对齐：分析数据画像，并执行任务需求、模型契约、数据可用性之间的三角校验。
- 流式交互：通过 SSE 实时返回智能体过程事件（token、tool_call、tool_result、final）。

## 目录概览

- `src/`：NestJS 业务模块（chat、data、model、index、resource 等）。
- `intelligent-server/`：FastAPI 智能体服务（model_recommend、data_scan、alignment）。
- `model-scripts/`、`python-scripts/`：模型脚本与 Python 辅助脚本。
- `uploads/`：上传文件目录。

## 快速启动

### 1) 启动 NestJS 服务

```bash
npm install
npm run start:dev
```

### 2) 启动智能体服务（FastAPI）

```bash
cd intelligent-server
# 建议先激活虚拟环境并安装依赖
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## 常用脚本（NestJS）

```bash
npm run build
npm run start:dev
npm run test
npm run test:e2e
```

### Session schema v2 迁移

迁移默认只统计，不写数据库：

```bash
npm run migrate:sessions
npm run migrate:sessions -- --apply
```

脚本可重复运行；它补齐 `stateRevision` / `schemaVersion`，转换旧 profile，并创建 AgentRun、Slot 与文件引用索引。旧 `dataScanResults` 数据不会被删除。

### Supervisor 运行参数

- NestJS `agentUrl`：Python 内部 API 根地址，例如 `http://localhost:8000/api/agent`。
- Python `MONGO_URI` / `MONGO_DB_NAME`：AgentRun、Slot 和新 Checkpoint 的 MongoDB 连接。
- `AGENT_INTERNAL_TOKEN`：NestJS 与 Python 共用的内部令牌。
- `NEST_INTERNAL_URL`：Python 回调 NestJS 的地址，默认 `http://localhost:3000`。
- `DATA_SCAN_MAX_CONCURRENCY`：Slot 扫描并发，默认 `3`。
- `DATA_SCAN_TIMEOUT_SECONDS`：单 Slot 超时，默认 `120` 秒。
- `SUPERVISOR_SEGMENT_TIMEOUT_SECONDS`：单个活跃片段超时，默认 `600` 秒。

## 说明

- 项目依赖 MongoDB 存储模型与索引数据。
- 智能体调用外部大模型时受配额与限流影响，建议在 `.env` 中配置可用模型与 API Key。
