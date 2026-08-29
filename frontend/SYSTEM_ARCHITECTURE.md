# GeoAgent 系统架构说明

本文档基于当前前端仓库源码整理。当前仓库主要承载 Vite + React + TypeScript 前端应用；后端服务通过 `VITE_BACK_URL` 接入，负责鉴权、会话、Agent 流式响应、资源检索、数据处理和模型运行。

## 1. 总体系统架构图

```mermaid
flowchart TB
  User[用户 / 浏览器]

  subgraph Client[前端应用: Vite + React + TypeScript]
    App[App 路由层<br/>BrowserRouter / Routes]
    Layout[全局布局层<br/>Header / Footer / 深浅色模式]
    Guard[受保护路由<br/>ProtectedRoute]

    subgraph Pages[页面层]
      Home[Home 首页]
      Resources[Resources 资源中心]
      Decision[Decision 智能对话决策页]
      Workbench[DecisionWorkbench 智能模拟工作台]
      Profile[Profile 用户中心]
      AuthPages[Login / Register]
      About[About]
    end

    subgraph State[前端状态与业务工具层]
      AuthLib[lib/auth<br/>登录态 / Cookie / 本地用户快照]
      UserCenter[lib/userCenter<br/>收藏 / 结果 / 用户资料]
      WorkbenchReducer[workbenchReducer<br/>模拟方案状态机]
      SimulationPlan[simulationPlan<br/>方案规范化 / 可运行校验]
      LocalCache[LocalStorage<br/>会话草稿 / 收藏 / 用户资料]
      RouteHooks[路由会话 Hook<br/>chat/:id / simulation/:id]
    end

    subgraph UI[可复用组件层]
      MapboxViewer[MapboxViewer<br/>GeoJSON / Raster 图层]
      ChatUI[Chat 面板 / 输入框]
      ModelUI[模型契约 / 执行流程 / 任务卡]
      CommonUI[动画 / 布局 / 通用 UI]
    end
  end

  subgraph Backend[后端服务: VITE_BACK_URL]
    AuthAPI[Auth API<br/>/auth/login / register / me / logout]
    ChatAPI[Chat / Agent API<br/>/chat/sessions<br/>SSE: /chat/sessions/:id/chat]
    ResourceAPI[Resource API<br/>/resource/findModels<br/>/resource/findMethods]
    DataAPI[Data API<br/>/data/uploadAndConvert<br/>/data-mapping/.../data-scan]
    ModelAPI[Model API<br/>/model/run<br/>/model/status/:taskId<br/>/model/result/:taskId]
    UserAPI[User API<br/>/user/favorites/*<br/>/user/simulation-results]
  end

  subgraph External[外部/运行时资源]
    Mapbox[Mapbox GL<br/>VITE_MAPBOX_TOKEN]
    ModelRuntime[模型执行环境 / 任务队列]
    FileStore[上传文件与结果文件存储]
    ResourceDB[模型/方法资源库]
    AgentTools[Agent 工具链<br/>模型搜索 / 数据分析 / 文件准备]
  end

  User --> App
  App --> Layout
  Layout --> Pages
  App --> Guard
  Guard --> AuthLib

  Pages --> State
  Pages --> UI
  UI --> Mapbox
  State --> LocalCache

  AuthLib --> AuthAPI
  UserCenter --> UserAPI
  Resources --> ResourceAPI
  Decision --> ChatAPI
  Decision --> DataAPI
  Decision --> ModelAPI
  Workbench --> ChatAPI
  Workbench --> ModelAPI

  ChatAPI --> AgentTools
  ResourceAPI --> ResourceDB
  DataAPI --> FileStore
  ModelAPI --> ModelRuntime
  ModelRuntime --> FileStore
```

## 2. 核心业务链路图

```mermaid
sequenceDiagram
  participant U as 用户
  participant FE as React 前端
  participant LS as LocalStorage
  participant BE as 后端服务
  participant AG as Agent / 工具链
  participant MR as 模型运行环境
  participant MAP as Mapbox 地图

  U->>FE: 登录 / 进入受保护页面
  FE->>BE: GET /auth/me 或 POST /auth/login
  BE-->>FE: 用户信息 + Cookie 登录态
  FE->>LS: 缓存用户快照

  U->>FE: 输入自然语言模拟需求
  FE->>BE: POST /chat/sessions 创建会话
  BE-->>FE: sessionId
  FE->>BE: SSE /chat/sessions/:id/chat?query=...
  BE->>AG: 规划任务、搜索模型、生成契约
  AG-->>BE: plan_draft / tool_result / final
  BE-->>FE: SSE 事件流
  FE->>FE: 归一化为 SimulationPlan
  FE->>LS: 防抖持久化方案和消息

  U->>FE: 补充文件或参数并点击运行
  FE->>BE: POST /model/run FormData
  BE->>MR: 创建模型任务
  MR-->>BE: taskId
  BE-->>FE: taskId

  loop 每 2 秒轮询
    FE->>BE: GET /model/status/:taskId
    BE-->>FE: Running / Finished / Failed
  end

  FE->>BE: GET /model/result/:taskId
  BE-->>FE: 结果文件 / GeoJSON / 输出元数据
  FE->>FE: collectResultOutputs / collectMapLayers
  FE->>MAP: 渲染矢量或栅格图层
```

## 3. 前端模块分层

```mermaid
flowchart LR
  Entry[main.tsx<br/>挂载 React] --> Router[App.tsx<br/>路由注册]
  Router --> Layout[Layout.tsx<br/>全局导航与主题]

  Router --> Public[公开页面<br/>Home / Resources / Login / Register / About]
  Router --> Protected[受保护页面<br/>Chat / Simulation / Profile]
  Protected --> RouteGuard[ProtectedRoute<br/>校验登录态]

  Public --> ResourcePage[Resources<br/>资源检索与收藏]
  Protected --> DecisionPage[Decision<br/>传统对话决策页]
  Protected --> WorkbenchPage[DecisionWorkbench<br/>结构化模拟工作台]

  WorkbenchPage --> Reducer[workbenchReducer<br/>状态机]
  WorkbenchPage --> Plan[simulationPlan<br/>方案合并与校验]
  WorkbenchPage --> Storage[workbenchStorage<br/>历史方案缓存]
  WorkbenchPage --> MapLayer[workbenchMap<br/>结果转地图图层]

  DecisionPage --> SessionState[sessionState<br/>会话级状态缓存]
  ResourcePage --> UserCenter[userCenter<br/>收藏模型/数据]
  RouteGuard --> Auth[auth<br/>登录、注册、登出、me]
```

## 4. 关键模块说明

### 4.1 路由与页面

- `App.tsx` 是应用路由入口，统一挂载在 `Layout` 下。
- `/` 映射首页，`/resources` 映射资源中心。
- `/chat/:sessionId?` 映射 `Decision`，用于传统智能对话决策流程。
- `/simulation/:sessionId?` 映射 `DecisionWorkbench`，用于结构化模拟方案编排和运行。
- `/profile`、`/chat`、`/simulation` 通过 `ProtectedRoute` 保护，访问前会调用鉴权逻辑校验当前用户。

### 4.2 鉴权与用户中心

- `lib/auth.ts` 通过 `VITE_BACK_URL/auth` 访问登录、注册、当前用户和登出接口。
- 请求使用 `credentials: "include"`，说明后端登录态主要依赖 Cookie。
- 前端同时把用户快照写入 `localStorage`，用于页面刷新后的快速展示。
- `lib/userCenter.ts` 管理收藏模型、收藏数据、模拟结果和用户资料；优先访问服务端接口，失败时回退到本地缓存。

### 4.3 资源中心

- `Resources.tsx` 使用本地 `record.ts` 构建四级资源分类菜单。
- 模型资源检索调用 `/resource/findModels`。
- 方法资源检索调用 `/resource/findMethods`。
- 模型收藏通过 `userCenter` 写入 `/user/favorites/models`，接口失败时保存在 `localStorage`。

### 4.4 智能对话决策页

- `Decision.tsx` 是较完整的对话式决策页面，覆盖会话列表、消息、文件上传、数据扫描、模型运行和结果获取。
- 会话消息通过 `/chat/sessions/:id/messages` 读取。
- Agent 回答通过 `EventSource` 连接 `/chat/sessions/:id/chat?query=...` 接收 SSE 事件。
- 文件上传与转换走 `/data/uploadAndConvert`。
- 数据扫描走 `/data-mapping/sessions/:id/data-scan` 的 SSE 流。
- 模型执行走 `/model/run`，随后轮询 `/model/status/:taskId`，完成后读取 `/model/result/:taskId`。

### 4.5 智能模拟工作台

- `DecisionWorkbench.tsx` 是当前更结构化的核心页面。
- 页面状态由 `workbenchReducer` 管理，核心状态包括 `activeChatId`、`plan`、`runtimeFiles`、`messages`、`activeSection` 和 Agent 运行状态。
- `SimulationPlan` 是工作台的核心数据模型，包含目标、推荐模型、输入数据槽、参数、结果和 Agent 备注。
- Agent SSE 事件会被合并进结构化方案：
  - `plan_draft` 进入 `normalizePlanDraft`
  - `task_spec_generated` 进入 `mergeTaskSpecIntoPlan`
  - `model_contract_generated` 进入 `mergeModelContractIntoPlan`
  - `search_most_model` 的工具结果进入 `mergeRecommendedModelIntoPlan`
- 运行前通过 `isPlanRunnable` 校验是否已有推荐模型、工作流和必填输入。
- 运行时把模型名、工作流、完整方案和用户选择的文件/参数打包为 `FormData` 提交到 `/model/run`。

### 4.6 模拟方案与状态机

- `types/index.ts` 定义 `WorkflowState`、`Message`、`SimulationPlan` 等核心类型。
- `simulationPlan.ts` 负责从后端返回的非稳定结构中提取字段，并归一化为前端稳定结构。
- `buildSlotsFromWorkflow` 会根据模型工作流自动生成输入槽。
- `getPlanParameterValuesFromSlots` 会把非文件输入同步为参数表。
- `collectResultOutputs` 从模型运行结果中提取可下载输出。
- `workbenchPlanState.ts` 根据目标、模型、数据、结果状态生成流程健康状态，用于顶部流程条展示。

### 4.7 本地持久化

- 工作台历史使用 `geoagent_simulation_workbench` 存储在 `localStorage`。
- `useDebouncedWorkbenchPersistence` 在方案和消息变化后延迟写入，减少频繁序列化。
- `/chat` 传统页面的会话状态使用 `geoagent_decision_session_state`。
- 文件对象不会持久化，历史方案只保留文件名等描述信息，因此回放历史方案后需要重新选择本地文件。

### 4.8 地图可视化

- `MapboxViewer` 使用动态导入加载 `mapbox-gl`。
- Mapbox Token 来自 `VITE_MAPBOX_TOKEN`。
- 矢量数据以 GeoJSON source 渲染：
  - Point 使用 circle layer
  - LineString 使用 line layer
  - Polygon 使用 fill + outline line layer
- 栅格数据以 image source + raster layer 渲染，依赖后端转换出的 PNG 和 bounds。
- `workbenchMap.collectMapLayers` 会从模型结果中识别 inline GeoJSON、conversion data 或 `.geojson/.json` URL，并转换为地图图层输入。

## 5. 外部接口边界

| 领域 | 前端调用 | 作用 |
| --- | --- | --- |
| 鉴权 | `/auth/register`, `/auth/login`, `/auth/me`, `/auth/logout` | 注册、登录、恢复登录态、退出 |
| 会话 | `/chat/sessions`, `/chat/sessions/:id`, `/chat/sessions/:id/messages` | 创建、读取、更新、删除会话和消息 |
| Agent SSE | `/chat/sessions/:id/chat?query=...` | 流式返回 token、工具调用、方案草稿和最终事件 |
| 资源 | `/resource/findModels`, `/resource/findMethods` | 按分类和关键词检索模型/方法 |
| 数据处理 | `/data/uploadAndConvert`, `/data-mapping/sessions/:id/data-scan` | 文件上传转换、数据扫描分析 |
| 模型运行 | `/model/run`, `/model/status/:taskId`, `/model/result/:taskId` | 提交模型任务、轮询状态、读取结果 |
| 用户中心 | `/user/favorites/*`, `/user/simulation-results` | 收藏模型/数据、记录模拟结果 |

## 6. 主要数据流

1. 用户进入受保护页面时，`ProtectedRoute` 调用 `fetchCurrentUser` 确认登录态。
2. 用户输入自然语言需求后，前端创建或复用会话。
3. 前端通过 SSE 接收 Agent 事件流，并逐步更新消息和结构化模拟方案。
4. 推荐模型和工作流返回后，前端生成输入槽和参数表。
5. 用户补齐文件与参数后，前端提交 `FormData` 到模型运行接口。
6. 前端轮询任务状态，完成后获取结果。
7. 结果被解析为下载项和地图图层，并交给 Mapbox 渲染。
8. 方案、消息、收藏和用户资料按需同步到服务端或 `localStorage`。

## 7. 部署与运行时依赖

- 构建工具：Vite。
- UI 技术栈：React、TypeScript、Tailwind CSS、Ant Design、Lucide React、Framer Motion。
- 地图：Mapbox GL JS。
- 必要环境变量：
  - `VITE_BACK_URL`：后端 API 基础地址。
  - `VITE_MAPBOX_TOKEN`：Mapbox 访问令牌。
- 生产部署时，前端构建产物可以作为静态资源部署，所有业务数据通过后端 API 获取。

## 8. 架构特点与注意事项

- 当前前端已将“会话式决策”和“结构化模拟工作台”分离，后者更适合作为主流程继续演进。
- 后端返回的 Agent 和模型结构可能不稳定，前端通过 `simulationPlan.ts` 做了防御式归一化。
- 本地文件对象无法长期保存，历史方案恢复后需要用户重新选择文件。
- `Decision.tsx` 与 `DecisionWorkbench.tsx` 存在部分能力重叠，后续可以考虑统一会话、模型运行和结果解析逻辑。
- README 和部分源码注释/文案存在编码显示异常，但不影响架构判断；建议后续统一文件编码为 UTF-8。
