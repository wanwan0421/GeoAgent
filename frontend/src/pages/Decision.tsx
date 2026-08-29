import React, { useState, useMemo } from "react";
import { SquarePen, Search, Sparkles, Activity, MoreVertical, Info, ScanSearch, Play, Columns2, Heart } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import ModelExecuteProcess from "../components/ModelExecuteProcess";
import type { Message } from "../types";
import TaskSpecCard from "../components/TaskSpecCard";
import { RequirementTooltip, type ModelContractItem } from "../components/ModelContract";
import { isModelFavorited, toggleFavoriteModel } from "../lib/userCenter.ts";
import ChatPanel from "../components/ChatPanel";
import DataScanModal from "../components/DataScanModal";
import {
  getMessageCopyText,
  getPayloadToolKind,
  normalizeHistoryMessage,
} from "../util/messageUtils";
import {
  createInitialDecisionWorkspaceState,
  decisionWorkspaceReducer,
  type DecisionWorkspaceState,
} from "../util/decisionWorkspaceReducer";
import { useDecisionSessionRoute } from "../util/useDecisionSessionRoute";
import { useAgentRun } from "../lib/agentRun";

// 后端API基础URL
const BACK_URL = import.meta.env.VITE_BACK_URL;

const authFetch = (input: RequestInfo | URL, init?: RequestInit) => {
  return fetch(input, {
    ...init,
    credentials: init?.credentials ?? "include",
  });
};

export default function IntelligentDecision() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);
  const copyResetTimerRef = React.useRef<number | null>(null);

  const [workspaceState, dispatchWorkspace] = React.useReducer(
    decisionWorkspaceReducer,
    undefined,
    createInitialDecisionWorkspaceState,
  );
  const {
    currentTaskSpec,
    modelContract,
    recommendedModelName,
    recommendedModelDesc,
    workflow,
    isRunning,
    modelTaskStatus,
    modelRunResult,
    modelRunError,
    isAgentRunning,
    agentStatusText,
    agentStatusAnchorId,
    rightPanelMode,
  } = workspaceState;

  const patchWorkspace = React.useCallback(
    (patch: Partial<DecisionWorkspaceState>) => {
      dispatchWorkspace({ type: "patch", patch });
    },
    [],
  );
  // 当前任务需求
  // 当前推荐模型要求

  // 推荐的模型信息
  const [isRecommendedModelFavorited, setIsRecommendedModelFavorited] = useState(false);

  // 扫描数据状态
  const [isScanning, setIsScanning] = useState(false);

  // 用户上传的数据
  const [uploadedData, setUploadedData] = useState<Record<string, File | string | number | null>>({});
  // 转换后的数据
  const [convertedData, setConvertedData] = useState<Record<string, any>>({});

  // 已上传的文件列表（带元数据）
  const [uploadedFiles, setUploadedFiles] = useState<Array<{ name: string; file: File; inputName: string; slotId: string }>>([]);

  // 扫描结果存储
  const [scanResults, setScanResults] = useState<Record<string, any>>({});

  // 扫描结果模态窗口
  const [showScanModal, setShowScanModal] = useState(false);
  const [selectedScanFile, setSelectedScanFile] = useState<string | null>(null);
  const [isAligning, setIsAligning] = useState(false);
  const [alignmentResult, setAlignmentResult] = useState<any | null>(null);

  const isNoGoAlignment =
    !!alignmentResult &&
    (
      alignmentResult.go_no_go === "no-go" ||
      alignmentResult.alignment_status === "mismatch" ||
      alignmentResult.can_run_now === false ||
      (Array.isArray(alignmentResult.blocking_issues) &&
        alignmentResult.blocking_issues.length > 0)
    );

  // 模型运行状态
  const statusCheckIntervalRef = React.useRef<ReturnType<typeof setInterval> | null>(null);
  const isHydratingSessionRef = React.useRef(false);

  // 设置对话列表状态
  const [sessionList, setSessionList] = useState<any[]>([]);
  const [openSessionMenuId, setOpenSessionMenuId] = useState<string | null>(null,);

  const resetWorkspaceForSessionRoute = React.useCallback(() => {
    setMessages([]);
    dispatchWorkspace({ type: "reset" });
    setUploadedData({});
    setUploadedFiles([]);
    setConvertedData({});
    setScanResults({});
    setAlignmentResult(null);
    if (statusCheckIntervalRef.current) {
      clearInterval(statusCheckIntervalRef.current);
      statusCheckIntervalRef.current = null;
    }
  }, []);

  const {
    activeChatId,
    setActiveChatId,
    isManualSwitch,
    navigateToNewChat,
    navigateToSession,
    navigateToAutoCreatedSession,
    clearSessionAndNavigateRoot,
  } = useDecisionSessionRoute({
    onResetForEmptyRoute: resetWorkspaceForSessionRoute,
  });
  const agentRun = useAgentRun(activeChatId);

  React.useEffect(() => {
    const labels: Partial<Record<typeof agentRun.status, string>> = {
      stale: "需求或模型已变化，请重新发送需求创建新 Run",
      waiting_for_input: "请在对话中补充缺失的需求信息",
      waiting_for_data: "请为必填 Slot 上传数据后执行扫描",
      waiting_for_alignment: "数据已就绪，可点击 Align 继续",
      degraded: "流程已完成，但存在非阻塞缺口，请查看建议",
    };
    const label = labels[agentRun.status];
    if (label) dispatchWorkspace({ type: "agent_status", statusText: label });
  }, [agentRun.status]);

  // 定义初始状态或使用重置函数
  const resetToInitialState = (keepSessionId: boolean = false) => {
    resetWorkspaceForSessionRoute();

    if (!keepSessionId) {
      setActiveChatId(null);
      isManualSwitch.current = false;
    }
  };

  const handleCreateNewChat = () => {
    navigateToNewChat();
  };

  // 聊天窗口自动滚动到底部
  const scrollRef = React.useRef<HTMLDivElement>(null);
  React.useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTo({
        top: scrollRef.current.scrollHeight,
        behavior: isHydratingSessionRef.current ? "auto" : "smooth",
      });
    }
  }, [messages]);

  React.useEffect(() => {
    return () => {
      if (copyResetTimerRef.current) {
        window.clearTimeout(copyResetTimerRef.current);
      }
      if (statusCheckIntervalRef.current) {
        clearInterval(statusCheckIntervalRef.current);
      }
    };
  }, []);

  React.useEffect(() => {
    if (!recommendedModelName) {
      setIsRecommendedModelFavorited(false);
      return;
    }

    let cancelled = false;
    isModelFavorited(recommendedModelName)
      .then((favorited: boolean) => {
        if (!cancelled) setIsRecommendedModelFavorited(favorited);
      })
      .catch(() => {
        if (!cancelled) setIsRecommendedModelFavorited(false);
      });

    return () => {
      cancelled = true;
    };
  }, [recommendedModelName]);

  const handleToggleRecommendedModelFavorite = async () => {
    if (!recommendedModelName) return;

    const favorited = await toggleFavoriteModel({
      name: recommendedModelName,
      description: recommendedModelDesc || "",
      source: "ai-recommendation",
    });

    setIsRecommendedModelFavorited(favorited);
    alert(favorited ? "已收藏该推荐模型" : "已取消收藏该推荐模型");
  };

  const copyTextToClipboard = async (text: string) => {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return;
    }

    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.appendChild(textarea);
    textarea.focus();
    textarea.select();

    const success = document.execCommand("copy");
    document.body.removeChild(textarea);

    if (!success) {
      throw new Error("Clipboard unavailable");
    }
  };

  const handleCopyMessage = async (msg: Message) => {
    const text = getMessageCopyText(msg);
    if (!text) return;

    try {
      await copyTextToClipboard(text);
      setCopiedMessageId(msg.id);

      if (copyResetTimerRef.current) {
        window.clearTimeout(copyResetTimerRef.current);
      }

      copyResetTimerRef.current = window.setTimeout(() => {
        setCopiedMessageId(null);
      }, 1500);
    } catch (err) {
      console.error("Copy message failed", err);
      alert("复制失败，请检查浏览器剪贴板权限");
    }
  };

  // 处理对话切换或者初始化
  React.useEffect(() => {
    // 如果没有ID或者是发送消息时自动设置的ID，则不触发历史加载
    if (!activeChatId || !isManualSwitch.current) return;

    isHydratingSessionRef.current = true;
    resetToInitialState(true);

    void agentRun.refresh().then((currentSession) => {
      if (!currentSession) return;
      patchWorkspace({
        recommendedModelName: currentSession.recommendedModel?.name || null,
        recommendedModelDesc: currentSession.recommendedModel?.description || null,
        workflow: currentSession.recommendedModel?.workflow || [],
        currentTaskSpec: currentSession.taskSpec || null,
        modelContract: currentSession.modelContract || null,
      });
      setAlignmentResult(currentSession.alignmentResult || null);
      setScanResults(currentSession.dataProfilesBySlot || {});
    }).catch((error) => console.error("Failed to restore AgentRun", error));

    // 模型输入参数只在当前连续对话流程中保留，不跨会话与刷新恢复。
    setUploadedData({});
    setUploadedFiles([]);
    setConvertedData({});
    setScanResults({});
    setAlignmentResult(null);

    // 调用后端获取历史消息的接口
    authFetch(`${BACK_URL}/chat/sessions/${activeChatId}/messages`)
      .then((res) => res.json())
      .then((data) => {
        if (data.success && Array.isArray(data.data)) {
          const mappedMessages: Message[] = data.data.map(normalizeHistoryMessage);
          setMessages(mappedMessages);
        }
      })
      .catch((err) => {
        console.error("Failed to fetch chat history:", err);
      })
      .finally(() => {
        isHydratingSessionRef.current = false;
      });
  }, [activeChatId]);

  // 初始化获取用户所有的历史对话
  React.useEffect(() => {
    authFetch(`${BACK_URL}/chat/sessions`)
      .then((res) => res.json())
      .then((data) => {
        if (data.success) {
          setSessionList(data.data);
          // // 如果有数据且当前没选中，默认选择第一个
          // if (data.data.length > 0 && !activeChatId) {
          //   setActiveChatId(data.data[data.data.length - 1]._id);
          // }
        }
      });
  }, []);

  // 全局点击后收起会话菜单
  React.useEffect(() => {
    const handleClickOutside = () => setOpenSessionMenuId(null);
    window.addEventListener("click", handleClickOutside);
    return () => window.removeEventListener("click", handleClickOutside);
  }, []);

  // 重命名会话
  const handleRenameSession = async (
    sessionId: string,
    currentTitle: string,
  ) => {
    const newTitle = window.prompt(
      "Rename session",
      currentTitle || "New Chat",
    );
    if (!newTitle || newTitle.trim() === currentTitle) return;

    const title = newTitle.trim();
    const prev = sessionList;
    setSessionList((p) =>
      p.map((s) => (s._id === sessionId ? { ...s, title } : s)),
    );

    try {
      const res = await authFetch(`${BACK_URL}/chat/sessions/${sessionId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
      });
      const data = await res.json();
      if (!data.success) throw new Error("Rename failed");
    } catch (err) {
      console.error("Rename session failed", err);
      setSessionList(prev);
    }
  };

  // 删除会话
  const handleDeleteSession = async (sessionId: string) => {
    const ok = window.confirm("Delete this session?");
    if (!ok) return;

    const prev = sessionList;
    setSessionList((p) => p.filter((s) => s._id !== sessionId));
    if (activeChatId === sessionId) {
      clearSessionAndNavigateRoot();
    }

    try {
      const res = await authFetch(`${BACK_URL}/chat/sessions/${sessionId}`, {
        method: "DELETE",
      });
      const data = await res.json();
      if (!data.success) throw new Error("Delete failed");
    } catch (err) {
      console.error("Delete session failed", err);
      setSessionList(prev);
    }
  };

  const handleSendMessage = async (prompt: string) => {
    let currentSessionId = activeChatId;
    if (!currentSessionId) {
      try {
        const response = await authFetch(`${BACK_URL}/chat/sessions`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: prompt.slice(0, 20) }),
        });
        const body = await response.json();
        if (!body.success || !body.data?._id) throw new Error("Failed to create session");
        currentSessionId = body.data._id;
        navigateToAutoCreatedSession(currentSessionId as string);
        setSessionList((previous) => [body.data, ...previous]);
      } catch (error) {
        console.error("Error creating new session:", error);
        dispatchWorkspace({ type: "agent_error", statusText: "Agent 会话创建失败" });
        return;
      }
    }

    const sessionId = currentSessionId as string;
    const toolMessageId = crypto.randomUUID();
    dispatchWorkspace({ type: "agent_start", statusText: "Agent 正在理解你的问题...", anchorId: toolMessageId });
    dispatchWorkspace({ type: "clear_recommendation" });
    setMessages((previous) => [
      ...previous,
      { id: crypto.randomUUID(), role: "user", content: prompt },
      { id: toolMessageId, role: "AI", type: "tool", content: "", tools: [] },
    ]);

    const titleFor = (kind: string, done = false) => ({
      search_relevant_models: done ? "模型库检索完成" : "正在检索地理模型库...",
      search_most_model: done ? "模型推荐完成" : "正在推荐最合适的模型...",
      get_model_details: done ? "模型工作流详情读取完成" : "正在读取模型工作流详情...",
    } as Record<string, string>)[kind] || (done ? "处理完成" : "正在处理...");

    const syncArtifacts = async () => {
      const response = await authFetch(`${BACK_URL}/chat/sessions/${sessionId}`);
      const body = await response.json();
      const session = body?.data;
      if (!session) return;
      patchWorkspace({
        currentTaskSpec: session.taskSpec || null,
        modelContract: session.modelContract || null,
        recommendedModelName: session.recommendedModel?.name || null,
        recommendedModelDesc: session.recommendedModel?.description || null,
        workflow: session.recommendedModel?.workflow || [],
      });
      setSessionList((previous) => previous.map((item) => item._id === sessionId ? session : item));
    };

    try {
      await agentRun.start(prompt, async (payload) => {
        if (payload.type === "tool_call") {
          dispatchWorkspace({ type: "agent_status", statusText: "Agent 正在调用工具..." });
        } else if (payload.type === "tool_result") {
          dispatchWorkspace({ type: "agent_status", statusText: "Agent 正在整理工具结果..." });
        } else if (payload.type === "token") {
          dispatchWorkspace({ type: "agent_status", statusText: "Agent 正在生成回复..." });
        } else if (payload.type === "artifact_validated") {
          await syncArtifacts();
        } else if (payload.type === "final") {
          await syncArtifacts();
          const status = payload.data?.status;
          const label = status === "waiting_for_input"
            ? "需要补充需求信息"
            : status === "waiting_for_data"
              ? "等待上传数据"
              : status === "stale"
                ? "当前结果已过期"
                : "Agent 已完成";
          dispatchWorkspace({ type: "agent_done", statusText: label });
        }

        setMessages((previous) => {
          if (payload.type === "token") {
            const text = payload.data?.text || "";
            if (!text) return previous;
            const next = [...previous];
            const last = next.at(-1);
            if (last?.role === "AI" && last.type === "text") {
              next[next.length - 1] = { ...last, content: last.content + text, started: true };
            } else {
              next.push({ id: crypto.randomUUID(), role: "AI", type: "text", content: text, started: true });
            }
            return next;
          }
          if (payload.type !== "tool_call" && payload.type !== "tool_result") return previous;
          const kind = getPayloadToolKind(payload);
          if (!kind) return previous;
          const next = [...previous];
          const index = next.findIndex((message) => message.id === toolMessageId);
          if (index < 0) return previous;
          const tools = [...(next[index].tools || [])];
          const existing = tools.findIndex((tool) => tool.kind === kind);
          const tool = {
            id: existing >= 0 ? tools[existing].id : crypto.randomUUID(),
            kind: kind as any,
            status: payload.type === "tool_call" ? "running" as const : "success" as const,
            title: titleFor(kind, payload.type === "tool_result"),
            result: payload.type === "tool_result" ? payload.data?.result : undefined,
          };
          if (existing >= 0) tools[existing] = tool;
          else tools.push(tool);
          next[index] = { ...next[index], tools, started: true };
          return next;
        });
      });
    } catch (error) {
      console.error("AgentRun stream failed", error);
      dispatchWorkspace({ type: "agent_error", statusText: "Agent 运行中断，请重试" });
    }
  };

  // 批量扫描已上传的文件（用于模态窗口）
  const handleBatchScan = async () => {
    if (!activeChatId || !agentRun.runId || uploadedFiles.length === 0) {
      console.error("No session or files to scan");
      return;
    }

    setIsScanning(true);
    setAlignmentResult(null);

    try {
      const uploaded = new Array<any>(uploadedFiles.length);
      let cursor = 0;
      const worker = async () => {
        while (cursor < uploadedFiles.length) {
          const index = cursor++;
          const item = uploadedFiles[index];
          const formData = new FormData();
          formData.append("file", item.file);
          formData.append("sessionId", activeChatId);
          const response = await authFetch(`${BACK_URL}/data/uploadAndConvert`, { method: "POST", body: formData });
          const result = await response.json();
          if (!response.ok || !result.success || !result.fileId) {
            throw new Error(`${item.name} 上传失败`);
          }
          uploaded[index] = result;
          setConvertedData((previous) => ({ ...previous, [item.name]: result }));
        }
      };
      await Promise.all(Array.from({ length: Math.min(3, uploadedFiles.length) }, () => worker()));

      await agentRun.stream(
        `/chat/sessions/${activeChatId}/runs/${agentRun.runId}/data-scan`,
        {
          bindings: uploadedFiles.map((item, index) => ({
            slotId: item.slotId,
            fileId: uploaded[index].fileId,
          })),
        },
        (event) => {
          if (event.type === "error") throw new Error(event.data?.message || "扫描失败");
          if (event.type !== "final" || !event.data?.dataProfilesBySlot) return;
          const profiles = event.data.dataProfilesBySlot;
          const results = Object.fromEntries(uploadedFiles.map((item, index) => [
            `${item.name}-${index}`,
            { tools: [], profile: profiles[item.slotId]?.profile || null },
          ]));
          setScanResults(results);
        },
      );
    } catch (error) {
      console.error("Batch scan error:", error);
    } finally {
      setIsScanning(false);
      // 扫描完成后，自动打开结果模态窗口并选中第一个文件
      if (uploadedFiles.length > 0) {
        setSelectedScanFile(`${uploadedFiles[0].name}-0`);
        setShowScanModal(true);
      }
    }
  };

  // 对齐由用户显式触发，并恢复同一个 AgentRun。
  const handleAlign = async () => {
    if (!activeChatId || !agentRun.runId) {
      console.error("No session to align");
      return;
    }

    setIsAligning(true);
    try {
      let result: any = null;
      await agentRun.stream(
        `/chat/sessions/${activeChatId}/runs/${agentRun.runId}/alignment`,
        { autoTransform: false },
        (event) => {
          if (event.type === "error") throw new Error(event.data?.message || "对齐失败");
          if (event.type === "final") result = event.data?.alignmentResult || null;
        },
      );
      if (!result) throw new Error("Alignment stream ended without result");
      setAlignmentResult(result);
    } catch (error) {
      alert(`对齐失败: ${error instanceof Error ? error.message : "未知错误"}`);
    } finally {
      setIsAligning(false);
    }
  };

  const handleMapping = () => {
    alert("当前为占位按钮：后续将在这里接入后端映射接口，将用户数据转换为模型需求数据。");
  };

  // 更新当前模型输入数据
  const handleInputChange = async(name: string, value: string) => {
    setUploadedData((prev) => ({
      ...prev,
      [name]: value,
    }));

    const scalarContext = Object.fromEntries(
      Object.entries({ ...uploadedData, [name]: value }).filter(([, item]) => !(item instanceof File)),
    );
    const updates = { context: scalarContext };
    // 调用GET接口读取持久化字段，刷新前端状态
      const sessionResponse = await authFetch(
        `${BACK_URL}/chat/sessions/${activeChatId}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(updates),
        }
      );

      if (!sessionResponse.ok) {
        throw new Error(`Fetch session failed with status ${sessionResponse.status}`);
      }

      await sessionResponse.json();
  }

  // 右侧面板滚动引用
  const rightPanelScrollRef = React.useRef<HTMLDivElement>(null);

  // 获取所有需要显示的数据
  const getAllGeoJsonDataForMap = useMemo(() => {
    const allData: any[] = [];

    uploadedFiles.forEach((file) => {
      if (convertedData[file.name]) {
        allData.push({
          name: file.name,
          data: convertedData[file.name],
        });
      }
    });

    return allData;
  }, [uploadedFiles, convertedData]);

  // 用于检查所有输入数据是否已经填写完整
  const isAllInputsFilled = () => {
    const allKeys: string[] = [];
    workflow.forEach((state) => {
      state.events.forEach((event) => {
        event.inputs.forEach((input) => {
          allKeys.push(input.name);
        });
      });
    });

    return (
      allKeys.length > 0 &&
      allKeys.every(
        (key) => uploadedData[key] !== undefined && uploadedData[key] !== null,
      )
    );
  };

  // 轮询获取任务状态
  const pollTaskStatus = async (taskId: string) => {
    try {
      const response = await authFetch(`${BACK_URL}/model/status/${taskId}`);
      const data = await response.json();

      if (!data.success) {
        throw new Error(data.message || "Failed to get task status");
      }

      const statusPayload = data.data;

      // 后端约定：轮询直到 status === "Finished"
      const currentStatus =
        typeof statusPayload === "string"
          ? statusPayload
          : statusPayload?.status ?? "Running";

      if (currentStatus === "Finished") {
        if (statusCheckIntervalRef.current) {
          clearInterval(statusCheckIntervalRef.current);
          statusCheckIntervalRef.current = null;
        }

        // 获取最终结果
        try {
          const resultResponse = await authFetch(`${BACK_URL}/model/result/${taskId}`);
          const resultData = await resultResponse.json();

          if (resultData.success) {
            // 后端约定：输出在 data.result 中（每项包含 url）
            dispatchWorkspace({ type: "run_complete", result: resultData.data ?? null });
          } else {
            throw new Error(resultData.message || "Failed to get result");
          }
        } catch (resultError) {
          console.error("Error fetching result:", resultError);
          dispatchWorkspace({
            type: "run_fail",
            error: resultError instanceof Error ? resultError.message : "Failed to fetch result",
          });
        }
      } else if (currentStatus === "Failed" || currentStatus === "Error") {
        console.error("Task execution failed with status:", currentStatus, "details:", statusPayload);
        if (statusCheckIntervalRef.current) {
          clearInterval(statusCheckIntervalRef.current);
          statusCheckIntervalRef.current = null;
        }
        dispatchWorkspace({ type: "run_fail", error: statusPayload?.error || "Task execution failed" });
      } else {
        // 其余状态继续轮询
        patchWorkspace({ modelTaskStatus: "running" });
      }
    } catch (error) {
      console.error("Error polling task status:", error);
      dispatchWorkspace({
        type: "run_fail",
        error: error instanceof Error ? error.message : "Failed to check task status",
      });
      if (statusCheckIntervalRef.current) {
        clearInterval(statusCheckIntervalRef.current);
        statusCheckIntervalRef.current = null;
      }
    }
  };

  // 运行模型：发布任务，然后轮询状态直到完成
  const handleRun = async () => {
    dispatchWorkspace({ type: "run_start" });

    // 自动滚动右侧面板到顶部，显示执行状态
    if (rightPanelScrollRef.current) {
      setTimeout(() => {
        rightPanelScrollRef.current?.scrollTo({ top: 0, behavior: 'smooth' });
      }, 0);
    }

    const formData = new FormData();

    // 构造基础信息
    const modelRunInfo = {
      modelName: recommendedModelName,
      workflow: workflow,
    };
    formData.append("info", JSON.stringify(modelRunInfo));

    // 构造输入数据
    workflow.forEach((state) => {
      state.events.forEach((event) => {
        event.inputs.forEach((input) => {
          const value = uploadedData[input.name];
          if (value !== undefined && value !== null) {
            // 使用state@@@event@@@key方便后端拆解映射
            const fieldKey = `${state.stateName}@@@${event.eventName}@@@${input.name}@@@${input.type}`;

            if (value instanceof File) {
              formData.append(fieldKey, value);
            } else {
              formData.append(fieldKey, value.toString());
            }
          }
        });
      });
    });

    try {
      const response = await authFetch(`${BACK_URL}/model/run`, {
        method: "POST",
        body: formData,
      });

      const responseData = await response.json();
      if (!response.ok) {
        throw new Error(responseData?.message || `Request failed: ${response.status}`);
      }

      const taskId = responseData.data?.taskId;
      if (!taskId) {
        throw new Error("No taskId returned from backend");
      }

      dispatchWorkspace({ type: "run_task_created", taskId });

      // 先立即检查一次，避免已经完成但UI还在等待
      pollTaskStatus(taskId);

      // 开始轮询任务状态（每2秒检查一次）
      if (statusCheckIntervalRef.current) {
        clearInterval(statusCheckIntervalRef.current);
      }
      statusCheckIntervalRef.current = setInterval(() => {
        pollTaskStatus(taskId);
      }, 2000);
    } catch (error) {
      console.error("Error running model:", error);
      const errorMessage = error instanceof Error ? error.message : "Task publish failed, please retry.";
      dispatchWorkspace({ type: "run_fail", error: errorMessage });

    }
  };

  return (
    <div className="flex flex-1 h-[calc(100vh-64px)] overflow-hidden bg-white">
      {/* ------------------------------- Left Sidebar ------------------------------- */}
      <aside className="w-72 bg-gray-900 text-white flex flex-col p-3">
        <div className="mb-5 space-y-2">
          <button
            className="w-full py-2 px-2 rounded-lg flex items-center gap-2 hover:bg-gray-700 transition"
            onClick={handleCreateNewChat}
          >
            <SquarePen size={20} />
            <span className="text-base">New Chat</span>
          </button>

          <button className="w-full py-2 px-2 rounded-lg flex items-center gap-2 hover:bg-gray-700 transition">
            <Search size={20} />
            <span className="text-base">Search Chats</span>
          </button>
        </div>

        <h3 className="font-bold text-base text-gray-200 mb-2 px-2">
          Historical Records
        </h3>
        <div
          className="flex-1 overflow-y-auto space-y-2 pr-1
          [scrollbar-color:transparent_transparent] hover:[scrollbar-color:#4b5563_transparent] [&::-webkit-scrollbar]:w-2 [&::-webkit-scrollbar-track]:bg-gray-800 [&::-webkit-scrollbar-thumb]:rounded-full hover:[&::-webkit-scrollbar-thumb]:bg-gray-400"
        >
          {sessionList.map((session) => {
            const isActive = activeChatId === session._id;
            const isMenuOpen = openSessionMenuId === session._id;

            return (
              <div
                key={session._id}
                className={`group relative w-full flex items-center gap-2 p-2 rounded-lg transition ${
                  isActive
                    ? "bg-gray-100/50 text-white"
                    : "hover:bg-gray-700 text-white"
                }`}
              >
                <button
                  className="flex-1 text-left truncate"
                  onClick={() => {
                    navigateToSession(session._id);
                    setOpenSessionMenuId(null);
                  }}
                >
                  <div className="text-base truncate w-full">
                    {session.title || "新对话"}
                  </div>
                </button>

                <button
                  className={`p-1 rounded hover:bg-gray-700 text-gray-300 opacity-0 group-hover:opacity-100 transition-opacity ${
                    isMenuOpen ? "opacity-100" : ""
                  }`}
                  onClick={(e) => {
                    e.stopPropagation();
                    setOpenSessionMenuId((prev) =>
                      prev === session._id ? null : session._id,
                    );
                  }}
                >
                  <MoreVertical size={16} />
                </button>

                {isMenuOpen && (
                  <div className="absolute right-2 top-11 z-10 bg-gray-900 text-sm text-white rounded-md shadow-lg border border-gray-700 min-w-[140px]">
                    <button
                      className="w-full text-left px-3 py-2 hover:bg-gray-800"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleRenameSession(
                          session._id,
                          session.title || "新对话",
                        );
                        setOpenSessionMenuId(null);
                      }}
                    >
                      重命名
                    </button>
                    <button
                      className="w-full text-left px-3 py-2 hover:bg-gray-800 text-red-300"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDeleteSession(session._id);
                        setOpenSessionMenuId(null);
                      }}
                    >
                      删除
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </aside>

      <ChatPanel
        messages={messages}
        scrollRef={scrollRef}
        copiedMessageId={copiedMessageId}
        isAgentRunning={isAgentRunning}
        agentStatusAnchorId={agentStatusAnchorId}
        agentStatusText={agentStatusText}
        onCopyMessage={handleCopyMessage}
        onSendMessage={handleSendMessage}
      />

      {/* ------------------------------- Right InputSlots + Result Panel ------------------------------- */}
      {/* Now, LLM don't recommend any model —— recommendedModelName: false; isRunning: false */}
      <AnimatePresence>
        {(recommendedModelName || currentTaskSpec) && (
          <motion.section
            initial={{ opacity: 0, x: 80 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: 80 }}
            transition={{ duration: 0.45, ease: "easeOut" }}
            className="flex-none w-full md:w-[45%] lg:w-[40%] min-w-[320px] max-w-[750px] flex flex-col overflow-y-auto
            [scrollbar-width:thin] [scrollbar-color:#e5e7eb_transparent]
            [&::-webkit-scrollbar]:w-1
            [&::-webkit-scrollbar-track]:bg-transparent
            [&::-webkit-scrollbar-thumb]:bg-gray-200/50
            hover:[&::-webkit-scrollbar-thumb]:bg-gray-300/60
            [&::-webkit-scrollbar-thumb]:rounded-full"
          >
            <div
              className="flex-1 overflow-y-auto p-5 custom-scrollbar"
              ref={rightPanelScrollRef}
            >
              {currentTaskSpec && (
                <div className="mb-8">
                  <TaskSpecCard data={currentTaskSpec} />
                </div>
              )}

              {recommendedModelName && (
                <div className="mb-5 rounded-xl border border-slate-200 bg-slate-50 p-2">
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2 text-sm text-slate-600">
                      <Columns2 size={14} />
                      <span>面板视图</span>
                    </div>
                    {rightPanelMode === "execution" ? (
                      <button
                        onClick={() => patchWorkspace({ rightPanelMode: "form" })}
                        className="px-3 py-1.5 rounded-md text-sm bg-blue-600 hover:bg-blue-700 text-white disabled:bg-gray-200 disabled:text-gray-500 transition"
                      >
                        查看输入表单
                      </button>
                    ) : (
                      <button
                        onClick={() => patchWorkspace({ rightPanelMode: "execution" })}
                        disabled={
                          modelTaskStatus === "idle" &&
                          !modelRunResult &&
                          !modelRunError
                        }
                        className="px-3 py-1.5 rounded-md text-sm bg-blue-600 hover:bg-blue-700 text-white disabled:bg-gray-200 disabled:text-gray-500 transition"
                      >
                        查看模型执行
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* 运行态/结果态：直接显示模型执行状态和结果 */}
              {recommendedModelName && rightPanelMode === "execution" && (
                <div className="space-y-3">
                  <div className="flex items-center space-x-2 mb-1">
                    <Activity size={20} className="text-blue-800" />
                    <h3 className="text-2xl text-blue-800 font-bold">
                      Model execution
                    </h3>
                  </div>
                  <div className="h-px w-full ml-1 mb-3 bg-linear-to-r from-blue-800 via-blue-500 to-transparent"></div>

                  <div className="flex-1 overflow-y-auto pr-2">
                    <ModelExecuteProcess
                      isRunning={isRunning || modelTaskStatus === "running"}
                      taskStatus={modelTaskStatus}
                      result={modelRunResult}
                      error={modelRunError}
                      modelName={recommendedModelName}
                      workflow={workflow}
                    />
                  </div>
                </div>
              )}

              {/* 输入态：显示输入表单和 Run 按钮 */}
              {recommendedModelName && rightPanelMode === "form" && (
                <div className="flex-1 custom-scrollbar mb-8">
                  <div className="mb-4">
                    <div className="flex items-center space-x-2 mb-1">
                      <Sparkles size={20} className="text-blue-800" />
                      <h3 className="text-2xl text-blue-800 font-bold">
                        Model recommendation
                      </h3>
                    </div>
                    <div className="h-px w-full ml-1 mb-3 bg-linear-to-r from-blue-800 via-blue-500 to-transparent"></div>

                    <div className="flex items-center justify-between gap-3">
                      <p className="text-xl text-blue-800 font-extrabold">
                        {recommendedModelName}
                      </p>
                      <button
                        type="button"
                        onClick={handleToggleRecommendedModelFavorite}
                        className={`inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-semibold transition-colors ${
                          isRecommendedModelFavorited
                            ? "border-rose-300 bg-rose-50 text-rose-600"
                            : "border-blue-200 bg-white text-blue-700 hover:bg-blue-50"
                        }`}
                      >
                        <Heart
                          size={14}
                          className={
                            isRecommendedModelFavorited
                              ? "fill-rose-500 text-rose-500"
                              : "text-blue-700"
                          }
                        />
                        {isRecommendedModelFavorited ? "已收藏" : "收藏模型"}
                      </button>
                    </div>
                    <p className="text-sm text-gray-600 mt-1">
                      {recommendedModelDesc}
                    </p>
                  </div>

                  <div className="flex-1 space-y-6 mb-5">
                    {workflow.map((state, sIdx) => (
                      <div
                        key={`state-${state.stateName}-${sIdx}`}
                        className="relative ml-2 pl-4 pb-2 border-l-2 border-blue-200"
                      >
                        {/* state层 */}
                        <div className="absolute -left-[9px] top-0 w-4 h-4 rounded-full bg-blue-500 border-2 border-white" />
                        <div className="mb-3">
                          <h4 className="text-xl font-bold text-black">
                            {state.stateName}
                          </h4>
                          {state.stateDescription && (
                            <p className="text-sm text-gray-500">
                              {state.stateDescription}
                            </p>
                          )}
                        </div>

                        {/* event层 */}
                        <div className="space-y-3">
                          {state.events.map((event, eIdx) => (
                            <div
                              key={`event-${state.stateName}-${event.eventName}-${eIdx}`}
                              className="bg-white p-3 rounded-lg border border-gray-100 shadow-sm hover:border-blue-200 hover:shadow-md transition-all duration-200"
                            >
                              <div className="mb-2 flex items-center gap-2">
                                <div className="w-1 h-3 bg-blue-400 rounded-full" />
                                <h5 className="text-lg font-semibold text-gray-800">
                                  {event.eventName}
                                </h5>
                              </div>
                              <div>
                                {event.eventDescription && (
                                  <p className="w-full mb-2 text-sm leading-relaxed line-clamp-1 text-gray-500">
                                    {event.eventDescription}
                                  </p>
                                )}
                              </div>

                              {/* input层 */}
                              <div className="space-y-3">
                                {event.inputs.map((input, iIdx) => {
                                  const value = uploadedData[input.name];
                                  const normalizedInputType = input.type.toLowerCase();
                                  const isFile = ["file", "raster", "vector", "table", "timeseries", "netcdf"]
                                    .some((marker) => normalizedInputType.includes(marker));

                                  const contractItems = Array.isArray(modelContract)
                                    ? modelContract
                                    : modelContract?.Required_slots || [];
                                  const specificContract = contractItems.find(
                                    (candidate: ModelContractItem & Record<string, any>) =>
                                      candidate.State_name === state.stateName &&
                                      candidate.Event_name === event.eventName &&
                                      candidate.Input_index === iIdx,
                                  ) || contractItems.find(
                                    (candidate: ModelContractItem) =>
                                      (candidate.Input_name || candidate.slot_name) === input.name,
                                  );

                                  return (
                                    <div
                                      key={`input-${state.stateName}-${event.eventName}-${input.name}-${iIdx}`}
                                      className="group relative flex flex-col gap-1 p-2 rounded-lg transition-colors border border-transparent"
                                    >
                                      <div className="flex items-center justify-between">
                                        <div className="flex items-center gap-2">
                                          <span className="text-sm font-bold text-gray-700 flex items-center gap-1">
                                            {input.name}
                                            <span className="relative inline-flex items-center group/info">
                                              <Info
                                                size={12}
                                                className="text-gray-400 transition-colors group-hover/info:text-blue-500"
                                              />
                                              {specificContract && (
                                                <div className="invisible opacity-0 group-hover/info:visible group-hover/info:opacity-100 absolute left-full top-1/2 -translate-y-1/2 ml-4 z-100 transition-all duration-200 -translate-x-2 group-hover/info:translate-x-0 group-focus-within/info:translate-x-0">
                                                  <RequirementTooltip
                                                    contract={specificContract}
                                                  />
                                                </div>
                                              )}
                                            </span>
                                          </span>
                                        </div>
                                      </div>
                                      <div className="flex items-center gap-2">
                                        {isFile ? (
                                          <div className="flex items-center gap-2 w-full">
                                            <label
                                              className={`shrink-0 cursor-pointer flex justify-center items-center h-8 px-3 border rounded-md text-sm transition-all
                                              ${value ? "bg-green-50 hover:bg-green-100 text-green-600 border-green-600" : "bg-gray-100 hover:bg-blue-50 text-blue-600 border-blue-300 border-dashed"}`}
                                            >
                                              {value
                                                ? "Reupload"
                                                : "Select File"}
                                              <input
                                                type="file"
                                                className="hidden"
                                                onChange={(e) => {
                                                  const file =
                                                    e.target.files?.[0];
                                                  if (file) {
                                                    setUploadedData((p) => ({
                                                      ...p,
                                                      [input.name]:
                                                        e.target.files?.[0] ||
                                                        null,
                                                    }));

                                                    const slotId = (specificContract as any)?.Slot_id;
                                                    if (!slotId) {
                                                      alert("当前输入缺少稳定 Slot ID，请重新生成模型契约");
                                                      return;
                                                    }
                                                    setUploadedFiles((prev) => [
                                                      ...prev.filter(
                                                        (f) => f.slotId !== slotId,
                                                      ),
                                                      {
                                                        name: file.name,
                                                        file,
                                                        inputName: input.name,
                                                        slotId,
                                                      },
                                                    ]);

                                                    // 清理所有扫描结果（重新上传会使旧的扫描结果失效）
                                                    setScanResults({});
                                                    // 清理对齐结果
                                                    setAlignmentResult(null);
                                                  }
                                                }}
                                              />
                                            </label>
                                            <span
                                              className={`text-xs truncate transition-colors ${
                                                value instanceof File
                                                  ? "text-green-600 italic"
                                                  : "text-gray-400"
                                              }`}
                                            >
                                              {value instanceof File
                                                ? `"${value.name}" has been successfully uploaded!`
                                                : "No data detected!"}
                                            </span>
                                          </div>
                                        ) : (
                                          <input
                                            className="w-full text-sm border-b border-gray-200 focus:border-blue-500 outline-none py-1 transition-colors text-black"
                                            placeholder="Please enter the input data..."
                                            value={
                                              typeof value === "string" ||
                                              typeof value === "number"
                                                ? String(value)
                                                : ""
                                            }
                                            onChange={(e) => {
                                              const nextValue = e.target.value;
                                              setUploadedData((p) => ({
                                                ...p,
                                                [input.name]: nextValue,
                                              }));
                                            }}
                                            onBlur={(e) => {
                                              handleInputChange(
                                                input.name,
                                                e.target.value,
                                              );
                                            }}
                                          />
                                        )}
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-3">
                    {/* 扫描按钮 */}
                    <button
                      disabled={uploadedFiles.length === 0 || isScanning}
                      onClick={handleBatchScan}
                      className="w-full py-3 bg-linear-to-r from-blue-600 to-cyan-600 hover:from-blue-700 hover:to-cyan-700 text-white rounded-xl font-semibold shadow-md disabled:from-gray-300 disabled:to-gray-300 disabled:text-gray-500 disabled:shadow-none transition-all flex items-center justify-center gap-2 text-sm"
                    >
                      <ScanSearch size={16} />
                      {isScanning
                        ? "Scanning..."
                        : `Scan (${uploadedFiles.length})`}
                    </button>

                    <button
                      disabled={!isAllInputsFilled()}
                      onClick={handleRun}
                      className="w-full py-3 bg-linear-to-r from-green-600 to-emerald-600 hover:from-green-700 hover:to-emerald-700 text-white rounded-xl font-semibold shadow-md disabled:from-gray-300 disabled:to-gray-300 disabled:text-gray-500 disabled:shadow-none transition-all flex items-center justify-center gap-2 text-sm"
                    >
                      <Play size={16} />
                      Run
                    </button>
                  </div>
                </div>
              )}
            </div>
          </motion.section>
        )}
      </AnimatePresence>

      <DataScanModal
        open={showScanModal}
        uploadedFiles={uploadedFiles}
        geoJsonDataForMap={getAllGeoJsonDataForMap}
        scanResults={scanResults}
        selectedScanFile={selectedScanFile}
        isScanning={isScanning}
        activeChatId={activeChatId}
        isAligning={isAligning}
        alignmentResult={alignmentResult}
        isNoGoAlignment={isNoGoAlignment}
        onClose={() => setShowScanModal(false)}
        onSelectScanFile={setSelectedScanFile}
        onAlign={handleAlign}
        onMapping={handleMapping}
      />
    </div>
  );
}
