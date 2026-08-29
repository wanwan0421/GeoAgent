import type { Dispatch, SetStateAction } from "react";
import type { Message, SimulationPlan, SimulationPlanSectionId, ToolEvent } from "../types";
import { createInitialSimulationPlan } from "./simulationPlan";

export type WorkbenchSectionId = Exclude<SimulationPlanSectionId, "parameters">;

export type WorkbenchState = {
  activeChatId: string | null;
  plan: SimulationPlan;
  runtimeFiles: Record<string, File>;
  messages: Message[];
  isChatOpen: boolean;
  activeSection: WorkbenchSectionId;
  isAgentRunning: boolean;
  agentStatusText: string;
  agentStatusAnchorId: string | null;
};

type WorkbenchAction =
  | { type: "set_session"; sessionId: string | null }
  | { type: "hydrate_session"; plan: SimulationPlan; messages: Message[] }
  | { type: "new_plan" }
  | { type: "load_history"; plan: SimulationPlan; messages: Message[]; sessionId: string | null }
  | { type: "update_plan"; updater: (current: SimulationPlan) => SimulationPlan }
  | { type: "set_runtime_files"; updater: SetStateAction<Record<string, File>> }
  | { type: "set_chat_open"; open: boolean | ((current: boolean) => boolean) }
  | { type: "set_active_section"; section: WorkbenchSectionId }
  | { type: "agent_start"; statusText: string }
  | { type: "agent_message_anchor"; userMessageId: string; anchorMessageId: string; prompt: string }
  | { type: "agent_status"; statusText: string }
  | { type: "agent_tool_call"; kind: ToolEvent["kind"]; title: string }
  | {
      type: "agent_tool_result";
      kind: ToolEvent["kind"];
      title: string;
      result: unknown;
      status: "success" | "error";
    }
  | { type: "agent_done"; statusText: string }
  | { type: "agent_error"; statusText: string }
  | { type: "append_ai_token"; text: string };

const DEFAULT_AGENT_STATUS = "Agent 待命";

const mergeToolAndAnswerMessages = (messages: Message[]): Message[] => {
  const merged: Message[] = [];
  for (const message of messages) {
    const previous = merged[merged.length - 1];
    if (
      message.role === "AI" &&
      message.content?.trim() &&
      !message.tools?.length &&
      previous?.role === "AI" &&
      previous.tools?.length &&
      !previous.content?.trim()
    ) {
      merged[merged.length - 1] = {
        ...previous,
        content: message.content,
        started: previous.started || message.started,
      };
      continue;
    }
    merged.push(message);
  }
  return merged;
};

export const createInitialWorkbenchState = (): WorkbenchState => ({
  activeChatId: null,
  plan: createInitialSimulationPlan(),
  runtimeFiles: {},
  messages: [],
  isChatOpen: true,
  activeSection: "goal",
  isAgentRunning: false,
  agentStatusText: DEFAULT_AGENT_STATUS,
  agentStatusAnchorId: null,
});

export const workbenchReducer = (
  state: WorkbenchState,
  action: WorkbenchAction,
): WorkbenchState => {
  switch (action.type) {
    case "set_session":
      return { ...state, activeChatId: action.sessionId };

    case "hydrate_session":
      return {
        ...state,
        plan: action.plan,
        messages: mergeToolAndAnswerMessages(action.messages),
      };

    case "new_plan":
      return {
        ...state,
        activeChatId: null,
        plan: createInitialSimulationPlan(),
        runtimeFiles: {},
        messages: [],
        activeSection: "goal",
        isAgentRunning: false,
        agentStatusText: DEFAULT_AGENT_STATUS,
        agentStatusAnchorId: null,
      };

    case "load_history":
      return {
        ...state,
        activeChatId: action.sessionId,
        plan: action.plan,
        messages: mergeToolAndAnswerMessages(action.messages),
        runtimeFiles: {},
        activeSection: "goal",
        isAgentRunning: false,
        agentStatusText: DEFAULT_AGENT_STATUS,
        agentStatusAnchorId: null,
      };

    case "update_plan":
      return {
        ...state,
        plan: stampPlan(action.updater(state.plan)),
      };

    case "set_runtime_files": {
      const nextRuntimeFiles =
        typeof action.updater === "function"
          ? action.updater(state.runtimeFiles)
          : action.updater;
      return {
        ...state,
        runtimeFiles: nextRuntimeFiles,
      };
    }

    case "set_chat_open": {
      const nextOpen =
        typeof action.open === "function" ? action.open(state.isChatOpen) : action.open;
      return { ...state, isChatOpen: nextOpen };
    }

    case "set_active_section":
      return { ...state, activeSection: action.section };

    case "agent_start":
      return {
        ...state,
        isChatOpen: true,
        isAgentRunning: true,
        agentStatusText: action.statusText,
      };

    case "agent_message_anchor":
      return {
        ...state,
        agentStatusAnchorId: action.anchorMessageId,
        messages: [
          ...state.messages,
          { id: action.userMessageId, role: "user", content: action.prompt },
          { id: action.anchorMessageId, role: "AI", type: "tool", content: "", tools: [] },
        ],
      };

    case "agent_status":
      return {
        ...state,
        agentStatusText: action.statusText,
      };

    case "agent_tool_call": {
      if (!state.agentStatusAnchorId) return state;
      const messages = state.messages.map((message) => {
        if (message.id !== state.agentStatusAnchorId) return message;
        const tools = [...(message.tools || [])];
        const existingIndex = tools.findIndex((tool) => tool.kind === action.kind);
        const event: ToolEvent = {
          id: existingIndex >= 0 ? tools[existingIndex].id : crypto.randomUUID(),
          kind: action.kind,
          status: "running",
          title: action.title,
          result: existingIndex >= 0 ? tools[existingIndex].result : undefined,
        };
        if (existingIndex >= 0) {
          tools[existingIndex] = event;
        } else {
          tools.push(event);
        }
        return { ...message, tools, started: true };
      });
      return { ...state, messages };
    }

    case "agent_tool_result": {
      if (!state.agentStatusAnchorId) return state;
      const messages = state.messages.map((message) => {
        if (message.id !== state.agentStatusAnchorId) return message;
        const tools = [...(message.tools || [])];
        const existingIndex = tools.findIndex((tool) => tool.kind === action.kind);
        const event: ToolEvent = {
          id: existingIndex >= 0 ? tools[existingIndex].id : crypto.randomUUID(),
          kind: action.kind,
          status: action.status,
          title: action.title,
          result: action.result,
        };
        if (existingIndex >= 0) {
          tools[existingIndex] = event;
        } else {
          tools.push(event);
        }
        return { ...message, tools, started: true };
      });
      return { ...state, messages };
    }

    case "agent_done":
      return {
        ...state,
        messages: state.messages.filter((message) => {
          if (message.id !== state.agentStatusAnchorId) return true;
          return Boolean(
            message.content?.trim() ||
            message.tools?.length ||
            message.profile,
          );
        }),
        isAgentRunning: false,
        agentStatusText: action.statusText,
        agentStatusAnchorId: null,
      };

    case "agent_error": {
      const messages = state.agentStatusAnchorId
        ? state.messages.map((message) =>
            message.id === state.agentStatusAnchorId &&
            !message.content?.trim() &&
            !message.tools?.length
              ? {
                  ...message,
                  type: "text" as const,
                  content: action.statusText,
                  started: true,
                }
              : message,
          )
        : state.messages;
      return {
        ...state,
        messages,
        isAgentRunning: false,
        agentStatusText: action.statusText,
        agentStatusAnchorId: null,
      };
    }

    case "append_ai_token": {
      if (!action.text) return state;
      const nextMessages = [...state.messages];
      const anchorIndex = state.agentStatusAnchorId
        ? nextMessages.findIndex((message) => message.id === state.agentStatusAnchorId)
        : -1;

      if (anchorIndex >= 0) {
        const anchor = nextMessages[anchorIndex];
        nextMessages[anchorIndex] = {
          ...anchor,
          type: anchor.tools?.length ? "tool" : "text",
          content: `${anchor.content || ""}${action.text}`,
          started: true,
        };
        return { ...state, messages: nextMessages };
      }

      const last = nextMessages[nextMessages.length - 1];

      if (last && last.role === "AI" && last.type === "text") {
        nextMessages[nextMessages.length - 1] = {
          ...last,
          content: last.content + action.text,
          started: true,
        };
      } else {
        nextMessages.push({
          id: crypto.randomUUID(),
          role: "AI",
          type: "text",
          content: action.text,
          started: true,
        });
      }

      return {
        ...state,
        messages: nextMessages,
      };
    }

    default:
      return state;
  }
};

export type RuntimeFilesSetter = Dispatch<SetStateAction<Record<string, File>>>;

const stampPlan = (plan: SimulationPlan): SimulationPlan => ({
  ...plan,
  updatedAt: new Date().toISOString(),
});
