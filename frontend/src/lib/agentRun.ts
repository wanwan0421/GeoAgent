import * as React from "react";

const BACK_URL = import.meta.env.VITE_BACK_URL;
const MAX_RECONNECT_ATTEMPTS = 8;
const MAX_RECONNECT_DELAY_MS = 15_000;

export type AgentRunStatus =
  | "idle"
  | "pending"
  | "running"
  | "waiting_for_input"
  | "waiting_for_data"
  | "waiting_for_alignment"
  | "succeeded"
  | "degraded"
  | "failed"
  | "cancelled"
  | "stale";

export type AgentRunEvent = {
  contractVersion: 1;
  type: string;
  runId: string;
  stage: string;
  seq: number;
  timestamp: string;
  data?: any;
};

export type AgentRunUsage = {
  llm_calls: number;
  embedding_calls: number;
  reported_calls: number;
  unreported_calls: number;
  priced_calls: number;
  unpriced_calls: number;
  tool_calls: number;
  input_tokens: number;
  output_tokens: number;
  cached_tokens: number;
  cost: number;
  currency: string;
};

class HttpResponseError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

class EventHandlerError extends Error {
  readonly cause: unknown;

  constructor(cause: unknown) {
    super(cause instanceof Error ? cause.message : "AgentRun event handler failed");
    this.cause = cause;
  }
}

function cursorKey(runId: string): string {
  return `geoagent:agent-run:${runId}:seq`;
}

function readCursor(runId: string): number {
  try {
    const value = Number(window.localStorage.getItem(cursorKey(runId)) || 0);
    return Number.isSafeInteger(value) && value >= 0 ? value : 0;
  } catch {
    return 0;
  }
}

function writeCursor(runId: string, seq: number): void {
  try {
    window.localStorage.setItem(cursorKey(runId), String(seq));
  } catch {
    // A disabled/full localStorage only removes cross-page replay; in-memory replay still works.
  }
}

function resetCursor(runId: string): void {
  try {
    window.localStorage.removeItem(cursorKey(runId));
  } catch {
    // Ignore unavailable localStorage.
  }
}

async function errorMessage(response: Response): Promise<string> {
  const raw = await response.text().catch(() => "");
  if (!raw) return `Request failed: ${response.status}`;
  try {
    const parsed = JSON.parse(raw);
    return String(parsed?.message || parsed?.error || raw);
  } catch {
    return raw;
  }
}

async function postJson(url: string, body: unknown, signal?: AbortSignal): Promise<any> {
  const response = await fetch(url, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(body ?? {}),
    signal,
  });
  if (!response.ok) {
    throw new HttpResponseError(await errorMessage(response), response.status);
  }
  return response.json();
}

async function consumeSse(
  response: Response,
  onEvent: (event: AgentRunEvent) => void | Promise<void>,
): Promise<boolean> {
  if (!response.body) return false;
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let terminal = false;

  const consumeBlock = async (block: string) => {
    const data = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data) return;
    const event = JSON.parse(data) as AgentRunEvent;
    if (event.type === "final" || event.type === "error") terminal = true;
    try {
      await onEvent(event);
    } catch (error) {
      throw new EventHandlerError(error);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      buffer += decoder.decode();
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    while (true) {
      const match = /\r?\n\r?\n/.exec(buffer);
      if (!match || match.index === undefined) break;
      const block = buffer.slice(0, match.index);
      buffer = buffer.slice(match.index + match[0].length);
      await consumeBlock(block);
    }
  }
  if (buffer.trim()) await consumeBlock(buffer);
  return terminal;
}

function reconnectDelay(attempt: number): number {
  return Math.min(1_000 * 2 ** Math.max(attempt - 1, 0), MAX_RECONNECT_DELAY_MS);
}

function waitForRetry(delay: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = window.setTimeout(resolve, delay);
    signal?.addEventListener("abort", () => {
      window.clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    }, { once: true });
  });
}

export async function subscribeRunEvents(
  sessionId: string,
  runId: string,
  onEvent: (event: AgentRunEvent) => void | Promise<void>,
  signal?: AbortSignal,
): Promise<void> {
  let cursor = readCursor(runId);
  let reconnectAttempts = 0;

  while (!signal?.aborted) {
    try {
      const response = await fetch(
        `${BACK_URL}/chat/sessions/${sessionId}/runs/${runId}/events/stream?afterSeq=${cursor}`,
        {
          method: "GET",
          credentials: "include",
          headers: { Accept: "text/event-stream" },
          signal,
        },
      );
      if (!response.ok) {
        throw new HttpResponseError(await errorMessage(response), response.status);
      }
      const terminal = await consumeSse(response, async (event) => {
        const seq = Number(event.seq);
        if (!Number.isSafeInteger(seq) || seq <= cursor) return;
        await onEvent(event);
        cursor = seq;
        writeCursor(runId, cursor);
        reconnectAttempts = 0;
      });
      if (terminal) return;
    } catch (error) {
      if (signal?.aborted || (error instanceof DOMException && error.name === "AbortError")) throw error;
      if (error instanceof EventHandlerError) throw error.cause;
      if (error instanceof HttpResponseError && error.status >= 400 && error.status < 500) throw error;
    }

    reconnectAttempts += 1;
    if (reconnectAttempts > MAX_RECONNECT_ATTEMPTS) {
      throw new Error(`AgentRun event stream could not reconnect after ${MAX_RECONNECT_ATTEMPTS} attempts`);
    }
    await waitForRetry(reconnectDelay(reconnectAttempts), signal);
  }
}

export async function postSse(
  url: string,
  body: unknown,
  onEvent: (event: AgentRunEvent) => void | Promise<void>,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(url, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body ?? {}),
    signal,
  });
  if (!response.ok) throw new HttpResponseError(await errorMessage(response), response.status);
  if (!(await consumeSse(response, onEvent))) {
    throw new Error("AgentRun stream ended before a terminal event");
  }
}

type RunView = {
  runId: string | null;
  status: AgentRunStatus;
  stage: string;
  slotStates: Record<string, string>;
  usage: AgentRunUsage | null;
  error: string | null;
};

const initialView: RunView = {
  runId: null,
  status: "idle",
  stage: "",
  slotStates: {},
  usage: null,
  error: null,
};

export function useAgentRun(sessionId: string | null) {
  const [view, setView] = React.useState<RunView>(initialView);
  const runIdRef = React.useRef<string | null>(null);
  const statusRef = React.useRef<AgentRunStatus>("idle");
  const subscriptionRef = React.useRef<AbortController | null>(null);

  const accept = React.useCallback((event: AgentRunEvent) => {
    runIdRef.current = event.runId || runIdRef.current;
    setView((current) => {
      const next = {
        ...current,
        runId: event.runId || current.runId,
        stage: event.stage || current.stage,
      };
      const status = event.data?.status as AgentRunStatus | undefined;
      if (status) {
        next.status = status;
        statusRef.current = status;
      }
      if (event.type === "slot_started" && event.data?.slotId) {
        next.slotStates = { ...current.slotStates, [event.data.slotId]: "running" };
      }
      if (event.type === "slot_completed" && event.data?.slotId) {
        next.slotStates = { ...current.slotStates, [event.data.slotId]: event.data.status };
      }
      if (event.type === "error") {
        next.status = "failed";
        statusRef.current = "failed";
        next.error = event.data?.message || "AgentRun failed";
      }
      if (event.data?.usage) next.usage = event.data.usage;
      return next;
    });
  }, []);

  const refresh = React.useCallback(async (targetSessionId = sessionId) => {
    if (!targetSessionId) {
      runIdRef.current = null;
      statusRef.current = "idle";
      setView(initialView);
      return null;
    }
    const sessionResponse = await fetch(`${BACK_URL}/chat/sessions/${targetSessionId}`, { credentials: "include" });
    const sessionBody = await sessionResponse.json();
    const session = sessionBody?.data;
    if (!session?.activeRunId) {
      runIdRef.current = null;
      statusRef.current = "idle";
      setView(initialView);
      return session;
    }
    const runResponse = await fetch(
      `${BACK_URL}/chat/sessions/${targetSessionId}/runs/${session.activeRunId}`,
      { credentials: "include" },
    );
    if (runResponse.ok) {
      const data = await runResponse.json();
      const run = data?.run;
      const slots = Array.isArray(data?.slots) ? data.slots : [];
      runIdRef.current = run?._id || session.activeRunId;
      statusRef.current = run?.status || "idle";
      setView({
        runId: runIdRef.current,
        status: run?.status || "idle",
        stage: run?.stage || session.workflowStage || "",
        slotStates: Object.fromEntries(slots.map((slot: any) => [slot.slot_id, slot.status])),
        usage: run?.usage || null,
        error: run?.error?.message || null,
      });
    }
    return session;
  }, [sessionId]);

  const subscribe = React.useCallback(async (
    runId: string,
    onEvent?: (event: AgentRunEvent) => void | Promise<void>,
    targetSessionId = sessionId,
  ) => {
    if (!targetSessionId) throw new Error("Session is required");
    subscriptionRef.current?.abort();
    const controller = new AbortController();
    subscriptionRef.current = controller;
    try {
      await subscribeRunEvents(targetSessionId, runId, async (event) => {
        accept(event);
        await onEvent?.(event);
      }, controller.signal);
    } finally {
      if (subscriptionRef.current === controller) subscriptionRef.current = null;
    }
  }, [accept, sessionId]);

  const start = React.useCallback(async (
    query: string,
    onEvent?: (event: AgentRunEvent) => void | Promise<void>,
    targetSessionId = sessionId,
  ) => {
    if (!targetSessionId) throw new Error("Session is required");
    const result = await postJson(`${BACK_URL}/chat/sessions/${targetSessionId}/runs`, { query });
    const runId = String(result?.run?._id || "");
    if (!runId) throw new Error("AgentRun start response did not include a run id");
    resetCursor(runId);
    runIdRef.current = runId;
    statusRef.current = "pending";
    setView({
      runId,
      status: "pending",
      stage: "created",
      slotStates: {},
      usage: null,
      error: null,
    });
    await subscribe(runId, onEvent, targetSessionId);
    await refresh(targetSessionId);
  }, [refresh, sessionId, subscribe]);

  const stream = React.useCallback(async (
    path: string,
    body: unknown,
    onEvent?: (event: AgentRunEvent) => void | Promise<void>,
  ) => {
    const runId = runIdRef.current;
    if (!runId) throw new Error("No active AgentRun");
    await postJson(`${BACK_URL}${path}`, body);
    await subscribe(runId, onEvent);
    await refresh();
  }, [refresh, subscribe]);

  React.useEffect(() => {
    let disposed = false;
    void refresh()
      .then(async () => {
        if (disposed) return;
        const runId = runIdRef.current;
        if (!runId || !["pending", "running"].includes(statusRef.current)) return;
        if (subscriptionRef.current) return;
        await subscribe(runId);
        if (!disposed) await refresh();
      })
      .catch((error) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setView((current) => ({
          ...current,
          error: error instanceof Error ? error.message : "AgentRun recovery failed",
        }));
      });
    return () => {
      disposed = true;
      subscriptionRef.current?.abort();
    };
  }, [refresh, subscribe]);

  return { ...view, accept, refresh, start, stream };
}
