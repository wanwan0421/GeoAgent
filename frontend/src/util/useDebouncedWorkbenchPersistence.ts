import React from "react";
import type { Message, SimulationPlan } from "../types";
import { persistWorkbenchSnapshot } from "./workbenchStorage";

export const useDebouncedWorkbenchPersistence = ({
  storageKey,
  plan,
  messages,
  delay = 600,
}: {
  storageKey: string;
  plan: SimulationPlan;
  messages: Message[];
  delay?: number;
}) => {
  React.useEffect(() => {
    // 服务端 Session/AgentRun 才是事实来源；localStorage 仅保存未创建 Session 的 UI 草稿。
    if (!storageKey.startsWith("local:")) return;
    const timer = window.setTimeout(() => {
      persistWorkbenchSnapshot(storageKey, plan, messages);
    }, delay);

    return () => {
      window.clearTimeout(timer);
    };
  }, [delay, messages, plan, storageKey]);
};
