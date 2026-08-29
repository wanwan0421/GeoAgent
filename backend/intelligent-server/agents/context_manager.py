from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import json
import math

from langchain.messages import AIMessage, AnyMessage, HumanMessage

from .prompt_cache import build_cached_messages, get_tokenizer, get_tool_manifest
from .store import Store


@dataclass(frozen=True)
class ContextConfig:
    window_tokens: int
    summary_trigger_ratio: float
    tool_result_max_tokens: int
    summary_max_tokens: int
    recent_dialogue_turns: int
    long_memory_max_tokens: int
    long_memory_top_k: int
    long_memory_min_score: float
    output_reserve_tokens: int
    protocol_reserve_tokens: int

    def validate(self) -> None:
        if self.window_tokens <= 0:
            raise ValueError("CONTEXT_WINDOW_TOKENS must be positive")
        if not 0.5 <= self.summary_trigger_ratio <= 0.9:
            raise ValueError("CONTEXT_SUMMARY_TRIGGER_RATIO must be between 0.5 and 0.9")
        if self.tool_result_max_tokens < 64:
            raise ValueError("CONTEXT_TOOL_RESULT_MAX_TOKENS must be at least 64")
        if self.summary_max_tokens < 128:
            raise ValueError("CONTEXT_SUMMARY_MAX_TOKENS must be at least 128")
        if self.recent_dialogue_turns < 1:
            raise ValueError("CONTEXT_RECENT_DIALOGUE_TURNS must be positive")
        if not 1 <= self.long_memory_top_k <= 3:
            raise ValueError("CONTEXT_LONG_MEMORY_TOP_K must be between 1 and 3")
        if self.long_memory_max_tokens < 64:
            raise ValueError("CONTEXT_LONG_MEMORY_MAX_TOKENS must be at least 64")
        if self.long_memory_min_score < 0:
            raise ValueError("CONTEXT_LONG_MEMORY_MIN_SCORE cannot be negative")
        reserved = self.output_reserve_tokens + self.protocol_reserve_tokens
        if reserved >= self.window_tokens:
            raise ValueError("Context output/protocol reserves must be smaller than the window")


class ContextManager:
    """Build bounded prompt context while preserving complete business state."""

    SUMMARY_VERSION = 1

    def __init__(self, config: ContextConfig, model: str):
        config.validate()
        self.config = config
        self.model = model
        self.enc = get_tokenizer(model)
        self._store: Optional[Store] = None

    @property
    def store(self) -> Store:
        if self._store is None:
            self._store = Store()
        return self._store

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self.enc:
            return len(self.enc.encode(text))
        cjk_count = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
        return cjk_count + math.ceil((len(text) - cjk_count) / 4)

    def count_tokens(self, value: Any) -> int:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        return self._count_tokens(text)

    def truncate_text(self, text: str, max_tokens: int) -> str:
        if not text or max_tokens <= 0:
            return ""
        if self.enc:
            tokens = self.enc.encode(text)
            return text if len(tokens) <= max_tokens else self.enc.decode(tokens[:max_tokens])
        if self._count_tokens(text) <= max_tokens:
            return text
        low, high = 0, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if self._count_tokens(text[:middle]) <= max_tokens:
                low = middle
            else:
                high = middle - 1
        return text[:low]

    def _message_text(self, message: AnyMessage) -> str:
        content = getattr(message, "content", "")
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) and part.get("type") == "text" else part
                for part in content
                if isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text")
            )
        return str(content or "")

    def normalize_summary(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, str):
            return {
                "version": 0,
                "content": value,
                "scope_id": "",
                "task_hash": "",
                "covered_through_message_id": "",
                "covered_message_count": 0,
                "source_hash": "",
                "generated_by_request_id": "",
                "updated_at": "",
            }
        if not isinstance(value, dict):
            value = {}
        return {
            "version": int(value.get("version") or self.SUMMARY_VERSION),
            "content": self.truncate_text(str(value.get("content") or ""), self.config.summary_max_tokens),
            "scope_id": str(value.get("scope_id") or ""),
            "task_hash": str(value.get("task_hash") or ""),
            "covered_through_message_id": str(value.get("covered_through_message_id") or ""),
            "covered_message_count": int(value.get("covered_message_count") or 0),
            "source_hash": str(value.get("source_hash") or ""),
            "generated_by_request_id": str(value.get("generated_by_request_id") or ""),
            "updated_at": str(value.get("updated_at") or ""),
        }

    def new_summary(
        self,
        content: str,
        scope_id: str,
        task_hash: str,
        covered_through_message_id: str,
        covered_message_count: int,
        source_hash: str,
        request_id: str,
    ) -> Dict[str, Any]:
        return {
            "version": self.SUMMARY_VERSION,
            "content": self.truncate_text(content, self.config.summary_max_tokens),
            "scope_id": scope_id,
            "task_hash": task_hash,
            "covered_through_message_id": covered_through_message_id,
            "covered_message_count": covered_message_count,
            "source_hash": source_hash,
            "generated_by_request_id": request_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    # 确定当前状态中活动的范围标识符
    # 优先使用传入的 scope_id，其次是 task_hash、tool_scope_id，再次是 request_id，最后返回空字符串。
    def active_scope_id(self, state: Dict[str, Any], scope_id: str = "") -> str:
        return str(
            scope_id
            or state.get("task_hash")
            or state.get("tool_scope_id")
            or state.get("request_id")
            or ""
        )

    def _effective_envelope(
        self,
        value: Any,
        active_scope: str,
        source: str,
        excluded: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not isinstance(value, dict) or not value:
            return {}
        source_scope = str(value.get("_scope_id") or "")
        if source_scope and active_scope and source_scope != active_scope:
            excluded.append({
                "source": source,
                "reason": "scope_mismatch",
                "source_scope": source_scope,
                "active_scope": active_scope,
            })
            return {}
        return {key: child for key, child in value.items() if not str(key).startswith("_")}

    # 解决当前状态中各个组件的有效值，排除与当前活动范围不匹配的内容
    # 并返回一个包含有效工具结果、推荐模型、模型契约和摘要的字典。
    def resolve_effective_state(
        self,
        state: Dict[str, Any],
        tool_results: Optional[Dict[str, Any]] = None,
        recommended_model: Optional[Dict[str, Any]] = None,
        model_contract: Optional[Dict[str, Any]] = None,
        scope_id: str = "",
    ) -> Dict[str, Any]:
        active_scope = self.active_scope_id(state, scope_id)
        excluded: List[Dict[str, Any]] = []
        raw_tools = state.get("tool_results", {}) if tool_results is None else tool_results
        raw_model = state.get("recommended_model", {}) if recommended_model is None else recommended_model
        raw_contract = state.get("Model_contract", {}) if model_contract is None else model_contract
        effective_tools = self._effective_envelope(raw_tools, active_scope, "tool_results", excluded)
        effective_model = self._effective_envelope(raw_model, active_scope, "recommended_model", excluded)

        contract_scope = str(state.get("model_contract_scope_id") or "")
        if raw_contract and contract_scope and active_scope and contract_scope != active_scope:
            excluded.append({
                "source": "Model_contract",
                "reason": "scope_mismatch",
                "source_scope": contract_scope,
                "active_scope": active_scope,
            })
            effective_contract: Dict[str, Any] = {}
        else:
            effective_contract = dict(raw_contract) if isinstance(raw_contract, dict) else {}

        summary = self.normalize_summary(state.get("conversation_summary"))
        summary_scope = str(summary.get("scope_id") or summary.get("task_hash") or "")
        if summary.get("content") and summary_scope and active_scope and summary_scope != active_scope:
            excluded.append({
                "source": "conversation_summary",
                "reason": "scope_mismatch",
                "source_scope": summary_scope,
                "active_scope": active_scope,
            })
            summary = self.normalize_summary({})

        return {
            "scope_id": active_scope,
            "tool_results": effective_tools,
            "recommended_model": effective_model,
            "model_contract": effective_contract,
            "summary": summary,
            "excluded": excluded,
        }

    # 计算给定值的规范化摘要哈希，用于快速比较和验证内容的一致性。
    def _canonical_digest(self, value: Any) -> str:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        return "sha256:" + sha256(raw.encode("utf-8")).hexdigest()

    def _reference_ids(self, value: Any, limit: int = 20) -> List[str]:
        keys = {"id", "_id", "md5", "modelmd5", "modelid", "model_id", "resource_id", "reference_id"}
        found: List[str] = []

        def visit(item: Any) -> None:
            if len(found) >= limit:
                return
            if isinstance(item, dict):
                for key, child in item.items():
                    if str(key).lower() in keys and child not in (None, ""):
                        candidate = str(child)
                        if candidate not in found:
                            found.append(candidate)
                    if isinstance(child, (dict, list)):
                        visit(child)
            elif isinstance(item, list):
                for child in item:
                    visit(child)

        visit(value)
        return found

    def _candidate_projection(self, models: Any, limit: int = 5) -> List[Dict[str, Any]]:
        if not isinstance(models, list):
            return []
        projected = []
        for index, item in enumerate(models[:limit], 1):
            if not isinstance(item, dict):
                continue
            projected.append({
                key: value
                for key, value in {
                    "rank": item.get("rank") or index,
                    "modelMd5": item.get("modelMd5"),
                    "modelName": item.get("modelName"),
                    "score": item.get("score"),
                    "description": self.truncate_text(
                        str(item.get("description") or item.get("modelDescription") or ""), 100
                    ),
                }.items()
                if value not in (None, "", [])
            })
        return projected

    # 工具结果压缩
    def compact_tool_result_for_prompt(self, tool_name: str, result: Any, max_items: int = 5) -> Dict[str, Any]:
        limit = self.config.tool_result_max_tokens
        digest = self._canonical_digest(result)
        if not isinstance(result, dict):
            projection: Dict[str, Any] = {
                "tool_name": tool_name,
                "summary": self.truncate_text(str(result or ""), min(240, limit // 2)),
                "result_digest": digest,
                "compressed": self.count_tokens(result) > limit,
            }
        else:
            projection = {
                "tool_name": tool_name,
                "status": result.get("status"),
                "count": result.get("count"),
                "message": self.truncate_text(str(result.get("message") or ""), 120),
                "query": self.truncate_text(str(result.get("query") or ""), 120),
                "top_items": self._candidate_projection(result.get("models"), max_items),
                "reference_ids": self._reference_ids(result),
                "result_digest": digest,
                "compressed": self.count_tokens(result) > limit,
            }

        projection = {key: value for key, value in projection.items() if value not in (None, "", [])}
        if self.count_tokens(projection) <= limit:
            return projection

        for item in projection.get("top_items", []) or []:
            item.pop("description", None)
        projection.pop("message", None)
        projection.pop("query", None)
        projection["compressed"] = True
        if self.count_tokens(projection) <= limit:
            return projection

        minimal = {
            "tool_name": self.truncate_text(tool_name, 24),
            "status": projection.get("status"),
            "count": projection.get("count"),
            "result_digest": digest,
            "reference_ids": [self.truncate_text(value, 24) for value in self._reference_ids(result, 5)],
            "compressed": True,
        }
        minimal = {key: value for key, value in minimal.items() if value not in (None, "", [])}
        if self.count_tokens(minimal) <= limit:
            return minimal

        absolute_minimum = {"result_digest": digest, "compressed": True}
        if self.count_tokens(absolute_minimum) > limit:
            raise ValueError("CONTEXT_TOOL_RESULT_MAX_TOKENS is too small for the minimal tool envelope")
        return absolute_minimum

    def compact_tool_results_for_prompt(self, tool_results: Dict[str, Any]) -> Dict[str, Any]:
        return {
            name: self.compact_tool_result_for_prompt(name, result)
            for name, result in tool_results.items()
            if not str(name).startswith("_")
        }

    def _is_real_dialogue_message(self, message: AnyMessage) -> bool:
        if not isinstance(message, (HumanMessage, AIMessage)):
            return False
        if getattr(message, "tool_calls", None):
            return False
        text = self._message_text(message).strip()
        if not text:
            return False
        return not text.startswith(("[对话摘要]", "[Conversation Summary]", "[结构化工具摘要："))

    def real_dialogue_messages(self, messages: Sequence[AnyMessage]) -> List[AnyMessage]:
        return [message for message in messages if self._is_real_dialogue_message(message)]

    def latest_user_message(self, messages: Sequence[AnyMessage]) -> Optional[HumanMessage]:
        for message in reversed(messages):
            if isinstance(message, HumanMessage) and self._is_real_dialogue_message(message):
                return message
        return None

    def dialogue_turns(self, messages: Sequence[AnyMessage]) -> List[List[AnyMessage]]:
        turns: List[List[AnyMessage]] = []
        current: List[AnyMessage] = []
        for message in self.real_dialogue_messages(messages):
            if isinstance(message, HumanMessage):
                if current:
                    turns.append(current)
                current = [message]
            elif current:
                current.append(message)
        if current:
            turns.append(current)
        return turns

    def split_dialogue_history(
        self, messages: Sequence[AnyMessage], recent_turns: Optional[int] = None
    ) -> Tuple[List[AnyMessage], List[AnyMessage]]:
        keep = self.config.recent_dialogue_turns if recent_turns is None else recent_turns
        turns = self.dialogue_turns(messages)
        split_at = max(len(turns) - keep, 0)
        return (
            [message for turn in turns[:split_at] for message in turn],
            [message for turn in turns[split_at:] for message in turn],
        )

    def _dialogue_projection(self, messages: Iterable[AnyMessage]) -> List[Dict[str, Any]]:
        return [
            {
                "id": str(getattr(message, "id", None) or ""),
                "role": "user" if isinstance(message, HumanMessage) else "assistant",
                "content": self._message_text(message),
            }
            for message in messages
            if self._is_real_dialogue_message(message)
        ]

    def _model_projection(self, model: Dict[str, Any]) -> Dict[str, Any]:
        if not model:
            return {}
        names: List[str] = []
        total = 0
        for state_item in model.get("workflow", []) or []:
            for event in state_item.get("events", []) or []:
                for item in event.get("inputs", []) or []:
                    if not isinstance(item, dict):
                        continue
                    total += 1
                    name = str(item.get("name") or "")
                    if name and name not in names and len(names) < 20:
                        names.append(name)
        return {
            "name": model.get("name", ""),
            "md5": model.get("md5", ""),
            "description": self.truncate_text(str(model.get("description") or ""), 240),
            "workflow_input_count": total,
            "workflow_input_names": names,
        }

    def _contract_projection(self, contract: Dict[str, Any]) -> Dict[str, Any]:
        slots = contract.get("Required_slots", []) if isinstance(contract, dict) else []
        return {
            "required_slot_count": len(slots) if isinstance(slots, list) else 0,
            "required_slot_names": [
                item.get("Input_name") for item in (slots or [])[:20]
                if isinstance(item, dict) and item.get("Input_name")
            ],
            "contract_hash": self._canonical_digest(contract) if contract else "",
        }

    def build_structured_facts(
        self,
        state: Dict[str, Any],
        recommended_model: Dict[str, Any],
        model_contract: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "task_spec": state.get("Task_spec", {}) or {},
            "selected_model": self._model_projection(recommended_model),
            "model_contract": self._contract_projection(model_contract),
        }

    def _effective_memory_hits(self, memories: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        effective = []
        for item in memories or []:
            if not isinstance(item, dict):
                continue
            try:
                score = float(item.get("score") or 0)
            except (TypeError, ValueError):
                score = 0.0
            if score >= self.config.long_memory_min_score:
                effective.append(item)
        return sorted(effective, key=lambda item: float(item.get("score") or 0), reverse=True)

    def _compact_memory_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        allowed = ("id", "memory_id", "summary", "reason", "model_name", "model_md5", "task_spec", "preferences", "score", "retrieval")
        compact: Dict[str, Any] = {}
        for field in allowed:
            value = item.get(field)
            if value in (None, "", [], {}):
                continue
            if isinstance(value, str):
                compact[field] = self.truncate_text(value, 100)
            elif isinstance(value, dict):
                compact[field] = {
                    key: self.truncate_text(str(child), 40)
                    for key, child in list(value.items())[:12]
                    if child not in (None, "")
                }
            else:
                compact[field] = value
        return compact

    # 构建长期记忆上下文，包括用户快照、任务记忆和模型记忆，并根据配置的最大tokens数进行裁剪。
    def build_long_memory_context(
        self,
        user_id: Optional[str],
        user_query: str,
        include_task_memory: bool,
        include_model_memory: bool,
    ) -> Dict[str, Any]:
        context: Dict[str, Any] = {"user_snapshot": {}, "task_memory": [], "model_memory": [], "skipped": []}
        if not user_id:
            context["skipped"].append("no_user_id")
            return context
        try:
            context["user_snapshot"] = self._compact_memory_item(self.store.retrieve_user_snapshot(user_id, user_query) or {})
        except Exception as exc:
            context["skipped"].append(f"user_snapshot_error:{type(exc).__name__}")
        tagged: List[Tuple[str, Dict[str, Any]]] = []
        for kind, enabled, loader in (
            ("task_memory", include_task_memory, self.store.retrieve_task_memory),
            ("model_memory", include_model_memory, self.store.retrieve_model_memory),
        ):
            if not enabled:
                context["skipped"].append(f"{kind}_not_requested")
                continue
            try:
                hits = loader(user_id, user_query, limit=self.config.long_memory_top_k) or []
                tagged.extend((kind, hit) for hit in self._effective_memory_hits(hits))
            except Exception as exc:
                context["skipped"].append(f"{kind}_error:{type(exc).__name__}")
        tagged.sort(key=lambda item: float(item[1].get("score") or 0), reverse=True)
        for kind, item in tagged[: self.config.long_memory_top_k]:
            context[kind].append(self._compact_memory_item(item))
        while self.count_tokens(context) > self.config.long_memory_max_tokens:
            candidates = [kind for kind in ("task_memory", "model_memory") if context[kind]]
            if candidates:
                lowest = min(candidates, key=lambda kind: float(context[kind][-1].get("score") or 0))
                context[lowest].pop()
                context["skipped"].append("long_memory_budget_exceeded")
            elif context["user_snapshot"]:
                context["user_snapshot"] = {}
                context["skipped"].append("user_snapshot_budget_exceeded")
            else:
                break
        return context

    # 构建一个包含结构化事实、活动证据、对话上下文、摘要上下文和长期记忆上下文的上下文包。
    # 权威事实:贯穿整个生命周期的任务规范、已确认模型和模型契约。
    # 当前工具检索证据:保留当前活动范围的工具结果投影，包括检索状态、候选模型、参考ID和错误信息。
    # 对话上下文:保留最近的用户和AI的历史对话轮次
    # 摘要上下文:保留旧对话的滚动摘要
    # 长期记忆上下文:保留与当前用户和查询相关的长期记忆
    def build_context_bundle_from_state(
        self,
        state: Dict[str, Any],
        tool_results: Optional[Dict[str, Any]] = None,
        recommended_model: Optional[Dict[str, Any]] = None,
        model_contract: Optional[Dict[str, Any]] = None,
        scope_id: str = "",
        include_task_memory: bool = False,
        include_model_memory: bool = False,
    ) -> Dict[str, Any]:
        # 识别当前任务scope
        effective = self.resolve_effective_state(
            state,
            tool_results=tool_results,
            recommended_model=recommended_model,
            model_contract=model_contract,
            scope_id=scope_id,
        )

        # 压缩工具结果
        tool_projection = self.compact_tool_results_for_prompt(effective["tool_results"])
        search = tool_projection.get("search_relevant_models", {})
        errors = {
            name: result.get("message") or "tool_error"
            for name, result in effective["tool_results"].items()
            if isinstance(result, dict) and result.get("status") == "error"
        }
        latest = self.latest_user_message(state.get("messages", []) or [])
        dialogue = self.real_dialogue_messages(state.get("messages", []) or [])
        if latest in dialogue:
            dialogue.remove(latest)
        summary = effective["summary"]
        if summary.get("content"):
            turns = self.dialogue_turns(dialogue)
            dialogue = [message for turn in turns[-self.config.recent_dialogue_turns :] for message in turn]
        long_memory = (
            self.build_long_memory_context(
                state.get("user_id"),
                str(state.get("latest_user_query") or (self._message_text(latest) if latest else "")),
                include_task_memory,
                include_model_memory,
            )
            if include_task_memory or include_model_memory
            else {"user_snapshot": {}, "task_memory": [], "model_memory": [], "skipped": ["long_memory_not_requested"]}
        )
        bundle = {
            "structured_facts": self.build_structured_facts(
                state, effective["recommended_model"], effective["model_contract"]
            ),
            "active_evidence": {
                "search_status": search.get("status"),
                "candidate_count": search.get("count", 0),
                "candidates": search.get("top_items", []),
                "reference_ids": search.get("reference_ids", []),
                "result_digest": search.get("result_digest", ""),
                "tool_errors": errors,
            },
            "dialogue_context": self._dialogue_projection(dialogue),
            "summary_context": summary,
            "long_memory_context": long_memory,
            "metadata": {
                "scope_id": effective["scope_id"],
                "excluded": effective["excluded"],
                "tool_projection": tool_projection,
            },
        }
        return bundle

    def tool_schema_tokens(self, tool_definitions: Optional[Sequence[Any]]) -> int:
        return get_tool_manifest(tool_definitions, self.model).token_count

    # 实际可用的prompt输入预算 = 窗口总tokens - 输出保留tokens - 协议保留tokens - 工具schema tokens
    def input_budget(self, tool_definitions: Optional[Sequence[Any]] = None) -> Dict[str, int]:
        schema_tokens = self.tool_schema_tokens(tool_definitions)
        available = (
            self.config.window_tokens
            - self.config.output_reserve_tokens
            - self.config.protocol_reserve_tokens
            - schema_tokens
        )
        if available <= 0:
            raise ValueError("No prompt input budget remains after output, protocol, and tool schema reserves")
        return {"input_tokens": available, "tool_schema_tokens": schema_tokens}

    def render_controlled_context(self, bundle: Dict[str, Any], sections: Sequence[str]) -> str:
        titles = {
            "structured_facts": "当前权威事实",
            "active_evidence": "当前检索证据",
            "dialogue_context": "历史真实对话",
            "summary_context": "旧对话滚动摘要",
            "long_memory_context": "长期记忆参考",
        }
        parts = []
        for section in sections:
            value = bundle.get(section)
            if value in (None, "", [], {}):
                continue
            parts.append(f"## {titles.get(section, section)}\n{json.dumps(value, ensure_ascii=False, default=str)}")
        return "\n\n".join(parts)

    # 准备最终的prompt上下文，包括系统消息和用户消息，并确保总tokens数不超过预算。
    def prepare_prompt(
        self,
        state: Dict[str, Any],
        base_system_prompt: str,
        sections: Sequence[str],
        tool_definitions: Optional[Sequence[Any]] = None,
        include_task_memory: bool = False,
        include_model_memory: bool = False,
        prompt_name: str = "agent",
        prompt_version: str = "v1",
    ) -> Tuple[Dict[str, Any], List[AnyMessage], Dict[str, Any]]:

        # 构建上下文包
        bundle = self.build_context_bundle_from_state(
            state,
            include_task_memory=include_task_memory,
            include_model_memory=include_model_memory,
        )
        budget = self.input_budget(tool_definitions)
        latest = self.latest_user_message(state.get("messages", []) or [])
        latest_text = str(state.get("latest_user_query") or (self._message_text(latest) if latest else ""))

        while True:
            controlled = self.render_controlled_context(bundle, sections)
            prompt_messages, prompt_metadata = build_cached_messages(
                prompt_name=prompt_name,
                prompt_version=prompt_version,
                system_prompt=base_system_prompt,
                dynamic_context=controlled,
                user_content=latest_text,
                model=self.model,
                tool_definitions=tool_definitions,
            )
            content_tokens = (
                int(prompt_metadata["system_prompt_tokens"])
                + self.count_tokens(controlled)
                + self.count_tokens(latest_text)
            )
            if content_tokens <= budget["input_tokens"]:
                break
            dialogue = bundle.get("dialogue_context") or []
            if dialogue:
                dialogue.pop(0)
                continue
            long_memory = bundle.get("long_memory_context") or {}
            if long_memory.get("task_memory") or long_memory.get("model_memory") or long_memory.get("user_snapshot"):
                bundle["long_memory_context"] = {"user_snapshot": {}, "task_memory": [], "model_memory": [], "skipped": ["prompt_budget_exceeded"]}
                continue
            summary = bundle.get("summary_context") or {}
            if summary.get("content"):
                current_summary_tokens = self.count_tokens(summary["content"])
                if current_summary_tokens > 64:
                    summary["content"] = self.truncate_text(
                        summary["content"], max(current_summary_tokens // 2, 64)
                    )
                    continue
                bundle["summary_context"] = {}
                continue
            evidence = bundle.get("active_evidence") or {}
            if evidence.get("candidates"):
                evidence["candidates"] = (
                    evidence["candidates"][:1]
                    if len(evidence["candidates"]) > 1
                    else []
                )
                continue
            raise ValueError("Prompt cannot fit the configured input budget")

        messages = prompt_messages
        if latest_text and latest is not None and isinstance(messages[-1], HumanMessage):
            messages[-1] = HumanMessage(content=latest_text, id=getattr(latest, "id", None))
        usage = {
            **budget,
            "content_tokens": content_tokens,
            "output_reserve_tokens": self.config.output_reserve_tokens,
            "protocol_reserve_tokens": self.config.protocol_reserve_tokens,
            "summary_trigger_tokens": int(budget["input_tokens"] * self.config.summary_trigger_ratio),
            **prompt_metadata,
        }
        bundle["metadata"]["usage"] = usage
        return bundle, messages, usage

    def estimate_state_usage(
        self,
        state: Dict[str, Any],
        tool_definitions: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        effective = self.resolve_effective_state(state)
        tool_projection = self.compact_tool_results_for_prompt(effective["tool_results"])
        facts = self.build_structured_facts(state, effective["recommended_model"], effective["model_contract"])
        dialogue = self._dialogue_projection(self.real_dialogue_messages(state.get("messages", []) or []))
        budget = self.input_budget(tool_definitions)
        content_tokens = sum(
            self.count_tokens(value)
            for value in (facts, tool_projection, dialogue, effective["summary"])
        )
        trigger = int(budget["input_tokens"] * self.config.summary_trigger_ratio)
        return {
            **budget,
            "content_tokens": content_tokens,
            "summary_trigger_tokens": trigger,
            "should_summarize": content_tokens >= trigger,
        }

    def summary_message_rows(self, messages: Sequence[AnyMessage]) -> List[str]:
        rows = []
        for message in self.real_dialogue_messages(messages):
            role = "user" if isinstance(message, HumanMessage) else "assistant"
            rows.append(
                json.dumps(
                    {"id": str(getattr(message, "id", None) or ""), "role": role, "content": self._message_text(message)},
                    ensure_ascii=False,
                )
            )
        return rows

    # 将摘要消息拆分为多个块，每个块的tokens数不超过max_tokens，以便在prompt中使用。
    def chunk_summary_rows(self, messages: Sequence[AnyMessage], max_tokens: int) -> List[str]:
        chunks: List[str] = []
        current: List[str] = []
        current_tokens = 0
        for row in self.summary_message_rows(messages):
            row = self.truncate_text(row, max_tokens)
            row_tokens = self.count_tokens(row)
            if current and current_tokens + row_tokens > max_tokens:
                chunks.append("\n".join(current))
                current = []
                current_tokens = 0
            current.append(row)
            current_tokens += row_tokens
        if current:
            chunks.append("\n".join(current))
        return chunks
