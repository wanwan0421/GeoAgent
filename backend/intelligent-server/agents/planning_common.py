from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Dict, Optional, TypedDict

from dotenv import load_dotenv
from langchain.messages import AnyMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from agents.runs.slots import stable_slot_id

from .context_manager import ContextConfig, ContextManager
from .structured_output import ValidationIssue


ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ENV_PATH)


def _validate_no_duplicate_env_keys(path: Path) -> None:
    seen = set()
    duplicates = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    if duplicates:
        raise RuntimeError(f"存在重复的配置键：{', '.join(sorted(duplicates))}")


def required_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        raise RuntimeError(f"必须在 intelligent-server/.env 中配置 {name}")
    return value.strip()


def env_int(name: str) -> int:
    try:
        return int(required_env(name))
    except ValueError as exc:
        raise RuntimeError(f"{name} 必须是整数") from exc


def env_float(name: str) -> float:
    try:
        return float(required_env(name))
    except ValueError as exc:
        raise RuntimeError(f"{name} 必须是数字") from exc


_validate_no_duplicate_env_keys(ENV_PATH)
CONTEXT_CONFIG = ContextConfig(
    window_tokens=env_int("CONTEXT_WINDOW_TOKENS"),
    summary_trigger_ratio=env_float("CONTEXT_SUMMARY_TRIGGER_RATIO"),
    tool_result_max_tokens=env_int("CONTEXT_TOOL_RESULT_MAX_TOKENS"),
    summary_max_tokens=env_int("CONTEXT_SUMMARY_MAX_TOKENS"),
    recent_dialogue_turns=env_int("CONTEXT_RECENT_DIALOGUE_TURNS"),
    user_preference_max_tokens=env_int("CONTEXT_USER_PREFERENCE_MAX_TOKENS"),
    output_reserve_tokens=env_int("CONTEXT_OUTPUT_RESERVE_TOKENS"),
    protocol_reserve_tokens=env_int("CONTEXT_PROTOCOL_RESERVE_TOKENS"),
)
CONTEXT_CONFIG.validate()


def replace_state_value(current: Any, incoming: Any) -> Any:
    return current if incoming is None else incoming


_MODEL_SELECTION_ACTION_MARKERS = (
    "use", "select", "choose", "pick",
    "使用", "选择", "指定", "采用", "调用", "想用", "要用",
)


def is_explicit_model_selection_request(query: str) -> bool:
    """判断用户是否在明确表达模型选择意图。"""
    normalized = str(query or "").casefold()
    if "模型" not in normalized and "model" not in normalized:
        return False
    return any(marker in normalized for marker in _MODEL_SELECTION_ACTION_MARKERS)

def messages_reducer(current: list[AnyMessage], incoming: Any) -> list[AnyMessage]:
    current = current or []
    if incoming is None:
        return current
    replacing = isinstance(incoming, dict) and incoming.get("__replace_messages__")
    items = incoming.get("items", []) if replacing else (incoming or [])
    normalized_current = []
    normalized_incoming = []
    for message, target in [
        *((message, normalized_current) for message in current),
        *((message, normalized_incoming) for message in items),
    ]:
        if getattr(message, "id", None):
            target.append(message)
            continue
        message_id = f"msg_{uuid.uuid4().hex}"
        if hasattr(message, "model_copy"):
            target.append(message.model_copy(update={"id": message_id}))
        else:
            message.id = message_id
            target.append(message)
    return normalized_incoming if replacing else normalized_current + normalized_incoming


class PlanningState(TypedDict):
    messages: Annotated[list[AnyMessage], messages_reducer]
    llm_calls: Annotated[int, replace_state_value]
    tool_call_count: Annotated[int, replace_state_value]
    request_id: Annotated[str, replace_state_value]
    task_hash: Annotated[str, replace_state_value]
    tool_scope_id: Annotated[str, replace_state_value]
    conversation_summary: Annotated[Dict[str, Any], replace_state_value]
    user_id: Annotated[str, replace_state_value]
    latest_user_query: Annotated[str, replace_state_value]
    Task_spec: Annotated[Dict[str, Any], replace_state_value]
    Model_contract: Annotated[Dict[str, Any], replace_state_value]
    model_contract_scope_id: Annotated[str, replace_state_value]
    recommended_model: Annotated[Dict[str, Any], replace_state_value]
    tool_results: Annotated[Dict[str, Any], replace_state_value]
    structured_candidate: Annotated[Dict[str, Any], replace_state_value]
    structured_raw: Annotated[str, replace_state_value]
    schema_issues: Annotated[list[Dict[str, Any]], replace_state_value]
    business_issues: Annotated[list[Dict[str, Any]], replace_state_value]
    schema_repair_count: Annotated[int, replace_state_value]
    business_repair_count: Annotated[int, replace_state_value]
    retry_events: Annotated[list[Dict[str, Any]], replace_state_value]
    requires_user_input: Annotated[bool, replace_state_value]
    model_selection_requested: Annotated[bool, replace_state_value]
    contract_skeleton: Annotated[list[Dict[str, Any]], replace_state_value]
    contract_batches: Annotated[list[list[Dict[str, Any]]], replace_state_value]
    contract_batch_index: Annotated[int, replace_state_value]
    contract_generated_by_slot_id: Annotated[Dict[str, Dict[str, Any]], replace_state_value]


def extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(part.get("text", ""))
            elif isinstance(part, str):
                text_parts.append(part)
        return "".join(text_parts)
    return ""


def get_latest_user_query(messages: list[AnyMessage]) -> str:
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage):
            content = extract_text_content(getattr(message, "content", ""))
            if content.strip():
                return content.strip()
    return ""


def build_task_hash(task_spec: Dict[str, Any]) -> str:
    raw = json.dumps(
        {"task_spec": task_spec or {}},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def get_tool_scope_id(state: PlanningState) -> str:
    task_hash = str(state.get("task_hash") or "").strip()
    if task_hash:
        return task_hash
    explicit_scope = str(state.get("tool_scope_id") or "").strip()
    if explicit_scope:
        return explicit_scope
    return str(state.get("request_id") or "").strip()


def get_scoped_tool_results(state: PlanningState) -> Dict[str, Any]:
    return create_context_manager().resolve_effective_state(
        state,
        scope_id=get_tool_scope_id(state),
    )["tool_results"]


def get_scoped_recommended_model(state: PlanningState) -> Dict[str, Any]:
    return create_context_manager().resolve_effective_state(
        state,
        scope_id=get_tool_scope_id(state),
    )["recommended_model"]


def scoped_tool_results_envelope(
    state: PlanningState,
    base_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "_scope_id": get_tool_scope_id(state),
        "_request_id": state.get("request_id", ""),
        "_task_hash": state.get("task_hash", ""),
        **dict(base_results or {}),
    }


def extract_workflow_inputs(model: Dict[str, Any]) -> list[Dict[str, Any]]:
    inputs: list[Dict[str, Any]] = []
    model_md5 = str(model.get("md5") or model.get("modelMd5") or "")
    for state_item in model.get("workflow") or []:
        if not isinstance(state_item, dict):
            continue
        state_name = str(state_item.get("stateName") or "")
        for event in state_item.get("events") or []:
            if not isinstance(event, dict):
                continue
            event_name = str(event.get("eventName") or "")
            for input_index, item in enumerate(event.get("inputs") or []):
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                if not name:
                    continue
                inputs.append({
                    "slot_id": stable_slot_id(
                        model_md5,
                        state_name,
                        event_name,
                        input_index,
                        name,
                    ),
                    "input_index": input_index,
                    "state_name": state_name,
                    "event_name": event_name,
                    "name": name,
                    "type": str(item.get("type") or ""),
                    "description": str(item.get("description") or "").strip(),
                    "required": bool(item.get("required", True)),
                })
    return inputs


def compact_model_identity_for_prompt(model: Dict[str, Any]) -> Dict[str, Any]:
    if not model:
        return {}
    return {
        "name": model.get("name") or "",
        "md5": model.get("md5") or "",
        "description": create_context_manager().truncate_text(
            str(model.get("description") or ""),
            240,
        ),
    }


def create_context_manager() -> ContextManager:
    return ContextManager(CONTEXT_CONFIG, model="gpt-4o-mini")


def log_context_usage(node_name: str, bundle: Dict[str, Any], sections: list[str]) -> None:
    metadata = bundle.get("metadata") or {}
    source_summary = {
        "sections": sections,
        "scope_id": metadata.get("scope_id", ""),
        "excluded": metadata.get("excluded", []),
        "usage": metadata.get("usage", {}),
    }
    logging.info(
        "上下文使用情况 节点=%s %s",
        node_name,
        json.dumps(source_summary, ensure_ascii=False, default=str),
    )


_TEXT_STOP_WORDS = {
    "and", "are", "can", "data", "detail", "for", "from", "input", "model",
    "must", "need", "required", "spec", "task", "that", "the", "this", "with",
    "任务", "模型", "数据", "输入", "要求", "需要", "用于", "相关", "能够", "可以",
    "进行", "支持", "提供", "具有", "符合", "当前", "说明", "信息", "结果",
}


def _normalized_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(value or "").lower())


def _text_units(value: Any) -> set[str]:
    text = str(value or "").lower()
    units = {
        token
        for token in re.findall(r"[a-z][a-z0-9_\-]{2,}|\d+(?:\.\d+)?", text)
        if token not in _TEXT_STOP_WORDS
    }
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        if run not in _TEXT_STOP_WORDS and len(run) <= 6:
            units.add(run)
        units.update(
            run[index:index + 2]
            for index in range(len(run) - 1)
            if run[index:index + 2] not in _TEXT_STOP_WORDS
        )
    return units


_FACT_ALIAS_GROUPS = (
    {"hydrology", "hydrological", "水文"},
    {"runoff", "discharge", "flow", "径流", "径流量", "流量"},
    {"meteorology", "meteorological", "气象"},
    {"rainfall", "precipitation", "降雨", "降水"},
    {"watershed", "basin", "流域"},
    {"yellow river", "黄河"},
    {"flood", "洪水", "洪涝"},
    {"daily", "day", "日尺度", "逐日", "每天"},
    {"monthly", "month", "月尺度", "逐月", "每月"},
    {"yearly", "annual", "year", "年尺度", "逐年", "每年"},
)


def texts_related(value: Any, evidence: Any, *, minimum_ratio: float = 0.34) -> bool:
    value_text = str(value or "").strip().lower()
    evidence_text = str(evidence or "").strip().lower()
    if not value_text or not evidence_text:
        return False
    normalized_value = _normalized_text(value_text)
    normalized_evidence = _normalized_text(evidence_text)
    if len(normalized_value) >= 2 and normalized_value in normalized_evidence:
        return True
    if any(
        any(alias in value_text for alias in aliases)
        and any(alias in evidence_text for alias in aliases)
        for aliases in _FACT_ALIAS_GROUPS
    ):
        return True
    value_units = _text_units(value_text)
    if not value_units:
        return False
    return len(value_units & _text_units(evidence_text)) / len(value_units) >= minimum_ratio


def issue_payloads(issues: list[ValidationIssue]) -> list[Dict[str, Any]]:
    return [issue.model_dump() for issue in issues]


def repair_prompt(
    *,
    title: str,
    schema: type[BaseModel],
    candidate: Dict[str, Any],
    raw_output: str,
    issues: list[Dict[str, Any]],
    facts: Dict[str, Any],
    immutable_fields: Optional[list[str]] = None,
) -> list[AnyMessage]:
    payload = {
        "invalid_candidate": candidate,
        "raw_output": raw_output,
        "issues": issues,
        "trusted_facts": facts,
        "immutable_fields": immutable_fields or [],
        "json_schema": schema.model_json_schema(),
    }
    return [
        SystemMessage(content=(
            f"你是{title}。只修复给定结构化对象，不重新解释任务，不访问历史对话，"
            "不编造事实。必须保持未列为问题的字段不变，并只输出指定 Schema。"
        )),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False, default=str)),
    ]
