from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, Optional
from uuid import uuid4

import requests
from bson import ObjectId
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from langchain.messages import AIMessageChunk, HumanMessage
from langgraph.types import Command
from pymongo import MongoClient

from agents.alignment.graph import AlignmentState, alignment_agent
from agents.checkpoint import close_checkpointer
from agents.data_scan.graph import DataScanState, data_scan_agent
from agents.model_recommend import tools as recommendation_tools
from agents.planning_common import (
    build_task_hash,
    extract_workflow_inputs,
    is_explicit_model_selection_request,
)
from agents.prompt_cache import PROMPT_CACHE_POLICY_VERSION
from agents.structured_output import (
    StageExecutionError,
    ValidationIssue,
    classify_exception,
    retry_call,
)
from agents.usage import (
    ProviderUsageAccumulator,
    ProviderUsageCallback,
    bind_usage_accumulator,
    pricing_snapshot,
    reset_usage_accumulator,
    usage_scope,
)

from .models import AlignmentRequest, CreateRunRequest, DataScanRequest, SlotBinding
from .planning_graph import close_planning_parent_graph, get_planning_parent_graph
from .repository import AgentRunConflict, AgentRunNotFound, AgentRunRepository, TERMINAL_STATUSES
from .state import current_session_revision, degraded_slot_ids, output_record, output_value, profiles_by_slot
from .validators import (
    ValidationFailure,
    validate_alignment,
    validate_data_profile,
    validate_model_contract,
    validate_recommended_model,
    validate_task_spec,
)


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agent/runs", tags=["agent-runs"])

DATA_SCAN_MAX_CONCURRENCY = int(os.getenv("DATA_SCAN_MAX_CONCURRENCY", "3"))
DATA_SCAN_TIMEOUT_SECONDS = int(os.getenv("DATA_SCAN_TIMEOUT_SECONDS", "120"))
SUPERVISOR_SEGMENT_TIMEOUT_SECONDS = int(os.getenv("SUPERVISOR_SEGMENT_TIMEOUT_SECONDS", "600"))
MAX_GENERATION_ATTEMPTS = 2
MAX_SCAN_ATTEMPTS = 2

_repository: Optional[AgentRunRepository] = None
_expiry_task: Optional[asyncio.Task] = None
_run_locks: Dict[str, asyncio.Lock] = {}
_background_segments: Dict[str, asyncio.Task] = {}
_recovery_tasks: set[asyncio.Task] = set()
_shutting_down = False




def _schedule_recovery(run_id: str) -> None:
    if _shutting_down:
        return
    task = asyncio.create_task(_recover_incomplete_run(run_id))
    _recovery_tasks.add(task)
    task.add_done_callback(_recovery_tasks.discard)


def _config_snapshot() -> Dict[str, Any]:
    """
    补充当前运行环境的配置快照，用于在 AgentRun 中记录模型、工具和限制信息。
    """
    return {
        "model": {
            "provider": "openai-compatible",
            "name": "gpt-4o-mini",
        },
        "prompt_cache_policy": PROMPT_CACHE_POLICY_VERSION,
        "tool_manifest_hash": recommendation_tools.TOOL_MANIFEST.digest,
        "pricing": pricing_snapshot(),
        "limits": {
            "alignment_generation_attempts": MAX_GENERATION_ATTEMPTS,
            "transport_attempts": 3,
            "schema_repairs_per_unit": 2,
            "contract_business_repairs_per_batch": 1,
            "scan_attempts": MAX_SCAN_ATTEMPTS,
            "scan_concurrency": DATA_SCAN_MAX_CONCURRENCY,
            "scan_timeout_seconds": DATA_SCAN_TIMEOUT_SECONDS,
            "segment_timeout_seconds": SUPERVISOR_SEGMENT_TIMEOUT_SECONDS,
        },
    }


def require_internal_agent_token(
    x_agent_token: Optional[str] = Header(default=None, alias="X-Agent-Token"),
) -> None:
    expected = os.getenv("AGENT_INTERNAL_TOKEN")
    if not expected:
        raise HTTPException(status_code=500, detail="AGENT_INTERNAL_TOKEN is not configured")
    if x_agent_token != expected:
        raise HTTPException(status_code=401, detail="Unauthorized agent request")


def get_repository() -> AgentRunRepository:
    global _repository
    if _repository is None:
        uri = os.getenv("MONGO_URI")
        database_name = os.getenv("MONGO_DB_NAME")
        if not uri or not database_name:
            raise RuntimeError("MONGO_URI and MONGO_DB_NAME must be configured")
        _repository = AgentRunRepository(
            MongoClient(uri, retryReads=False, retryWrites=False)[database_name]
        )
        retry_call(
            _repository.ensure_indexes,
            owner="agent_run_repository",
            operation="agent-run.ensure-indexes",
        )
    return _repository


async def _expire_waiting_runs() -> None:
    while True:
        try:
            await asyncio.to_thread(get_repository().cancel_expired_waiting, 7)
        except Exception:
            logger.exception("Failed to expire waiting AgentRuns")
        await asyncio.sleep(3600)


@router.on_event("startup")
async def start_expiry_worker() -> None:
    global _expiry_task, _shutting_down
    _shutting_down = False
    _expiry_task = asyncio.create_task(_expire_waiting_runs())
    for run in await asyncio.to_thread(get_repository().list_recoverable):
        _schedule_recovery(str(run["_id"]))


@router.on_event("shutdown")
async def stop_expiry_worker() -> None:
    global _shutting_down
    _shutting_down = True
    if _expiry_task:
        _expiry_task.cancel()
    for task in [*_recovery_tasks, *_background_segments.values()]:
        task.cancel()
    close_planning_parent_graph()
    close_checkpointer()

# 将值转换为 JSON 安全的格式，确保 ObjectId 和 datetime 类型可以被序列化。
def _json_safe(value: Any) -> Any:
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


async def _exclusive(run_id: str, source: AsyncIterator[str]) -> AsyncIterator[str]:
    lock = _run_locks.setdefault(run_id, asyncio.Lock())
    if lock.locked():
        repo = get_repository()
        run = repo.get(run_id)
        yield _sse(
            _event(
                repo,
                run_id,
                "status_changed",
                run["stage"],
                {"status": "running", "alreadyActive": True},
            )
        )
        return
    async with lock:
        async for item in source:
            yield item

# 将事件数据转换为 JSON 安全的格式，并将其追加到 AgentRun 的事件日志中。
def _event(repo: AgentRunRepository, run_id: str, event_type: str, stage: str, data: Any = None) -> Dict[str, Any]:
    payload = _json_safe(data)
    if event_type in {"final", "error"}:
        payload = {
            **(payload if isinstance(payload, dict) else {"value": payload}),
            "usage": _json_safe(repo.get_usage_summary(run_id)),
        }
    return repo.append_event(
        run_id,
        event_type=event_type,
        stage=stage,
        data=payload,
    )

# 服务端发送事件
def _sse(event: Dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text") or "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return ""


class SessionRevisionConflict(RuntimeError):
    pass


def _session_revision_failure(exc: BaseException, *, stage: str) -> Dict[str, Any]:
    """把外部 Session CAS 冲突统一转换为不可重试的 stale 错误。"""
    return StageExecutionError(
        code="VERSION_CONFLICT",
        message=str(exc),
        category="conflict",
        owner="supervisor_cas_publish",
        retryable=False,
        operation="session.publish-cas",
    ).as_run_error(stage=stage)


def _session_revision_event_data(error: Dict[str, Any]) -> Dict[str, Any]:
    details = error.get("details") or {}
    return {
        "status": "stale",
        "message": error.get("message"),
        "code": details.get("code"),
        "category": details.get("category"),
        "owner": details.get("owner"),
        "retryable": False,
        "attempts": details.get("attempts", 1),
        "issues": details.get("issues") or [],
    }


def _run_error_event_data(error: Dict[str, Any], *, status: str) -> Dict[str, Any]:
    """SSE 与 AgentRun.error 共用同一份机器可读错误字段。"""
    details = error.get("details") or {}
    return {
        "status": status,
        "message": error.get("message"),
        "code": details.get("code"),
        "category": details.get("category"),
        "owner": details.get("owner"),
        "retryable": bool(error.get("retryable", False)),
        "attempts": details.get("attempts", 1),
        "issues": details.get("issues") or [],
    }


def _persist_classified_failure(
    repo: AgentRunRepository,
    run_id: str,
    *,
    stage: str,
    exc: BaseException,
    owner: str,
    operation: str,
) -> tuple[StageExecutionError, Dict[str, Any], str]:
    failure = classify_exception(exc, owner=owner, operation=operation)
    target_status = "stale" if failure.category == "conflict" else "failed"
    error = failure.as_run_error(stage=stage)
    current = repo.get(run_id)
    if current.get("status") not in TERMINAL_STATUSES:
        _transition_current(
            repo,
            run_id,
            {str(current["status"])},
            target_status,
            "stale" if target_status == "stale" else stage,
            error,
        )
    return failure, error, target_status


async def _publish_artifact(
    run: Dict[str, Any],
    expected_revision: int,
    artifact_type: str,
    payload: Dict[str, Any],
) -> int:
    base_url = os.getenv("NEST_INTERNAL_URL", "http://localhost:3000").rstrip("/")
    token = os.getenv("AGENT_INTERNAL_TOKEN", "")
    url = f"{base_url}/api/internal/agent/sessions/{run['session_id']}/publish"

    def send() -> requests.Response:
        response = requests.post(
            url,
            headers={"X-Agent-Token": token},
            json={
                "runId": run["_id"],
                "userId": run["user_id"],
                "expectedSessionRevision": expected_revision,
                "artifactType": artifact_type,
                "payload": payload,
            },
            timeout=30,
        )
        if response.status_code in {404, 409}:
            raise SessionRevisionConflict(response.text)
        response.raise_for_status()
        return response

    response = await asyncio.to_thread(
        retry_call,
        send,
        owner="supervisor_cas_publish",
        operation=f"publish.{artifact_type}",
    )
    body = response.json()
    revision = body.get("stateRevision")
    if not isinstance(revision, int):
        raise RuntimeError("NestJS publish response omitted stateRevision")
    return revision


def _transition_current(
    repo: AgentRunRepository,
    run_id: str,
    from_statuses: set[str],
    to_status: str,
    stage: str,
    error: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    current = repo.get(run_id)
    expected_revision = int(current["revision"])

    def transition_once() -> Dict[str, Any]:
        try:
            return repo.transition(
                run_id,
                expected_revision=expected_revision,
                from_statuses=from_statuses,
                to_status=to_status,
                stage=stage,
                error=error,
            )
        except AgentRunConflict:
            latest = repo.get(run_id)
            # 写入已在服务端成功、但响应在网络中丢失时，按目标状态识别为幂等成功。
            if (
                int(latest.get("revision") or 0) == expected_revision + 1
                and latest.get("status") == to_status
                and latest.get("stage") == stage
            ):
                return latest
            raise

    return _repository_call(
        repo,
        run_id,
        operation=f"agent-run.transition.{to_status}",
        call=transition_once,
    )


def _patch_current(repo: AgentRunRepository, run_id: str, fields: Dict[str, Any]) -> Dict[str, Any]:
    current = repo.get(run_id)
    expected_revision = int(current["revision"])

    def patch_once() -> Dict[str, Any]:
        try:
            return repo.patch(
                run_id,
                expected_revision=expected_revision,
                set_fields=fields,
            )
        except AgentRunConflict:
            latest = repo.get(run_id)
            if (
                int(latest.get("revision") or 0) == expected_revision + 1
                and all(_dotted_value(latest, key) == value for key, value in fields.items())
            ):
                return latest
            raise

    return _repository_call(
        repo,
        run_id,
        operation="agent-run.patch",
        call=patch_once,
    )


def _dotted_value(value: Dict[str, Any], path: str) -> Any:
    current: Any = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _repository_call(
    repo: AgentRunRepository,
    run_id: str,
    *,
    operation: str,
    call,
    preserve_conflict: bool = False,
) -> Dict[str, Any]:
    retry_events: list[Dict[str, Any]] = []
    try:
        result = retry_call(
            call,
            owner="agent_run_repository",
            operation=operation,
            retry_events=retry_events,
        )
    except StageExecutionError as exc:
        # lease 竞争不是当前执行失败。调用方需要识别“已有执行者”，
        # 因此该场景保留仓储层冲突类型，不转换为 Run 的 stale 状态。
        if preserve_conflict and exc.category == "conflict":
            raise AgentRunConflict(str(exc)) from exc
        raise
    for retry_event in retry_events:
        try:
            repo.append_event(
                run_id,
                event_type="retry_scheduled",
                stage=str(result.get("stage") or "repository"),
                data=retry_event,
            )
        except Exception:
            logger.exception("Failed to persist repository retry event for AgentRun %s", run_id)
    return result


def _record_provider_usage(
    repo: AgentRunRepository,
    run_id: str,
    accumulator: ProviderUsageAccumulator,
    *,
    tool_calls: int = 0,
) -> None:
    accumulator.tool_calls += max(int(tool_calls), 0)
    # usage record_id 保证幂等，因此瞬时 Mongo 故障可以安全重试。
    retry_call(
        lambda: repo.add_usage(run_id, accumulator.as_delta()),
        owner="agent_run_usage_repository",
        operation="agent-run.add-usage",
    )


def _acquire_segment(repo: AgentRunRepository, run_id: str, stage: str) -> Dict[str, Any]:
    lease_id = str(uuid4())
    current = repo.get(run_id)
    expected_revision = int(current["revision"])

    def acquire_once() -> Dict[str, Any]:
        try:
            return repo.acquire_lease(
                run_id,
                expected_revision=expected_revision,
                stage=stage,
                lease_id=lease_id,
                ttl_seconds=SUPERVISOR_SEGMENT_TIMEOUT_SECONDS + 30,
            )
        except AgentRunConflict:
            latest = repo.get(run_id)
            if (
                int(latest.get("revision") or 0) == expected_revision + 1
                and str((latest.get("lease") or {}).get("id") or "") == lease_id
            ):
                return latest
            raise

    return _repository_call(
        repo,
        run_id,
        operation="agent-run.acquire-lease",
        call=acquire_once,
        preserve_conflict=True,
    )


async def _publish_and_record(
    repo: AgentRunRepository,
    run_id: str,
    expected_revision: int,
    artifact_type: str,
    payload: Dict[str, Any],
) -> int:
    run = repo.get(run_id)
    if current_session_revision(run) != expected_revision:
        raise SessionRevisionConflict(
            f"expected revision {expected_revision} does not match run revision "
            f"{current_session_revision(run)}"
        )
    next_revision = await _publish_artifact(run, expected_revision, artifact_type, payload)
    output_name = {
        "task_spec": "task_spec",
        "recommended_model": "recommended_model",
        "model_contract": "model_contract",
        "alignment_result": "alignment",
    }.get(artifact_type)
    publication_path = (
        f"work.{output_name}.published_session_revision"
        if output_name
        else "work.slots.published_session_revision"
    )
    _patch_current(
        repo,
        run_id,
        {
            "session_revision": next_revision,
            publication_path: next_revision,
        },
    )
    return next_revision


def _original_query(run: Dict[str, Any]) -> str:
    """读取不可变的原始问题；修复提示词完全由各子图节点负责。"""
    return str((((run.get("snapshots") or {}).get("input") or {}).get("query")) or "")

# 把“权威执行状态”转换成某次专业智能体调用所需的临时输入
def _planning_state(
    run: Dict[str, Any],
    *,
    stage: str,
    attempt: int,
    task_spec: Dict[str, Any],
) -> Dict[str, Any]:
    query = _original_query(run)
    request_id = f"{run['_id']}:{stage}:{attempt}"
    task_hash = build_task_hash(task_spec) if task_spec else ""
    return {
        "messages": [HumanMessage(content=query, id=f"msg_{request_id}")],
        "llm_calls": 0,
        "tool_call_count": 0,
        "request_id": request_id,
        "user_id": run["user_id"],
        "latest_user_query": query,
        "model_selection_requested": is_explicit_model_selection_request(query),
        "Task_spec": task_spec,
        "task_hash": task_hash,
        "tool_scope_id": task_hash,
    }


def _validate_task_spec_before_model_selection(state: Dict[str, Any]) -> None:
    """仅在用户未明确选择模型时执行任务规范必填校验。"""
    if state.get("model_selection_requested"):
        return
    try:
        validate_task_spec(state.get("Task_spec") or {})
    except ValidationFailure as exc:
        logger.warning("任务规范最终校验失败: %s", exc)
        raise StageExecutionError(
            code="FINAL_TASK_SPEC_INVALID",
            message="请补充任务目标，例如要处理的对象、区域或时间范围。",
            category="business",
            owner="supervisor_final_validator",
            retryable=False,
            operation="task-spec.final-validate",
            issues=[
                ValidationIssue(
                    code="FINAL_TASK_SPEC_INVALID",
                    category="business",
                    message="任务信息不完整，请补充任务目标后再试。",
                    repairable=False,
                    action="ask_user",
                    owner="supervisor_final_validator",
                )
            ],
        ) from exc

def _planning_parent_input(
    state: Dict[str, Any],
    *,
    run_id: str,
    start_stage: str,
) -> Dict[str, Any]:
    """
    构建规划父图的输入状态，包含运行 ID 和起始阶段。
    """
    return {
        **state,
        "planning_parent_run_id": run_id,
        "planning_parent_start": start_stage,
    }


def _planning_parent_stream_item(item: Any) -> tuple[tuple[str, ...], str, Any]:
    """
    将规划父图的流式输出项解析为命名空间、模式和数据。
    """
    if isinstance(item, dict) and {"type", "ns", "data"}.issubset(item):
        return tuple(item["ns"] or ()), str(item["type"]), item["data"]

    namespace: tuple[str, ...] = ()
    payload = item
    if isinstance(item, tuple) and len(item) == 3 and isinstance(item[0], tuple):
        return tuple(item[0]), str(item[1]), item[2]
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], tuple):
        namespace = tuple(item[0])
        payload = item[1]
    if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], str):
        return namespace, payload[0], payload[1]
    return namespace, "updates", payload


def _planning_stage_from_namespace(namespace: tuple[str, ...]) -> Optional[str]:
    if not namespace:
        return None
    stage = str(namespace[0]).split(":", 1)[0]
    return stage if stage in {"task-spec", "model-recommend", "model-contract"} else None


async def _stream_planning_parent_stage(
    parent_graph: Any,
    *,
    stage: str,
    input_state: Optional[Dict[str, Any]],
    run_id: str,
    recursion_limit: int,
    callbacks: list[Any],
    stream_mode: list[str],
) -> AsyncIterator[tuple[str, Any]]:
    """流式转发父图中指定子图的事件。"""
    async for item in parent_graph.astream(
        input_state,
        config={
            "recursion_limit": recursion_limit,
            "configurable": {"thread_id": run_id},
            "callbacks": callbacks,
        },
        stream_mode=stream_mode,
        subgraphs=True,
    ):
        namespace, mode, chunk = _planning_parent_stream_item(item)
        if _planning_stage_from_namespace(namespace) == stage:
            yield mode, chunk


def _interrupt_payload(chunk: Any) -> Dict[str, Any]:
    if not isinstance(chunk, dict):
        return {}
    values = chunk.get("__interrupt__") or []
    if not isinstance(values, (list, tuple)):
        values = [values]
    if not values:
        return {}
    value = getattr(values[0], "value", values[0])
    return dict(value) if isinstance(value, dict) else {}


async def _wait_for_planning_interrupt(
    parent_graph: Any,
    *,
    run_id: str,
    status: str,
) -> Dict[str, Any]:
    """继续父图，直到进入指定的用户等待中断。"""
    async for item in parent_graph.astream(
        None,
        config={"configurable": {"thread_id": run_id}},
        stream_mode=["updates"],
    ):
        namespace, mode, chunk = _planning_parent_stream_item(item)
        if namespace or mode != "updates":
            continue
        payload = _interrupt_payload(chunk)
        if payload.get("status") == status:
            return payload
    raise RuntimeError(f"规划父图未进入 {status} 中断")


async def _resume_data_wait(parent_graph: Any, run_id: str) -> None:
    """数据已完成扫描后结束父图中的等待中断。"""
    snapshot = await parent_graph.aget_state(
        {"configurable": {"thread_id": run_id}}
    )
    if "wait-for-data" not in set(getattr(snapshot, "next", ()) or ()):
        return
    await parent_graph.ainvoke(
        Command(resume={"status": "data_ready"}),
        config={"configurable": {"thread_id": run_id}},
    )


async def _publish_validated_stage(
    repo: AgentRunRepository,
    run_id: str,
    *,
    artifact_type: str,
    candidate_key: str,
    payload: Dict[str, Any],
    attempt: int,
    extra_candidates: Optional[Dict[str, Any]] = None,
) -> int:
    output_name = {
        "task_spec": "task_spec",
        "recommended_model": "recommended_model",
        "model_contract": "model_contract",
        "alignment_result": "alignment",
    }[artifact_type]
    record = {
        "value": _json_safe(payload),
        "attempt": attempt,
        "published_session_revision": None,
        "evidence": _json_safe(extra_candidates or {}),
        "error": None,
    }
    _patch_current(repo, run_id, {f"work.{output_name}": record})
    current = repo.get(run_id)
    published_revision = output_record(current, output_name).get("published_session_revision")
    if published_revision is not None:
        return int(published_revision)
    return await _publish_and_record(
        repo,
        run_id,
        current_session_revision(current),
        artifact_type,
        _json_safe(payload),
    )


def _record_missing_business_input(
    repo: AgentRunRepository,
    run_id: str,
    *,
    candidate: Dict[str, Any],
    issues: list[Dict[str, Any]],
) -> None:
    """将任务规范中断投影为供 API 和 SSE 消费的运行状态。"""
    error = {
        "type": "input",
        "message": "缺少必要业务信息",
        "retryable": False,
        "details": {
            "code": "MISSING_BUSINESS_INPUT",
            "category": "input",
            "owner": "task_business_validate",
            "attempts": 1,
            "issues": _json_safe(issues),
        },
    }
    _patch_current(
        repo,
        run_id,
        {
            "work.task_spec": {
                "value": _json_safe(candidate),
                "attempt": 1,
                "published_session_revision": None,
                "evidence": {},
                "error": error,
            }
        },
    )
    _transition_current(
        repo,
        run_id,
        {"running"},
        "waiting_for_input",
        "task-spec",
        error,
    )


_REPAIR_NODE_OWNERS = {
    "task_generate_node": ("task_structured_output", "schema_repair_count"),
    "contract_batch_generate_node": (
        "contract_batch_structured_output",
        "schema_repair_count",
    ),
    "contract_batch_business_subgraph": (
        "batch_business_repair",
        "business_repair_count",
    ),
}


def _graph_diagnostic_events(
    repo: AgentRunRepository,
    run_id: str,
    *,
    stage: str,
    node: str,
    output: Dict[str, Any],
) -> list[Dict[str, Any]]:
    events: list[Dict[str, Any]] = []
    repair_info = _REPAIR_NODE_OWNERS.get(node)
    owner = repair_info[0] if repair_info else ""
    repair_count = int(output.get(repair_info[1]) or 0) if repair_info else 0
    attempts = repair_count or 1
    if owner and repair_count:
        events.append(
            _event(
                repo,
                run_id,
                "repair_started",
                stage,
                {"owner": owner, "attempts": attempts},
            )
        )
    for retry_event in output.get("retry_events") or []:
        events.append(_event(repo, run_id, "retry_scheduled", stage, retry_event))
    for issue_key in ("schema_issues", "business_issues"):
        issues = output.get(issue_key) or []
        if not issues:
            continue
        first = issues[0] if isinstance(issues[0], dict) else {}
        events.append(
            _event(
                repo,
                run_id,
                "validation_failed",
                stage,
                {
                    "code": str(first.get("code") or "VALIDATION_FAILED"),
                    "category": str(first.get("category") or "business"),
                    "owner": str(first.get("owner") or owner or "unknown"),
                    "retryable": False,
                    "attempts": attempts,
                    "issues": issues,
                },
            )
        )
    return events

# 启动一个新的 Agent 执行任务，并返回一个异步迭代器，用于流式传输任务执行过程中的事件和状态更新。
async def start_stream(run_id: str) -> AsyncIterator[str]:
    repo = get_repository()
    run = repo.get(run_id)
    yield _sse(_event(repo, run_id, "run_created", "created", {"status": run["status"]}))

    can_resume = run["status"] == "running" and run["stage"] in {
        "task-spec", "model-recommend", "model-contract"
    }
    if run["status"] not in {"pending", "waiting_for_input"} and not can_resume:
        yield _sse(_event(repo, run_id, "error", run["stage"], {"message": "run cannot start"}))
        return

    if run["status"] != "running":
        run = _transition_current(repo, run_id, {run["status"]}, "running", "task-spec")
    try:
        _acquire_segment(repo, run_id, str(repo.get(run_id)["stage"]))
    except AgentRunConflict:
        yield _sse(_event(repo, run_id, "status_changed", "task-spec", {"status": "running", "alreadyActive": True}))
        return
    try:
        planning_parent_graph = get_planning_parent_graph()
    except Exception as exc:
        failure, error, status = _persist_classified_failure(
            repo,
            run_id,
            stage="task-spec",
            exc=exc,
            owner="planning_parent_checkpoint",
            operation="planning-parent.initialize",
        )
        for retry_event in failure.retry_events:
            yield _sse(_event(repo, run_id, "retry_scheduled", "task-spec", retry_event))
        event_type = "final" if status == "stale" else "error"
        yield _sse(_event(repo, run_id, event_type, status, _run_error_event_data(error, status=status)))
        return
    yield _sse(_event(repo, run_id, "status_changed", "task-spec", {"status": "running"}))

    active_model_usage: Optional[ProviderUsageAccumulator] = None
    active_model_usage_token: Any = None

    async def execute() -> AsyncIterator[str]:
        """
        执行任务的主要逻辑，包括任务规范验证、模型推荐和合同验证等阶段
        并通过异步迭代器返回每个阶段的事件和状态更新
        """
        nonlocal active_model_usage, active_model_usage_token
        planning_parent_started = False

        task_record = output_record(repo.get(run_id), "task_spec")
        stored_task = task_record.get("value") or {}
        stored_task_revision = task_record.get("published_session_revision")
        task_state: Dict[str, Any]
        if stored_task_revision is not None and stored_task:
            task_state = _planning_state(
                run,
                stage="task-spec",
                attempt=1,
                task_spec=stored_task,
            )
            _validate_task_spec_before_model_selection(task_state)
            revision = int(stored_task_revision)
            yield _sse(
                _event(
                    repo,
                    run_id,
                    "artifact_validated",
                    "task-spec",
                    {
                        "artifactType": "task_spec",
                        "sessionRevision": revision,
                        "alreadyPublished": True,
                    },
                )
            )
        else:
            _patch_current(repo, run_id, {"stage": "task-spec"})
            yield _sse(_event(repo, run_id, "stage_started", "task-spec", {"attempt": 1}))
            task_input = _planning_state(
                run,
                stage="task-spec",
                attempt=1,
                task_spec=(
                    ((run.get("snapshots") or {}).get("session") or {}).get("task_spec")
                    or {}
                ),
            )
            task_state = dict(task_input)
            task_usage = ProviderUsageAccumulator(scope="task-spec")
            planning_parent_started = True
            try:
                with usage_scope(task_usage):
                    async for mode, chunk in _stream_planning_parent_stage(
                        planning_parent_graph,
                        stage="task-spec",
                        input_state=_planning_parent_input(
                            task_input,
                            run_id=run_id,
                            start_stage="task-spec",
                        ),
                        run_id=run_id,
                        recursion_limit=50,
                        callbacks=[ProviderUsageCallback(task_usage, "gpt-4o-mini")],
                        stream_mode=["updates", "values"],
                    ):
                        if mode == "values" and isinstance(chunk, dict):
                            task_state = dict(chunk)
                        elif mode == "updates" and isinstance(chunk, dict):
                            for node, output in chunk.items():
                                if not isinstance(output, dict):
                                    continue
                                task_state.update(output)
                                for event in _graph_diagnostic_events(
                                    repo,
                                    run_id,
                                    stage="task-spec",
                                    node=node,
                                    output=output,
                                ):
                                    yield _sse(event)
            finally:
                _record_provider_usage(repo, run_id, task_usage)

            task_spec = task_state.get("Task_spec") or {}
            if task_state.get("requires_user_input"):
                issues = list(task_state.get("business_issues") or [])
                _record_missing_business_input(
                    repo,
                    run_id,
                    candidate=task_spec,
                    issues=issues,
                )
                yield _sse(
                    _event(
                        repo,
                        run_id,
                        "final",
                        "task-spec",
                        {
                            "status": "waiting_for_input",
                            "code": "MISSING_BUSINESS_INPUT",
                            "category": "input",
                            "owner": "task_business_validate",
                            "retryable": False,
                            "attempts": 1,
                            "issues": issues,
                        },
                    )
                )
                return
            _validate_task_spec_before_model_selection(task_state)
            revision = await _publish_validated_stage(
                repo,
                run_id,
                artifact_type="task_spec",
                candidate_key="Task_spec",
                payload=task_spec,
                attempt=1,
            )
            yield _sse(
                _event(
                    repo,
                    run_id,
                    "artifact_validated",
                    "task-spec",
                    {"artifactType": "task_spec", "sessionRevision": revision},
                )
            )

        model_record = output_record(repo.get(run_id), "recommended_model")
        stored_model = model_record.get("value") or {}
        model_evidence = model_record.get("evidence") or {}
        stored_model_revision = model_record.get("published_session_revision")
        model_state: Dict[str, Any]
        if stored_model_revision is not None and stored_model:
            validate_recommended_model(stored_model, model_evidence.get("tool_results") or {})
            model_state = {
                **task_state,
                "recommended_model": stored_model,
                "tool_results": model_evidence.get("tool_results") or {},
            }
            revision = int(stored_model_revision)
            yield _sse(
                _event(
                    repo,
                    run_id,
                    "artifact_validated",
                    "model-recommend",
                    {
                        "artifactType": "recommended_model",
                        "sessionRevision": revision,
                        "alreadyPublished": True,
                    },
                )
            )
        else:
            _patch_current(repo, run_id, {"stage": "model-recommend"})
            yield _sse(
                _event(repo, run_id, "stage_started", "model-recommend", {"attempt": 1})
            )
            model_input = {
                **task_state,
                **_planning_state(
                    run,
                    stage="model-recommend",
                    attempt=1,
                    task_spec=task_state.get("Task_spec") or {},
                ),
                "recommended_model": {},
            }
            model_state = dict(model_input)
            model_usage = ProviderUsageAccumulator(scope="model-recommend")
            model_usage_token = bind_usage_accumulator(model_usage)
            active_model_usage = model_usage
            active_model_usage_token = model_usage_token
            tool_calls_before = int(model_input.get("tool_call_count") or 0)
            parent_input = None
            if not planning_parent_started:
                parent_input = _planning_parent_input(
                    model_input,
                    run_id=run_id,
                    start_stage="model-recommend",
                )
                planning_parent_started = True
            try:
                async for mode, chunk in _stream_planning_parent_stage(
                    planning_parent_graph,
                    stage="model-recommend",
                    input_state=parent_input,
                    run_id=run_id,
                    recursion_limit=50,
                    callbacks=[ProviderUsageCallback(model_usage, "gpt-4o-mini")],
                    stream_mode=["messages", "updates", "values"],
                ):
                    if mode == "messages":
                        message, metadata = chunk if isinstance(chunk, tuple) else (chunk, {})
                        if metadata.get("langgraph_node") == "recommend_model_node" and isinstance(
                            message, AIMessageChunk
                        ):
                            content = _text(message.content)
                            if content and not message.tool_call_chunks:
                                yield _sse(
                                    _event(
                                        repo,
                                        run_id,
                                        "token",
                                        "model-recommend",
                                        {"text": content},
                                    )
                                )
                        continue
                    if mode == "values" and isinstance(chunk, dict):
                        model_state = dict(chunk)
                        continue
                    if mode != "updates" or not isinstance(chunk, dict):
                        continue
                    for node, output in chunk.items():
                        if not isinstance(output, dict):
                            continue
                        model_state.update(output)
                        for event in _graph_diagnostic_events(
                            repo,
                            run_id,
                            stage="model-recommend",
                            node=node,
                            output=output,
                        ):
                            yield _sse(event)
                        if node == "recommend_model_node":
                            for message in output.get("messages") or []:
                                for call in getattr(message, "tool_calls", []) or []:
                                    yield _sse(
                                        _event(repo, run_id, "tool_call", "model-recommend", call)
                                    )
                        elif node == "tool_node":
                            for message in output.get("messages") or []:
                                try:
                                    value = json.loads(message.content)
                                except Exception:
                                    value = message.content
                                yield _sse(
                                    _event(
                                        repo,
                                        run_id,
                                        "tool_result",
                                        "model-recommend",
                                        {
                                            "tool": getattr(message, "tool_name", "unknown"),
                                            "result": value,
                                        },
                                    )
                                )
            finally:
                reset_usage_accumulator(model_usage_token)
                active_model_usage_token = None
                _record_provider_usage(
                    repo,
                    run_id,
                    model_usage,
                    tool_calls=max(
                        int(model_state.get("tool_call_count") or 0) - tool_calls_before,
                        0,
                    ),
                )
                active_model_usage = None

            authoritative_model = model_state.get("recommended_model") or {}
            # Session 和已验证产物只发布兼容的四个权威字段；内部范围标识留在图状态中。
            recommended_model = {
                "name": authoritative_model.get("name") or "",
                "md5": authoritative_model.get("md5") or "",
                "description": authoritative_model.get("description") or "",
                "workflow": authoritative_model.get("workflow") or [],
            }
            tool_results = model_state.get("tool_results") or {}
            try:
                validate_recommended_model(recommended_model, tool_results)
            except ValidationFailure as exc:
                raise StageExecutionError(
                    code="FINAL_RECOMMENDATION_INVALID",
                    message=str(exc),
                    category="business",
                    owner="supervisor_final_validator",
                    retryable=False,
                    operation="model-recommend.final-validate",
                    issues=[
                        ValidationIssue(
                            code="FINAL_RECOMMENDATION_INVALID",
                            category="business",
                            message=issue,
                            repairable=False,
                            action="fail",
                            owner="supervisor_final_validator",
                        )
                        for issue in exc.issues
                    ],
                ) from exc
            revision = await _publish_validated_stage(
                repo,
                run_id,
                artifact_type="recommended_model",
                candidate_key="recommended_model",
                payload=recommended_model,
                attempt=1,
                extra_candidates={
                    "tool_results": tool_results,
                },
            )
            yield _sse(
                _event(
                    repo,
                    run_id,
                    "artifact_validated",
                    "model-recommend",
                    {"artifactType": "recommended_model", "sessionRevision": revision},
                )
            )

        contract_record = output_record(repo.get(run_id), "model_contract")
        stored_contract = contract_record.get("value") or {}
        stored_contract_revision = contract_record.get("published_session_revision")
        workflow_inputs = extract_workflow_inputs(model_state.get("recommended_model") or {})
        if stored_contract_revision is not None and stored_contract:
            validate_model_contract(stored_contract, workflow_inputs)
            revision = int(stored_contract_revision)
            yield _sse(
                _event(
                    repo,
                    run_id,
                    "artifact_validated",
                    "model-contract",
                    {
                        "artifactType": "model_contract",
                        "sessionRevision": revision,
                        "alreadyPublished": True,
                    },
                )
            )
        else:
            _patch_current(repo, run_id, {"stage": "model-contract"})
            yield _sse(
                _event(repo, run_id, "stage_started", "model-contract", {"attempt": 1})
            )
            contract_input = {
                **model_state,
                "Model_contract": {},
                "model_contract_scope_id": "",
            }
            contract_state = dict(contract_input)
            contract_usage = ProviderUsageAccumulator(scope="model-contract")
            parent_input = None
            if not planning_parent_started:
                parent_input = _planning_parent_input(
                    contract_input,
                    run_id=run_id,
                    start_stage="model-contract",
                )
                planning_parent_started = True
            try:
                with usage_scope(contract_usage):
                    async for mode, chunk in _stream_planning_parent_stage(
                        planning_parent_graph,
                        stage="model-contract",
                        input_state=parent_input,
                        run_id=run_id,
                        recursion_limit=100,
                        callbacks=[ProviderUsageCallback(contract_usage, "gpt-4o-mini")],
                        stream_mode=["updates", "values"],
                    ):
                        if mode == "values" and isinstance(chunk, dict):
                            contract_state = dict(chunk)
                        elif mode == "updates" and isinstance(chunk, dict):
                            for node, output in chunk.items():
                                if not isinstance(output, dict):
                                    continue
                                contract_state.update(output)
                                for event in _graph_diagnostic_events(
                                    repo,
                                    run_id,
                                    stage="model-contract",
                                    node=node,
                                    output=output,
                                ):
                                    yield _sse(event)
            finally:
                _record_provider_usage(repo, run_id, contract_usage)
            contract = contract_state.get("Model_contract") or {}
            try:
                validate_model_contract(contract, workflow_inputs)
            except ValidationFailure as exc:
                raise StageExecutionError(
                    code="FINAL_CONTRACT_INVALID",
                    message=str(exc),
                    category="system",
                    owner="supervisor_final_validator",
                    retryable=False,
                    operation="model-contract.final-validate",
                ) from exc
            revision = await _publish_validated_stage(
                repo,
                run_id,
                artifact_type="model_contract",
                candidate_key="Model_contract",
                payload=contract,
                attempt=1,
            )
            yield _sse(
                _event(
                    repo,
                    run_id,
                    "artifact_validated",
                    "model-contract",
                    {"artifactType": "model_contract", "sessionRevision": revision},
                )
            )

        if planning_parent_started:
            await _wait_for_planning_interrupt(
                planning_parent_graph,
                run_id=run_id,
                status="waiting_for_data",
            )
        _transition_current(
            repo,
            run_id,
            {"running"},
            "waiting_for_data",
            "waiting-for-data",
        )
        yield _sse(
            _event(
                repo,
                run_id,
                "final",
                "waiting-for-data",
                {"status": "waiting_for_data", "sessionRevision": revision},
            )
        )

    try:
        async with asyncio.timeout(SUPERVISOR_SEGMENT_TIMEOUT_SECONDS):
            async for item in execute():
                yield item
    except StageExecutionError as exc:
        current = repo.get(run_id)
        target_status = "stale" if exc.category == "conflict" else "failed"
        error = exc.as_run_error(stage=str(current.get("stage") or "planning"))
        for retry_event in exc.retry_events:
            yield _sse(
                _event(
                    repo,
                    run_id,
                    "retry_scheduled",
                    current["stage"],
                    retry_event,
                )
            )
        if current["status"] not in TERMINAL_STATUSES:
            _transition_current(
                repo,
                run_id,
                {current["status"]},
                target_status,
                "stale" if target_status == "stale" else current["stage"],
                error,
            )
        details = error.get("details") or {}
        yield _sse(
            _event(
                repo,
                run_id,
                "final" if target_status == "stale" else "error",
                "stale" if target_status == "stale" else current["stage"],
                {
                    "status": target_status,
                    "message": str(exc),
                    "code": details.get("code"),
                    "category": details.get("category"),
                    "owner": details.get("owner"),
                    "retryable": error.get("retryable", False),
                    "attempts": details.get("attempts", 1),
                    "issues": details.get("issues") or [],
                },
            )
        )
    except SessionRevisionConflict as exc:
        current = repo.get(run_id)
        error = _session_revision_failure(exc, stage=str(current.get("stage") or "planning"))
        if current["status"] not in TERMINAL_STATUSES:
            _transition_current(repo, run_id, {current["status"]}, "stale", "stale", error)
        yield _sse(_event(repo, run_id, "final", "stale", _session_revision_event_data(error)))
    except asyncio.CancelledError:
        _schedule_recovery(run_id)
        raise
    except Exception as exc:
        logger.exception("AgentRun planning failed: %s", run_id)
        current = repo.get(run_id)
        failure = classify_exception(
            exc,
            owner="supervisor",
            operation=f"agent-run.{current.get('stage') or 'planning'}",
        )
        error = failure.as_run_error(stage=str(current.get("stage") or "planning"))
        if current["status"] not in TERMINAL_STATUSES:
            _transition_current(
                repo,
                run_id,
                {current["status"]},
                "failed",
                current["stage"],
                error,
            )
        details = error.get("details") or {}
        yield _sse(
            _event(
                repo,
                run_id,
                "error",
                current["stage"],
                {
                    "status": "failed",
                    "message": str(failure),
                    "code": details.get("code"),
                    "category": details.get("category"),
                    "owner": details.get("owner"),
                    "retryable": error.get("retryable", False),
                    "attempts": details.get("attempts", 1),
                    "issues": details.get("issues") or [],
                },
            )
        )
    finally:
        if active_model_usage is not None:
            if active_model_usage_token is not None:
                reset_usage_accumulator(active_model_usage_token)
            _record_provider_usage(repo, run_id, active_model_usage)


async def _scan_one(
    repo: AgentRunRepository,
    run_id: str,
    binding: SlotBinding,
    semaphore: asyncio.Semaphore,
    queue: asyncio.Queue,
) -> Dict[str, Any]:
    async with semaphore:
        repo.stale_running_slots(run_id, binding.slot_id)
        await queue.put(_event(repo, run_id, "slot_started", "data-scan", {"slotId": binding.slot_id}))
        last_error: Optional[Exception] = None
        first_attempt = repo.next_slot_attempt(run_id, binding.slot_id)
        for attempt in range(first_attempt, first_attempt + MAX_SCAN_ATTEMPTS):
            slot = repo.begin_slot(
                run_id=run_id,
                slot_id=binding.slot_id,
                file_id=binding.file_id,
                file_path=binding.file_path,
                input_binding_revision=binding.input_binding_revision,
                input_hash=binding.input_hash,
                attempt=attempt,
                required=binding.required,
            )
            try:
                state: DataScanState = {
                    "messages": [],
                    "file_path": binding.file_path,
                    "facts": {},
                    "profile": {},
                    "status": "processing",
                }
                scan_usage = ProviderUsageAccumulator(
                    scope=f"data-scan:{binding.slot_id}:attempt-{attempt}"
                )
                try:
                    with usage_scope(scan_usage):
                        result = await asyncio.wait_for(
                            data_scan_agent.ainvoke(
                                state,
                                config={
                                    "recursion_limit": 50,
                                    "callbacks": [ProviderUsageCallback(scan_usage, "gpt-4o-mini")],
                                },
                            ),
                            timeout=DATA_SCAN_TIMEOUT_SECONDS,
                        )
                finally:
                    _record_provider_usage(repo, run_id, scan_usage)
                profile = result.get("profile") or {}
                validate_data_profile(profile)
                finished = repo.finish_slot(
                    run_id=run_id,
                    slot_id=binding.slot_id,
                    input_binding_revision=binding.input_binding_revision,
                    input_hash=binding.input_hash,
                    attempt=attempt,
                    expected_revision=slot["revision"],
                    status="succeeded",
                    profile=profile,
                )
                await queue.put(
                    _event(
                        repo,
                        run_id,
                        "slot_completed",
                        "data-scan",
                        {"slotId": binding.slot_id, "status": "succeeded", "attempt": attempt},
                    )
                )
                return {"binding": binding, "slot": finished, "profile": profile}
            except asyncio.TimeoutError as exc:
                last_error = exc
                repo.finish_slot(
                    run_id=run_id,
                    slot_id=binding.slot_id,
                    input_binding_revision=binding.input_binding_revision,
                    input_hash=binding.input_hash,
                    attempt=attempt,
                    expected_revision=slot["revision"],
                    status="timed_out",
                    error={"message": f"scan timed out after {DATA_SCAN_TIMEOUT_SECONDS}s"},
                )
            except asyncio.CancelledError:
                try:
                    repo.finish_slot(
                        run_id=run_id,
                        slot_id=binding.slot_id,
                        input_binding_revision=binding.input_binding_revision,
                        input_hash=binding.input_hash,
                        attempt=attempt,
                        expected_revision=slot["revision"],
                        status="stale",
                        error={"message": "scan segment cancelled"},
                    )
                except AgentRunConflict:
                    pass
                raise
            except Exception as exc:
                last_error = exc
                repo.finish_slot(
                    run_id=run_id,
                    slot_id=binding.slot_id,
                    input_binding_revision=binding.input_binding_revision,
                    input_hash=binding.input_hash,
                    attempt=attempt,
                    expected_revision=slot["revision"],
                    status="failed",
                    error={"message": str(exc)},
                )

        status = "timed_out" if isinstance(last_error, asyncio.TimeoutError) else "failed"
        last_attempt = first_attempt + MAX_SCAN_ATTEMPTS - 1
        await queue.put(
            _event(
                repo,
                run_id,
                "slot_completed",
                "data-scan",
                {"slotId": binding.slot_id, "status": status, "attempt": last_attempt},
            )
        )
        return {"binding": binding, "slot": None, "profile": None, "error": str(last_error)}


async def data_scan_stream(run_id: str, request: DataScanRequest) -> AsyncIterator[str]:
    repo = get_repository()
    run = repo.get(run_id)
    yield _sse(_event(repo, run_id, "run_created", run["stage"], {"status": run["status"]}))
    can_resume = run["status"] == "running" and run["stage"] == "data-scan"
    if run["status"] not in {"waiting_for_data", "waiting_for_alignment"} and not can_resume:
        yield _sse(_event(repo, run_id, "error", run["stage"], {"message": "run is not waiting for data"}))
        return
    contract_slots = (output_value(run, "model_contract").get("Required_slots") or [])
    known_slot_ids = {str(slot.get("Slot_id") or "") for slot in contract_slots if isinstance(slot, dict)}
    supplied_slot_ids = {binding.slot_id for binding in request.bindings} | set(request.parameter_profiles_by_slot)
    unknown_slot_ids = sorted(supplied_slot_ids - known_slot_ids)
    required_slot_ids = {
        str(slot.get("Slot_id") or "")
        for slot in contract_slots
        if isinstance(slot, dict) and slot.get("Required", True)
    }
    missing_slot_ids = sorted(required_slot_ids - supplied_slot_ids)
    if unknown_slot_ids or missing_slot_ids:
        yield _sse(
            _event(
                repo,
                run_id,
                "final",
                "waiting-for-data",
                {
                    "status": run["status"],
                    "missingSlots": missing_slot_ids,
                    "unknownSlots": unknown_slot_ids,
                },
            )
        )
        return
    if not can_resume:
        _patch_current(
            repo,
            run_id,
            {
                "work.slots": {"items": {}, "published_session_revision": None},
                "work.alignment": {
                    "value": {},
                    "attempt": 0,
                    "published_session_revision": None,
                    "evidence": {},
                    "error": None,
                },
            },
        )
    if run["status"] != "running":
        _transition_current(repo, run_id, {run["status"]}, "running", "data-scan")
    try:
        _acquire_segment(repo, run_id, "data-scan")
    except AgentRunConflict:
        yield _sse(_event(repo, run_id, "status_changed", "data-scan", {"status": "running", "alreadyActive": True}))
        return
    yield _sse(_event(repo, run_id, "stage_started", "data-scan", {"status": "running", "slotCount": len(request.bindings)}))

    queue: asyncio.Queue = asyncio.Queue()
    semaphore = asyncio.Semaphore(DATA_SCAN_MAX_CONCURRENCY)
    tasks = [
        asyncio.create_task(_scan_one(repo, run_id, binding, semaphore, queue))
        for binding in request.bindings
    ]
    gather_task = asyncio.gather(*tasks, return_exceptions=True)
    try:
        async with asyncio.timeout(SUPERVISOR_SEGMENT_TIMEOUT_SECONDS):
            while not gather_task.done() or not queue.empty():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.25)
                    yield _sse(event)
                except asyncio.TimeoutError:
                    continue
            results = await gather_task

        normalized = []
        for binding, item in zip(request.bindings, results):
            if isinstance(item, dict):
                normalized.append(item)
            else:
                normalized.append({"binding": binding, "slot": None, "profile": None, "error": str(item)})
        required_failures = [
            item for item in normalized if item.get("profile") is None and item["binding"].required
        ]
        if required_failures:
            _transition_current(
                repo,
                run_id,
                {"running"},
                "waiting_for_data",
                "waiting-for-data",
                {"slots": [item["binding"].slot_id for item in required_failures]},
            )
            yield _sse(
                _event(
                    repo,
                    run_id,
                    "final",
                    "waiting-for-data",
                    {"status": "waiting_for_data", "failedSlots": [item["binding"].slot_id for item in required_failures]},
                )
            )
            return

        if request.parameter_profiles_by_slot:
            parameter_fields = {}
            for slot_id, profile in request.parameter_profiles_by_slot.items():
                parameter_fields[f"work.slots.items.{slot_id}"] = {
                    "binding": {
                        "file_id": "",
                        "file_path": "",
                        "input_hash": "inline-parameter",
                        "revision": 1,
                        "required": True,
                    },
                    "status": "succeeded",
                    "revision": 0,
                    "attempt": 1,
                    "profile": profile,
                    "error": None,
                }
            _patch_current(repo, run_id, parameter_fields)

        current = repo.get(run_id)
        profiles = profiles_by_slot(current)
        degraded_slots = degraded_slot_ids(current)
        published_revision = ((current.get("work") or {}).get("slots") or {}).get(
            "published_session_revision"
        )
        revision = int(published_revision) if published_revision is not None else await _publish_and_record(
            repo, run_id, request.expected_session_revision, "data_profiles", profiles,
        )
        await _resume_data_wait(get_planning_parent_graph(), run_id)
        _transition_current(repo, run_id, {"running"}, "waiting_for_alignment", "waiting-for-alignment")
        yield _sse(
            _event(
                repo,
                run_id,
                "final",
                "waiting-for-alignment",
                {
                    "status": "waiting_for_alignment",
                    "sessionRevision": revision,
                    "degradedSlots": degraded_slots,
                    "dataProfilesBySlot": profiles,
                },
            )
        )
    except SessionRevisionConflict as exc:
        error = _session_revision_failure(exc, stage="data-scan")
        _transition_current(repo, run_id, {"running"}, "stale", "stale", error)
        yield _sse(_event(repo, run_id, "final", "stale", _session_revision_event_data(error)))
    except asyncio.CancelledError:
        _schedule_recovery(run_id)
        raise
    except Exception as exc:
        logger.exception("AgentRun data scan failed: %s", run_id)
        failure, error, status = _persist_classified_failure(
            repo,
            run_id,
            stage="data-scan",
            exc=exc,
            owner="data_scan_supervisor",
            operation="agent-run.data-scan",
        )
        for retry_event in failure.retry_events:
            yield _sse(_event(repo, run_id, "retry_scheduled", "data-scan", retry_event))
        event_type = "final" if status == "stale" else "error"
        yield _sse(_event(repo, run_id, event_type, status, _run_error_event_data(error, status=status)))
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if not gather_task.done():
            gather_task.cancel()
        try:
            await gather_task
        except asyncio.CancelledError:
            pass


def _merged_profile(profiles_by_slot: Dict[str, Any]) -> Dict[str, Any]:
    values = list(profiles_by_slot.values())
    if len(values) == 1:
        return values[0].get("profile") or {}
    return {
        "data_sources": [
            {
                "file_id": item.get("fileId"),
                "form": (item.get("profile") or {}).get("Form"),
                "spatial": (item.get("profile") or {}).get("Spatial"),
                "temporal": (item.get("profile") or {}).get("Temporal"),
            }
            for item in values
        ]
    }


async def alignment_stream(run_id: str, request: AlignmentRequest) -> AsyncIterator[str]:
    repo = get_repository()
    run = repo.get(run_id)
    yield _sse(_event(repo, run_id, "run_created", run["stage"], {"status": run["status"]}))
    can_resume = run["status"] == "running" and run["stage"] == "alignment"
    if run["status"] != "waiting_for_alignment" and not can_resume:
        yield _sse(_event(repo, run_id, "error", run["stage"], {"message": "run is not waiting for alignment"}))
        return
    if run["status"] != "running":
        _transition_current(repo, run_id, {"waiting_for_alignment"}, "running", "alignment")
    try:
        _acquire_segment(repo, run_id, "alignment")
    except AgentRunConflict:
        yield _sse(_event(repo, run_id, "status_changed", "alignment", {"status": "running", "alreadyActive": True}))
        return
    yield _sse(_event(repo, run_id, "stage_started", "alignment", {"status": "running"}))
    current = repo.get(run_id)
    profile_map = profiles_by_slot(current)
    profiles = list(profile_map.values())
    initial: AlignmentState = {
        "messages": [],
        "Task_spec": output_value(current, "task_spec"),
        "Model_contract": output_value(current, "model_contract"),
        "Data_profile": _merged_profile(profile_map),
        "Data_profiles": profiles,
        "auto_transform": request.auto_transform,
        "Alignment_result": {},
        "alignment_status": "processing",
        "status": "processing",
    }
    try:
        result: Dict[str, Any] = {}
        validation_error: Optional[ValidationFailure] = None
        for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
            alignment_usage = ProviderUsageAccumulator(scope=f"alignment:attempt-{attempt}")
            try:
                with usage_scope(alignment_usage):
                    result = await asyncio.wait_for(
                        alignment_agent.ainvoke(
                            initial,
                            config={
                                "recursion_limit": 50,
                                "callbacks": [ProviderUsageCallback(alignment_usage, "gpt-4o-mini")],
                            },
                        ),
                        timeout=SUPERVISOR_SEGMENT_TIMEOUT_SECONDS,
                    )
            finally:
                _record_provider_usage(repo, run_id, alignment_usage)
            try:
                validate_alignment(result.get("Alignment_result") or {}, result.get("alignment_status") or "")
                validation_error = None
                break
            except ValidationFailure as exc:
                validation_error = exc
                yield _sse(
                    _event(repo, run_id, "status_changed", "alignment", {"status": "repairing", "attempt": attempt})
                )
        if validation_error:
            _transition_current(
                repo,
                run_id,
                {"running"},
                "degraded",
                "alignment",
                {"type": "validation", "issues": validation_error.issues},
            )
            yield _sse(
                _event(repo, run_id, "final", "alignment", {"status": "degraded", "issues": validation_error.issues})
            )
            return

        alignment_result = result.get("Alignment_result") or {}
        terminal = (
            "succeeded"
            if result.get("alignment_status") == "matched" and not degraded_slot_ids(repo.get(run_id))
            else "degraded"
        )
        alignment_payload = {
            "result": alignment_result,
            "status": result.get("alignment_status"),
            "runStatus": terminal,
        }
        current = _patch_current(
            repo,
            run_id,
            {
                "work.alignment": {
                    "value": alignment_payload,
                    "attempt": attempt,
                    "published_session_revision": None,
                    "evidence": {},
                    "error": None,
                }
            },
        )
        published_revision = output_record(current, "alignment").get("published_session_revision")
        revision = int(published_revision) if published_revision is not None else await _publish_and_record(
            repo,
            run_id,
            request.expected_session_revision,
            "alignment_result",
            alignment_payload,
        )
        _transition_current(repo, run_id, {"running"}, terminal, "completed")
        yield _sse(
            _event(
                repo,
                run_id,
                "final",
                "completed",
                {"status": terminal, "sessionRevision": revision, "alignmentResult": alignment_result},
            )
        )
    except SessionRevisionConflict as exc:
        error = _session_revision_failure(exc, stage="alignment")
        _transition_current(repo, run_id, {"running"}, "stale", "stale", error)
        yield _sse(_event(repo, run_id, "final", "stale", _session_revision_event_data(error)))
    except asyncio.CancelledError:
        _schedule_recovery(run_id)
        raise
    except Exception as exc:
        logger.exception("AgentRun alignment failed: %s", run_id)
        failure, error, status = _persist_classified_failure(
            repo,
            run_id,
            stage="alignment",
            exc=exc,
            owner="alignment_supervisor",
            operation="agent-run.alignment",
        )
        for retry_event in failure.retry_events:
            yield _sse(_event(repo, run_id, "retry_scheduled", "alignment", retry_event))
        event_type = "final" if status == "stale" else "error"
        yield _sse(_event(repo, run_id, event_type, status, _run_error_event_data(error, status=status)))


async def _drain_segment(run_id: str, source: AsyncIterator[str]) -> None:
    try:
        async for _ in _exclusive(run_id, source):
            pass
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Background AgentRun segment failed: %s", run_id)
        _schedule_recovery(run_id)

# 安排一个段的执行
def _schedule_segment(run_id: str, source: AsyncIterator[str]) -> bool:
    current = _background_segments.get(run_id)
    if current is not None and not current.done():
        return False

    # 创建一个新的后台任务来处理执行
    task = asyncio.create_task(_drain_segment(run_id, source))
    _background_segments[run_id] = task

    def cleanup(completed: asyncio.Task) -> None:
        if _background_segments.get(run_id) is completed:
            _background_segments.pop(run_id, None)

    task.add_done_callback(cleanup)
    return True


async def _recover_incomplete_run(run_id: str) -> None:
    """
    通过检查运行的状态和阶段来恢复未完成的 AgentRun
    如果运行处于 "running" 状态并且有一个有效的租约，则等待租约过期后再继续恢复。
    根据当前阶段，选择适当的恢复流（planning、data-scan 或 alignment）并安排其执行。
    如果恢复失败，则将运行标记为 "failed" 并记录错误事件。
    """
    try:
        run = await asyncio.to_thread(get_repository().get, run_id)
        lease = run.get("lease") or {}
        expires_at = lease.get("expires_at")
        if run.get("status") == "running" and isinstance(expires_at, datetime):
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            delay = max((expires_at - datetime.now(timezone.utc)).total_seconds(), 0)
            if delay:
                await asyncio.sleep(delay + 0.1)

        repo = get_repository()
        run = await asyncio.to_thread(repo.get, run_id)
        if run.get("status") not in {"pending", "running"}:
            return
        recovery = run.get("recovery") or {}
        segment = recovery.get("segment")
        request_data = recovery.get("request") or {}
        stage = str(run.get("stage") or "")

        if run.get("status") == "pending" or segment == "planning" or stage in {
            "created",
            "task-spec",
            "model-recommend",
            "model-contract",
        }:
            source = start_stream(run_id)
        elif segment == "data-scan" or stage == "data-scan":
            source = data_scan_stream(run_id, DataScanRequest.model_validate(request_data))
        elif segment == "alignment" or stage == "alignment":
            source = alignment_stream(run_id, AlignmentRequest.model_validate(request_data))
        else:
            raise ValueError(f"no recovery request for active stage {stage!r}")
        _schedule_segment(run_id, source)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception("Failed to recover AgentRun %s", run_id)
        try:
            repo = get_repository()
            current = repo.get(run_id)
            if current.get("status") in {"pending", "running"}:
                failure, error, status = _persist_classified_failure(
                    repo,
                    run_id,
                    stage="recovery-failed",
                    exc=exc,
                    owner="recovery_supervisor",
                    operation="agent-run.recovery",
                )
                for retry_event in failure.retry_events:
                    _event(repo, run_id, "retry_scheduled", "recovery-failed", retry_event)
                _event(
                    repo,
                    run_id,
                    "final" if status == "stale" else "error",
                    "recovery-failed",
                    _run_error_event_data(error, status=status),
                )
        except Exception:
            logger.exception("Failed to mark unrecoverable AgentRun %s", run_id)


async def persisted_event_stream(run_id: str, after_seq: int) -> AsyncIterator[str]:
    repo = get_repository()
    initial = repo.get(run_id)
    if initial.get("status") == "pending":
        _schedule_segment(run_id, start_stream(run_id))
    cursor = max(int(after_seq), 0)
    heartbeat_at = asyncio.get_running_loop().time()
    while True:
        events = await asyncio.to_thread(repo.list_events, run_id, after_seq=cursor, limit=1000)
        if events:
            for event in events:
                cursor = max(cursor, int(event.get("seq") or 0))
                yield _sse(_json_safe(event))
            if (
                len(events) < 1000
                and events[-1].get("type") in {"final", "error"}
            ):
                return
            heartbeat_at = asyncio.get_running_loop().time()
            continue

        run = await asyncio.to_thread(repo.get, run_id)
        if run.get("status") in TERMINAL_STATUSES:
            latest = await asyncio.to_thread(repo.latest_event, run_id)
            if latest and latest.get("type") in {"final", "error"}:
                return
            stored_error = run.get("error") or {}
            recovered_data = (
                _run_error_event_data(stored_error, status=str(run.get("status")))
                if stored_error
                else {"status": run.get("status")}
            )
            recovered_data["recovered"] = True
            recovery = _event(
                repo,
                run_id,
                "final" if not stored_error else "error",
                str(run.get("stage") or "completed"),
                recovered_data,
            )
            if int(recovery["seq"]) > cursor:
                yield _sse(recovery)
            return

        now = asyncio.get_running_loop().time()
        if now - heartbeat_at >= 15:
            yield ": heartbeat\n\n"
            heartbeat_at = now
        await asyncio.sleep(0.25)


@router.post("", dependencies=[Depends(require_internal_agent_token)])
async def create_run(request: CreateRunRequest):
    repo = get_repository()
    source: Optional[Dict[str, Any]] = None
    input_snapshot = request.input_snapshot
    if request.retry_from_run_id:
        source = repo.get(request.retry_from_run_id)
        if source.get("session_id") != request.session_id or source.get("user_id") != request.user_id:
            raise HTTPException(status_code=404, detail="AgentRun not found")
        source_error = source.get("error") or {}
        if source.get("status") != "failed" or not bool(source_error.get("retryable")):
            raise HTTPException(
                status_code=409,
                detail="Only failed retryable AgentRuns can be retried",
            )
        input_snapshot = dict(((source.get("snapshots") or {}).get("input") or {}))

    run = repo.create(
        session_id=request.session_id,
        user_id=request.user_id,
        input_snapshot=input_snapshot,
        session_snapshot=request.session_snapshot,
        config_snapshot=_config_snapshot(),
        retry_of_run_id=request.retry_from_run_id,
    )
    if source is not None:
        reusable: Dict[str, Any] = {}
        for artifact in ("task_spec", "recommended_model", "model_contract", "alignment"):
            record = output_record(source, artifact)
            if record.get("published_session_revision") is None or not record.get("value"):
                continue
            reusable[f"work.{artifact}"] = {
                "value": _json_safe(record.get("value") or {}),
                "attempt": 0,
                "published_session_revision": record.get("published_session_revision"),
                "evidence": _json_safe(record.get("evidence") or {}),
                "error": None,
            }
        if reusable:
            run = _patch_current(repo, run["_id"], reusable)
    return _json_safe(run)


@router.post("/{run_id}/start", dependencies=[Depends(require_internal_agent_token)])
async def start_run_background(run_id: str):
    repo = get_repository()
    _patch_current(
        repo,
        run_id,
        {"recovery.segment": "planning", "recovery.request": {}},
    )
    scheduled = _schedule_segment(run_id, start_stream(run_id))
    return {"runId": run_id, "accepted": True, "alreadyActive": not scheduled}


@router.post("/{run_id}/start/stream", dependencies=[Depends(require_internal_agent_token)])
async def start_run(run_id: str):
    _patch_current(
        get_repository(),
        run_id,
        {"recovery.segment": "planning", "recovery.request": {}},
    )
    return StreamingResponse(_exclusive(run_id, start_stream(run_id)), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/{run_id}/data-scan", dependencies=[Depends(require_internal_agent_token)])
async def scan_run_background(run_id: str, request: DataScanRequest):
    repo = get_repository()
    _patch_current(
        repo,
        run_id,
        {
            "recovery.segment": "data-scan",
            "recovery.request": request.model_dump(),
        },
    )
    scheduled = _schedule_segment(run_id, data_scan_stream(run_id, request))
    return {"runId": run_id, "accepted": True, "alreadyActive": not scheduled}


@router.post("/{run_id}/data-scan/stream", dependencies=[Depends(require_internal_agent_token)])
async def scan_run(run_id: str, request: DataScanRequest):
    _patch_current(
        get_repository(),
        run_id,
        {
            "recovery.segment": "data-scan",
            "recovery.request": request.model_dump(),
        },
    )
    return StreamingResponse(
        _exclusive(run_id, data_scan_stream(run_id, request)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


@router.post("/{run_id}/alignment", dependencies=[Depends(require_internal_agent_token)])
async def align_run_background(run_id: str, request: AlignmentRequest):
    repo = get_repository()
    _patch_current(
        repo,
        run_id,
        {
            "recovery.segment": "alignment",
            "recovery.request": request.model_dump(),
        },
    )
    scheduled = _schedule_segment(run_id, alignment_stream(run_id, request))
    return {"runId": run_id, "accepted": True, "alreadyActive": not scheduled}


@router.post("/{run_id}/alignment/stream", dependencies=[Depends(require_internal_agent_token)])
async def align_run(run_id: str, request: AlignmentRequest):
    _patch_current(
        get_repository(),
        run_id,
        {
            "recovery.segment": "alignment",
            "recovery.request": request.model_dump(),
        },
    )
    return StreamingResponse(
        _exclusive(run_id, alignment_stream(run_id, request)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/{run_id}/events", dependencies=[Depends(require_internal_agent_token)])
async def get_run_events(
    run_id: str,
    after_seq: int = Query(default=0, ge=0),
    limit: int = Query(default=1000, ge=1, le=10_000),
):
    events = get_repository().list_events(run_id, after_seq=after_seq, limit=limit)
    return {"runId": run_id, "events": _json_safe(events)}


@router.get("/{run_id}/events/stream", dependencies=[Depends(require_internal_agent_token)])
async def stream_run_events(
    run_id: str,
    after_seq: int = Query(default=0, ge=0),
):
    return StreamingResponse(
        persisted_event_stream(run_id, after_seq),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _stop_run(run_id: str, status: str):
    repo = get_repository()
    run = repo.get(run_id)
    if run["status"] in TERMINAL_STATUSES:
        return _json_safe(run)
    updated = _transition_current(repo, run_id, {run["status"]}, status, status)
    return _json_safe(updated)


@router.post("/{run_id}/cancel", dependencies=[Depends(require_internal_agent_token)])
async def cancel_run(run_id: str):
    result = _stop_run(run_id, "cancelled")
    return result


@router.post("/{run_id}/stale", dependencies=[Depends(require_internal_agent_token)])
async def stale_run(run_id: str):
    result = _stop_run(run_id, "stale")
    return result


@router.get("/{run_id}", dependencies=[Depends(require_internal_agent_token)])
async def get_run(run_id: str):
    repo = get_repository()
    run = repo.get(run_id)
    usage_records = repo.list_usage_records(run_id)
    run_view = {**run, "usage": repo.get_usage_summary(run_id, records=usage_records)}
    return {
        "run": _json_safe(run_view),
        "slots": _json_safe(repo.list_slots(run_id)),
        "usageRecords": _json_safe(usage_records),
    }


def install_exception_handlers(app) -> None:
    @app.exception_handler(AgentRunNotFound)
    async def handle_not_found(_, exc: AgentRunNotFound):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=404, content={"detail": f"AgentRun not found: {exc}"})

    @app.exception_handler(AgentRunConflict)
    async def handle_conflict(_, exc: AgentRunConflict):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=409, content={"detail": str(exc)})
