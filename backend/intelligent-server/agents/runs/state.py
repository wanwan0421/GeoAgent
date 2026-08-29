from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


SCHEMA_VERSION = 2

RunStatus = Literal[
    "pending",
    "running",
    "waiting_for_input",
    "waiting_for_data",
    "waiting_for_alignment",
    "succeeded",
    "degraded",
    "failed",
    "cancelled",
    "stale",
]

SlotStatus = Literal[
    "pending",
    "running",
    "succeeded",
    "degraded",
    "failed",
    "timed_out",
    "stale",
]


class RunSnapshots(BaseModel):
    """
    The only immutable request/session/config capture for an AgentRun.

    - input: facts submitted by the caller for this run.
    - session: the session projection read at activation time.
    - config: model, prompt, tool, safety and budget versions used by the run.
    """

    model_config = ConfigDict(extra="forbid")

    input: Dict[str, Any] = Field(default_factory=dict)
    session: Dict[str, Any] = Field(default_factory=dict)
    config: Dict[str, Any] = Field(default_factory=dict)


class RunError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = "runtime"
    message: str
    retryable: bool = False
    details: Dict[str, Any] = Field(default_factory=dict)


class LeaseState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    expires_at: datetime


class OutputState(BaseModel):
    """
    统一保存输出记录的状态，包括值、尝试次数、已发布的会话修订版本、证据和错误信息等。
    """

    model_config = ConfigDict(extra="forbid")

    value: Dict[str, Any] = Field(default_factory=dict)
    attempt: int = Field(default=0, ge=0)
    published_session_revision: Optional[int] = Field(default=None, ge=0)
    evidence: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[RunError] = None


class SlotBindingState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_id: str
    file_path: str
    input_hash: str
    revision: int = Field(ge=1)
    required: bool = True


class SlotState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    binding: SlotBindingState
    status: SlotStatus = "pending"
    revision: int = Field(default=0, ge=0)
    attempt: int = Field(default=0, ge=0)
    profile: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[RunError] = None


class SlotCollectionState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: Dict[str, SlotState] = Field(default_factory=dict)
    published_session_revision: Optional[int] = Field(default=None, ge=0)


class WorkState(BaseModel):
    """
    Mutable business state. Every fact has exactly one authoritative location.

    Data profiles live only under ``slots`` and are derived as a map when publishing.
    Degraded slot IDs are derived from slot status and are never persisted separately.
    """

    model_config = ConfigDict(extra="forbid")

    task_spec: OutputState = Field(default_factory=OutputState)
    recommended_model: OutputState = Field(default_factory=OutputState)
    model_contract: OutputState = Field(default_factory=OutputState)
    slots: SlotCollectionState = Field(default_factory=SlotCollectionState)
    alignment: OutputState = Field(default_factory=OutputState)


class UsageState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm_calls: int = Field(default=0, ge=0)
    embedding_calls: int = Field(default=0, ge=0)
    reported_calls: int = Field(default=0, ge=0)
    unreported_calls: int = Field(default=0, ge=0)
    priced_calls: int = Field(default=0, ge=0)
    unpriced_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    cost: float = Field(default=0.0, ge=0)
    currency: str = "USD"
    applied_record_ids: list[str] = Field(default_factory=list)


class RecoveryState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment: Optional[Literal["planning", "data-scan", "alignment"]] = None
    request: Dict[str, Any] = Field(default_factory=dict)


class AgentRunState(BaseModel):
    """
    初始化一个新的 AgentRunState 实例，包含会话 ID、用户 ID、输入快照、会话快照和配置快照等信息。
    该实例用于跟踪和管理 Agent 的运行状态，包括运行状态、阶段、修订版本、租约状态、错误信息、工作状态和使用情况等。
    该类还提供了方法来创建新的 AgentRunState 实例、获取输出记录、获取输出值、获取当前会话修订版本、按槽位获取配置文件以及获取降级槽位 ID 列表等功能。
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid4()), alias="_id")
    schema_version: Literal[SCHEMA_VERSION] = SCHEMA_VERSION
    session_id: str
    user_id: str
    retry_of_run_id: Optional[str] = None
    snapshots: RunSnapshots

    status: RunStatus = "pending"
    stage: str = "created"
    revision: int = Field(default=0, ge=0)
    session_revision: int = Field(default=0, ge=0)
    lease: Optional[LeaseState] = None
    error: Optional[RunError] = None

    work: WorkState = Field(default_factory=WorkState)
    usage: UsageState = Field(default_factory=UsageState)
    recovery: RecoveryState = Field(default_factory=RecoveryState)

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

# 创建一个新的 AgentRunState 实例，并返回其字典表示形式。
def new_agent_run_state(
    *,
    session_id: str,
    user_id: str,
    input_snapshot: Dict[str, Any],
    session_snapshot: Dict[str, Any],
    config_snapshot: Dict[str, Any],
    retry_of_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    state = AgentRunState(
        session_id=session_id,
        user_id=user_id,
        retry_of_run_id=retry_of_run_id,
        session_revision=int(session_snapshot.get("revision") or 0),
        snapshots=RunSnapshots(
            input=input_snapshot,
            session=session_snapshot,
            config=config_snapshot,
        ),
    )
    return state.model_dump(by_alias=True)


def output_record(state: Dict[str, Any], name: str) -> Dict[str, Any]:
    return dict((((state.get("work") or {}).get(name)) or {}))


def output_value(state: Dict[str, Any], name: str) -> Dict[str, Any]:
    return dict(output_record(state, name).get("value") or {})


def current_session_revision(state: Dict[str, Any]) -> int:
    """Return the mutable CAS cursor for the external Session projection."""
    return int(state.get("session_revision") or 0)


def profiles_by_slot(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    items = (((state.get("work") or {}).get("slots") or {}).get("items") or {})
    for slot_id, slot in items.items():
        profile = (slot or {}).get("profile") or {}
        if profile:
            binding = (slot or {}).get("binding") or {}
            result[str(slot_id)] = {
                "slotId": str(slot_id),
                "fileId": binding.get("file_id", ""),
                "inputHash": binding.get("input_hash", ""),
                "inputBindingRevision": int(binding.get("revision") or 0),
                "profile": profile,
            }
    return result


def degraded_slot_ids(state: Dict[str, Any]) -> list[str]:
    items = (((state.get("work") or {}).get("slots") or {}).get("items") or {})
    return sorted(
        str(slot_id)
        for slot_id, slot in items.items()
        if (slot or {}).get("status") in {"degraded", "failed", "timed_out"}
    )
