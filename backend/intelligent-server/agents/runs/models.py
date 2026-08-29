from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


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


class CreateRunRequest(BaseModel):
    session_id: str
    user_id: str
    input_snapshot: Dict[str, Any] = Field(default_factory=dict)
    session_snapshot: Dict[str, Any] = Field(default_factory=dict)
    retry_from_run_id: Optional[str] = None


class SlotBinding(BaseModel):
    slot_id: str
    file_id: str
    file_path: str
    input_hash: str
    input_binding_revision: int = Field(ge=1)
    required: bool = True


class DataScanRequest(BaseModel):
    expected_session_revision: int = Field(ge=0)
    bindings: List[SlotBinding]
    parameter_profiles_by_slot: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class AlignmentRequest(BaseModel):
    expected_session_revision: int = Field(ge=0)
    auto_transform: bool = False


class AgentEvent(BaseModel):
    contractVersion: int = 1
    type: str
    runId: str
    stage: str
    seq: int
    timestamp: str
    data: Optional[Any] = None
