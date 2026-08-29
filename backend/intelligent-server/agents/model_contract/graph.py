from typing import Any, Callable, Dict

import json
import re

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from ..context_manager import ContextManager
from ..planning_common import (
    PlanningState,
    compact_model_identity_for_prompt,
    create_context_manager,
    extract_workflow_inputs,
    get_scoped_recommended_model,
    get_tool_scope_id,
    issue_payloads,
    repair_prompt,
    texts_related,
)
from ..prompt_cache import build_cached_messages
from ..structured_output import (
    StageExecutionError,
    ValidationIssue,
    invoke_structured_with_repair,
    raw_text,
)
from . import tools


ModelContractState = PlanningState


class SpatialRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    Region: str = Field(description="地理区域；没有可信依据时使用空字符串")
    Crs: str = Field(description="坐标参考系统；只有权威输入明确给出时填写，否则使用空字符串")


class RequiredSlot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    Slot_id: str
    State_name: str
    Event_name: str
    Input_index: int
    Input_name: str
    Required: bool
    Data_type: str
    Semantic_requirement: str
    Spatial_requirement: SpatialRequirement
    Temporal_requirement: str
    Format_requirement: str


class ModelContractEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    Required_slots: list[RequiredSlot]


class ContractSemanticSlot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    Slot_id: str
    Semantic_requirement: str
    Spatial_requirement: SpatialRequirement
    Temporal_requirement: str
    Format_requirement: str


class ContractSemanticEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    Required_slots: list[ContractSemanticSlot]


def _workflow_input_batches(
    ctx_mgr: ContextManager,
    workflow_inputs: list[Dict[str, Any]],
    prompt_prefix: str,
) -> list[list[Dict[str, Any]]]:
    budget = ctx_mgr.input_budget([ContractSemanticEnvelope])["input_tokens"]
    payload_budget = budget - ctx_mgr.count_tokens(prompt_prefix) - 256
    if payload_budget <= 0:
        raise ValueError("模型契约提示词前缀超出已配置的输入预算")
    batches: list[list[Dict[str, Any]]] = []
    current: list[Dict[str, Any]] = []
    for item in workflow_inputs:
        bounded = dict(item)
        if ctx_mgr.count_tokens(bounded) > payload_budget:
            bounded["description"] = ctx_mgr.truncate_text(
                str(bounded.get("description") or ""),
                max(payload_budget // 2, 64),
            )
        if current and ctx_mgr.count_tokens(current + [bounded]) > payload_budget:
            batches.append(current)
            current = []
        current.append(bounded)
    if current:
        batches.append(current)
    return batches


def _contract_identity_slot(input_item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "Slot_id": str(input_item["slot_id"]),
        "State_name": str(input_item["state_name"]),
        "Event_name": str(input_item["event_name"]),
        "Input_index": int(input_item["input_index"]),
        "Input_name": str(input_item["name"]),
        "Required": bool(input_item.get("required", True)),
        "Data_type": str(input_item.get("type") or "FILE"),
    }


def contract_skeleton_node(state: ModelContractState) -> Dict[str, Any]:
    model = get_scoped_recommended_model(state)
    if not model:
        raise StageExecutionError(
            code="AUTHORITATIVE_MODEL_MISSING",
            message="缺少权威模型详情，无法生成模型契约",
            category="system",
            owner="contract_skeleton",
            retryable=False,
            operation="model-contract.skeleton",
        )
    workflow_inputs = extract_workflow_inputs(model)
    if not workflow_inputs:
        raise StageExecutionError(
            code="WORKFLOW_INPUTS_MISSING",
            message="权威模型工作流中没有有效输入槽位",
            category="business",
            owner="contract_skeleton",
            retryable=False,
            operation="model-contract.skeleton",
        )
    skeleton = [_contract_identity_slot(item) for item in workflow_inputs]
    prompt_prefix = json.dumps(
        {
            "task_spec": state.get("Task_spec") or {},
            "authoritative_model": compact_model_identity_for_prompt(model),
            "instruction": "只为给定的不可变槽位身份生成语义字段。",
        },
        ensure_ascii=False,
    )
    batches = _workflow_input_batches(
        create_context_manager(),
        workflow_inputs,
        prompt_prefix,
    )
    return {
        "contract_skeleton": skeleton,
        "contract_batches": batches,
        "contract_batch_index": 0,
        "contract_generated_by_slot_id": {},
        "structured_candidate": {},
        "structured_raw": "",
        "schema_issues": [],
        "business_issues": [],
        "schema_repair_count": 0,
        "business_repair_count": 0,
    }


def _current_contract_batch(state: ModelContractState) -> list[Dict[str, Any]]:
    batches = list(state.get("contract_batches") or [])
    index = int(state.get("contract_batch_index") or 0)
    if index < 0 or index >= len(batches):
        raise StageExecutionError(
            code="CONTRACT_BATCH_STATE_INVALID",
            message="契约批次游标超出已生成的批次范围",
            category="system",
            owner="contract_batch_merge",
            retryable=False,
            operation="model-contract.batch-state",
        )
    return list(batches[index])


def _contract_semantic_context(state: ModelContractState) -> Dict[str, Any]:
    return {
        "task_spec": state.get("Task_spec") or {},
        "authoritative_model": compact_model_identity_for_prompt(
            get_scoped_recommended_model(state)
        ),
        "immutable_slots": [
            {
                "Slot_id": item["slot_id"],
                "Input_name": item["name"],
                "Data_type": item.get("type") or "FILE",
                "workflow_description": item.get("description") or "",
            }
            for item in _current_contract_batch(state)
        ],
    }


def contract_batch_generate_node(state: ModelContractState) -> Dict[str, Any]:
    system_prompt = """
        你负责为一个已经由工具确认的权威模型生成结构化模型契约。
        只生成给定批次的契约语义字段，不得选择新模型，不得修改模型名称、MD5 或工作流，不得补充权威详情中不存在的能力。
        所有字段必须出现。Semantic_requirement 必须依据任务规范、输入槽位或权威模型详情填写。
        Region、Crs、Temporal_requirement、Format_requirement 没有可信依据时必须使用空字符串。
        特别禁止默认填写 EPSG:4326、source CRS、daily、GeoTIFF 等未在可信事实中出现的值。
    """
    messages, metadata = build_cached_messages(
        prompt_name="model-contract-semantic-batch",
        prompt_version="v2",
        system_prompt=system_prompt,
        user_content=json.dumps(_contract_semantic_context(state), ensure_ascii=False),
        tool_definitions=[ContractSemanticEnvelope],
    )
    result, repair_count = invoke_structured_with_repair(
        tools.contract_model,
        ContractSemanticEnvelope,
        messages,
        repair_model=tools.repair_model,
        build_repair_messages=lambda current, issues, _attempt: repair_prompt(
            title="模型契约批次结构修复器",
            schema=ContractSemanticEnvelope,
            candidate=dict(current.parsed or {}),
            raw_output=raw_text(current.raw),
            issues=issue_payloads(issues),
            facts=_contract_semantic_context(state),
            immutable_fields=["Slot_id"],
        ),
        owner="contract_batch_structured_output",
        operation="model-contract.batch-generate",
        max_repairs=2,
        provider_kwargs=metadata["provider_kwargs"],
    )
    return {
        "structured_candidate": result.parsed or {},
        "structured_raw": raw_text(result.raw),
        "schema_issues": [],
        "business_issues": [],
        "schema_repair_count": repair_count,
        "business_repair_count": 0,
        "retry_events": result.retry_events,
        "llm_calls": int(state.get("llm_calls") or 0) + 1 + repair_count,
    }


_FORMAT_BY_DATA_TYPE = (
    (("raster", "grid", "image"), ("geotiff", "tiff", "tif", "netcdf", "hdf", "img")),
    (("vector", "feature", "shape"), ("geojson", "shapefile", "shp", "gpkg", "geopackage")),
    (("table", "tabular", "spreadsheet"), ("csv", "xlsx", "xls", "parquet", "table")),
    (("timeseries", "time_series", "time series"), ("csv", "netcdf", "json", "parquet")),
    (("float", "double", "integer", "number", "scalar", "parameter"),
     ("number", "numeric", "float", "integer", "json", "text")),
)


def _format_matches_data_type(data_type: str, format_requirement: str) -> bool:
    normalized_type = data_type.lower()
    normalized_format = format_requirement.lower()
    for type_markers, format_markers in _FORMAT_BY_DATA_TYPE:
        if any(marker in normalized_type for marker in type_markers):
            return any(marker in normalized_format for marker in format_markers)
    return True


def _contract_batch_business_issues(
    state: ModelContractState,
) -> list[ValidationIssue]:
    batch = _current_contract_batch(state)
    expected = [str(item["slot_id"]) for item in batch]
    authoritative_slots = {str(item["slot_id"]): item for item in batch}
    candidate = dict(state.get("structured_candidate") or {})
    slots = candidate.get("Required_slots") or []
    actual = [
        str(slot.get("Slot_id") or "")
        for slot in slots
        if isinstance(slot, dict)
    ]
    issues: list[ValidationIssue] = []
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    duplicates = sorted({slot_id for slot_id in actual if actual.count(slot_id) > 1})
    for code, values, message in (
        ("CONTRACT_BATCH_SLOT_MISSING", missing, "批次缺少必需的 Slot_id"),
        ("CONTRACT_BATCH_SLOT_EXTRA", extra, "批次出现了额外的 Slot_id"),
        ("CONTRACT_BATCH_SLOT_DUPLICATE", duplicates, "批次中的 Slot_id 重复"),
    ):
        if values:
            issues.append(ValidationIssue(
                code=code,
                category="business",
                path="Required_slots",
                message=f"{message}：{', '.join(values)}",
                expected=", ".join(expected),
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))

    task_spec = state.get("Task_spec") or {}
    expected_spatial = str(task_spec.get("Spatial_scope") or "").strip()
    expected_region = re.sub(
        r"(?i)\bEPSG\s*:\s*\d+\b|(?:CRS|坐标参考系统|坐标系)\s*[:：]?\s*[A-Za-z0-9_.:-]+",
        "",
        expected_spatial,
    ).strip(" ,，;；")
    expected_temporal = str(task_spec.get("Temporal_scope") or "").strip()
    trusted_context = json.dumps(_contract_semantic_context(state), ensure_ascii=False)

    for slot in slots:
        if not isinstance(slot, dict) or str(slot.get("Slot_id") or "") not in expected:
            continue
        slot_id = str(slot["Slot_id"])
        if not str(slot.get("Semantic_requirement") or "").strip():
            issues.append(ValidationIssue(
                code="CONTRACT_SEMANTIC_FIELD_EMPTY",
                category="business",
                path=f"Required_slots.{slot_id}.Semantic_requirement",
                message="槽位语义要求不能为空",
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))

        spatial = slot.get("Spatial_requirement") or {}
        region = str(spatial.get("Region") or "").strip()
        if expected_region and (
            not region or not texts_related(expected_region, region)
        ):
            issues.append(ValidationIssue(
                code="CONTRACT_SPATIAL_CONFLICT",
                category="business",
                path=f"Required_slots.{slot_id}.Spatial_requirement.Region",
                message="空间范围与任务规范中的明确范围不一致",
                expected=expected_region,
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))
        elif region and not texts_related(region, trusted_context, minimum_ratio=0.2):
            issues.append(ValidationIssue(
                code="CONTRACT_SPATIAL_UNGROUNDED",
                category="business",
                path=f"Required_slots.{slot_id}.Spatial_requirement.Region",
                message="空间范围无法追溯到任务规范、槽位或权威模型详情",
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))

        crs = str(spatial.get("Crs") or "").strip()
        if crs and not texts_related(crs, trusted_context, minimum_ratio=0.5):
            issues.append(ValidationIssue(
                code="CONTRACT_CRS_UNGROUNDED",
                category="business",
                path=f"Required_slots.{slot_id}.Spatial_requirement.Crs",
                message="坐标参考系统没有可信依据；未知时必须留空，不能默认填写",
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))

        temporal = str(slot.get("Temporal_requirement") or "").strip()
        if expected_temporal and (
            not temporal or not texts_related(expected_temporal, temporal)
        ):
            issues.append(ValidationIssue(
                code="CONTRACT_TEMPORAL_CONFLICT",
                category="business",
                path=f"Required_slots.{slot_id}.Temporal_requirement",
                message="时间范围与任务规范中的明确范围不一致",
                expected=expected_temporal,
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))
        elif temporal and not texts_related(
            temporal,
            trusted_context,
            minimum_ratio=0.2,
        ):
            issues.append(ValidationIssue(
                code="CONTRACT_TEMPORAL_UNGROUNDED",
                category="business",
                path=f"Required_slots.{slot_id}.Temporal_requirement",
                message="时间要求无法追溯到任务规范、槽位或权威模型详情",
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))

        authoritative_slot = authoritative_slots[slot_id]
        semantic = str(slot.get("Semantic_requirement") or "").strip()
        semantic_evidence = json.dumps(
            {
                "input_name": authoritative_slot.get("name") or "",
                "workflow_description": authoritative_slot.get("description") or "",
                "task_spec": task_spec,
                "authoritative_model": compact_model_identity_for_prompt(
                    get_scoped_recommended_model(state)
                ),
            },
            ensure_ascii=False,
        )
        if semantic and not texts_related(
            semantic,
            semantic_evidence,
            minimum_ratio=0.2,
        ):
            issues.append(ValidationIssue(
                code="CONTRACT_SEMANTIC_UNGROUNDED",
                category="business",
                path=f"Required_slots.{slot_id}.Semantic_requirement",
                message="语义要求无法追溯到槽位、任务规范或权威模型详情",
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))

        format_requirement = str(slot.get("Format_requirement") or "").strip()
        data_type = str(authoritative_slot.get("type") or "FILE")
        if format_requirement and not _format_matches_data_type(
            data_type,
            format_requirement,
        ):
            issues.append(ValidationIssue(
                code="CONTRACT_FORMAT_TYPE_CONFLICT",
                category="business",
                path=f"Required_slots.{slot_id}.Format_requirement",
                message="格式要求与权威工作流中的数据类型不兼容",
                expected=data_type,
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))
        elif format_requirement and not texts_related(
            format_requirement,
            trusted_context,
            minimum_ratio=0.5,
        ):
            issues.append(ValidationIssue(
                code="CONTRACT_FORMAT_UNGROUNDED",
                category="business",
                path=f"Required_slots.{slot_id}.Format_requirement",
                message="格式要求没有可信依据；未知时必须留空",
                repairable=True,
                action="repair_business",
                owner="batch_business_repair",
            ))
    return issues


def contract_batch_business_validate_node(
    state: ModelContractState,
) -> Dict[str, Any]:
    return {
        "business_issues": issue_payloads(_contract_batch_business_issues(state)),
    }


def contract_batch_business_repair_node(
    state: ModelContractState,
) -> Dict[str, Any]:
    count = int(state.get("business_repair_count") or 0)
    issues = list(state.get("business_issues") or [])
    if count >= 1:
        raise StageExecutionError(
            code="CONTRACT_BATCH_BUSINESS_REPAIR_EXHAUSTED",
            message="契约批次经过一次业务修复后仍未通过校验",
            category="business",
            owner="batch_business_repair",
            retryable=False,
            attempts=count + 1,
            operation="model-contract.batch-business-repair",
            issues=issues,
        )
    result, schema_repair_count = invoke_structured_with_repair(
        tools.repair_model,
        ContractSemanticEnvelope,
        repair_prompt(
            title="模型契约批次业务修复器",
            schema=ContractSemanticEnvelope,
            candidate=dict(state.get("structured_candidate") or {}),
            raw_output=str(state.get("structured_raw") or ""),
            issues=issues,
            facts=_contract_semantic_context(state),
            immutable_fields=["Slot_id"],
        ),
        repair_model=tools.repair_model,
        build_repair_messages=lambda current, schema_items, _attempt: repair_prompt(
            title="模型契约批次结构修复器",
            schema=ContractSemanticEnvelope,
            candidate=dict(current.parsed or {}),
            raw_output=raw_text(current.raw),
            issues=issue_payloads(schema_items),
            facts=_contract_semantic_context(state),
            immutable_fields=["Slot_id"],
        ),
        owner="contract_batch_structured_output",
        operation="model-contract.batch-business-repair",
        max_repairs=2,
    )
    return {
        "structured_candidate": result.parsed or {},
        "structured_raw": raw_text(result.raw),
        "schema_issues": [],
        "business_issues": [],
        "schema_repair_count": int(state.get("schema_repair_count") or 0)
        + schema_repair_count,
        "business_repair_count": count + 1,
        "retry_events": result.retry_events,
        "llm_calls": int(state.get("llm_calls") or 0) + 1 + schema_repair_count,
    }


def contract_batch_merge_node(state: ModelContractState) -> Dict[str, Any]:
    candidate = dict(state.get("structured_candidate") or {})
    generated = dict(state.get("contract_generated_by_slot_id") or {})
    for slot in candidate.get("Required_slots") or []:
        slot_id = str(slot.get("Slot_id") or "")
        generated[slot_id] = {
            key: slot[key]
            for key in (
                "Semantic_requirement",
                "Spatial_requirement",
                "Temporal_requirement",
                "Format_requirement",
            )
        }
    return {
        "contract_generated_by_slot_id": generated,
        "contract_batch_index": int(state.get("contract_batch_index") or 0) + 1,
        "structured_candidate": {},
        "structured_raw": "",
        "schema_issues": [],
        "business_issues": [],
        "schema_repair_count": 0,
        "business_repair_count": 0,
    }


def route_contract_batch_merge(state: ModelContractState) -> str:
    return (
        "contract_batch_generate_node"
        if int(state.get("contract_batch_index") or 0)
        < len(state.get("contract_batches") or [])
        else "contract_final_validate_node"
    )


def contract_final_validate_node(state: ModelContractState) -> Dict[str, Any]:
    from agents.runs.validators import validate_model_contract

    skeleton = list(state.get("contract_skeleton") or [])
    generated = dict(state.get("contract_generated_by_slot_id") or {})
    expected = {str(slot.get("Slot_id") or "") for slot in skeleton}
    if set(generated) != expected:
        raise StageExecutionError(
            code="CONTRACT_MERGE_SLOT_MISMATCH",
            message="合并后的语义槽位集合与程序生成的骨架不一致",
            category="system",
            owner="contract_batch_merge",
            retryable=False,
            operation="model-contract.final-merge",
        )
    contract = {
        "Required_slots": [
            {**identity, **generated[str(identity["Slot_id"])]}
            for identity in skeleton
        ]
    }
    try:
        ModelContractEnvelope.model_validate(contract)
        validate_model_contract(
            contract,
            extract_workflow_inputs(get_scoped_recommended_model(state)),
        )
    except Exception as exc:
        raise StageExecutionError(
            code="FINAL_CONTRACT_INVALID",
            message=str(exc),
            category="system",
            owner="contract_final_validate",
            retryable=False,
            operation="model-contract.final-validate",
        ) from exc
    return {
        "Model_contract": contract,
        "model_contract_scope_id": get_tool_scope_id(state),
    }


def build_business_validation_subgraph(
    validate_node: Callable[[ModelContractState], Dict[str, Any]],
    repair_node: Callable[[ModelContractState], Dict[str, Any]],
) -> Any:
    builder = StateGraph(ModelContractState)
    builder.add_node("business_validate", validate_node)
    builder.add_node("business_repair", repair_node)
    builder.add_edge(START, "business_validate")
    builder.add_conditional_edges(
        "business_validate",
        lambda state: "business_repair" if state.get("business_issues") else END,
        {"business_repair": "business_repair", END: END},
    )
    builder.add_edge("business_repair", "business_validate")
    return builder.compile()


contract_business_subgraph = build_business_validation_subgraph(
    contract_batch_business_validate_node,
    contract_batch_business_repair_node,
)
model_contract_builder = StateGraph(ModelContractState)
model_contract_builder.add_node("contract_skeleton_node", contract_skeleton_node)
model_contract_builder.add_node("contract_batch_generate_node", contract_batch_generate_node)
model_contract_builder.add_node(
    "contract_batch_business_subgraph",
    contract_business_subgraph,
)
model_contract_builder.add_node("contract_batch_merge_node", contract_batch_merge_node)
model_contract_builder.add_node("contract_final_validate_node", contract_final_validate_node)
model_contract_builder.add_edge(START, "contract_skeleton_node")
model_contract_builder.add_edge("contract_skeleton_node", "contract_batch_generate_node")
model_contract_builder.add_edge(
    "contract_batch_generate_node",
    "contract_batch_business_subgraph",
)
model_contract_builder.add_edge(
    "contract_batch_business_subgraph",
    "contract_batch_merge_node",
)
model_contract_builder.add_conditional_edges(
    "contract_batch_merge_node",
    route_contract_batch_merge,
    {
        "contract_batch_generate_node": "contract_batch_generate_node",
        "contract_final_validate_node": "contract_final_validate_node",
    },
)
model_contract_builder.add_edge("contract_final_validate_node", END)

model_contract_agent = model_contract_builder.compile()
