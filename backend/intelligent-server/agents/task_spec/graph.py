from typing import Any, Dict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field

from ..planning_common import (
    PlanningState,
    build_task_hash,
    create_context_manager,
    get_latest_user_query,
    issue_payloads,
    is_explicit_model_selection_request,
    repair_prompt,
    scoped_tool_results_envelope,
    texts_related,
)
from ..structured_output import (
    StageExecutionError,
    ValidationIssue,
    invoke_structured_with_repair,
    raw_text,
)
from . import tools


TaskSpecState = PlanningState


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    Domain: str = Field(description="地理建模领域，如水文、气象、土地利用等")
    Target_object: str = Field(description="具体研究对象，如径流量、土壤侵蚀度、降水、河流、植被等")
    Spatial_scope: str = Field(description="空间范围；未指定时使用空字符串")
    Temporal_scope: str = Field(description="时间范围；未指定时使用空字符串")
    Resolution_requirements: str = Field(description="分辨率要求；未指定时使用空字符串")


class TaskSpecEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    Task_spec: TaskSpec




def _task_success_update(
    state: TaskSpecState,
    task_spec: Dict[str, Any],
) -> Dict[str, Any]:
    latest_query = state.get("latest_user_query") or get_latest_user_query(
        state.get("messages", [])
    )
    ctx_mgr = create_context_manager()
    new_task_hash = build_task_hash(task_spec)
    old_task_hash = str(state.get("task_hash") or "")
    update: Dict[str, Any] = {
        "Task_spec": task_spec,
        "structured_candidate": task_spec,
        "schema_issues": [],
        "business_issues": [],
        "requires_user_input": False,
        "model_selection_requested": is_explicit_model_selection_request(latest_query),
        "latest_user_query": latest_query,
        "task_hash": new_task_hash,
        "tool_scope_id": new_task_hash,
        "llm_calls": 0,
        "tool_call_count": 0,
    }
    if not old_task_hash or old_task_hash != new_task_hash:
        update.update({
            "tool_results": scoped_tool_results_envelope(
                {**state, "task_hash": new_task_hash, "tool_scope_id": new_task_hash},
                {},
            ),
            "recommended_model": {},
            "Model_contract": {},
            "model_contract_scope_id": "",
            "conversation_summary": ctx_mgr.normalize_summary({}),
        })
        latest_message = ctx_mgr.latest_user_message(state.get("messages", []) or [])
        update["messages"] = {
            "__replace_messages__": True,
            "items": [latest_message] if latest_message else [],
        }
    return update


def task_generate_node(state: TaskSpecState) -> Dict[str, Any]:
    base_system_prompt = """
        你是一位资深地理建模专家。请从最新用户输入更新 TaskSpecEnvelope。
        所有字段都必须出现且必须是字符串；未指定的时空范围和分辨率使用空字符串。
        已有任务规范中的字段只有在用户明确修改时才能变化，不得编造用户未提供的事实。
    """
    base_system_prompt += "\n        当用户只是明确选择模型名称时，这只表示模型选择意图；不得根据模型名称推断或修改任务的领域、目标对象、时空范围或分辨率。"
    ctx_mgr = create_context_manager()
    latest_query = state.get("latest_user_query") or get_latest_user_query(
        state.get("messages", [])
    )
    _, messages, usage = ctx_mgr.prepare_prompt(
        state,
        base_system_prompt=base_system_prompt,
        sections=["structured_facts", "summary_context", "dialogue_context"],
        tool_definitions=[TaskSpecEnvelope],
        prompt_name="task-spec",
        prompt_version="v2",
    )
    result, repair_count = invoke_structured_with_repair(
        tools.task_model,
        TaskSpecEnvelope,
        messages,
        repair_model=tools.repair_model,
        build_repair_messages=lambda current, issues, _attempt: repair_prompt(
            title="任务规范结构修复器",
            schema=TaskSpecEnvelope,
            candidate=((current.parsed or {}).get("Task_spec") or {}),
            raw_output=raw_text(current.raw),
            issues=issue_payloads(issues),
            facts={
                "latest_user_query": latest_query,
                "existing_task_spec": state.get("Task_spec") or {},
            },
        ),
        owner="task_structured_output",
        operation="task-spec.generate",
        max_repairs=2,
        provider_kwargs=usage["provider_kwargs"],
    )
    candidate = ((result.parsed or {}).get("Task_spec") or {})
    return {
        "latest_user_query": latest_query,
        "structured_candidate": candidate,
        "structured_raw": raw_text(result.raw),
        "schema_issues": [],
        "business_issues": [],
        "schema_repair_count": repair_count,
        "business_repair_count": 0,
        "retry_events": result.retry_events,
        "requires_user_input": False,
        "llm_calls": int(state.get("llm_calls") or 0) + 1 + repair_count,
    }


_DOMAIN_FACT_MARKERS = {
    "hydrology", "hydrological", "runoff", "watershed", "river", "flood",
    "meteorology", "rainfall", "precipitation", "climate", "soil", "land use",
    "水文", "径流", "流域", "河流", "洪水", "气象", "降雨", "降水", "气候", "土壤", "土地利用",
}
_TARGET_FACT_MARKERS = {
    "runoff", "flow", "discharge", "rainfall", "precipitation", "flood", "erosion",
    "temperature", "soil", "river", "watershed", "径流", "流量", "降雨", "降水", "洪水",
    "侵蚀", "温度", "土壤", "河流", "流域",
}
_TASK_FIELD_LABELS = {
    "Domain": ("domain", "领域"),
    "Target_object": ("target", "object", "目标", "对象"),
    "Spatial_scope": ("spatial", "region", "空间", "区域", "范围"),
    "Temporal_scope": ("temporal", "time", "时间", "时段"),
    "Resolution_requirements": ("resolution", "分辨率", "尺度"),
}

def _input_contains_required_fact(state: TaskSpecState, field: str) -> bool:
    query = str(
        state.get("latest_user_query")
        or get_latest_user_query(state.get("messages") or [])
        or ""
    ).lower()
    markers = _DOMAIN_FACT_MARKERS if field == "Domain" else _TARGET_FACT_MARKERS
    return any(marker in query for marker in markers)


def _field_clear_requested(field: str, query: str) -> bool:
    clear_markers = (
        "clear", "remove", "delete", "unset", "取消", "清空", "删除", "不限制",
    )
    return any(marker in query for marker in clear_markers) and any(
        label in query for label in _TASK_FIELD_LABELS[field]
    )


def task_business_validate_node(state: TaskSpecState) -> Dict[str, Any]:
    candidate = dict(state.get("structured_candidate") or {})
    current = dict(state.get("Task_spec") or {})
    latest_query = str(
        state.get("latest_user_query")
        or get_latest_user_query(state.get("messages") or [])
        or ""
    ).lower()
    model_selection_requested = is_explicit_model_selection_request(latest_query)
    drift_issues: list[ValidationIssue] = []
    for field in (
        "Domain",
        "Target_object",
        "Spatial_scope",
        "Temporal_scope",
        "Resolution_requirements",
    ):
        previous = str(current.get(field) or "").strip()
        generated = str(candidate.get(field) or "").strip()
        if generated == previous:
            continue
        if not generated and previous and _field_clear_requested(field, latest_query):
            continue
        if generated and texts_related(generated, latest_query):
            continue
        if model_selection_requested:
            candidate[field] = previous
            continue
        drift_issues.append(ValidationIssue(
            code="TASK_FACT_DRIFT" if previous else "TASK_FACT_UNGROUNDED",
            category="business",
            path=f"Task_spec.{field}",
            message=(
                f"已有任务事实 {field} 在用户未明确修改时发生变化"
                if previous
                else f"生成的任务事实 {field} 在用户输入中没有依据"
            ),
            expected=previous or "能够追溯到最新用户输入的事实",
            repairable=False,
            action="fail",
            owner="task_business_validate",
        ))
    if drift_issues:
        raise StageExecutionError(
            code="TASK_SPEC_BUSINESS_INVALID",
            message="请明确说明需要修改的任务信息，系统不会根据未说明的内容改变任务范围。",
            category="business",
            owner="task_business_validate",
            retryable=False,
            operation="task-spec.business-validate",
            issues=drift_issues,
        )

    missing = [
        field
        for field in ("Domain", "Target_object")
        if not str(candidate.get(field) or "").strip()
    ]
    if missing:
        if model_selection_requested:
            return _task_success_update(state, candidate)
        facts_lost = [
            field
            for field in missing
            if str(current.get(field) or "").strip()
            or _input_contains_required_fact(state, field)
        ]
        if facts_lost:
            issues = [
                ValidationIssue(
                    code="TASK_REQUIRED_FACT_DROPPED",
                    category="business",
                    path=f"Task_spec.{field}",
                    message=f"已有任务事实 {field} 被生成结果清空",
                    repairable=False,
                    action="fail",
                    owner="task_business_validate",
                )
                for field in facts_lost
            ]
            raise StageExecutionError(
                code="TASK_SPEC_BUSINESS_INVALID",
                message="任务规范违反已有事实约束",
                category="business",
                owner="task_business_validate",
                retryable=False,
                operation="task-spec.business-validate",
                issues=issues,
            )
        issues = [
            ValidationIssue(
                code="MISSING_BUSINESS_INPUT",
                category="input",
                path=f"Task_spec.{field}",
                message=f"请补充任务的 {field}",
                repairable=False,
                action="ask_user",
                owner="task_business_validate",
            )
            for field in missing
        ]
        return {
            "Task_spec": candidate,
            "business_issues": issue_payloads(issues),
            "requires_user_input": True,
        }
    return _task_success_update(state, candidate)


def task_wait_for_input_node(state: TaskSpecState) -> Dict[str, Any]:
    """缺少必要业务信息时暂停，等待用户补充后再恢复。"""
    interrupt(
        {
            "status": "waiting_for_input",
            "code": "MISSING_BUSINESS_INPUT",
            "issues": list(state.get("business_issues") or []),
        }
    )
    return {}


def route_task_business_validation(state: TaskSpecState) -> str:
    return "task_wait_for_input_node" if state.get("requires_user_input") else END


task_spec_builder = StateGraph(TaskSpecState)
task_spec_builder.add_node("task_generate_node", task_generate_node)
task_spec_builder.add_node("task_business_validate_node", task_business_validate_node)
task_spec_builder.add_node("task_wait_for_input_node", task_wait_for_input_node)
task_spec_builder.add_edge(START, "task_generate_node")
task_spec_builder.add_edge("task_generate_node", "task_business_validate_node")
task_spec_builder.add_conditional_edges(
    "task_business_validate_node",
    route_task_business_validation,
    {"task_wait_for_input_node": "task_wait_for_input_node", END: END},
)
task_spec_builder.add_edge("task_wait_for_input_node", END)

task_spec_agent = task_spec_builder.compile()
