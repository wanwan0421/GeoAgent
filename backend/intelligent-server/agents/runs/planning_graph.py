from __future__ import annotations

from typing import Any, Annotated, Dict, Literal

from langchain.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents.checkpoint import get_checkpointer
from agents.model_contract.graph import model_contract_agent
from agents.model_recommend.graph import model_recommendation_agent
from agents.planning_common import PlanningState, build_task_hash, replace_state_value
from agents.task_spec.graph import task_spec_agent


PlanningStage = Literal["task-spec", "model-recommend", "model-contract"]


class PlanningParentState(PlanningState):
    """规划父图的共享状态。"""

    planning_parent_start: Annotated[str, replace_state_value]
    planning_parent_run_id: Annotated[str, replace_state_value]


def _route_from_start(state: PlanningParentState) -> PlanningStage | str:
    start = str(state.get("planning_parent_start") or "task-spec")
    if start in {"task-spec", "model-recommend", "model-contract"}:
        return start
    raise ValueError(f"不支持的规划父级启动阶段: {start}")


def _route_after_task_spec(state: PlanningParentState) -> str:
    return END if state.get("requires_user_input") else "prepare-model-recommend"


def _prepare_model_recommendation(state: PlanningParentState) -> Dict[str, Any]:
    """准备模型推荐阶段的临时状态。"""
    run_id = str(state.get("planning_parent_run_id") or "")
    request_id = f"{run_id}:model-recommend:1" if run_id else "model-recommend:1"
    query = str(state.get("latest_user_query") or "")
    task_spec = dict(state.get("Task_spec") or {})
    task_hash = build_task_hash(task_spec) if task_spec else ""
    return {
        "messages": {
            "__replace_messages__": True,
            "items": [HumanMessage(content=query, id=f"msg_{request_id}")],
        },
        "llm_calls": 0,
        "tool_call_count": 0,
        "request_id": request_id,
        "Task_spec": task_spec,
        "task_hash": task_hash,
        "tool_scope_id": task_hash,
        "recommended_model": {},
        "tool_results": {},
        "structured_candidate": {},
        "structured_raw": "",
        "schema_issues": [],
        "business_issues": [],
        "retry_events": [],
    }


def _prepare_model_contract(state: PlanningParentState) -> Dict[str, Any]:
    """准备模型契约阶段的临时状态。"""
    return {
        "Model_contract": {},
        "model_contract_scope_id": "",
        "contract_skeleton": [],
        "contract_batches": [],
        "contract_batch_index": 0,
        "contract_generated_by_slot_id": {},
        "structured_candidate": {},
        "structured_raw": "",
        "schema_issues": [],
        "business_issues": [],
        "retry_events": [],
    }


def _wait_for_data(state: PlanningParentState) -> Dict[str, Any]:
    """模型契约已发布后暂停，等待前端提交数据绑定。"""
    interrupt(
        {
            "status": "waiting_for_data",
            "required_slots": list(
                ((state.get("Model_contract") or {}).get("Required_slots") or [])
            ),
        }
    )
    return {}


def build_planning_parent_graph(*, checkpointer: Any) -> Any:
    """构建持久化规划父图。"""
    builder = StateGraph(PlanningParentState)
    builder.add_node("task-spec", task_spec_agent)
    builder.add_node("prepare-model-recommend", _prepare_model_recommendation)
    builder.add_node("model-recommend", model_recommendation_agent)
    builder.add_node("prepare-model-contract", _prepare_model_contract)
    builder.add_node("model-contract", model_contract_agent)
    builder.add_node("wait-for-data", _wait_for_data)

    builder.add_conditional_edges(
        START,
        _route_from_start,
        {
            "task-spec": "task-spec",
            "model-recommend": "prepare-model-recommend",
            "model-contract": "prepare-model-contract",
        },
    )
    builder.add_conditional_edges(
        "task-spec",
        _route_after_task_spec,
        {"prepare-model-recommend": "prepare-model-recommend", END: END},
    )
    builder.add_edge("prepare-model-recommend", "model-recommend")
    builder.add_edge("model-recommend", "prepare-model-contract")
    builder.add_edge("prepare-model-contract", "model-contract")
    builder.add_edge("model-contract", "wait-for-data")
    builder.add_edge("wait-for-data", END)
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_after=["task-spec", "model-recommend", "model-contract"],
    )


_planning_parent_graph: Any = None


def get_planning_parent_graph() -> Any:
    """惰性获取规划父图实例。"""
    global _planning_parent_graph
    if _planning_parent_graph is None:
        _planning_parent_graph = build_planning_parent_graph(checkpointer=get_checkpointer())
    return _planning_parent_graph


def close_planning_parent_graph() -> None:
    """关闭规划父图实例。"""
    global _planning_parent_graph
    _planning_parent_graph = None
