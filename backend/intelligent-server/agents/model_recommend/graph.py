from typing import Annotated, Any, Dict, Optional, get_args, get_origin, get_type_hints

import inspect
import json
import logging

from langchain.messages import ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import InjectedState

from ..planning_common import (
    PlanningState,
    create_context_manager,
    env_int,
    extract_workflow_inputs,
    get_scoped_recommended_model,
    get_scoped_tool_results,
    get_tool_scope_id,
    log_context_usage,
    scoped_tool_results_envelope,
)
from ..store import Store
from ..structured_output import StageExecutionError, retry_call
from . import tools


ModelState = PlanningState
MAX_TOOL_CALL_ITERATIONS = env_int("MAX_TOOL_CALL_ITERATIONS")


def get_model_md5_list_from_result(result: Dict[str, Any]) -> list[str]:
    models = (result or {}).get("models", []) or []
    return [
        item.get("modelMd5")
        for item in models
        if isinstance(item, dict) and item.get("modelMd5")
    ]


def normalized_tool_args(
    tool_name: str,
    raw_args: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    args = dict(raw_args) if isinstance(raw_args, dict) else {}
    if tool_name == "search_most_model":
        return {"model_md5": str(args.get("model_md5") or "").strip()}
    if tool_name == "search_relevant_models":
        try:
            top_k = int(args.get("top_k", 10))
        except Exception:
            top_k = 10
        return {
            "user_query_text": str(args.get("user_query_text") or "").strip(),
            "top_k": top_k,
        }
    return args


def tool_call_cache_key(
    tool_name: str,
    raw_args: Optional[Dict[str, Any]],
) -> str:
    normalized = normalized_tool_args(tool_name, raw_args)
    try:
        args_text = json.dumps(
            normalized,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    except Exception:
        args_text = str(normalized)
    return f"{tool_name}:{args_text}"


def reusable_tool_observation(
    tool_name: str,
    raw_args: Optional[Dict[str, Any]],
    tool_results: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    args = normalized_tool_args(tool_name, raw_args)
    cached = tool_results.get(tool_name)
    if not isinstance(cached, dict) or cached.get("status") != "success":
        return None
    if tool_name == "search_most_model":
        model_md5 = args.get("model_md5")
        if model_md5 and cached.get("md5") == model_md5:
            return cached
    if tool_name == "search_relevant_models":
        requested_query = args.get("user_query_text") or ""
        requested_top_k = int(args.get("top_k") or 10)
        cached_query = str(cached.get("query") or "").strip()
        cached_top_k = int(cached.get("top_k") or cached.get("count") or 0)
        if (
            (not requested_query or requested_query == cached_query)
            and cached_top_k >= requested_top_k
        ):
            return cached
    return None


def validate_model_detail_tool_call(
    tool_name: str,
    raw_args: Optional[Dict[str, Any]],
    tool_results: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if tool_name != "search_most_model":
        return None
    model_md5 = normalized_tool_args(tool_name, raw_args).get("model_md5")
    if not model_md5:
        return {
            "status": "invalid_request",
            "code": "MISSING_TOOL_ARGUMENT",
            "owner": "agent_tool_loop",
            "message": "调用 search_most_model 时必须提供 model_md5。",
        }
    candidate_md5s = get_model_md5_list_from_result(
        tool_results.get("search_relevant_models", {}) or {}
    )
    if not candidate_md5s:
        return {
            "status": "invalid_request",
            "code": "MISSING_MODEL_CANDIDATES",
            "owner": "agent_tool_loop",
            "message": "请先调用 search_relevant_models 获取真实候选模型。",
        }
    if model_md5 not in candidate_md5s:
        return {
            "status": "invalid_request",
            "code": "MODEL_MD5_OUTSIDE_CANDIDATES",
            "owner": "agent_tool_loop",
            "message": f"model_md5 {model_md5} 不在当前候选列表中。",
        }
    return None


def validate_tool_call_parameters(
    tool_name: str,
    raw_args: Any,
    tool_results: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not isinstance(raw_args, dict):
        return {
            "status": "invalid_request",
            "code": "TOOL_ARGUMENTS_NOT_OBJECT",
            "owner": "agent_tool_loop",
            "message": f"工具 {tool_name} 的参数必须是 JSON 对象。",
        }
    allowed_fields = {
        "search_relevant_models": {"user_query_text", "top_k"},
        "search_most_model": {"model_md5"},
    }.get(tool_name)
    extra_fields = set(raw_args) - allowed_fields if allowed_fields is not None else set()
    if extra_fields:
        return {
            "status": "invalid_request",
            "code": "TOOL_ARGUMENTS_EXTRA_FIELDS",
            "owner": "agent_tool_loop",
            "message": f"工具 {tool_name} 出现多余参数：{sorted(extra_fields)}",
        }
    if tool_name == "search_relevant_models":
        query = raw_args.get("user_query_text")
        if query is not None and not isinstance(query, str):
            return {
                "status": "invalid_request",
                "code": "TOOL_ARGUMENT_TYPE_INVALID",
                "owner": "agent_tool_loop",
                "message": "search_relevant_models.user_query_text 必须是字符串。",
            }
        if "top_k" in raw_args:
            try:
                top_k = int(raw_args["top_k"])
            except (TypeError, ValueError):
                top_k = 0
            if top_k < 1 or top_k > 100:
                return {
                    "status": "invalid_request",
                    "code": "TOOL_ARGUMENT_RANGE_INVALID",
                    "owner": "agent_tool_loop",
                    "message": "search_relevant_models.top_k 必须是 1 到 100 的整数。",
                }
        return None
    return validate_model_detail_tool_call(tool_name, raw_args, tool_results)


def is_injected_state_annotation(annotation: Any) -> bool:
    if annotation is InjectedState:
        return True
    if get_origin(annotation) is Annotated:
        return any(
            meta is InjectedState or meta.__class__.__name__ == "InjectedState"
            for meta in get_args(annotation)[1:]
        )
    return False


def inject_state_for_tool(
    tool_obj: Any,
    raw_args: Dict[str, Any],
    state: ModelState,
) -> Dict[str, Any]:
    args = dict(raw_args or {})
    callable_fn = getattr(tool_obj, "func", None)
    if callable_fn is None:
        return args
    try:
        hints = get_type_hints(callable_fn, include_extras=True)
    except Exception:
        hints = getattr(callable_fn, "__annotations__", {}) or {}
    for param_name in inspect.signature(callable_fn).parameters:
        annotation = hints.get(param_name)
        if annotation is not None and is_injected_state_annotation(annotation):
            args[param_name] = state
    return args


def recommend_model_node(state: ModelState) -> Dict[str, Any]:
    tool_results = get_scoped_tool_results(state)
    relevant_models = (
        (tool_results.get("search_relevant_models", {}) or {}).get("models", [])
        or []
    )
    search_status = (
        tool_results.get("search_relevant_models", {}) or {}
    ).get("status")
    recommended_model = get_scoped_recommended_model(state)
    llm_calls = int(state.get("llm_calls") or 0)

    if search_status == "no_candidates" or (
        search_status == "success" and not relevant_models
    ):
        raise StageExecutionError(
            code="NO_MODEL_CANDIDATE",
            message="未检索到符合当前任务的模型候选",
            category="business",
            owner="agent_tool_loop",
            retryable=False,
            operation="model-recommend.search-candidates",
        )
    if search_status == "error":
        search_result = tool_results.get("search_relevant_models") or {}
        raise StageExecutionError(
            code=str(search_result.get("code") or "MODEL_SEARCH_FAILED"),
            message=str(search_result.get("message") or "模型检索失败"),
            category="business",
            owner="agent_tool_loop",
            retryable=False,
            operation="model-recommend.search-candidates",
        )
    if (
        int(state.get("tool_call_count") or 0) >= MAX_TOOL_CALL_ITERATIONS
        and not recommended_model
    ):
        raise StageExecutionError(
            code="TOOL_ITERATION_LIMIT",
            message="模型推荐工具调用达到上限",
            category="system",
            owner="agent_tool_loop",
            retryable=False,
            attempts=int(state.get("tool_call_count") or 0),
            operation="model-recommend.tool-loop",
        )

    sections = [
        "structured_facts",
        "dialogue_context",
        "summary_context",
        "active_evidence",
    ]
    base_system_prompt = """
        # 角色
        你是地理建模模型推荐智能体，可以自主分析任务并选择工具。

        # 工具调用规则
        - 当前调用范围内没有成功的候选列表时，先调用 `search_relevant_models` 检索候选模型。
        - 只有 `search_relevant_models` 已返回候选模型后，才能调用 `search_most_model`。
        - 当前上下文已经包含候选列表时，必须立即从候选中选择最匹配项并调用 `search_most_model`，不得再次检索候选。
        - `search_most_model.model_md5` 必须原样复制自当前候选列表中的某个 `modelMd5`。
        - 如果详情工具返回模型不存在，只能从现有候选中改选，不得重复选择同一 MD5，也不得重新检索。
        - 状态中已有 `recommended_model` 后，不得再调用任何工具，应直接生成最终推荐说明。
        - 没有合适候选或工具错误无法修复时，应明确说明无法完成推荐，不得编造模型。

        # 推荐依据与输出要求
        - 最终推荐必须基于 `search_most_model` 返回的真实模型详情，不得根据长期记忆或主观猜测补全事实。
        - 使用中文 Markdown 输出，说明所选模型、与任务的匹配原因、主要优势、局限性和重要的输入数据注意事项。
    """
    ctx_mgr = create_context_manager()
    bundle, messages, prompt_usage = ctx_mgr.prepare_prompt(
        state,
        base_system_prompt=base_system_prompt,
        sections=sections,
        tool_definitions=(
            None
            if recommended_model
            else [tools.search_most_model]
            if relevant_models
            else [tools.search_relevant_models]
        ),
        include_task_memory=False,
        include_model_memory=False,
        prompt_name="model-recommend",
        prompt_version="v1",
    )
    log_context_usage("recommend_model_node", bundle, sections)

    retry_events: list[Dict[str, Any]] = []
    if recommended_model:
        response = retry_call(
            lambda: tools.recommendation_model.invoke(
                messages,
                **prompt_usage["provider_kwargs"],
            ),
            owner="agent_tool_loop",
            operation="model-recommend.final-response",
            retry_events=retry_events,
        )
    elif relevant_models:
        response = retry_call(
            lambda: tools.select_candidate_model.invoke(
                messages,
                **prompt_usage["provider_kwargs"],
            ),
            owner="agent_tool_loop",
            operation="model-recommend.select-tool",
            retry_events=retry_events,
        )
    else:
        response = retry_call(
            lambda: tools.search_candidates_model.invoke(
                messages,
                **prompt_usage["provider_kwargs"],
            ),
            owner="agent_tool_loop",
            operation="model-recommend.choose-tool",
            retry_events=retry_events,
        )
    return {
        "messages": [response],
        "llm_calls": llm_calls + 1,
        "retry_events": retry_events,
    }


def tool_node(state: ModelState) -> Dict[str, Any]:
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", []) or []
    tool_messages = []
    tool_results = get_scoped_tool_results(state)
    turn_start_tool_results = dict(tool_results or {})
    recommended_model = get_scoped_recommended_model(state)
    retry_events: list[Dict[str, Any]] = []
    batch_observations: Dict[str, Any] = {}

    for tool_call in tool_calls:
        tool_name = tool_call.get("name")
        tool = tools.TOOLS_BY_NAME.get(tool_name)
        if tool is None:
            observation = {
                "status": "invalid_request",
                "code": "UNKNOWN_TOOL",
                "owner": "agent_tool_loop",
                "message": f"未知工具：{tool_name}",
            }
            tool_messages.append(ToolMessage(
                content=json.dumps(observation, ensure_ascii=False),
                tool_call_id=tool_call.get("id", f"unknown_tool_{len(tool_messages)}"),
                tool_name=tool_name or "unknown",
            ))
            continue

        raw_args = tool_call.get("args", {})
        validation_error = validate_tool_call_parameters(
            tool_name,
            raw_args,
            turn_start_tool_results,
        )
        cache_key = tool_call_cache_key(tool_name, raw_args)
        if validation_error is not None:
            observation = validation_error
        elif cache_key in batch_observations:
            observation = batch_observations[cache_key]
        else:
            observation = reusable_tool_observation(
                tool_name,
                raw_args,
                tool_results,
            )
            if observation is None:
                args_with_state = inject_state_for_tool(
                    tool,
                    normalized_tool_args(tool_name, raw_args),
                    state,
                )
                observation = retry_call(
                    lambda: tool.invoke(args_with_state),
                    owner="model_tool_transport",
                    operation=f"model-recommend.tool.{tool_name}",
                    retry_events=retry_events,
                )
            batch_observations[cache_key] = observation

        tool_results[tool_name] = observation
        if isinstance(observation, dict):
            if (
                tool_name == "search_most_model"
                and observation.get("status") == "not_found"
            ):
                missing_md5 = str(observation.get("model_md5") or "")
                candidates = get_model_md5_list_from_result(
                    tool_results.get("search_relevant_models", {}) or {}
                )
                observation = {
                    **observation,
                    "remaining_candidate_md5s": [
                        item for item in candidates if item != missing_md5
                    ],
                    "message": "所选模型不存在，请从剩余候选中改选；不得重复该 MD5，也不得重新检索。",
                }
                tool_results[tool_name] = observation
            elif (
                tool_name == "search_most_model"
                and observation.get("status") == "success"
            ):
                selected_md5 = normalized_tool_args(
                    tool_name,
                    raw_args,
                ).get("model_md5")
                model_detail = {
                    "name": str(observation.get("name") or ""),
                    "md5": str(observation.get("md5") or ""),
                    "description": str(observation.get("description") or ""),
                    "workflow": list(observation.get("workflow") or []),
                    "_scope_id": get_tool_scope_id(state),
                    "_request_id": state.get("request_id", ""),
                    "_task_hash": state.get("task_hash", ""),
                }
                if (
                    model_detail["md5"] != selected_md5
                    or not model_detail["name"]
                    or not extract_workflow_inputs(model_detail)
                ):
                    observation = {
                        "status": "invalid_response",
                        "code": "MODEL_DETAIL_INVALID",
                        "owner": "agent_tool_loop",
                        "message": "模型详情缺少名称或有效工作流，请从现有候选中改选。",
                    }
                    tool_results[tool_name] = observation
                else:
                    recommended_model = model_detail
                    try:
                        user_id = state.get("user_id")
                        if user_id:
                            Store().add_model_memory(
                                user_id=user_id,
                                model_md5=recommended_model["md5"],
                                model_name=recommended_model["name"],
                                reason=(
                                    "为任务选择："
                                    f"{(state.get('Task_spec') or {}).get('Target_object', '')}"
                                ),
                                success=True,
                            )
                    except Exception:
                        logging.exception("写入可选模型记忆失败")

        tool_messages.append(ToolMessage(
            content=json.dumps(observation, ensure_ascii=False),
            tool_call_id=tool_call["id"],
            tool_name=tool_name,
        ))

    return {
        "messages": tool_messages,
        "Task_spec": state.get("Task_spec", {}),
        "tool_results": scoped_tool_results_envelope(state, tool_results),
        "recommended_model": recommended_model,
        "retry_events": retry_events,
        "tool_call_count": int(state.get("tool_call_count") or 0) + len(tool_calls),
    }


def should_continue_recommendation(state: ModelState) -> Any:
    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    if getattr(last_message, "tool_calls", None):
        if int(state.get("tool_call_count") or 0) < MAX_TOOL_CALL_ITERATIONS:
            return "tool_node"
        raise StageExecutionError(
            code="TOOL_ITERATION_LIMIT",
            message="模型推荐工具循环达到调用上限",
            category="system",
            owner="agent_tool_loop",
            retryable=False,
            attempts=int(state.get("tool_call_count") or 0),
            operation="model-recommend.tool-loop",
        )
    if get_scoped_recommended_model(state):
        return END
    if (
        state.get("Task_spec")
        and int(state.get("tool_call_count") or 0) < MAX_TOOL_CALL_ITERATIONS
        and int(state.get("llm_calls") or 0) < MAX_TOOL_CALL_ITERATIONS + 2
    ):
        return "recommend_model_node"
    raise StageExecutionError(
        code="MODEL_SELECTION_NOT_COMPLETED",
        message="模型推荐循环结束，但尚未确认权威模型",
        category="system",
        owner="agent_tool_loop",
        retryable=False,
        attempts=max(
            int(state.get("tool_call_count") or 0),
            int(state.get("llm_calls") or 0),
            1,
        ),
        operation="model-recommend.tool-loop",
    )


model_recommendation_builder = StateGraph(ModelState)
model_recommendation_builder.add_node("recommend_model_node", recommend_model_node)
model_recommendation_builder.add_node("tool_node", tool_node)
model_recommendation_builder.add_edge(START, "recommend_model_node")
model_recommendation_builder.add_conditional_edges(
    "recommend_model_node",
    should_continue_recommendation,
    {
        "recommend_model_node": "recommend_model_node",
        "tool_node": "tool_node",
        END: END,
    },
)
model_recommendation_builder.add_edge("tool_node", "recommend_model_node")

model_recommendation_agent = model_recommendation_builder.compile()
