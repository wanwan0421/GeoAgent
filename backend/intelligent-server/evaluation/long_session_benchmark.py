"""Deterministic 200+ turn context-management benchmark.

This benchmark does not call an LLM. It replays the same synthetic hydrology
conversation through two context policies and counts tokens with the project's
configured tokenizer:

* baseline_raw: complete dialogue plus every uncompressed historical tool result.
* baseline_windowed: the same raw chunks with oldest chunks dropped to fit the
  model input budget.
* optimized: the production ContextManager, compact tool evidence, structured
  facts, recent dialogue, and a conservative rolling summary.

The windowed baseline is the primary comparison because it, like the optimized
policy, can complete all turns without exceeding the context window.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import random
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool

from agents.context_manager import ContextConfig, ContextManager


load_dotenv(ENV_PATH)


@tool
def benchmark_search_models(user_query_text: str, top_k: int = 10) -> Dict[str, Any]:
    """Search the real model catalog and return ranked model candidates."""
    raise RuntimeError("Schema-only benchmark tool")


@tool
def benchmark_model_details(model_md5: str) -> Dict[str, Any]:
    """Load the final selected model details and workflow by candidate MD5."""
    raise RuntimeError("Schema-only benchmark tool")


BENCHMARK_TOOLS = [benchmark_search_models, benchmark_model_details]

SYSTEM_PROMPT = """
你是地理建模模型推荐智能体。根据当前任务规范、候选模型证据和真实对话，
选择最匹配的模型。不得编造模型；最终推荐必须引用真实候选 MD5，并说明
匹配原因、限制条件、空间范围、时间尺度和输入数据要求。
""".strip()


def _env_int(name: str) -> int:
    value = __import__("os").getenv(name)
    if value is None:
        raise RuntimeError(f"{name} must be configured in {ENV_PATH}")
    return int(value)


def _env_float(name: str) -> float:
    value = __import__("os").getenv(name)
    if value is None:
        raise RuntimeError(f"{name} must be configured in {ENV_PATH}")
    return float(value)


def build_config() -> ContextConfig:
    return ContextConfig(
        window_tokens=_env_int("CONTEXT_WINDOW_TOKENS"),
        summary_trigger_ratio=_env_float("CONTEXT_SUMMARY_TRIGGER_RATIO"),
        tool_result_max_tokens=_env_int("CONTEXT_TOOL_RESULT_MAX_TOKENS"),
        summary_max_tokens=_env_int("CONTEXT_SUMMARY_MAX_TOKENS"),
        recent_dialogue_turns=_env_int("CONTEXT_RECENT_DIALOGUE_TURNS"),
        long_memory_max_tokens=_env_int("CONTEXT_LONG_MEMORY_MAX_TOKENS"),
        long_memory_top_k=_env_int("CONTEXT_LONG_MEMORY_TOP_K"),
        long_memory_min_score=_env_float("CONTEXT_LONG_MEMORY_MIN_SCORE"),
        output_reserve_tokens=_env_int("CONTEXT_OUTPUT_RESERVE_TOKENS"),
        protocol_reserve_tokens=_env_int("CONTEXT_PROTOCOL_RESERVE_TOKENS"),
    )


def build_turn(turn: int) -> Tuple[str, str]:
    changes = {
        1: "项目代号固定为 YR-LONG-001，模拟黄河流域降雨径流过程。",
        20: "空间范围限定为黄河中游的多个子流域。",
        40: "模拟期固定为 2000-2020 年。",
        60: "时间步长固定为 1 小时。",
        100: "目标同时包含产流、坡面汇流和河网汇流。",
        150: "校准期采用 2000-2010 年，验证期采用 2011-2020 年。",
        200: "继续沿用项目代号、空间范围、时间步长和校准验证期。",
        220: "请汇总全部既有约束并给出最终模型建议。",
    }
    user = changes.get(
        turn,
        f"第 {turn} 轮：保持既有黄河流域任务约束，补充分析第 {(turn % 12) + 1} 个子流域的汇流响应。",
    )
    detail = (
        "本轮继续依据降雨、蒸散、土壤、土地利用、DEM、河网和实测流量组织模型输入；"
        "同时检查空间分区、时间尺度、参数率定、验证期独立性、不确定性和水量平衡。"
    )
    assistant_sections = [
        "任务规范更新",
        "候选模型匹配",
        "空间与时间尺度检查",
        "输入数据完整性检查",
        "参数率定与验证",
        "限制条件与不确定性",
    ]
    assistant = f"已处理第 {turn} 轮约束。" + "".join(
        f"【{section}】{detail}" for section in assistant_sections
    )
    return user, assistant


def update_facts(turn: int, facts: Dict[str, str]) -> None:
    updates = {
        1: {"Project_code": "YR-LONG-001", "Domain": "水文"},
        20: {"Spatial_scope": "黄河中游多个子流域"},
        40: {"Temporal_scope": "2000-2020年"},
        60: {"Resolution_requirements": "1小时时间步长"},
        100: {"Target_object": "产流、坡面汇流和河网汇流"},
        150: {"Calibration": "2000-2010年", "Validation": "2011-2020年"},
    }
    facts.update(updates.get(turn, {}))


def build_tool_result(turn: int, rng: random.Random) -> Dict[str, Any]:
    models: List[Dict[str, Any]] = []
    names = ["SCS降雨径流模型", "SWAT流域模型", "地表径流估算", "河网汇流模型", "全流域径流量模型"]
    for rank, name in enumerate(names, 1):
        description = (
            f"{name}用于黄河流域第{turn}轮候选分析，描述降雨损失、产流、子流域汇流、"
            "河道路由、参数率定和水量平衡；要求提供DEM、河网、土地利用、土壤、气象与流量数据。"
            * 4
        )
        workflow = [
            {
                "stateName": f"state-{index}",
                "events": [{
                    "eventName": "run",
                    "inputs": [
                        {"name": f"input-{slot}", "type": "FILE", "description": description[:240]}
                        for slot in range(6)
                    ],
                }],
            }
            for index in range(3)
        ]
        models.append({
            "modelMd5": f"bench-{rank:02d}-{turn:03d}",
            "modelName": name,
            "modelDescription": description,
            "score": round(0.95 - rank * 0.05 + rng.random() * 0.01, 6),
            "rank": rank,
            "workflow": workflow,
        })
    return {
        "status": "success",
        "query": f"黄河流域降雨径流与子流域汇流，第{turn}轮",
        "top_k": 5,
        "count": len(models),
        "models": models,
    }


def conservative_summary(manager: ContextManager, facts: Dict[str, str], turn: int) -> str:
    required = "；".join(f"{key}={value}" for key, value in sorted(facts.items()))
    filler = (
        "；历史讨论持续关注黄河流域降雨径流、子流域空间关系、河网汇流、参数率定、"
        "输入数据质量、水量平衡和不确定性分析"
    )
    target = max(manager.config.summary_max_tokens - 32, 128)
    text = required
    while manager.count_tokens(text + filler) <= target:
        text += filler
    return manager.truncate_text(text, target)


def windowed_baseline_tokens(
    manager: ContextManager,
    chunks: Sequence[str],
    schema_tokens: int,
) -> Tuple[int, List[str]]:
    available = (
        manager.config.window_tokens
        - manager.config.output_reserve_tokens
        - manager.config.protocol_reserve_tokens
        - schema_tokens
    )
    system_tokens = manager.count_tokens(SYSTEM_PROMPT)
    remaining = max(available - system_tokens, 0)
    selected: List[str] = []
    used = 0
    for chunk in reversed(chunks):
        chunk_tokens = manager.count_tokens(chunk)
        if used + chunk_tokens > remaining:
            continue
        selected.append(chunk)
        used += chunk_tokens
    selected.reverse()
    return system_tokens + used + schema_tokens, selected


def run_benchmark(turns: int, seed: int) -> Dict[str, Any]:
    config = build_config()
    config.validate()
    manager = ContextManager(config, model="gpt-4o-mini")
    rng = random.Random(seed)
    schema_tokens = manager.tool_schema_tokens(BENCHMARK_TOOLS)

    messages: List[Any] = []
    summary: Dict[str, Any] = {}
    facts: Dict[str, str] = {}
    raw_chunks: List[str] = []
    window_chunks: deque[Tuple[str, int]] = deque()

    raw_cumulative = 0
    raw_running_tokens = manager.count_tokens(SYSTEM_PROMPT) + schema_tokens
    windowed_cumulative = 0
    windowed_content_tokens = 0
    optimized_cumulative = 0
    raw_first_overflow_turn = None
    optimized_overflow_turns: List[int] = []
    summary_turns: List[int] = []
    max_checkpoint_messages = 0
    curve: List[Dict[str, Any]] = []
    final_optimized_prompt = ""
    final_windowed_prompt = ""

    for turn in range(1, turns + 1):
        user, assistant = build_turn(turn)
        update_facts(turn, facts)
        tool_result = build_tool_result(turn, rng)

        messages.extend([
            HumanMessage(content=user, id=f"u-{turn}"),
            AIMessage(content=assistant, id=f"a-{turn}"),
        ])
        new_raw_chunks = [
            json.dumps({"role": "user", "content": user}, ensure_ascii=False),
            json.dumps({"role": "assistant", "content": assistant}, ensure_ascii=False),
            json.dumps({"tool": "search_relevant_models", "result": tool_result}, ensure_ascii=False),
        ]
        raw_chunks.extend(new_raw_chunks)
        for chunk in new_raw_chunks:
            chunk_tokens = manager.count_tokens(chunk)
            raw_running_tokens += chunk_tokens
            window_chunks.append((chunk, chunk_tokens))
            windowed_content_tokens += chunk_tokens

        task_spec = {
            key: value
            for key, value in facts.items()
            if key in {"Domain", "Target_object", "Spatial_scope", "Temporal_scope", "Resolution_requirements"}
        }
        state = {
            "messages": messages,
            "latest_user_query": user,
            "Task_spec": task_spec,
            "task_hash": "long-session-benchmark",
            "tool_scope_id": "long-session-benchmark",
            "request_id": f"request-{turn}",
            "tool_results": {
                "_scope_id": "long-session-benchmark",
                "search_relevant_models": tool_result,
            },
            "recommended_model": {},
            "Model_contract": {},
            "model_contract_scope_id": "",
            "conversation_summary": summary,
        }

        raw_turn_tokens = raw_running_tokens
        raw_cumulative += raw_turn_tokens
        input_limit = config.window_tokens - config.output_reserve_tokens - config.protocol_reserve_tokens
        if raw_turn_tokens > input_limit and raw_first_overflow_turn is None:
            raw_first_overflow_turn = turn

        window_content_budget = max(
            input_limit - manager.count_tokens(SYSTEM_PROMPT) - schema_tokens,
            0,
        )
        while window_chunks and windowed_content_tokens > window_content_budget:
            _, removed_tokens = window_chunks.popleft()
            windowed_content_tokens -= removed_tokens
        windowed_turn_tokens = (
            manager.count_tokens(SYSTEM_PROMPT)
            + schema_tokens
            + windowed_content_tokens
        )
        selected_chunks = [chunk for chunk, _ in window_chunks]
        windowed_cumulative += windowed_turn_tokens

        bundle, prompt_messages, usage = manager.prepare_prompt(
            state,
            base_system_prompt=SYSTEM_PROMPT,
            sections=["structured_facts", "dialogue_context", "active_evidence", "summary_context"],
            tool_definitions=BENCHMARK_TOOLS,
        )
        optimized_turn_tokens = usage["content_tokens"] + usage["tool_schema_tokens"]
        optimized_cumulative += optimized_turn_tokens
        if optimized_turn_tokens > input_limit:
            optimized_overflow_turns.append(turn)

        final_optimized_prompt = "\n".join(str(message.content) for message in prompt_messages)
        final_windowed_prompt = "\n".join(selected_chunks)

        usage_before_summary = manager.estimate_state_usage(state, tool_definitions=BENCHMARK_TOOLS)
        if usage_before_summary["should_summarize"]:
            old_messages, recent_messages = manager.split_dialogue_history(messages)
            if old_messages:
                summary_text = conservative_summary(manager, facts, turn)
                summary = manager.new_summary(
                    content=summary_text,
                    scope_id="long-session-benchmark",
                    task_hash="long-session-benchmark",
                    covered_through_message_id=str(getattr(old_messages[-1], "id", "")),
                    covered_message_count=len(old_messages),
                    source_hash=f"benchmark-{turn}",
                    request_id=f"request-{turn}",
                )
                messages = list(recent_messages)
                summary_turns.append(turn)

        max_checkpoint_messages = max(max_checkpoint_messages, len(messages))
        if turn == 1 or turn % 20 == 0 or turn == turns:
            curve.append({
                "turn": turn,
                "baseline_raw_input_tokens": raw_turn_tokens,
                "baseline_windowed_input_tokens": windowed_turn_tokens,
                "optimized_input_tokens": optimized_turn_tokens,
                "checkpoint_message_count": len(messages),
                "summary_version": int(summary.get("version") or 0),
            })

    required_values = list(facts.values())
    optimized_retained = {value: value in final_optimized_prompt for value in required_values}
    windowed_retained = {value: value in final_windowed_prompt for value in required_values}
    reduction_vs_windowed = (
        1 - optimized_cumulative / windowed_cumulative
    ) * 100 if windowed_cumulative else 0.0
    reduction_vs_raw = (
        1 - optimized_cumulative / raw_cumulative
    ) * 100 if raw_cumulative else 0.0

    acceptance = {
        "completed_at_least_200_turns": turns >= 200 and not optimized_overflow_turns,
        "optimized_no_context_overflow": not optimized_overflow_turns,
        "input_token_reduction_at_least_30_pct": reduction_vs_windowed >= 30.0,
        "all_critical_facts_retained": all(optimized_retained.values()),
        "rolling_summary_exercised": bool(summary_turns),
    }
    acceptance["passed"] = all(acceptance.values())

    return {
        "experiment": "long_session_context_ab",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "turns": turns,
        "tokenizer": "tiktoken:gpt-4o-mini",
        "comparison_policy": "optimized_vs_naive_windowed_raw_history",
        "config": asdict(config),
        "baseline_raw": {
            "cumulative_input_tokens": raw_cumulative,
            "first_context_overflow_turn": raw_first_overflow_turn,
        },
        "baseline_windowed": {
            "cumulative_input_tokens": windowed_cumulative,
            "critical_facts_retained_at_final_turn": windowed_retained,
        },
        "optimized": {
            "cumulative_input_tokens": optimized_cumulative,
            "context_overflow_turns": optimized_overflow_turns,
            "summary_turns": summary_turns,
            "max_checkpoint_message_count": max_checkpoint_messages,
            "final_checkpoint_message_count": len(messages),
            "critical_facts_retained_at_final_turn": optimized_retained,
        },
        "reduction": {
            "vs_windowed_baseline_pct": round(reduction_vs_windowed, 4),
            "vs_raw_full_history_pct": round(reduction_vs_raw, 4),
        },
        "curve": curve,
        "acceptance": acceptance,
        "limitations": [
            "Local deterministic context-layer replay; no paid LLM calls were made.",
            "Counts input context with the project tokenizer, not provider billing metadata.",
            "Rolling summaries are conservative deterministic summaries, not LLM-generated text.",
            "A provider-billed production claim still requires a live paired A/B run with stream_usage enabled.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a deterministic 200+ turn context A/B benchmark")
    parser.add_argument("--turns", type=int, default=220)
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.turns < 1:
        parser.error("--turns must be positive")

    result = run_benchmark(args.turns, args.seed)
    output = args.output or (
        ROOT.parent / "docs" / "context-experiments" / f"long_session_{args.turns}_turns.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "output": str(output),
        "turns": result["turns"],
        "optimized_input_tokens": result["optimized"]["cumulative_input_tokens"],
        "baseline_windowed_input_tokens": result["baseline_windowed"]["cumulative_input_tokens"],
        "reduction_pct": result["reduction"]["vs_windowed_baseline_pct"],
        "raw_overflow_turn": result["baseline_raw"]["first_context_overflow_turn"],
        "summary_turns": result["optimized"]["summary_turns"],
        "passed": result["acceptance"]["passed"],
    }, ensure_ascii=False, indent=2))
    return 0 if result["acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
