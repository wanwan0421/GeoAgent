from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import os
from threading import Lock
from typing import Any, Dict, Optional
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import ChatGeneration, LLMResult


def _number(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0


def _non_negative_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return max(result, 0.0)


def _model_key(value: Any) -> str:
    return str(value or "").strip() or "unknown"


def _pricing_table() -> Dict[str, Dict[str, float]]:
    raw = os.getenv("LLM_PRICING_JSON", "").strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(value, dict):
        return {}
    table: Dict[str, Dict[str, float]] = {}
    for model, prices in value.items():
        if not isinstance(prices, dict):
            continue
        table[str(model)] = {
            "input_per_1m": float(prices.get("input_per_1m") or 0),
            "cached_input_per_1m": float(prices.get("cached_input_per_1m") or 0),
            "output_per_1m": float(prices.get("output_per_1m") or 0),
        }
    return table


def pricing_snapshot() -> Dict[str, Any]:
    table = _pricing_table()
    return {
        "currency": "USD",
        "unit": "per_1m_tokens",
        "models": table,
        "configured": bool(table),
    }


def _prices_for(model: str) -> Dict[str, float]:
    table = _pricing_table()
    if model in table:
        return table[model]
    normalized = model.split(":", 1)[-1]
    if normalized in table:
        return table[normalized]
    for key, prices in table.items():
        if key != "default" and (model.startswith(key) or normalized.startswith(key)):
            return prices
    return table.get("default", {})


def calculate_cost(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int,
) -> float:
    prices = _prices_for(model)
    uncached = max(input_tokens - cached_tokens, 0)
    cost = (
        uncached * float(prices.get("input_per_1m") or 0)
        + cached_tokens * float(prices.get("cached_input_per_1m") or 0)
        + output_tokens * float(prices.get("output_per_1m") or 0)
    ) / 1_000_000
    return round(cost, 12)


def _usage_from_mapping(value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    input_tokens = _number(value.get("input_tokens", value.get("prompt_tokens")))
    output_tokens = _number(value.get("output_tokens", value.get("completion_tokens")))
    total_tokens = _number(value.get("total_tokens"))
    details = value.get("input_token_details") or value.get("prompt_tokens_details") or {}
    cached_tokens = _number(
        details.get("cache_read", details.get("cached_tokens"))
        if isinstance(details, dict)
        else 0
    )
    cost_value = value.get("cost") if "cost" in value else value.get("total_cost")
    provider_cost = _non_negative_float(cost_value)
    if not input_tokens and not output_tokens and not total_tokens and provider_cost is None:
        return None
    result: Dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": min(cached_tokens, input_tokens) if input_tokens else cached_tokens,
    }
    if provider_cost is not None:
        result["provider_cost"] = provider_cost
    return result


@dataclass
class ProviderUsageAccumulator:
    record_id: str = field(default_factory=lambda: str(uuid4()))
    scope: str = ""
    llm_calls: int = 0
    embedding_calls: int = 0
    reported_calls: int = 0
    unreported_calls: int = 0
    priced_calls: int = 0
    unpriced_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost: float = 0.0
    by_model: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def add_call(
        self,
        model: str,
        usage: Optional[Dict[str, Any]],
        *,
        kind: str = "llm",
    ) -> None:
        with self._lock:
            if kind == "embedding":
                self.embedding_calls += 1
            else:
                self.llm_calls += 1
            if usage is None:
                self.unreported_calls += 1
                return
            self.reported_calls += 1
            input_tokens = _number(usage.get("input_tokens"))
            output_tokens = _number(usage.get("output_tokens"))
            cached_tokens = min(_number(usage.get("cached_tokens")), input_tokens)
            prices = _prices_for(model)
            provider_cost = _non_negative_float(usage.get("provider_cost"))
            if provider_cost is not None:
                self.priced_calls += 1
                call_cost = round(provider_cost, 12)
                cost_source = "provider"
            elif prices:
                self.priced_calls += 1
                call_cost = calculate_cost(
                    model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cached_tokens=cached_tokens,
                )
                cost_source = "configured_rates"
            else:
                self.unpriced_calls += 1
                call_cost = 0.0
                cost_source = "unpriced"
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.cached_tokens += cached_tokens
            self.cost = round(self.cost + call_cost, 12)
            model_name = _model_key(model)
            key = f"{kind}:{model_name}"
            item = self.by_model.setdefault(
                key,
                {
                    "kind": kind,
                    "model": model_name,
                    "priced": provider_cost is not None or bool(prices),
                    "cost_source": cost_source,
                    "rates_per_1m": dict(prices),
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                    "cost": 0.0,
                },
            )
            item["calls"] += 1
            item["input_tokens"] += input_tokens
            item["output_tokens"] += output_tokens
            item["cached_tokens"] += cached_tokens
            item["cost"] = round(float(item["cost"]) + call_cost, 12)

    def as_delta(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "scope": self.scope,
            "llm_calls": self.llm_calls,
            "embedding_calls": self.embedding_calls,
            "reported_calls": self.reported_calls,
            "unreported_calls": self.unreported_calls,
            "priced_calls": self.priced_calls,
            "unpriced_calls": self.unpriced_calls,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "cost": self.cost,
            "by_model": list(self.by_model.values()),
        }


class ProviderUsageCallback(BaseCallbackHandler):
    """Collect provider-reported usage once for every completed chat-model call."""

    def __init__(self, accumulator: ProviderUsageAccumulator, model_hint: str = ""):
        super().__init__()
        self.accumulator = accumulator
        self.model_hint = _model_key(model_hint)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        model = self.model_hint
        usage: Optional[Dict[str, Any]] = None
        try:
            generation = response.generations[0][0]
        except (IndexError, TypeError):
            generation = None
        if isinstance(generation, ChatGeneration):
            message = generation.message
            response_metadata = getattr(message, "response_metadata", {}) or {}
            model = _model_key(
                response_metadata.get("model_name")
                or response_metadata.get("model")
                or model
            )
            usage = _usage_from_mapping(getattr(message, "usage_metadata", None))
            metadata_usage = _usage_from_mapping(response_metadata.get("token_usage"))
            if usage is None:
                usage = metadata_usage
            elif metadata_usage and "provider_cost" in metadata_usage:
                usage["provider_cost"] = metadata_usage["provider_cost"]
        if usage is None:
            llm_output = response.llm_output or {}
            model = _model_key(model or llm_output.get("model_name"))
            usage = _usage_from_mapping(
                llm_output.get("token_usage")
                or llm_output.get("usage")
            )
        self.accumulator.add_call(model, usage, kind="llm")

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        self.accumulator.add_call("unknown", None, kind="llm")


_current_accumulator: ContextVar[Optional[ProviderUsageAccumulator]] = ContextVar(
    "provider_usage_accumulator",
    default=None,
)

# 绑定当前的使用量累加器
def bind_usage_accumulator(accumulator: ProviderUsageAccumulator):
    return _current_accumulator.set(accumulator)

# 重置当前的使用量累加器
def reset_usage_accumulator(token: Any) -> None:
    _current_accumulator.reset(token)


@contextmanager
def usage_scope(accumulator: ProviderUsageAccumulator):
    token = bind_usage_accumulator(accumulator)
    try:
        yield accumulator
    finally:
        reset_usage_accumulator(token)


def record_embedding_response(response: Any, model: str) -> None:
    """
    记录嵌入响应
    """
    accumulator = _current_accumulator.get()
    if accumulator is None:
        return
    usage_object = getattr(response, "usage", None)
    if usage_object is None:
        accumulator.add_call(model, None, kind="embedding")
        return
    if hasattr(usage_object, "model_dump"):
        raw = usage_object.model_dump()
    elif isinstance(usage_object, dict):
        raw = usage_object
    else:
        raw = {
            "prompt_tokens": getattr(usage_object, "prompt_tokens", 0),
            "total_tokens": getattr(usage_object, "total_tokens", 0),
            "cost": getattr(usage_object, "cost", None),
        }
    accumulator.add_call(model, _usage_from_mapping(raw), kind="embedding")


def record_embedding_error(model: str) -> None:
    """
    记录嵌入错误
    """
    accumulator = _current_accumulator.get()
    if accumulator is not None:
        accumulator.add_call(model, None, kind="embedding")
