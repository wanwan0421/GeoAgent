from __future__ import annotations

import asyncio
import random
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Literal, Optional, Type

import httpx
import requests
from pydantic import BaseModel, ConfigDict, ValidationError
from pymongo.errors import (
    AutoReconnect,
    ConnectionFailure,
    ExecutionTimeout,
    NetworkTimeout,
    ServerSelectionTimeoutError,
)


ErrorCategory = Literal[
    "schema",
    "business",
    "input",
    "transport",
    "database",
    "authorization",
    "conflict",
    "system",
]

class ValidationIssue(BaseModel):
    """
    表示结构化输出中的验证问题。
    """

    model_config = ConfigDict(extra="forbid")

    code: str
    category: Literal["schema", "business", "input"]
    path: str = ""
    message: str
    expected: str = ""
    repairable: bool = False
    action: Literal["repair_schema", "repair_business", "ask_user", "fail"] = "fail"
    owner: str

class StageExecutionError(RuntimeError):
    """
    表示阶段执行过程中发生的错误。
    """

    def __init__(
        self,
        *,
        code: str,
        message: str,
        category: ErrorCategory,
        owner: str,
        retryable: bool = False,
        attempts: int = 1,
        operation: str = "",
        issues: Optional[list[ValidationIssue | Dict[str, Any]]] = None,
        retry_events: Optional[list[Dict[str, Any]]] = None,
        http_status: Optional[int] = None,
    ) -> None:
        self.code = code
        self.category = category
        self.owner = owner
        self.retryable = retryable
        self.attempts = max(int(attempts), 1)
        self.operation = operation
        self.http_status = http_status
        self.issues = [
            issue.model_dump() if isinstance(issue, ValidationIssue) else dict(issue)
            for issue in (issues or [])
        ]
        self.retry_events = [dict(item) for item in (retry_events or [])]
        super().__init__(message)

    def as_run_error(self, *, stage: str) -> Dict[str, Any]:
        return {
            "type": self.category,
            "message": str(self),
            "retryable": self.retryable,
            "details": {
                "code": self.code,
                "category": self.category,
                "owner": self.owner,
                "stage": stage,
                "operation": self.operation,
                "attempts": self.attempts,
                "http_status": self.http_status,
                "issues": self.issues,
                "retry_events": self.retry_events,
            },
        }

@dataclass
class StructuredInvocation:
    """
    表示一次结构化输出的调用结果。
    """
    raw: Any = None
    parsed: Optional[Dict[str, Any]] = None
    parsing_error: Any = None
    retry_events: list[Dict[str, Any]] = field(default_factory=list)

def _status_code(exc: BaseException) -> Optional[int]:
    value = getattr(exc, "status_code", None)
    if isinstance(value, int):
        return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def _retry_after_seconds(exc: BaseException) -> Optional[float]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return max(0.0, min(float(value), 60.0))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
            return max(0.0, min(seconds, 60.0))
        except (TypeError, ValueError, OverflowError):
            return None


def classify_exception(
    exc: BaseException,
    *,
    owner: str,
    operation: str,
) -> StageExecutionError:
    """
    根据异常类型和状态码，将异常分类为特定的阶段执行错误。
    """
    
    if isinstance(exc, StageExecutionError):
        return exc

    status = _status_code(exc)
    class_name = exc.__class__.__name__
    message = str(exc) or class_name

    if status == 429 or class_name == "RateLimitError":
        return StageExecutionError(
            code="UPSTREAM_RATE_LIMITED",
            message=message,
            category="transport",
            owner=owner,
            retryable=True,
            operation=operation,
            http_status=status or 429,
        )
    if status == 408:
        return StageExecutionError(
            code="UPSTREAM_TIMEOUT",
            message=message,
            category="transport",
            owner=owner,
            retryable=True,
            operation=operation,
            http_status=status,
        )
    if status is not None and 500 <= status <= 599:
        return StageExecutionError(
            code="UPSTREAM_UNAVAILABLE",
            message=message,
            category="transport",
            owner=owner,
            retryable=True,
            operation=operation,
            http_status=status,
        )
    if status == 409 or class_name in {"SessionRevisionConflict", "AgentRunConflict"}:
        return StageExecutionError(
            code="VERSION_CONFLICT",
            message=message,
            category="conflict",
            owner=owner,
            retryable=False,
            operation=operation,
            http_status=status,
        )
    if status in {401, 403}:
        return StageExecutionError(
            code="UPSTREAM_AUTHORIZATION_FAILED",
            message=message,
            category="authorization",
            owner=owner,
            retryable=False,
            operation=operation,
            http_status=status,
        )
    if status is not None and 400 <= status <= 499:
        return StageExecutionError(
            code="UPSTREAM_REQUEST_REJECTED",
            message=message,
            category="system",
            owner=owner,
            retryable=False,
            operation=operation,
            http_status=status,
        )

    transient_database = (
        AutoReconnect,
        ConnectionFailure,
        ExecutionTimeout,
        NetworkTimeout,
        ServerSelectionTimeoutError,
    )
    if isinstance(exc, transient_database):
        return StageExecutionError(
            code="DATABASE_UNAVAILABLE",
            message=message,
            category="database",
            owner=owner,
            retryable=True,
            operation=operation,
        )

    transient_network = (
        httpx.ConnectError,
        httpx.TimeoutException,
        requests.ConnectionError,
        requests.Timeout,
    )
    if isinstance(exc, (TimeoutError, *transient_network)) or class_name in {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectTimeout",
        "ReadTimeout",
    }:
        return StageExecutionError(
            code="UPSTREAM_CONNECTION_FAILED",
            message=message,
            category="transport",
            owner=owner,
            retryable=True,
            operation=operation,
        )

    return StageExecutionError(
        code="UNEXPECTED_SYSTEM_ERROR",
        message=message,
        category="system",
        owner=owner,
        retryable=False,
        operation=operation,
    )


def retry_call(
    call: Callable[[], Any],
    *,
    owner: str,
    operation: str,
    max_attempts: int = 3,
    retry_events: Optional[list[Dict[str, Any]]] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """
    执行 call()，在遇到可重试的异常时进行重试，直到成功或达到最大尝试次数。
    """

    events = retry_events if retry_events is not None else []
    for attempt in range(1, max(int(max_attempts), 1) + 1):
        try:
            return call()
        except ValidationError:
            # ValidationError 是结构化输出解析错误，属于不可重试的异常，直接抛出。
            raise
        except Exception as exc:
            # 对异常进行分类，判断是否可重试，并在必要时抛出 StageExecutionError。
            failure = classify_exception(exc, owner=owner, operation=operation)
            failure.attempts = attempt
            if not failure.retryable or attempt >= max_attempts:
                failure.retry_events = list(events)
                raise failure from exc
            delay = _retry_after_seconds(exc)
            if delay is None:
                delay = min(float(2 ** (attempt - 1)), 30.0) + random.uniform(0.0, 0.25)
            events.append(
                {
                    "type": "retry_scheduled",
                    "code": failure.code,
                    "category": failure.category,
                    "owner": owner,
                    "operation": operation,
                    "attempt": attempt,
                    "next_attempt": attempt + 1,
                    "delay_seconds": round(delay, 3),
                }
            )
            sleep(delay)

    raise AssertionError("重试循环意外退出！")


async def async_retry_call(
    call: Callable[[], Any],
    *,
    owner: str,
    operation: str,
    max_attempts: int = 3,
    retry_events: Optional[list[Dict[str, Any]]] = None,
) -> Any:
    """异步 I/O 的统一重试入口；等待期间不阻塞 FastAPI 事件循环。"""
    events = retry_events if retry_events is not None else []
    for attempt in range(1, max(int(max_attempts), 1) + 1):
        try:
            result = call()
            return await result if hasattr(result, "__await__") else result
        except ValidationError:
            raise
        except Exception as exc:
            failure = classify_exception(exc, owner=owner, operation=operation)
            failure.attempts = attempt
            if not failure.retryable or attempt >= max_attempts:
                failure.retry_events = list(events)
                raise failure from exc
            delay = _retry_after_seconds(exc)
            if delay is None:
                delay = min(float(2 ** (attempt - 1)), 30.0) + random.uniform(0.0, 0.25)
            events.append(
                {
                    "type": "retry_scheduled",
                    "code": failure.code,
                    "category": failure.category,
                    "owner": owner,
                    "operation": operation,
                    "attempt": attempt,
                    "next_attempt": attempt + 1,
                    "delay_seconds": round(delay, 3),
                }
            )
            await asyncio.sleep(delay)

    raise AssertionError("异步重试循环意外退出！")


def _to_dict(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return dict(value)
    return None


def invoke_structured(
    model: Any,
    schema: Type[BaseModel],
    messages: list[Any],
    *,
    owner: str,
    operation: str,
    provider_kwargs: Optional[Dict[str, Any]] = None,
) -> StructuredInvocation:
    """
    调用模型的结构化输出接口，并返回解析结果或验证错误。
    """

    retry_events: list[Dict[str, Any]] = []
    structured_model = model.with_structured_output(schema, include_raw=True)

    try:
        result = retry_call(
            lambda: structured_model.invoke(messages, **(provider_kwargs or {})),
            owner=owner,
            operation=operation,
            retry_events=retry_events,
        )
    except StageExecutionError:
        raise
    except ValidationError as exc:
        return StructuredInvocation(parsing_error=exc, retry_events=retry_events)

    if isinstance(result, dict) and {"raw", "parsed", "parsing_error"}.intersection(result):
        parsed = _to_dict(result.get("parsed"))
        parsing_error = result.get("parsing_error")
        if parsed is None and parsing_error is None:
            parsing_error = ValueError("结构化输出为空")
        return StructuredInvocation(
            raw=result.get("raw"),
            parsed=parsed,
            parsing_error=parsing_error,
            retry_events=retry_events,
        )

    return StructuredInvocation(
        parsed=_to_dict(result),
        parsing_error=None if _to_dict(result) is not None else ValueError("结构化输出为空"),
        retry_events=retry_events,
    )


def schema_issues(error: Any, *, owner: str) -> list[ValidationIssue]:
    if isinstance(error, ValidationError):
        return [
            ValidationIssue(
                code="STRUCTURED_FIELD_INVALID",
                category="schema",
                path=".".join(str(part) for part in item.get("loc", ())),
                message=f"字段未通过结构校验：{item.get('msg') or '字段值无效'}",
                expected=str(item.get("type") or ""),
                repairable=True,
                action="repair_schema",
                owner=owner,
            )
            for item in error.errors()
        ]
    return [
        ValidationIssue(
            code="STRUCTURED_OUTPUT_INVALID",
            category="schema",
            message=f"结构化输出无法解析：{error or '输出为空'}",
            repairable=True,
            action="repair_schema",
            owner=owner,
        )
    ]


def raw_text(raw: Any, *, limit: int = 12_000) -> str:
    content = getattr(raw, "content", raw)
    if isinstance(content, str):
        text = content
    else:
        text = str(content or "")
    return text[:limit]


def invoke_structured_with_repair(
    model: Any,
    schema: Type[BaseModel],
    messages: list[Any],
    *,
    repair_model: Any,
    build_repair_messages: Callable[
        [StructuredInvocation, list[ValidationIssue], int], list[Any]
    ],
    owner: str,
    operation: str,
    max_repairs: int = 2,
    provider_kwargs: Optional[Dict[str, Any]] = None,
) -> tuple[StructuredInvocation, int]:
    """执行结构化调用，并在 Schema 失败时用同一套策略限次修复。"""

    result = invoke_structured(
        model,
        schema,
        messages,
        owner=owner,
        operation=operation,
        provider_kwargs=provider_kwargs,
    )
    retry_events = list(result.retry_events)
    repair_count = 0

    while result.parsing_error is not None and repair_count < max(int(max_repairs), 0):
        repair_count += 1
        issues = schema_issues(result.parsing_error, owner=owner)
        result = invoke_structured(
            repair_model,
            schema,
            build_repair_messages(result, issues, repair_count),
            owner=owner,
            operation=f"{operation}.schema-repair-{repair_count}",
        )
        retry_events.extend(result.retry_events)

    result.retry_events = retry_events
    if result.parsing_error is not None:
        raise StageExecutionError(
            code="STRUCTURED_OUTPUT_INVALID",
            message="结构化输出在限定次数内仍未通过 Schema 校验",
            category="schema",
            owner=owner,
            retryable=False,
            attempts=repair_count + 1,
            operation=operation,
            issues=schema_issues(result.parsing_error, owner=owner),
            retry_events=retry_events,
        )
    return result, repair_count
