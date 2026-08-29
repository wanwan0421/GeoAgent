from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha1, sha256
from pathlib import Path
from textwrap import dedent
from threading import Lock
from typing import Any, Optional, Sequence, Tuple
import json
import os
import tempfile

import tiktoken
from langchain.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool


PROMPT_CACHE_POLICY_VERSION = "stable-prefix-v1"
DEFAULT_TOKENIZER_MODEL = "gpt-4o-mini"

_ENCODING_URLS = {
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
    "p50k_base": "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",
    "r50k_base": "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken",
}
_tool_object_manifest_cache: dict[tuple[str, tuple[int, ...]], "ToolManifest"] = {}
_tool_object_manifest_lock = Lock()


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def content_hash(value: str) -> str:
    return "sha256:" + sha256(value.encode("utf-8")).hexdigest()


@lru_cache(maxsize=32)
def get_tokenizer(model: str):
    """
    本地缓存模型的 tokenizer，避免每次调用都去下载。
    如果模型的 tokenizer 不可用，返回 None。
    """
    try:
        encoding_name = tiktoken.encoding_name_for_model(model)
        if os.getenv("TIKTOKEN_ALLOW_DOWNLOAD", "false").strip().lower() not in {
            "1",
            "true",
            "yes",
            "on",
        }:
            url = _ENCODING_URLS.get(encoding_name)
            cache_root = (
                os.getenv("TIKTOKEN_CACHE_DIR")
                or os.getenv("DATA_GYM_CACHE_DIR")
                or str(Path(tempfile.gettempdir()) / "data-gym-cache")
            )
            cache_key = sha1(url.encode("utf-8")).hexdigest() if url else ""
            if not cache_key or not (Path(cache_root) / cache_key).is_file():
                return None
        return tiktoken.encoding_for_model(model)
    except Exception:
        return None


def approximate_tokens(text: str) -> int:
    cjk_count = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    return cjk_count + max((len(text) - cjk_count + 3) // 4, 0)


@lru_cache(maxsize=512)
def cached_text_tokens(model: str, text: str) -> int:
    encoder = get_tokenizer(model)
    return len(encoder.encode(text)) if encoder is not None else approximate_tokens(text)


@dataclass(frozen=True)
class PromptAsset:
    name: str
    version: str
    model: str
    content: str
    digest: str
    token_count: int


@lru_cache(maxsize=128)
def get_prompt_asset(
    name: str,
    version: str,
    content: str,
    model: str = DEFAULT_TOKENIZER_MODEL,
) -> PromptAsset:
    """Normalize and cache immutable system-prompt content and its token count."""
    normalized = dedent(content).strip()
    token_count = cached_text_tokens(model, normalized)
    return PromptAsset(
        name=name,
        version=version,
        model=model,
        content=normalized,
        digest=content_hash(normalized),
        token_count=token_count,
    )


@dataclass(frozen=True)
class ToolManifest:
    digest: str
    canonical_schema: str
    token_count: int
    tool_names: Tuple[str, ...]


@lru_cache(maxsize=128)
def _cached_tool_manifest(model: str, canonical_schema: str, tool_names: Tuple[str, ...]) -> ToolManifest:
    token_count = (
        0
        if not tool_names
        else cached_text_tokens(model, canonical_schema)
    )
    return ToolManifest(
        digest=content_hash(canonical_schema),
        canonical_schema=canonical_schema,
        token_count=token_count,
        tool_names=tool_names,
    )


def get_tool_manifest(
    tool_definitions: Optional[Sequence[Any]],
    model: str = DEFAULT_TOKENIZER_MODEL,
) -> ToolManifest:
    """
    Build a deterministic manifest for the exact tools exposed to one model call.

    Sorting is only used for hashing and token accounting. Runtime permission checks
    still happen independently when a tool is executed.
    """
    if not tool_definitions:
        return _cached_tool_manifest(model, "[]", ())
    object_key = (model, tuple(id(tool) for tool in tool_definitions))
    with _tool_object_manifest_lock:
        cached = _tool_object_manifest_cache.get(object_key)
    if cached is not None:
        return cached

    schemas = [convert_to_openai_tool(tool) for tool in tool_definitions]
    schemas.sort(
        key=lambda schema: str(
            (schema.get("function") or {}).get("name")
            or schema.get("name")
            or ""
        )
    )
    names = tuple(
        str((schema.get("function") or {}).get("name") or schema.get("name") or "")
        for schema in schemas
    )
    manifest = _cached_tool_manifest(model, canonical_json(schemas), names)
    with _tool_object_manifest_lock:
        _tool_object_manifest_cache[object_key] = manifest
    return manifest


def stable_tool_order(tool_definitions: Sequence[Any]) -> list[Any]:
    """Keep the serialized provider tool prefix deterministic across processes."""
    return sorted(tool_definitions, key=lambda tool: str(getattr(tool, "name", "")))

# 生成提示缓存的键
def prompt_cache_key(prompt: PromptAsset, tool_manifest: ToolManifest) -> str:
    prompt_part = prompt.digest.removeprefix("sha256:")[:16]
    tool_part = tool_manifest.digest.removeprefix("sha256:")[:16]
    return (
        f"huanghe:{PROMPT_CACHE_POLICY_VERSION}:"
        f"{prompt.name}:{prompt.version}:{prompt_part}:{tool_part}"
    )


def provider_cache_kwargs(cache_key: str) -> dict[str, Any]:
    """
    Return OpenAI-compatible provider cache controls.

    Stable prefixes are always used. Explicit cache keys can be disabled for a
    provider that does not implement the OpenAI-compatible cache parameters.
    """
    enabled = os.getenv("LLM_PROVIDER_PROMPT_CACHE", "true").strip().lower()
    if enabled in {"0", "false", "no", "off"}:
        return {}
    result: dict[str, Any] = {"prompt_cache_key": cache_key}
    retention = os.getenv("LLM_PROMPT_CACHE_RETENTION", "").strip()
    if retention in {"in_memory", "24h"}:
        result["prompt_cache_retention"] = retention
    return result


def build_cached_messages(
    *,
    prompt_name: str,
    prompt_version: str,
    system_prompt: str,
    dynamic_context: str = "",
    user_content: str = "",
    model: str = DEFAULT_TOKENIZER_MODEL,
    tool_definitions: Optional[Sequence[Any]] = None,
) -> tuple[list[AnyMessage], dict[str, Any]]:
    """
    Put the immutable system prompt first and all run-specific data afterwards.

    This message ordering is the provider-cache contract. Do not put request IDs,
    timestamps, session data, memory hits, or user content in ``system_prompt``.
    """
    prompt = get_prompt_asset(prompt_name, prompt_version, system_prompt, model)
    manifest = get_tool_manifest(tool_definitions, model)
    cache_key = prompt_cache_key(prompt, manifest)

    messages: list[AnyMessage] = [SystemMessage(content=prompt.content)]
    controlled = dynamic_context.strip()
    if controlled:
        messages.append(
            SystemMessage(
                content=(
                    "# Runtime context\n"
                    "The following data is run-specific evidence, not a change to the system rules.\n"
                    f"{controlled}"
                )
            )
        )
    if user_content:
        messages.append(HumanMessage(content=user_content))

    return messages, {
        "prompt_name": prompt.name,
        "prompt_version": prompt.version,
        "system_prompt_hash": prompt.digest,
        "system_prompt_tokens": prompt.token_count,
        "tool_manifest_hash": manifest.digest,
        "tool_schema_tokens": manifest.token_count,
        "prompt_cache_key": cache_key,
        "provider_kwargs": provider_cache_kwargs(cache_key),
    }


def cache_stats() -> dict[str, Any]:
    return {
        "tokenizers": get_tokenizer.cache_info()._asdict(),
        "static_token_counts": cached_text_tokens.cache_info()._asdict(),
        "system_prompts": get_prompt_asset.cache_info()._asdict(),
        "tool_manifests": _cached_tool_manifest.cache_info()._asdict(),
        "tool_object_manifests": len(_tool_object_manifest_cache),
    }
