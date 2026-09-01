import os
import logging
import re
import unicodedata
from typing import List, Dict, Any, Optional, Annotated
from pathlib import Path
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage
from pymongo import MongoClient
import math
import httpx
from dotenv import load_dotenv
from langgraph.prebuilt import InjectedState
from openai import OpenAI
from ..prompt_cache import get_tool_manifest, stable_tool_order
from ..usage import record_embedding_error, record_embedding_response

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

connections = None
Collection = None
AnnSearchRequest = None
WeightedRanker = None


def _load_milvus_dependencies() -> None:
    global connections, Collection, AnnSearchRequest, WeightedRanker
    if all(item is not None for item in (connections, Collection, AnnSearchRequest, WeightedRanker)):
        return
    from pymilvus import (
        AnnSearchRequest as MilvusAnnSearchRequest,
        Collection as MilvusCollection,
        WeightedRanker as MilvusWeightedRanker,
        connections as milvus_connections,
    )
    connections = milvus_connections
    Collection = MilvusCollection
    AnnSearchRequest = MilvusAnnSearchRequest
    WeightedRanker = MilvusWeightedRanker

# 初始化模型
load_dotenv(Path(__file__).resolve().parents[2] / ".env")
AIHUBMIX_API_KEY = os.getenv("AIHUBMIX_API_KEY")
AIHUBMIX_BASE_URL = os.getenv("AIHUBMIX_BASE_URL")

def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default

AIHUBMIX_CONNECT_TIMEOUT = _float_env("AIHUBMIX_CONNECT_TIMEOUT", 30.0)
AIHUBMIX_REQUEST_TIMEOUT = _float_env("AIHUBMIX_REQUEST_TIMEOUT", 60.0)
client = OpenAI(
    api_key=AIHUBMIX_API_KEY,
    base_url=AIHUBMIX_BASE_URL,
    timeout=httpx.Timeout(AIHUBMIX_REQUEST_TIMEOUT, connect=AIHUBMIX_CONNECT_TIMEOUT),
    # Retry ownership lives in agents.structured_output.retry_call.
    max_retries=0,
)

# 用于模型推荐的工具模型
recommendation_model = ChatOpenAI(
    model= "gpt-4o-mini",
    temperature=1.0,
    max_retries=0,
    streaming=True,
    stream_usage=True,
    openai_api_key=AIHUBMIX_API_KEY,
    openai_api_base=AIHUBMIX_BASE_URL,
    request_timeout=AIHUBMIX_REQUEST_TIMEOUT,
)

# 连接配置
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("MONGO_DB_NAME")
MILVUS_HOST = os.getenv("MILVUS_HOST")
MILVUS_PORT = int(os.getenv("MILVUS_PORT"))
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION")

DEFAULT_SEMANTIC_WEIGHT = _float_env("MODEL_SEARCH_SEMANTIC_WEIGHT", 0.7)
DEFAULT_KEYWORD_WEIGHT = _float_env("MODEL_SEARCH_KEYWORD_WEIGHT", 0.3)

# MongoDB连接池
_db_client = None
_milvus_collection = None
logger = logging.getLogger(__name__)

def _latest_user_query_from_state(state: Optional[Dict[str, Any]]) -> str:
    if not state:
        return ""

    direct = str(state.get("latest_user_query") or "").strip()
    if direct:
        return direct

    for msg in reversed(state.get("messages", []) or []):
        if not isinstance(msg, HumanMessage):
            continue
        content = getattr(msg, "content", "")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            text = "".join(
                p.get("text", "") if isinstance(p, dict) else p
                for p in content
                if isinstance(p, str) or (isinstance(p, dict) and p.get("type") == "text")
            ).strip()
            if text:
                return text

    return ""


def get_db():
    """获取 MongoDB 数据库连接"""
    global _db_client
    if not MONGO_URI or not DB_NAME:
        raise RuntimeError("必须在 intelligent-server/.env 中配置 MONGO_URI 和 MONGO_DB_NAME")
    if _db_client is None:
        _db_client = MongoClient(MONGO_URI, retryReads=False, retryWrites=False)
    return _db_client[DB_NAME]

def get_milvus_collection():
    """获取 Milvus collection 连接"""
    global _milvus_collection
    if _milvus_collection is None:
        _load_milvus_dependencies()
        connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
        _milvus_collection = Collection(MILVUS_COLLECTION)
        _milvus_collection.load()
    return _milvus_collection

def _collection_has_sparse_field(collection: Any) -> bool:
    try:
        schema = getattr(collection, "schema", None)
        fields = getattr(schema, "fields", None) or []
        for field in fields:
            if getattr(field, "name", "") == "sparse":
                return True
        return False
    except Exception:
        return False

def _safe_hit_value(hit: Any, field_name: str) -> Any:
    if isinstance(hit, dict):
        return hit.get(field_name)

    if hasattr(hit, "get"):
        try:
            return hit.get(field_name)
        except Exception:
            pass

    entity = getattr(hit, "entity", None)
    if entity is not None:
        try:
            return entity.get(field_name)
        except Exception:
            pass

    return getattr(hit, field_name, None)

def _make_weighted_ranker(semantic_weight: float = 0.65, keyword_weight: float = 0.35):
    """
    创建一个 WeightedRanker，兼容不同版本的 pymilvus
    """
    try:
        return WeightedRanker(semantic_weight, keyword_weight)
    except TypeError:
        return WeightedRanker([semantic_weight, keyword_weight])

def _extract_hybrid_hits(search_result: Any) -> List[Any]:
    """
    从 Milvus 的搜索结果中提取命中项，兼容不同版本的 pymilvus
    """
    candidates: List[Any] = []

    if isinstance(search_result, dict):
        candidates.extend([search_result.get("results"), search_result.get("data")])
    else:
        candidates.append(getattr(search_result, "results", None))
        candidates.append(getattr(search_result, "data", None))
        candidates.append(search_result)

    for candidate in candidates:
        if candidate is None:
            continue
        if isinstance(candidate, list):
            if len(candidate) > 0 and isinstance(candidate[0], list):
                return candidate[0]
            return candidate

        if hasattr(candidate, "__iter__") and not isinstance(candidate, (str, bytes, dict)):
            try:
                items = list(candidate)
                if len(items) > 0 and isinstance(items[0], list):
                    return items[0]
                if items:
                    return items
            except Exception:
                continue

    return []

def _milvus_vector_search(query_vector: List[float], top_k: int) -> List[Dict[str, Any]]:
    collection = get_milvus_collection()
    search_result = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param={"metric_type": "COSINE", "params": {"ef": 128}},
        limit=top_k,
        output_fields=["modelId", "modelMd5", "modelName", "modelDescription", "embeddingSource"],
    )

    rows = _extract_hybrid_hits(search_result)
    vector_results: List[Dict[str, Any]] = []
    for rank, hit in enumerate(rows, start=1):
        vector_results.append({
            "modelId": _safe_hit_value(hit, "modelId"),
            "modelMd5": _safe_hit_value(hit, "modelMd5"),
            "modelName": _safe_hit_value(hit, "modelName"),
            "modelDescription": _safe_hit_value(hit, "modelDescription"),
            "embeddingSource": _safe_hit_value(hit, "embeddingSource"),
            "score": float(getattr(hit, "score", 0.0) or 0.0),
            "rank": rank,
        })

    return vector_results

def _milvus_hybrid_search(query_text: str, query_vector: List[float], top_k: int) -> List[Dict[str, Any]]:
    """
    在 Milvus 中执行语义 + 关键词混合检索，并返回格式化结果
    """
    try:
        collection = get_milvus_collection()
        if not _collection_has_sparse_field(collection):
            logger.info("向量集合不包含 'sparse' 字段，降级为向量搜索")
            return _milvus_vector_search(query_vector, top_k)

        search_limit = top_k
        semantic_request = AnnSearchRequest(
            data=[query_vector],
            anns_field="embedding",
            param={"metric_type": "COSINE", "params": {"ef": 128}},
            limit=search_limit,
        )
        keyword_request = AnnSearchRequest(
            data=[query_text],
            anns_field="sparse",
            param={"metric_type": "BM25", "params": {}},
            limit=search_limit,
        )
        results = collection.hybrid_search(
            [semantic_request, keyword_request],
            rerank=_make_weighted_ranker(
                DEFAULT_SEMANTIC_WEIGHT,
                DEFAULT_KEYWORD_WEIGHT,
            ),
            limit=top_k,
            output_fields=["modelId", "modelMd5", "modelName", "modelDescription", "embeddingSource"],
        )

        hits = _extract_hybrid_hits(results)
        hybrid_results: List[Dict[str, Any]] = []
        for rank, hit in enumerate(hits, start=1):
            hybrid_results.append({
                "modelId": _safe_hit_value(hit, "modelId"),
                "modelMd5": _safe_hit_value(hit, "modelMd5"),
                "modelName": _safe_hit_value(hit, "modelName"),
                "modelDescription": _safe_hit_value(hit, "modelDescription"),
                "embeddingSource": _safe_hit_value(hit, "embeddingSource"),
                "score": float(getattr(hit, "score", 0.0) or 0.0),
                "rank": rank,
            })

        if not hybrid_results:
            logger.warning("Milvus hybrid search returned no hits; falling back to vector-only search")
            return _milvus_vector_search(query_vector, top_k)

        return hybrid_results
    except Exception:
        logger.exception("Milvus hybrid search failed; falling back to vector-only search")
        return _milvus_vector_search(query_vector, top_k)

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """计算两个向量的余弦相似度"""
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a ** 2 for a in vec1))
    magnitude2 = math.sqrt(sum(b ** 2 for b in vec2))
    
    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0
    
    return dot_product / (magnitude1 * magnitude2)


def _format_model_hit(model: Dict[str, Any], rank: int, score: float, source: str) -> Dict[str, Any]:
    return {
        "modelId": str(model.get("id") or model.get("_id") or ""),
        "modelMd5": model.get("md5", ""),
        "modelName": model.get("name", ""),
        "modelDescription": model.get("description", ""),
        "embeddingSource": source,
        "score": score,
        "rank": rank,
    }


def _model_alias_values(model: Dict[str, Any]) -> List[Any]:
    values: List[Any] = []
    for key in ("name", "modelName", "title", "displayName"):
        if model.get(key):
            values.append(model.get(key))

    for key in ("aliases", "alias"):
        raw = model.get(key)
        if isinstance(raw, list):
            values.extend(raw)
        elif isinstance(raw, dict):
            values.extend(raw.values())
        elif raw:
            values.append(raw)

    return values


def _normalize_catalog_name(value: Any) -> str:
    """规范化名称以容忍大小写、全角字符和名称分隔符的书写差异。"""
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    if not normalized:
        return ""
    return " ".join(
        "".join(char if char.isalnum() else " " for char in normalized).split()
    )


def _contains_complete_catalog_name(query_text: str, name_value: Any) -> bool:
    """仅确认原始用户输入中完整出现的模型名或别名，不做近似匹配。"""
    query = _normalize_catalog_name(query_text)
    name = _normalize_catalog_name(name_value)
    if not query or not name:
        return False

    # ASCII 名称需要词边界，避免别名 "E" 命中 "SEIMS" 等更长单词。
    if name.isascii():
        pattern = r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])"
        return bool(re.search(pattern, query))
    return name in query


def _mongo_exact_model_name_search(query_text: str, top_k: int) -> List[Dict[str, Any]]:
    """基于原始用户输入查找完整出现的模型名或别名。"""
    collection = get_db()["modelResource"]
    projection = {
        "id": 1,
        "name": 1,
        "md5": 1,
        "description": 1,
        "modelName": 1,
        "title": 1,
        "displayName": 1,
        "aliases": 1,
        "alias": 1,
    }
    matched_rows: List[Dict[str, Any]] = []
    for model in collection.find({}, projection):
        if any(
            _contains_complete_catalog_name(query_text, alias)
            for alias in _model_alias_values(model)
        ):
            matched_rows.append(model)

    matched_rows.sort(key=lambda model: -len(str(model.get("name") or "")))
    return [
        _format_model_hit(model, rank, 1.0, "mongo_catalog_exact_name")
        for rank, model in enumerate(matched_rows[:top_k], start=1)
    ]

@tool
def search_relevant_models(
    user_query_text: Optional[str] = None,
    top_k: int = 10,
    state: Annotated[Dict[str, Any], InjectedState] = None,
) -> Dict[str, Any]:
    """
    使用语义检索和关键词检索的混合方法，在Milvus中搜索与用户查询相关的模型，并返回相关模型的详细信息列表
    参数：
        user_query_text：用户查询文本。
        top_k：返回的最相关模型数，默认 10。
    返回：
        包含相关模型详细信息的字典
    """
    latest_user_query = _latest_user_query_from_state(state)
    retrieval_query = str(user_query_text or "").strip() or latest_user_query

    if not retrieval_query:
        return {
            "status": "invalid_request",
            "code": "MISSING_TOOL_ARGUMENT",
            "owner": "agent_tool_loop",
            "message": "缺少 user_query_text，且无法从状态注入中推断。",
        }

    # 名称直达只使用状态中的原始用户输入，不能由 LLM 组织的检索文本触发。
    exact_name_results = (
        _mongo_exact_model_name_search(latest_user_query, top_k)
        if latest_user_query else []
    )
    if exact_name_results:
        return {
            "status": "success",
            "count": len(exact_name_results),
            "query": latest_user_query,
            "top_k": top_k,
            "match_mode": "exact_name",
            "models": exact_name_results,
            "message": "",
        }

    try:
        embedding_response = client.embeddings.create(
            model="gemini-embedding-001",
            input=retrieval_query,
        )
    except Exception:
        record_embedding_error("gemini-embedding-001")
        raise
    record_embedding_response(embedding_response, "gemini-embedding-001")
    query_vector = embedding_response.data[0].embedding

    result = _milvus_hybrid_search(retrieval_query, query_vector, top_k)
    if not result:
        return {
            "status": "no_candidates",
            "code": "NO_MODEL_CANDIDATE",
            "owner": "agent_tool_loop",
            "message": "未检索到符合当前任务的模型候选。",
            "models": [],
            "count": 0,
        }

    return {
        "status": "success",
        "count": len(result),
        "query": retrieval_query,
        "top_k": top_k,
        "models": result,
    }

@tool
def search_most_model(
    model_md5: str
) -> Dict[str, Any]:
    """
    锁定并获取选定模型的最终详细信息和工作流。
    注意：在调用此工具前，你必须已经从搜索列表中选出了【最匹配的一个】模型 MD5。
    """
    if not model_md5:
        return {
            "status": "invalid_request",
            "code": "MISSING_TOOL_ARGUMENT",
            "owner": "agent_tool_loop",
            "message": "未提供模型 MD5。",
        }

    model = get_db()["modelResource"].find_one({"md5": model_md5})
    if not model:
        return {
            "status": "not_found",
            "code": "MODEL_NOT_FOUND",
            "owner": "agent_tool_loop",
            "model_md5": model_md5,
            "message": f"未找到 MD5 为 {model_md5} 的模型。",
        }

    result = {
        "status": "success",
        "name": model.get("name", ""),
        "md5": model.get("md5", ""),
        "description": model.get("description", ""),
        "workflow": [],
    }

    workflow_steps = []
    if model.get("data") and model["data"].get("input"):
        for state_item in model["data"]["input"]:
            events = []
            for event in state_item.get("events", []):
                event_data = event.get("eventData", {})
                inputs = []

                if event_data.get("eventDataType") == "internal" and event_data.get("nodeList"):
                    for node in event_data.get("nodeList", []):
                        inputs.append({
                            "name": node.get("name", ""),
                            "type": node.get("dataType", ""),
                            "description": node.get("description", ""),
                        })

                if event_data.get("eventDataType") == "external":
                    inputs.append({
                        "name": event_data.get("eventDataName") or event.get("eventName", ""),
                        "type": "FILE",
                        "description": event_data.get("exentDataDesc", ""),
                        "nodeList": event_data.get("nodeList", []),
                    })

                events.append({
                    "eventName": event.get("eventName", ""),
                    "eventDescription": event.get("eventDescription", ""),
                    "inputs": inputs,
                })

            workflow_steps.append({
                "stateName": state_item.get("stateName", ""),
                "stateDescription": state_item.get("stateDescription", ""),
                "events": events,
            })

    result["workflow"] = workflow_steps
    return result

# ============================================================================
# 工具集合 - 供 LangGraph 绑定
# ============================================================================

search_relevant_models.description = """
从真实的地理空间模型目录中检索候选模型。工具会先基于状态中的原始 latest_user_query
确认完整出现的模型名或别名；命中时以 match_mode=exact_name 直接返回，不执行混合检索。
当前调用范围内没有候选列表时，应先调用本工具。
参数：
    user_query_text：当前用户需求，或根据 Task_spec 整理出的简洁检索文本；仅用于未命名命中时的混合检索。
    top_k：需要返回的候选模型数量。
返回：
    status、query、top_k、count，以及包含 modelMd5、modelName、modelDescription、score、rank 的 models。
"""

search_most_model.description = """
获取一个已选候选模型的最终详情。
只有在 search_relevant_models 已返回候选模型后才能调用本工具。
参数 model_md5 必须原样复制自候选列表中的某个 modelMd5。
返回：
    status、name、md5、description 和 workflow。
"""

tools = stable_tool_order([
    search_relevant_models,
    search_most_model
])

TOOLS_BY_NAME = {tool.name: tool for tool in tools}
TOOL_MANIFEST = get_tool_manifest(tools, model="gpt-4o-mini")
model_with_tools = recommendation_model.bind_tools(tools)
search_candidates_model = recommendation_model.bind_tools(
    [search_relevant_models],
    tool_choice="required",
)
select_candidate_model = recommendation_model.bind_tools(
    [search_most_model],
    tool_choice="required",
)
