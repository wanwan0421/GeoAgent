from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from typing import Any, Dict, Iterable, Optional
from uuid import uuid4

from pymongo import ASCENDING, ReturnDocument
from pymongo.database import Database

from .state import SCHEMA_VERSION, new_agent_run_state
from agents.structured_output import StageExecutionError, retry_call

TERMINAL_STATUSES = {"succeeded", "degraded", "failed", "cancelled", "stale"}
RUN_ID_FIELD = "runId"
ALLOWED_TRANSITIONS = {
    "pending": {"running", "failed", "cancelled", "stale"},
    "running": {
        "waiting_for_input",
        "waiting_for_data",
        "waiting_for_alignment",
        "succeeded",
        "degraded",
        "failed",
        "cancelled",
        "stale",
    },
    "waiting_for_input": {"running", "cancelled", "stale"},
    "waiting_for_data": {"running", "cancelled", "stale"},
    "waiting_for_alignment": {"running", "cancelled", "stale"},
}


class AgentRunNotFound(LookupError):
    pass


class AgentRunConflict(RuntimeError):
    pass


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def structured_error(value: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    details = dict(value.get("details") or {})
    for key, child in value.items():
        if key not in {"type", "message", "retryable", "details"}:
            details[key] = child
    return {
        "type": str(value.get("type") or "runtime"),
        "message": str(value.get("message") or value.get("type") or "AgentRun failed"),
        "retryable": bool(value.get("retryable", False)),
        "details": details,
    }


class AgentRunRepository:
    """
    单一写入网关，用于统一管理 AgentRunState 文档。
    """

    def __init__(self, database: Database):
        self._database = database
        self.runs = database["agentRuns"]
        self._events = None
        self._event_counters = None
        self._usage_records = None

    @property
    def events(self):
        if self._events is None:
            self._events = self._database["agentRunEvents"]
        return self._events

    @property
    def event_counters(self):
        if self._event_counters is None:
            self._event_counters = self._database["agentRunEventCounters"]
        return self._event_counters

    @property
    def usage_records(self):
        if self._usage_records is None:
            self._usage_records = self._database["agentRunUsageRecords"]
        return self._usage_records

    def ensure_indexes(self) -> None:
        self.runs.create_index([("session_id", ASCENDING), ("created_at", -1)])
        self.runs.create_index([("status", ASCENDING), ("updated_at", ASCENDING)])
        for index_name, definition in self.events.index_information().items():
            if list(definition.get("key") or []) == [
                ("run_id", ASCENDING),
                ("seq", ASCENDING),
            ]:
                self.events.drop_index(index_name)
        self.events.create_index(
            [(RUN_ID_FIELD, ASCENDING), ("seq", ASCENDING)],
            name="runId_1_seq_1",
            unique=True,
        )
        self._migrate_usage_schema()
        for index_name, definition in self.usage_records.index_information().items():
            if list(definition.get("key") or []) == [
                ("run_id", ASCENDING),
                ("created_at", ASCENDING),
            ]:
                self.usage_records.drop_index(index_name)
        self.usage_records.create_index(
            [(RUN_ID_FIELD, ASCENDING), ("created_at", ASCENDING)],
            name="runId_1_created_at_1",
        )
        retention_days = max(int(os.getenv("AGENT_EVENT_RETENTION_DAYS", "30")), 1)
        self.events.create_index(
            [("created_at", ASCENDING)],
            expireAfterSeconds=retention_days * 24 * 60 * 60,
        )

    def append_event(
        self,
        run_id: str,
        *,
        event_type: str,
        stage: str,
        data: Any = None,
    ) -> Dict[str, Any]:
        """Append one durable, run-global event and allocate its sequence atomically."""
        self.get(run_id)
        event_id = f"{run_id}:{uuid4()}"

        def persist() -> Dict[str, Any]:
            existing = self.events.find_one({"_id": event_id})
            if isinstance(existing, dict):
                return {
                    key: value
                    for key, value in existing.items()
                    if key not in {"_id", "created_at"}
                }
            counter = self.event_counters.find_one_and_update(
                {"_id": run_id},
                {"$inc": {"seq": 1}},
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
            now = utc_now()
            event = {
                "_id": event_id,
                "contractVersion": 1,
                "type": event_type,
                RUN_ID_FIELD: run_id,
                "stage": stage,
                "seq": int(counter["seq"]),
                "timestamp": now.isoformat(),
                "data": data,
                "created_at": now,
            }
            self.events.insert_one(event)
            return {
                key: value
                for key, value in event.items()
                if key not in {"_id", "created_at"}
            }

        # event_id 在三次尝试中保持不变，避免响应丢失后产生重复事件。
        return retry_call(
            persist,
            owner="agent_run_event_repository",
            operation=f"agent-run.event.{event_type}",
        )

    def list_events(
        self,
        run_id: str,
        *,
        after_seq: int = 0,
        limit: int = 1000,
    ) -> list[Dict[str, Any]]:
        self.get(run_id)
        bounded_limit = min(max(int(limit), 1), 10_000)
        return retry_call(
            lambda: list(
                self.events.find(
                    {RUN_ID_FIELD: run_id, "seq": {"$gt": max(int(after_seq), 0)}},
                    {"_id": 0, "created_at": 0},
                ).sort("seq", ASCENDING).limit(bounded_limit)
            ),
            owner="agent_run_event_repository",
            operation="agent-run.events.list",
        )

    def latest_event(self, run_id: str) -> Optional[Dict[str, Any]]:
        self.get(run_id)
        event = retry_call(
            lambda: self.events.find_one(
                {RUN_ID_FIELD: run_id},
                {"_id": 0, "created_at": 0},
                sort=[("seq", -1)],
            ),
            owner="agent_run_event_repository",
            operation="agent-run.events.latest",
        )
        return dict(event) if event else None

    def add_usage(self, run_id: str, delta: Dict[str, Any]) -> Dict[str, Any]:
        """仅向不可变用量记录集合写入一次，运行主文档不保存汇总副本。"""
        numeric_fields = {
            "llm_calls",
            "embedding_calls",
            "reported_calls",
            "unreported_calls",
            "priced_calls",
            "unpriced_calls",
            "tool_calls",
            "input_tokens",
            "output_tokens",
            "cached_tokens",
            "cost",
        }
        now = utc_now()
        record_id = str(delta.get("record_id") or "").strip()
        if not record_id:
            raise ValueError("usage delta requires record_id")
        run = self.get(run_id)
        by_model = delta.get("by_model")
        self.usage_records.update_one(
            {"_id": record_id},
            {
                "$setOnInsert": {
                    RUN_ID_FIELD: run_id,
                    "record_id": record_id,
                    "scope": str(delta.get("scope") or ""),
                    "created_at": now,
                    "currency": "USD",
                    "totals": {
                        key: value
                        for key, value in delta.items()
                        if key in numeric_fields and isinstance(value, (int, float))
                    },
                    "by_model": list(by_model) if isinstance(by_model, list) else [],
                }
            },
            upsert=True,
        )
        return run

    def list_usage_records(self, run_id: str) -> list[Dict[str, Any]]:
        self.get(run_id)
        return retry_call(
            lambda: list(
                self.usage_records.find(
                    {RUN_ID_FIELD: run_id},
                    {"_id": 0},
                ).sort("created_at", ASCENDING)
            ),
            owner="agent_run_usage_repository",
            operation="agent-run.usage.list",
        )

    def get_usage_summary(
        self,
        run_id: str,
        *,
        records: Optional[list[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """从专用明细记录聚合出 API/SSE 兼容的运行用量视图。"""
        numeric_fields = (
            "llm_calls", "embedding_calls", "reported_calls", "unreported_calls",
            "priced_calls", "unpriced_calls", "tool_calls", "input_tokens",
            "output_tokens", "cached_tokens", "cost",
        )
        summary: Dict[str, Any] = {key: 0 for key in numeric_fields}
        summary["currency"] = "USD"
        models: Dict[tuple[str, str], Dict[str, Any]] = {}
        for record in records if records is not None else self.list_usage_records(run_id):
            for key in numeric_fields:
                value = (record.get("totals") or {}).get(key, 0)
                if isinstance(value, (int, float)):
                    summary[key] += value
            for item in record.get("by_model") or []:
                if not isinstance(item, dict):
                    continue
                kind = str(item.get("kind") or "unknown")
                model = str(item.get("model") or "unknown")
                aggregate = models.setdefault(
                    (kind, model),
                    {
                        "kind": kind,
                        "model": model,
                        "priced": bool(item.get("priced")),
                        "cost_source": str(item.get("cost_source") or "unpriced"),
                        "rates_per_1m": dict(item.get("rates_per_1m") or {}),
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cached_tokens": 0,
                        "cost": 0.0,
                    },
                )
                aggregate["priced"] = aggregate["priced"] or bool(item.get("priced"))
                for key in ("calls", "input_tokens", "output_tokens", "cached_tokens", "cost"):
                    value = item.get(key, 0)
                    if isinstance(value, (int, float)):
                        aggregate[key] += value
        summary["cost"] = round(float(summary["cost"]), 12)
        summary["by_model"] = list(models.values())
        return summary

    def _migrate_usage_schema(self) -> None:
        """将历史 run_id 迁为 runId，并仅移除已有明细的主文档重复汇总。"""
        legacy_records = self.usage_records.find(
            {"run_id": {"$exists": True}},
            {"_id": 1, "run_id": 1},
        )
        for record in legacy_records:
            legacy_run_id = str(record.get("run_id") or "").strip()
            if not legacy_run_id:
                continue
            self.usage_records.update_one(
                {"_id": record["_id"]},
                {"$set": {RUN_ID_FIELD: legacy_run_id}, "$unset": {"run_id": ""}},
            )
        run_ids = self.usage_records.distinct(RUN_ID_FIELD)
        if run_ids:
            self.runs.update_many(
                {
                    "_id": {"$in": run_ids},
                    "usage": {"$exists": True},
                },
                {"$unset": {"usage": ""}},
            )

    def list_recoverable(self) -> list[Dict[str, Any]]:
        return retry_call(
            lambda: list(
                self.runs.find(
                    {"status": {"$in": ["pending", "running"]}},
                    {
                        "_id": 1,
                        "status": 1,
                        "stage": 1,
                        "lease": 1,
                        "recovery": 1,
                    },
                )
            ),
            owner="agent_run_repository",
            operation="agent-run.recovery.list",
        )

    def cancel_expired_waiting(self, retention_days: int = 7) -> int:
        expired = self.runs.find(
            {
                "status": {"$in": ["waiting_for_input", "waiting_for_data", "waiting_for_alignment"]},
                "updated_at": {"$lt": utc_now() - timedelta(days=retention_days)},
            },
            {"_id": 1, "revision": 1, "status": 1},
        )
        cancelled = 0
        for run in expired:
            try:
                self.transition(
                    run["_id"],
                    expected_revision=int(run["revision"]),
                    from_statuses={run["status"]},
                    to_status="cancelled",
                    stage="expired",
                    error={"message": "waiting state expired"},
                )
                cancelled += 1
            except AgentRunConflict:
                continue
        return cancelled

    # 创建一个新的Agent执行任务，并持久化其运行控制状态
    def create(
        self,
        *,
        session_id: str,
        user_id: str,
        input_snapshot: Dict[str, Any],
        session_snapshot: Dict[str, Any],
        config_snapshot: Dict[str, Any],
        retry_of_run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        document = new_agent_run_state(
            session_id=session_id,
            user_id=user_id,
            input_snapshot=input_snapshot,
            session_snapshot=session_snapshot,
            config_snapshot=config_snapshot,
            retry_of_run_id=retry_of_run_id,
        )

        def persist() -> Dict[str, Any]:
            existing = self.runs.find_one({"_id": document["_id"]})
            if isinstance(existing, dict):
                return existing
            self.runs.insert_one(document)
            return document

        # AgentRun ID 在重试之间固定，确保创建操作幂等。
        return retry_call(
            persist,
            owner="agent_run_repository",
            operation="agent-run.create",
        )

    def get(self, run_id: str) -> Dict[str, Any]:
        run = retry_call(
            lambda: self.runs.find_one({"_id": run_id}),
            owner="agent_run_repository",
            operation="agent-run.get",
        )
        if not run:
            raise AgentRunNotFound(run_id)
        if run.get("schema_version") != SCHEMA_VERSION:
            raise AgentRunConflict(f"unsupported AgentRun schema_version: {run.get('schema_version')}")
        return run

    def list_slots(self, run_id: str) -> list[Dict[str, Any]]:
        run = self.get(run_id)
        items = ((run.get("work") or {}).get("slots") or {}).get("items") or {}
        return [
            self._slot_document(run_id, slot_id, value)
            for slot_id, value in sorted(items.items())
        ]

    def next_slot_attempt(self, run_id: str, slot_id: str) -> int:
        run = self.get(run_id)
        items = ((run.get("work") or {}).get("slots") or {}).get("items") or {}
        slot = items.get(slot_id) or {}
        return int(slot.get("attempt") or 0) + 1

    def transition(
        self,
        run_id: str,
        *,
        expected_revision: int,
        from_statuses: Iterable[str],
        to_status: str,
        stage: Optional[str] = None,
        error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sources = set(from_statuses)
        if not sources:
            raise ValueError("from_statuses cannot be empty")
        if any(source in TERMINAL_STATUSES for source in sources):
            raise ValueError("terminal AgentRuns cannot transition")
        if any(to_status not in ALLOWED_TRANSITIONS.get(source, set()) for source in sources):
            raise ValueError(f"illegal AgentRun transition {sorted(sources)} -> {to_status}")

        update: Dict[str, Any] = {
            "$set": {"status": to_status, "updated_at": utc_now()},
            "$inc": {"revision": 1},
            "$unset": {"lease": ""},
        }
        if stage is not None:
            update["$set"]["stage"] = stage
        if error is not None:
            update["$set"]["error"] = structured_error(error)

        result = self.runs.find_one_and_update(
            {
                "_id": run_id,
                "revision": expected_revision,
                "status": {"$in": sorted(sources)},
            },
            update,
            return_document=ReturnDocument.AFTER,
        )
        if result:
            return result
        self._raise_cas_error(run_id)

    def acquire_lease(
        self,
        run_id: str,
        *,
        expected_revision: int,
        stage: str,
        lease_id: str,
        ttl_seconds: int,
    ) -> Dict[str, Any]:
        now = utc_now()
        result = self.runs.find_one_and_update(
            {
                "_id": run_id,
                "revision": expected_revision,
                "status": "running",
                "stage": stage,
                "$or": [
                    {"lease": None},
                    {"lease": {"$exists": False}},
                    {"lease.expires_at": {"$lte": now}},
                ],
            },
            {
                "$set": {
                    "lease": {
                        "id": lease_id,
                        "expires_at": now + timedelta(seconds=ttl_seconds),
                    },
                    "updated_at": now,
                },
                "$inc": {"revision": 1},
            },
            return_document=ReturnDocument.AFTER,
        )
        if result:
            return result
        self._raise_cas_error(run_id)

    def patch(
        self,
        run_id: str,
        *,
        expected_revision: int,
        set_fields: Dict[str, Any],
    ) -> Dict[str, Any]:
        protected_roots = {
            "_id", "revision", "status", "schema_version", "session_id", "user_id",
            "snapshots", "created_at",
        }
        forbidden = {key for key in set_fields if key.split(".", 1)[0] in protected_roots}
        if forbidden:
            raise ValueError(f"patch cannot set protected fields: {sorted(forbidden)}")
        result = self.runs.find_one_and_update(
            {"_id": run_id, "revision": expected_revision, "status": {"$nin": list(TERMINAL_STATUSES)}},
            {"$set": {**set_fields, "updated_at": utc_now()}, "$inc": {"revision": 1}},
            return_document=ReturnDocument.AFTER,
        )
        if result:
            return result
        self._raise_cas_error(run_id)

    def begin_slot(
        self,
        *,
        run_id: str,
        slot_id: str,
        file_id: str,
        file_path: str,
        input_binding_revision: int,
        input_hash: str,
        attempt: int,
        required: bool = True,
    ) -> Dict[str, Any]:
        path = f"work.slots.items.{slot_id}"
        intended_slot = {
            "binding": {
                "file_id": file_id,
                "file_path": file_path,
                "input_hash": input_hash,
                "revision": input_binding_revision,
                "required": required,
            },
            "status": "running",
            "revision": 0,
            "attempt": attempt,
            "profile": {},
            "error": None,
        }

        def persist() -> Dict[str, Any]:
            # 若首次写入已提交但响应丢失，按同一绑定和 attempt 识别为成功。
            existing = self.runs.find_one({"_id": run_id})
            if isinstance(existing, dict):
                existing_slot = (
                    (((existing.get("work") or {}).get("slots") or {}).get("items") or {}).get(slot_id)
                    or {}
                )
                binding = existing_slot.get("binding") or {}
                if (
                    existing_slot.get("status") == "running"
                    and int(existing_slot.get("attempt") or 0) == attempt
                    and int(existing_slot.get("revision") or 0) == 0
                    and int(binding.get("revision") or 0) == input_binding_revision
                    and str(binding.get("input_hash") or "") == input_hash
                ):
                    return self._slot_document(run_id, slot_id, existing_slot)

            now = utc_now()
            result = self.runs.find_one_and_update(
                {"_id": run_id, "status": {"$nin": list(TERMINAL_STATUSES)}},
                {
                    "$set": {
                        path: intended_slot,
                        "updated_at": now,
                    },
                    "$inc": {"revision": 1},
                },
                return_document=ReturnDocument.AFTER,
            )
            if not result:
                self._raise_cas_error(run_id)
            return self._slot_document(
                run_id,
                slot_id,
                (((result.get("work") or {}).get("slots") or {}).get("items") or {})[slot_id],
            )

        try:
            return retry_call(
                persist,
                owner="agent_run_slot_repository",
                operation="agent-run.slot.begin",
            )
        except StageExecutionError as exc:
            if exc.category == "conflict":
                raise AgentRunConflict(str(exc)) from exc
            raise

    def stale_running_slots(self, run_id: str, slot_id: str) -> int:
        path = f"work.slots.items.{slot_id}"

        def persist() -> int:
            result = self.runs.update_one(
                {"_id": run_id, f"{path}.status": "running"},
                {
                    "$set": {f"{path}.status": "stale", "updated_at": utc_now()},
                    "$inc": {f"{path}.revision": 1, "revision": 1},
                },
            )
            return int(result.modified_count)

        return retry_call(
            persist,
            owner="agent_run_slot_repository",
            operation="agent-run.slot.mark-stale",
        )

    def finish_slot(
        self,
        *,
        run_id: str,
        slot_id: str,
        input_binding_revision: int,
        input_hash: str,
        attempt: int,
        expected_revision: int,
        status: str,
        profile: Optional[Dict[str, Any]] = None,
        error: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if status not in {"succeeded", "degraded", "failed", "timed_out", "stale"}:
            raise ValueError(f"invalid slot terminal status: {status}")
        path = f"work.slots.items.{slot_id}"
        intended_profile = profile or {}
        intended_error = structured_error(error)

        def persist() -> Dict[str, Any]:
            existing = self.runs.find_one({"_id": run_id})
            if isinstance(existing, dict):
                existing_slot = (
                    (((existing.get("work") or {}).get("slots") or {}).get("items") or {}).get(slot_id)
                    or {}
                )
                binding = existing_slot.get("binding") or {}
                if (
                    existing_slot.get("status") == status
                    and int(existing_slot.get("attempt") or 0) == attempt
                    and int(existing_slot.get("revision") or 0) == expected_revision + 1
                    and int(binding.get("revision") or 0) == input_binding_revision
                    and str(binding.get("input_hash") or "") == input_hash
                    and (existing_slot.get("profile") or {}) == intended_profile
                    and existing_slot.get("error") == intended_error
                ):
                    return self._slot_document(run_id, slot_id, existing_slot)

            result = self.runs.find_one_and_update(
                {
                    "_id": run_id,
                    f"{path}.binding.revision": input_binding_revision,
                    f"{path}.binding.input_hash": input_hash,
                    f"{path}.attempt": attempt,
                    f"{path}.revision": expected_revision,
                    f"{path}.status": "running",
                },
                {
                    "$set": {
                        f"{path}.status": status,
                        f"{path}.profile": intended_profile,
                        f"{path}.error": intended_error,
                        "updated_at": utc_now(),
                    },
                    "$inc": {f"{path}.revision": 1, "revision": 1},
                },
                return_document=ReturnDocument.AFTER,
            )
            if not result:
                raise AgentRunConflict(f"late or conflicting slot result: {run_id}/{slot_id}/{attempt}")
            slot = (((result.get("work") or {}).get("slots") or {}).get("items") or {})[slot_id]
            return self._slot_document(run_id, slot_id, slot)

        try:
            return retry_call(
                persist,
                owner="agent_run_slot_repository",
                operation="agent-run.slot.finish",
            )
        except StageExecutionError as exc:
            if exc.category == "conflict":
                raise AgentRunConflict(str(exc)) from exc
            raise

    @staticmethod
    def _slot_document(run_id: str, slot_id: str, slot: Dict[str, Any]) -> Dict[str, Any]:
        """Compatibility view for execution code; these fields are not persisted twice."""
        binding = slot.get("binding") or {}
        return {
            "run_id": run_id,
            "slot_id": slot_id,
            "input_binding_revision": int(binding.get("revision") or 0),
            "input_hash": str(binding.get("input_hash") or ""),
            "attempt": int(slot.get("attempt") or 0),
            "profile": slot.get("profile") or {},
            "error": slot.get("error"),
            "revision": int(slot.get("revision") or 0),
            "status": slot.get("status") or "pending",
        }

    def _raise_cas_error(self, run_id: str):
        existing = self.runs.find_one({"_id": run_id}, {"revision": 1, "status": 1})
        if not existing:
            raise AgentRunNotFound(run_id)
        raise AgentRunConflict(
            f"AgentRun revision/status conflict: revision={existing.get('revision')} status={existing.get('status')}"
        )
