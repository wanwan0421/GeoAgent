from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient


load_dotenv(Path(__file__).resolve().parents[1] / ".env")

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME")
USER_PREFERENCES_COLLECTION = "userPreferences"
PREFERENCE_GROUPS = ("interaction", "workflow")


class UserPreferenceStore:
    """跨会话保存用户明确确认的行为偏好。

    任务事实属于 Session，运行状态属于 AgentRun 与 Checkpoint；本存储只保存
    不依赖某一任务、可在后续会话安全复用的交互和工作流偏好。
    """

    def __init__(
        self,
        mongo_uri: Optional[str] = MONGO_URI,
        db_name: Optional[str] = MONGO_DB_NAME,
    ):
        if not mongo_uri or not db_name:
            raise RuntimeError("MONGO_URI and MONGO_DB_NAME must be configured in intelligent-server/.env")
        self.client = MongoClient(mongo_uri, retryReads=False, retryWrites=False)
        self.collection = self.client[db_name][USER_PREFERENCES_COLLECTION]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self.collection.create_index(
            [("userId", ASCENDING)],
            name="userId_1",
            unique=True,
        )

    @staticmethod
    def _normalize_group(value: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(value, dict):
            return {}
        normalized: Dict[str, Any] = {}
        for key, item in value.items():
            name = str(key or "").strip()
            if not name or not isinstance(item, (str, int, float, bool)):
                continue
            normalized[name] = item.strip() if isinstance(item, str) else item
        return normalized

    def get_user_preferences(self, user_id: Optional[str]) -> Dict[str, Dict[str, Any]]:
        result: Dict[str, Dict[str, Any]] = {
            "interaction": {},
            "workflow": {},
        }
        if not user_id:
            return result
        document = self.collection.find_one(
            {"userId": str(user_id)},
            {"_id": 0, "interaction": 1, "workflow": 1},
        ) or {}
        for group in PREFERENCE_GROUPS:
            result[group] = self._normalize_group(document.get(group))
        return result

    def upsert_user_preferences(
        self,
        user_id: str,
        *,
        interaction: Optional[Dict[str, Any]] = None,
        workflow: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        normalized_user_id = str(user_id or "").strip()
        if not normalized_user_id:
            raise ValueError("user_id is required")

        updates: Dict[str, Any] = {
            "userId": normalized_user_id,
            "updated_at": datetime.now(timezone.utc),
        }
        if interaction is not None:
            updates["interaction"] = self._normalize_group(interaction)
        if workflow is not None:
            updates["workflow"] = self._normalize_group(workflow)
        if len(updates) == 2:
            return self.get_user_preferences(normalized_user_id)

        self.collection.update_one(
            {"userId": normalized_user_id},
            {
                "$set": updates,
                "$setOnInsert": {
                    "schemaVersion": 1,
                    "created_at": datetime.now(timezone.utc),
                },
            },
            upsert=True,
        )
        return self.get_user_preferences(normalized_user_id)
