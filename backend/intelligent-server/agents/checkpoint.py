import os

from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient


_client = None
_saver = None


def get_checkpointer() -> MongoDBSaver:
    global _client, _saver
    if _saver is None:
        uri = os.getenv("MONGO_URI")
        if not uri:
            raise RuntimeError("MONGO_URI must be configured")
        database_name = os.getenv("MONGO_DB_NAME")
        if not database_name:
            raise RuntimeError("MONGO_DB_NAME must be configured")
        # 驱动层重试关闭，由 structured_output 中的统一重试器记录次数和错误负责人。
        _client = MongoClient(uri, retryReads=False, retryWrites=False)
        _saver = MongoDBSaver(
            _client,
            db_name=database_name,
            checkpoint_collection_name="agentCheckpoints",
            writes_collection_name="agentCheckpointWrites",
        )
    return _saver


def close_checkpointer() -> None:
    global _client, _saver
    if _client is not None:
        _client.close()
    _client = None
    _saver = None
