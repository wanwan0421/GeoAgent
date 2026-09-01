import unittest

from pydantic import BaseModel, Field

from agents.prompt_cache import (
    build_cached_messages,
    get_prompt_asset,
    get_tokenizer,
    get_tool_manifest,
)
from agents.runs.state import (
    AgentRunState,
    current_session_revision,
    new_agent_run_state,
)


class SearchTool(BaseModel):
    query: str = Field(description="Search query")


class DetailTool(BaseModel):
    identifier: str = Field(description="Resource identifier")


class PromptCacheTests(unittest.TestCase):
    def test_tokenizer_and_prompt_asset_are_process_cached(self):
        self.assertIs(get_tokenizer("gpt-4o-mini"), get_tokenizer("gpt-4o-mini"))
        first = get_prompt_asset("test", "v1", "\n  fixed rules\n", "gpt-4o-mini")
        second = get_prompt_asset("test", "v1", "\n  fixed rules\n", "gpt-4o-mini")
        self.assertIs(first, second)
        self.assertEqual(first.content, "fixed rules")

    def test_dynamic_context_does_not_change_stable_prefix_or_cache_key(self):
        first_messages, first_meta = build_cached_messages(
            prompt_name="test",
            prompt_version="v1",
            system_prompt="fixed rules",
            dynamic_context="session=A",
            user_content="question A",
        )
        second_messages, second_meta = build_cached_messages(
            prompt_name="test",
            prompt_version="v1",
            system_prompt="fixed rules",
            dynamic_context="session=B",
            user_content="question B",
        )
        self.assertEqual(first_messages[0].content, second_messages[0].content)
        self.assertNotEqual(first_messages[1].content, second_messages[1].content)
        self.assertEqual(first_meta["prompt_cache_key"], second_meta["prompt_cache_key"])

    def test_tool_manifest_is_order_independent(self):
        first = get_tool_manifest([SearchTool, DetailTool])
        second = get_tool_manifest([DetailTool, SearchTool])
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.token_count, second.token_count)


class AgentRunStateTests(unittest.TestCase):
    def test_state_has_one_snapshot_and_no_parallel_output_maps(self):
        state = new_agent_run_state(
            session_id="session-1",
            user_id="user-1",
            input_snapshot={"query": "recommend a runoff model"},
            session_snapshot={"revision": 4, "task_spec": {}},
            config_snapshot={"tool_manifest_hash": "sha256:test"},
        )
        validated = AgentRunState.model_validate(state)
        self.assertEqual(validated.schema_version, 2)
        self.assertEqual(current_session_revision(state), 4)
        self.assertEqual(
            set(state["snapshots"]),
            {"input", "session", "config"},
        )
        for legacy_key in ("candidate_outputs", "published_artifacts", "attempts"):
            self.assertNotIn(legacy_key, state)
        self.assertNotIn("event_seq", state)


    def test_new_requests_get_new_run_ids_and_keep_the_session_scope(self):
        first = new_agent_run_state(
            session_id="session-1",
            user_id="user-1",
            input_snapshot={"query": "first request"},
            session_snapshot={"revision": 4, "task_spec": {"Domain": "hydrology"}},
            config_snapshot={"tool_manifest_hash": "sha256:test"},
        )
        second = new_agent_run_state(
            session_id="session-1",
            user_id="user-1",
            input_snapshot={"query": "second request"},
            session_snapshot={"revision": 5, "task_spec": {"Domain": "hydrology"}},
            config_snapshot={"tool_manifest_hash": "sha256:test"},
        )

        self.assertNotEqual(first["_id"], second["_id"])
        self.assertEqual(first["session_id"], second["session_id"])
        self.assertNotIn("task_id", first)
        self.assertEqual(second["snapshots"]["session"]["revision"], 5)



if __name__ == "__main__":
    unittest.main()
