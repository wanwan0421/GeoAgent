import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool

from agents.context_manager import ContextConfig, ContextManager


class FakeStore:
    def retrieve_user_snapshot(self, user_id, query):
        return {"summary": f"profile for {user_id}", "score": 0.0}

    def retrieve_task_memory(self, user_id, query, limit=3):
        return [
            {"summary": "low", "score": 0.1},
            {"summary": "watershed task", "score": 0.8, "task_spec": {"Domain": "hydrology"}},
        ]

    def retrieve_model_memory(self, user_id, query, limit=3):
        return [{"model_name": "SWAT", "reason": "watershed", "score": 0.9}]


def make_manager(window_tokens=4000, tool_limit=1200) -> ContextManager:
    config = ContextConfig(
        window_tokens=window_tokens,
        summary_trigger_ratio=0.65,
        tool_result_max_tokens=tool_limit,
        summary_max_tokens=900,
        recent_dialogue_turns=6,
        long_memory_max_tokens=450,
        long_memory_top_k=3,
        long_memory_min_score=0.3,
        output_reserve_tokens=512,
        protocol_reserve_tokens=128,
    )
    manager = ContextManager(config, model="gpt-4o-mini")
    manager._store = FakeStore()
    return manager


def model_envelope(scope="scope-1"):
    return {
        "_scope_id": scope,
        "name": "SWAT",
        "md5": "m1",
        "description": "watershed model",
        "workflow": [{"events": [{"inputs": [{"name": "rainfall", "type": "Raster"}]}]}],
    }


class ContextBundleTests(unittest.TestCase):
    def test_task_hash_takes_precedence_over_stale_request_scope(self):
        manager = make_manager()
        state = {
            "task_hash": "task-scope",
            "tool_scope_id": "stale-request-scope",
            "request_id": "request-scope",
            "recommended_model": model_envelope("task-scope"),
        }

        effective = manager.resolve_effective_state(state)

        self.assertEqual(effective["scope_id"], "task-scope")
        self.assertEqual(effective["recommended_model"]["md5"], "m1")

    def test_scope_mismatch_really_filters_all_effective_values(self):
        manager = make_manager()
        state = {
            "tool_scope_id": "new-scope",
            "tool_results": {"_scope_id": "old-scope", "search_relevant_models": {"status": "success"}},
            "recommended_model": model_envelope("old-scope"),
            "Model_contract": {"Required_slots": [{"Input_name": "stale"}]},
            "model_contract_scope_id": "old-scope",
            "conversation_summary": {"version": 1, "content": "stale", "scope_id": "old-scope"},
        }

        bundle = manager.build_context_bundle_from_state(state)

        self.assertEqual(bundle["active_evidence"]["candidate_count"], 0)
        self.assertEqual(bundle["structured_facts"]["selected_model"], {})
        self.assertEqual(bundle["structured_facts"]["model_contract"]["required_slot_count"], 0)
        self.assertEqual(bundle["summary_context"]["content"], "")
        self.assertEqual({item["source"] for item in bundle["metadata"]["excluded"]}, {
            "tool_results", "recommended_model", "Model_contract", "conversation_summary"
        })

    def test_explicit_empty_clears_while_none_falls_back_to_state(self):
        manager = make_manager()
        state = {"tool_scope_id": "scope-1", "recommended_model": model_envelope()}

        fallback = manager.resolve_effective_state(state, recommended_model=None)
        cleared = manager.resolve_effective_state(state, recommended_model={})

        self.assertEqual(fallback["recommended_model"]["md5"], "m1")
        self.assertEqual(cleared["recommended_model"], {})

    def test_structured_facts_and_evidence_have_distinct_ownership(self):
        manager = make_manager()
        candidates = [{"modelMd5": "m1", "modelName": "SWAT", "score": 0.9, "modelDescription": "runoff"}]
        state = {
            "messages": [HumanMessage(content="runoff", id="u1")],
            "latest_user_query": "runoff",
            "tool_scope_id": "scope-1",
            "Task_spec": {"Domain": "hydrology"},
            "tool_results": {"_scope_id": "scope-1", "search_relevant_models": {"status": "success", "count": 1, "models": candidates}},
            "recommended_model": model_envelope(),
            "Model_contract": {"Required_slots": [{"Input_name": "rainfall"}]},
            "model_contract_scope_id": "scope-1",
        }

        bundle = manager.build_context_bundle_from_state(state)

        self.assertEqual(bundle["structured_facts"]["task_spec"]["Domain"], "hydrology")
        self.assertEqual(bundle["structured_facts"]["selected_model"]["md5"], "m1")
        self.assertEqual(bundle["active_evidence"]["candidates"][0]["modelMd5"], "m1")
        self.assertNotIn("selected_model", bundle["active_evidence"])
        self.assertNotIn("task_spec", bundle["active_evidence"])
        self.assertNotIn("task_context", bundle)

    def test_tool_projection_has_absolute_token_cap(self):
        manager = make_manager(tool_limit=96)
        huge = {
            "status": "success",
            "message": "x" * 10000,
            "models": [
                {"modelMd5": "id" + "z" * 5000, "modelName": "M", "modelDescription": "d" * 10000}
                for _ in range(20)
            ],
        }

        compact = manager.compact_tool_result_for_prompt("search_relevant_models", huge)

        self.assertLessEqual(manager.count_tokens(compact), 96)
        self.assertTrue(compact["compressed"])
        self.assertIn("result_digest", compact)

    def test_prepare_prompt_uses_one_current_human_and_system_context(self):
        manager = make_manager()
        state = {
            "messages": [
                HumanMessage(content="old question", id="u1"),
                AIMessage(content="old answer", id="a1"),
                ToolMessage(content="large internal result", tool_call_id="t1", id="t1"),
                HumanMessage(content="current question", id="u2"),
            ],
            "latest_user_query": "current question",
            "Task_spec": {"Domain": "hydrology"},
            "tool_scope_id": "scope-1",
        }

        bundle, messages, usage = manager.prepare_prompt(
            state,
            base_system_prompt="base",
            sections=["structured_facts", "dialogue_context", "summary_context"],
        )

        self.assertEqual(len([message for message in messages if isinstance(message, HumanMessage)]), 1)
        self.assertIsInstance(messages[0], SystemMessage)
        self.assertEqual(messages[0].content, "base")
        self.assertIn("old question", messages[1].content)
        self.assertNotIn("large internal result", messages[1].content)
        self.assertEqual(messages[2].content, "current question")
        self.assertIn("prompt_cache_key", usage)
        self.assertGreater(usage["output_reserve_tokens"], 0)
        self.assertNotIn("current question", str(bundle["dialogue_context"]))

    def test_tool_schema_and_reserves_reduce_input_budget(self):
        manager = make_manager()

        @tool
        def sample_tool(query: str) -> str:
            """Search for a sample."""
            return query

        plain = manager.input_budget()
        with_tool = manager.input_budget([sample_tool])

        self.assertLess(with_tool["input_tokens"], plain["input_tokens"])
        self.assertGreater(with_tool["tool_schema_tokens"], 0)

    def test_legacy_summary_is_normalized(self):
        manager = make_manager()
        summary = manager.normalize_summary("legacy summary")
        self.assertEqual(summary["version"], 0)
        self.assertEqual(summary["content"], "legacy summary")

    def test_summary_chunks_cover_all_rows_in_order(self):
        manager = make_manager()
        messages = []
        for index in range(20):
            messages.append(HumanMessage(content=f"question-{index} " + "x" * 100, id=f"u{index}"))
            messages.append(AIMessage(content=f"answer-{index} " + "y" * 100, id=f"a{index}"))

        chunks = manager.chunk_summary_rows(messages, max_tokens=220)
        merged = "\n".join(chunks)

        for index in range(20):
            self.assertIn(f"question-{index}", merged)
            self.assertIn(f"answer-{index}", merged)

    def test_long_memory_combines_top_three_under_budget(self):
        manager = make_manager()
        context = manager.build_long_memory_context("u1", "watershed", True, True)
        count = len(context["task_memory"]) + len(context["model_memory"])
        self.assertLessEqual(count, 3)
        self.assertLessEqual(manager.count_tokens(context), manager.config.long_memory_max_tokens)


if __name__ == "__main__":
    unittest.main()
