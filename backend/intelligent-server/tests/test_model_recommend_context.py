import sys
import unittest
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain.messages import AIMessage, HumanMessage

from agents.model_contract import graph as contract_graph
from agents.model_recommend import graph as recommendation_graph
from agents.planning_common import extract_workflow_inputs, messages_reducer
from agents.task_spec import graph as task_graph


class FakeStructuredModel:
    def __init__(self, response):
        self.response = response

    def invoke(self, messages, **kwargs):
        return self.response


class FakeRecommendationModel:
    def __init__(self, structured_response=None, text_response="summary"):
        self.structured_response = structured_response or {"Required_slots": []}
        self.text_response = text_response

    def with_structured_output(self, schema, include_raw=False):
        if include_raw:
            return FakeStructuredModel({
                "raw": self.structured_response,
                "parsed": schema.model_validate(self.structured_response),
                "parsing_error": None,
            })
        return FakeStructuredModel(self.structured_response)

    def invoke(self, messages, **kwargs):
        return AIMessage(content=self.text_response)


class RecordingToolModel:
    def __init__(self, tool_name):
        self.tool_name = tool_name
        self.calls = 0
        self.last_kwargs = {}

    def invoke(self, messages, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        return AIMessage(
            content="",
            tool_calls=[{
                "name": self.tool_name,
                "args": {},
                "id": f"call-{self.tool_name}",
                "type": "tool_call",
            }],
        )


class FixedTool:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def invoke(self, args):
        self.calls += 1
        return dict(self.result)


def full_model(input_count=80):
    return {
        "_scope_id": "task-scope",
        "name": "FullModel",
        "md5": "model-md5",
        "description": "full workflow model",
        "workflow": [
            {
                "stateName": "state",
                "events": [
                    {
                        "eventName": "event",
                        "inputs": [
                            {"name": f"input-{index}", "type": "Raster", "description": f"desc-{index}"}
                            for index in range(input_count)
                        ],
                    }
                ],
            }
        ],
    }


class GraphContextTests(unittest.TestCase):
    def test_task_rejects_new_fact_that_is_not_in_user_input(self):
        with self.assertRaises(task_graph.StageExecutionError) as raised:
            task_graph.task_business_validate_node({
                "structured_candidate": {
                    "Domain": "hydrology",
                    "Target_object": "runoff",
                    "Spatial_scope": "Mars basin",
                    "Temporal_scope": "",
                    "Resolution_requirements": "",
                },
                "Task_spec": {},
                "latest_user_query": "hydrology runoff simulation",
                "messages": [],
            })

        codes = {issue["code"] for issue in raised.exception.issues}
        self.assertIn("TASK_FACT_UNGROUNDED", codes)
        self.assertEqual(raised.exception.owner, "task_business_validate")

    def test_task_missing_input_is_distinct_from_generator_dropping_known_facts(self):
        generic = task_graph.task_business_validate_node({
            "structured_candidate": {
                "Domain": "",
                "Target_object": "",
                "Spatial_scope": "",
                "Temporal_scope": "",
                "Resolution_requirements": "",
            },
            "Task_spec": {},
            "latest_user_query": "please recommend a model",
            "messages": [],
        })
        self.assertTrue(generic["requires_user_input"])
        self.assertTrue(all(
            issue["owner"] == "task_business_validate"
            for issue in generic["business_issues"]
        ))

        with self.assertRaises(task_graph.StageExecutionError) as raised:
            task_graph.task_business_validate_node({
                "structured_candidate": {
                    "Domain": "",
                    "Target_object": "",
                    "Spatial_scope": "",
                    "Temporal_scope": "",
                    "Resolution_requirements": "",
                },
                "Task_spec": {},
                "latest_user_query": "hydrology runoff simulation",
                "messages": [],
            })
        self.assertEqual(raised.exception.owner, "task_business_validate")
        self.assertFalse(raised.exception.retryable)


    def test_explicit_model_selection_does_not_infer_or_overwrite_task_facts(self):
        state = {
            "structured_candidate": {
                "Domain": "城市扩张",
                "Target_object": "城市增长",
                "Spatial_scope": "",
                "Temporal_scope": "",
                "Resolution_requirements": "",
            },
            "Task_spec": {
                "Domain": "水文",
                "Target_object": "径流",
                "Spatial_scope": "",
                "Temporal_scope": "",
                "Resolution_requirements": "",
            },
            "latest_user_query": "我要使用UrbanM2M模型",
            "messages": [],
        }

        result = task_graph.task_business_validate_node(state)

        self.assertFalse(result["requires_user_input"])
        self.assertTrue(result["model_selection_requested"])
        self.assertEqual(result["Task_spec"], state["Task_spec"])

    def test_explicit_model_selection_can_continue_with_an_empty_task_spec(self):
        result = task_graph.task_business_validate_node({
            "structured_candidate": {
                "Domain": "城市扩张",
                "Target_object": "城市增长",
                "Spatial_scope": "",
                "Temporal_scope": "",
                "Resolution_requirements": "",
            },
            "Task_spec": {},
            "latest_user_query": "我要使用UrbanM2M模型",
            "messages": [],
        })

        self.assertFalse(result["requires_user_input"])
        self.assertTrue(result["model_selection_requested"])
        self.assertEqual(result["Task_spec"]["Domain"], "")
        self.assertEqual(result["Task_spec"]["Target_object"], "")

    def test_invalid_tool_md5_is_owned_only_by_agent_tool_loop(self):
        tool_error = recommendation_graph.validate_model_detail_tool_call(
            "search_most_model",
            {"model_md5": "outside"},
            {
                "search_relevant_models": {
                    "status": "success",
                    "models": [{"modelMd5": "candidate"}],
                }
            },
        )
        self.assertEqual(tool_error["owner"], "agent_tool_loop")
        self.assertNotIn(
            "recommendation_decision",
            recommendation_graph.ModelState.__annotations__,
        )

    def test_confirmed_model_generates_recommendation_text_directly(self):
        state = {
            "messages": [HumanMessage(content="runoff", id="u1")],
            "latest_user_query": "runoff",
            "task_hash": "task-scope",
            "tool_scope_id": "task-scope",
            "request_id": "request-1",
            "Task_spec": {"Domain": "hydrology", "Target_object": "runoff"},
            "recommended_model": {**full_model(1), "_scope_id": "task-scope"},
            "tool_results": {
                "_scope_id": "task-scope",
                "search_relevant_models": {
                    "models": [{"modelMd5": "model-md5", "modelDescription": "runoff workflow"}],
                },
            },
            "Model_contract": {},
            "conversation_summary": {},
            "llm_calls": 2,
            "tool_call_count": 2,
        }

        with patch.object(
            recommendation_graph.tools,
            "recommendation_model",
            FakeRecommendationModel(text_response="推荐原因"),
        ):
            result = recommendation_graph.recommend_model_node(state)

        self.assertEqual(result["messages"][0].content, "推荐原因")
        self.assertFalse(result["messages"][0].tool_calls)

    def test_contract_batch_slot_set_errors_have_only_batch_business_owner(self):
        state = {
            "contract_batches": [[{
                "slot_id": "slot-a",
                "name": "rainfall",
                "type": "Raster",
                "description": "rainfall",
                "state_name": "prepare",
                "event_name": "run",
                "input_index": 0,
                "required": True,
            }]],
            "contract_batch_index": 0,
            "Task_spec": {},
            "structured_candidate": {
                "Required_slots": [
                    {
                        "Slot_id": "slot-b",
                        "Semantic_requirement": "rainfall",
                        "Spatial_requirement": {"Region": "basin", "Crs": "EPSG:4326"},
                        "Temporal_requirement": "daily",
                        "Format_requirement": "GeoTIFF",
                    }
                ]
            },
        }
        issues = contract_graph._contract_batch_business_issues(state)
        self.assertTrue(issues)
        self.assertEqual({issue.owner for issue in issues}, {"batch_business_repair"})

    def test_contract_semantics_and_format_are_checked_against_authority(self):
        state = {
            "contract_batches": [[{
                "slot_id": "slot-a",
                "name": "rainfall",
                "type": "Raster",
                "description": "watershed rainfall grid",
                "state_name": "prepare",
                "event_name": "run",
                "input_index": 0,
                "required": True,
            }]],
            "contract_batch_index": 0,
            "Task_spec": {"Domain": "hydrology", "Target_object": "runoff"},
            "structured_candidate": {
                "Required_slots": [{
                    "Slot_id": "slot-a",
                    "Semantic_requirement": "quantum stock pricing feed",
                    "Spatial_requirement": {"Region": "watershed", "Crs": "source CRS"},
                    "Temporal_requirement": "daily",
                    "Format_requirement": "CSV",
                }],
            },
        }

        issues = contract_graph._contract_batch_business_issues(state)
        codes = {issue.code for issue in issues}
        self.assertIn("CONTRACT_SEMANTIC_UNGROUNDED", codes)
        self.assertIn("CONTRACT_FORMAT_TYPE_CONFLICT", codes)
        self.assertEqual({issue.owner for issue in issues}, {"batch_business_repair"})

    def test_contract_allows_unknown_crs_time_and_format_to_remain_empty(self):
        state = {
            "contract_batches": [[{
                "slot_id": "slot-a",
                "name": "rainfall",
                "type": "Raster",
                "description": "rainfall grid",
                "state_name": "prepare",
                "event_name": "run",
                "input_index": 0,
                "required": True,
            }]],
            "contract_batch_index": 0,
            "Task_spec": {
                "Domain": "hydrology",
                "Target_object": "runoff",
                "Spatial_scope": "",
                "Temporal_scope": "",
            },
            "structured_candidate": {
                "Required_slots": [{
                    "Slot_id": "slot-a",
                    "Semantic_requirement": "rainfall grid",
                    "Spatial_requirement": {"Region": "", "Crs": ""},
                    "Temporal_requirement": "",
                    "Format_requirement": "",
                }],
            },
        }

        self.assertEqual(contract_graph._contract_batch_business_issues(state), [])

    def test_contract_rejects_default_crs_without_authoritative_evidence(self):
        state = {
            "contract_batches": [[{
                "slot_id": "slot-a",
                "name": "rainfall",
                "type": "Raster",
                "description": "rainfall grid",
                "state_name": "prepare",
                "event_name": "run",
                "input_index": 0,
                "required": True,
            }]],
            "contract_batch_index": 0,
            "Task_spec": {"Domain": "hydrology", "Target_object": "runoff"},
            "structured_candidate": {
                "Required_slots": [{
                    "Slot_id": "slot-a",
                    "Semantic_requirement": "rainfall grid",
                    "Spatial_requirement": {"Region": "", "Crs": "EPSG:4326"},
                    "Temporal_requirement": "",
                    "Format_requirement": "",
                }],
            },
        }

        codes = {
            issue.code
            for issue in contract_graph._contract_batch_business_issues(state)
        }
        self.assertIn("CONTRACT_CRS_UNGROUNDED", codes)

    def test_missing_mongo_model_returns_tool_feedback_to_agent_loop(self):
        candidates = {
            "status": "success",
            "models": [{"modelMd5": "missing-a"}, {"modelMd5": "missing-b"}],
        }
        state = {
            "messages": [AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_most_model",
                    "args": {"model_md5": "missing-a"},
                    "id": "select-a",
                    "type": "tool_call",
                }],
            )],
            "Task_spec": {"Domain": "hydrology", "Target_object": "runoff"},
            "task_hash": "task-scope",
            "tool_scope_id": "task-scope",
            "request_id": "request-1",
            "tool_results": {
                "_scope_id": "task-scope",
                "search_relevant_models": candidates,
            },
            "recommended_model": {},
            "tool_call_count": 1,
        }
        missing_tool = FixedTool({
            "status": "not_found",
            "code": "MODEL_NOT_FOUND",
            "owner": "agent_tool_loop",
            "model_md5": "missing-a",
        })
        with patch.object(
            recommendation_graph.tools,
            "TOOLS_BY_NAME",
            {"search_most_model": missing_tool},
        ):
            result = recommendation_graph.tool_node(state)

        self.assertEqual(
            result["tool_results"]["search_relevant_models"]["models"],
            candidates["models"],
        )
        observation = json.loads(result["messages"][0].content)
        self.assertEqual(observation["owner"], "agent_tool_loop")
        self.assertEqual(observation["remaining_candidate_md5s"], ["missing-b"])
        self.assertEqual(result["recommended_model"], {})

    def test_successful_detail_is_copied_directly_by_tool_node(self):
        state = {
            "messages": [AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_most_model",
                    "args": {"model_md5": "mongo-md5"},
                    "id": "select-model",
                    "type": "tool_call",
                }],
            )],
            "task_hash": "task-scope",
            "tool_scope_id": "task-scope",
            "request_id": "request-1",
            "user_id": "",
            "Task_spec": {"Target_object": "runoff"},
            "tool_results": {
                "_scope_id": "task-scope",
                "search_relevant_models": {
                    "status": "success",
                    "models": [{"modelMd5": "mongo-md5"}],
                },
            },
            "recommended_model": {},
            "tool_call_count": 1,
        }
        detail_tool = FixedTool(
            {
                    "status": "success",
                    "name": "Mongo Model",
                    "md5": "mongo-md5",
                    "description": "Mongo description",
                    "workflow": full_model(1)["workflow"],
                    "invented_capability": "must not be copied",
            }
        )

        with patch.object(
            recommendation_graph.tools,
            "TOOLS_BY_NAME",
            {"search_most_model": detail_tool},
        ):
            result = recommendation_graph.tool_node(state)
        public_fields = {
            key: value
            for key, value in result["recommended_model"].items()
            if not key.startswith("_")
        }
        self.assertEqual(
            set(public_fields),
            {"name", "md5", "description", "workflow"},
        )
        self.assertEqual(result["recommended_model"]["md5"], "mongo-md5")

    def test_recommend_node_only_allows_candidate_search_before_retrieval(self):
        state = {
            "messages": [HumanMessage(content="runoff", id="u1")],
            "latest_user_query": "runoff",
            "Task_spec": {"Domain": "hydrology"},
            "task_hash": "task-scope",
            "tool_scope_id": "task-scope",
            "request_id": "request-1",
            "tool_results": {"_scope_id": "task-scope"},
            "recommended_model": {},
            "Model_contract": {},
            "conversation_summary": {},
            "llm_calls": 0,
            "tool_call_count": 0,
        }
        search_model = RecordingToolModel("search_relevant_models")
        select_model = RecordingToolModel("search_most_model")

        with patch.object(
            recommendation_graph.tools,
            "search_candidates_model",
            search_model,
        ), patch.object(
            recommendation_graph.tools,
            "select_candidate_model",
            select_model,
        ):
            result = recommendation_graph.recommend_model_node(state)

        self.assertEqual(result["messages"][0].tool_calls[0]["name"], "search_relevant_models")
        self.assertEqual(search_model.calls, 1)
        self.assertEqual(select_model.calls, 0)
        self.assertIn("prompt_cache_key", search_model.last_kwargs)

    def test_recommend_node_only_allows_detail_selection_after_retrieval(self):
        candidates = [{
            "modelMd5": "model-md5",
            "modelName": "SCS rainfall-runoff",
            "modelDescription": "Watershed rainfall-runoff simulation",
            "score": 0.9,
        }]
        state = {
            "messages": [HumanMessage(content="runoff", id="u1")],
            "latest_user_query": "runoff",
            "Task_spec": {"Domain": "hydrology"},
            "task_hash": "task-scope",
            "tool_scope_id": "task-scope",
            "request_id": "request-1",
            "tool_results": {
                "_scope_id": "task-scope",
                "search_relevant_models": {
                    "status": "success",
                    "count": 1,
                    "models": candidates,
                },
            },
            "recommended_model": {},
            "Model_contract": {},
            "conversation_summary": {},
            "llm_calls": 1,
            "tool_call_count": 1,
        }
        search_model = RecordingToolModel("search_relevant_models")
        select_model = RecordingToolModel("search_most_model")

        with patch.object(
            recommendation_graph.tools,
            "search_candidates_model",
            search_model,
        ), patch.object(
            recommendation_graph.tools,
            "select_candidate_model",
            select_model,
        ):
            result = recommendation_graph.recommend_model_node(state)

        self.assertEqual(result["messages"][0].tool_calls[0]["name"], "search_most_model")
        self.assertEqual(search_model.calls, 0)
        self.assertEqual(select_model.calls, 1)
        self.assertIn("prompt_cache_key", select_model.last_kwargs)

    def test_messages_reducer_assigns_ids_to_old_and_new_messages(self):
        current = [HumanMessage(content="old")]
        incoming = [AIMessage(content="new")]

        result = messages_reducer(current, incoming)

        self.assertTrue(result[0].id)
        self.assertTrue(result[1].id)
        self.assertNotEqual(result[0].id, result[1].id)

    def test_extract_workflow_inputs_keeps_duplicate_names_in_distinct_slots(self):
        model = full_model(80)
        model["workflow"][0]["events"][0]["inputs"].append(
            {"name": "input-0", "type": "Raster", "description": "second description"}
        )

        inputs = extract_workflow_inputs(model)

        self.assertEqual(len(inputs), 81)
        self.assertNotEqual(inputs[0]["slot_id"], inputs[-1]["slot_id"])

    def test_contract_identity_is_program_generated_and_semantics_cannot_override_it(self):
        state = {
            "messages": [HumanMessage(content="run", id="u1")],
            "Task_spec": {"Domain": "hydrology", "Spatial_scope": "Yellow River"},
            "task_hash": "task-scope",
            "tool_scope_id": "task-scope",
            "request_id": "request-1",
            "recommended_model": full_model(2),
            "Model_contract": {},
            "model_contract_scope_id": "",
        }

        skeleton_state = {**state, **contract_graph.contract_skeleton_node(state)}
        semantic_slots = []
        for slot in skeleton_state["contract_skeleton"]:
            semantic_slots.append({
                "Slot_id": slot["Slot_id"],
                "State_name": "attempted-overwrite",
                "Semantic_requirement": f"semantic for {slot['Input_name']}",
                "Spatial_requirement": {"Region": "Yellow River", "Crs": "EPSG:4326"},
                "Temporal_requirement": "daily",
                "Format_requirement": "GeoTIFF",
            })
        merged = contract_graph.contract_batch_merge_node({
            **skeleton_state,
            "structured_candidate": {"Required_slots": semantic_slots},
        })
        final = contract_graph.contract_final_validate_node({**skeleton_state, **merged})

        slots = final["Model_contract"]["Required_slots"]
        self.assertEqual(len(slots), 2)
        self.assertEqual([slot["Input_name"] for slot in slots], ["input-0", "input-1"])
        self.assertTrue(all(slot["State_name"] == "state" for slot in slots))
        self.assertEqual(final["model_contract_scope_id"], "task-scope")

    def test_new_task_resets_task_scoped_context(self):
        state = {
            "messages": [
                HumanMessage(content="old task", id="u-old"),
                AIMessage(content="old answer", id="a-old"),
                HumanMessage(content="new meteorology rainfall task", id="u-new"),
            ],
            "latest_user_query": "new meteorology rainfall task",
            "Task_spec": {"Domain": "hydrology"},
            "task_hash": "old-task",
            "tool_scope_id": "old-task",
            "request_id": "request-2",
            "tool_results": {"_scope_id": "old-task", "search_relevant_models": {"status": "success"}},
            "recommended_model": full_model(1),
            "Model_contract": {"Required_slots": [{"Input_name": "old"}]},
            "model_contract_scope_id": "old-task",
            "conversation_summary": {"version": 1, "content": "old", "scope_id": "old-task"},
            "user_id": "",
        }
        response = {
            "Task_spec": {
                "Domain": "meteorology",
                "Target_object": "rainfall",
                "Spatial_scope": "",
                "Temporal_scope": "",
                "Resolution_requirements": "",
            }
        }

        with patch.object(
            task_graph.tools,
            "task_model",
            FakeRecommendationModel(structured_response=response),
        ):
            generated = task_graph.task_generate_node(state)
            result = task_graph.task_business_validate_node({**state, **generated})

        self.assertEqual(result["messages"]["items"][0].id, "u-new")
        self.assertEqual(result["recommended_model"], {})
        self.assertEqual(result["Model_contract"], {})
        self.assertEqual(result["conversation_summary"]["content"], "")
        self.assertEqual(result["tool_scope_id"], result["task_hash"])


    def test_exact_name_uses_latest_user_query_and_skips_hybrid_search(self):
        rows = [{
            "id": "model-1",
            "name": "SWAT-CUP",
            "md5": "swat-cup-md5",
            "description": "calibration model",
        }]

        class FakeCollection:
            def find(self, *_):
                return rows

        embedding_calls = []
        with patch.object(
            recommendation_graph.tools,
            "get_db",
            return_value={"modelResource": FakeCollection()},
        ), patch.object(
            recommendation_graph.tools.client.embeddings,
            "create",
            side_effect=lambda **kwargs: embedding_calls.append(kwargs),
        ), patch.object(
            recommendation_graph.tools,
            "_milvus_hybrid_search",
            side_effect=AssertionError("exact name must not run hybrid search"),
        ):
            result = recommendation_graph.tools.search_relevant_models.func(
                user_query_text="rewritten task text without a model name",
                state={"latest_user_query": "请使用ＳＷＡＴ－ＣＵＰ进行率定"},
            )

        self.assertEqual(result["match_mode"], "exact_name")
        self.assertEqual(result["query"], "请使用ＳＷＡＴ－ＣＵＰ进行率定")
        self.assertEqual(result["models"][0]["modelMd5"], "swat-cup-md5")
        self.assertFalse(embedding_calls)

    def test_llm_retrieval_text_cannot_trigger_exact_name_shortcut(self):
        rows = [{
            "id": "model-1",
            "name": "SWAT-CUP",
            "md5": "swat-cup-md5",
            "description": "calibration model",
        }]

        class FakeCollection:
            def find(self, *_):
                return rows

        embedding_calls = []
        hybrid_calls = []

        def fake_embedding_create(**kwargs):
            embedding_calls.append(kwargs)
            return type(
                "EmbeddingResponse",
                (),
                {"data": [type("Embedding", (), {"embedding": [0.1, 0.2]})()]},
            )()

        def fake_hybrid_search(query_text, query_vector, top_k):
            hybrid_calls.append((query_text, query_vector, top_k))
            return [{
                "modelMd5": "semantic-result",
                "modelName": "Semantic model",
                "score": 0.8,
                "rank": 1,
            }]

        with patch.object(
            recommendation_graph.tools,
            "get_db",
            return_value={"modelResource": FakeCollection()},
        ), patch.object(
            recommendation_graph.tools.client.embeddings,
            "create",
            side_effect=fake_embedding_create,
        ), patch.object(
            recommendation_graph.tools,
            "record_embedding_response",
        ), patch.object(
            recommendation_graph.tools,
            "_milvus_hybrid_search",
            side_effect=fake_hybrid_search,
        ):
            result = recommendation_graph.tools.search_relevant_models.func(
                user_query_text="use SWAT-CUP for runoff",
                state={"latest_user_query": "请模拟黄河流域径流"},
            )

        self.assertNotIn("match_mode", result)
        self.assertEqual(embedding_calls[0]["input"], "use SWAT-CUP for runoff")
        self.assertEqual(hybrid_calls[0][0], "use SWAT-CUP for runoff")


if __name__ == "__main__":
    unittest.main()
