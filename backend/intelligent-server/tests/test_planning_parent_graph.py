import unittest
from unittest.mock import patch

from agents.runs import planning_graph
from agents.task_spec import graph as task_graph


class _RecordingBuilder:
    def __init__(self):
        self.nodes = []
        self.conditional_edges = []
        self.edges = []
        self.compile_kwargs = None

    def add_node(self, name, node):
        self.nodes.append((name, node))

    def add_conditional_edges(self, source, route, path_map):
        self.conditional_edges.append((source, route, path_map))

    def add_edge(self, source, target):
        self.edges.append((source, target))

    def compile(self, **kwargs):
        self.compile_kwargs = kwargs
        return self


class PlanningParentGraphTests(unittest.TestCase):
    def test_parent_mounts_only_the_three_planning_subgraphs(self):
        builder = _RecordingBuilder()
        with patch.object(planning_graph, "StateGraph", return_value=builder):
            result = planning_graph.build_planning_parent_graph(checkpointer="checkpoint")

        self.assertIs(result, builder)
        mounted = dict(builder.nodes)
        self.assertIs(mounted["task-spec"], planning_graph.task_spec_agent)
        self.assertIs(mounted["model-recommend"], planning_graph.model_recommendation_agent)
        self.assertIs(mounted["model-contract"], planning_graph.model_contract_agent)
        self.assertIs(mounted["wait-for-data"], planning_graph._wait_for_data)
        self.assertEqual(builder.compile_kwargs["checkpointer"], "checkpoint")
        self.assertEqual(
            builder.compile_kwargs["interrupt_after"],
            ["task-spec", "model-recommend", "model-contract"],
        )

    def test_parent_routes_missing_business_input_to_end(self):
        self.assertEqual(
            planning_graph._route_after_task_spec({"requires_user_input": True}),
            planning_graph.END,
        )
        self.assertEqual(
            planning_graph._route_after_task_spec({"requires_user_input": False}),
            "prepare-model-recommend",
        )

    def test_wait_nodes_emit_json_safe_interrupt_payloads(self):
        with patch.object(task_graph, "interrupt") as task_interrupt:
            self.assertEqual(
                task_graph.task_wait_for_input_node(
                    {"business_issues": [{"code": "MISSING_BUSINESS_INPUT"}]}
                ),
                {},
            )
        task_interrupt.assert_called_once_with(
            {
                "status": "waiting_for_input",
                "code": "MISSING_BUSINESS_INPUT",
                "issues": [{"code": "MISSING_BUSINESS_INPUT"}],
            }
        )

        with patch.object(planning_graph, "interrupt") as data_interrupt:
            self.assertEqual(
                planning_graph._wait_for_data(
                    {"Model_contract": {"Required_slots": [{"Slot_id": "rainfall"}]}}
                ),
                {},
            )
        data_interrupt.assert_called_once_with(
            {
                "status": "waiting_for_data",
                "required_slots": [{"Slot_id": "rainfall"}],
            }
        )


    def test_model_adapter_restores_the_former_stage_boundary(self):
        prepared = planning_graph._prepare_model_recommendation(
            {
                "planning_parent_run_id": "run-1",
                "latest_user_query": "推荐一个径流模型",
                "Task_spec": {"Domain": "水文"},
                "llm_calls": 3,
                "tool_call_count": 2,
            }
        )

        self.assertEqual(prepared["request_id"], "run-1:model-recommend:1")
        self.assertEqual(prepared["llm_calls"], 0)
        self.assertEqual(prepared["tool_call_count"], 0)
        self.assertTrue(prepared["messages"]["__replace_messages__"])
        self.assertEqual(prepared["messages"]["items"][0].content, "推荐一个径流模型")


if __name__ == "__main__":
    unittest.main()
