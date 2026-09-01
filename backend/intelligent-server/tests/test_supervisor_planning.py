import unittest
from copy import deepcopy
from unittest.mock import patch

from agents.runs import supervisor
from agents.runs.models import CreateRunRequest
from agents.runs.repository import AgentRunConflict


def set_dotted(target, dotted_key, value):
    current = target
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


class FakeRepository:
    def __init__(self):
        self.run = {
            "_id": "run-1",
            "status": "running",
            "revision": 0,
            "session_revision": 1,
            "work": {
                "task_spec": {},
                "recommended_model": {},
                "model_contract": {},
                "slots": {"items": {}, "published_session_revision": None},
                "alignment": {},
            },
        }

    def get(self, run_id):
        self.assert_run(run_id)
        return deepcopy(self.run)

    def patch(self, run_id, *, expected_revision, set_fields):
        self.assert_run(run_id)
        if expected_revision != self.run["revision"]:
            raise AssertionError("revision mismatch")
        for key, value in set_fields.items():
            set_dotted(self.run, key, value)
        self.run["revision"] += 1
        return self.get(run_id)

    def assert_run(self, run_id):
        if run_id != self.run["_id"]:
            raise AssertionError("wrong run")


class SupervisorPlanningTests(unittest.IsolatedAsyncioTestCase):
    def test_lease_conflict_remains_coordination_conflict(self):
        class LeaseRepository:
            def get(self, run_id):
                return {"_id": run_id, "revision": 4, "stage": "task-spec"}

            def acquire_lease(self, *args, **kwargs):
                raise AgentRunConflict("lease already owned")

        with self.assertRaises(AgentRunConflict):
            supervisor._acquire_segment(LeaseRepository(), "run-1", "task-spec")

    def test_stage_state_keeps_the_original_user_query(self):
        run = {
            "_id": "run-1",
            "user_id": "user-1",
            "snapshots": {"input": {"query": "推荐径流模型"}},
        }
        state = supervisor._planning_state(
            run,
            stage="model-recommend",
            attempt=2,
            task_spec={"Domain": "水文"},
        )
        self.assertEqual(state["request_id"], "run-1:model-recommend:2")
        self.assertEqual(state["latest_user_query"], "推荐径流模型")
        self.assertEqual(state["Task_spec"], {"Domain": "水文"})

    def test_explicit_model_selection_skips_task_required_field_validation(self):
        state = supervisor._planning_state(
            {
                "_id": "run-1",
                "user_id": "user-1",
                "snapshots": {"input": {"query": "我要使用UrbanVCA模型"}},
            },
            stage="task-spec",
            attempt=1,
            task_spec={
                "Domain": "",
                "Target_object": "",
                "Spatial_scope": "",
                "Temporal_scope": "",
                "Resolution_requirements": "",
            },
        )

        supervisor._validate_task_spec_before_model_selection(state)

    def test_task_validation_error_is_user_friendly(self):
        state = supervisor._planning_state(
            {
                "_id": "run-1",
                "user_id": "user-1",
                "snapshots": {"input": {"query": "帮我推荐模型"}},
            },
            stage="task-spec",
            attempt=1,
            task_spec={},
        )

        with self.assertRaises(supervisor.StageExecutionError) as raised:
            supervisor._validate_task_spec_before_model_selection(state)

        self.assertEqual(str(raised.exception), "请补充任务目标，例如要处理的对象、区域或时间范围。")
        self.assertNotIn("Domain", raised.exception.issues[0]["message"])

    async def test_each_validated_gate_is_published_with_the_next_revision(self):
        repo = FakeRepository()
        published = []

        async def fake_publish(run, expected_revision, artifact_type, payload):
            published.append((artifact_type, expected_revision, payload))
            return expected_revision + 1

        with patch.object(supervisor, "_publish_artifact", fake_publish):
            first = await supervisor._publish_validated_stage(
                repo,
                "run-1",
                artifact_type="task_spec",
                candidate_key="Task_spec",
                payload={"Domain": "水文"},
                attempt=1,
            )
            second = await supervisor._publish_validated_stage(
                repo,
                "run-1",
                artifact_type="recommended_model",
                candidate_key="recommended_model",
                payload={"name": "径流模型"},
                attempt=1,
                extra_candidates={"tool_results": {"search_relevant_models": {}}},
            )
            third = await supervisor._publish_validated_stage(
                repo,
                "run-1",
                artifact_type="model_contract",
                candidate_key="Model_contract",
                payload={"Required_slots": []},
                attempt=1,
            )

        self.assertEqual((first, second, third), (2, 3, 4))
        self.assertEqual(
            [(kind, revision) for kind, revision, _ in published],
            [("task_spec", 1), ("recommended_model", 2), ("model_contract", 3)],
        )
        self.assertEqual(repo.run["work"]["task_spec"]["attempt"], 1)
        self.assertEqual(repo.run["work"]["recommended_model"]["attempt"], 1)
        self.assertEqual(repo.run["work"]["model_contract"]["attempt"], 1)
        self.assertEqual(
            repo.run["work"]["model_contract"]["value"],
            {"Required_slots": []},
        )

    async def test_retry_run_copies_only_published_validated_artifacts(self):
        source = {
            "_id": "run-1",
            "session_id": "session-1",
            "user_id": "user-1",
            "status": "failed",
            "error": {"retryable": True},
            "snapshots": {"input": {"query": "original query"}},
            "work": {
                "task_spec": {
                    "value": {"Domain": "hydrology"},
                    "attempt": 3,
                    "published_session_revision": 2,
                    "evidence": {"trusted": True},
                    "error": None,
                },
                "recommended_model": {
                    "value": {"name": "unvalidated"},
                    "attempt": 2,
                    "published_session_revision": None,
                    "evidence": {"candidate": True},
                    "error": {"message": "failed"},
                },
                "model_contract": {},
                "alignment": {},
            },
        }

        class RetryRepository:
            def __init__(self):
                self.runs = {"run-1": deepcopy(source)}

            def get(self, run_id):
                return deepcopy(self.runs[run_id])

            def create(self, **kwargs):
                run = {
                    "_id": "run-2",
                    "revision": 0,
                    "retry_of_run_id": kwargs.get("retry_of_run_id"),
                    "snapshots": {"input": kwargs["input_snapshot"]},
                    "work": {
                        "task_spec": {},
                        "recommended_model": {},
                        "model_contract": {},
                        "alignment": {},
                    },
                }
                self.runs["run-2"] = run
                return deepcopy(run)

            def patch(self, run_id, *, expected_revision, set_fields):
                self.runs[run_id]["revision"] += 1
                for key, value in set_fields.items():
                    set_dotted(self.runs[run_id], key, value)
                return deepcopy(self.runs[run_id])

        repo = RetryRepository()
        request = CreateRunRequest(
            session_id="session-1",
            user_id="user-1",
            input_snapshot={"query": "must be ignored"},
            session_snapshot={"revision": 8},
            retry_from_run_id="run-1",
        )
        with patch.object(supervisor, "get_repository", return_value=repo):
            retried = await supervisor.create_run(request)

        self.assertEqual(retried["retry_of_run_id"], "run-1")
        self.assertEqual(retried["snapshots"]["input"], {"query": "original query"})
        self.assertEqual(retried["work"]["task_spec"]["attempt"], 0)
        self.assertIsNone(retried["work"]["task_spec"]["error"])
        self.assertEqual(retried["work"]["recommended_model"], {})


if __name__ == "__main__":
    unittest.main()
