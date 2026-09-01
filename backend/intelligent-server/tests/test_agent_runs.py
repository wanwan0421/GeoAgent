import unittest
from unittest.mock import MagicMock, patch

from pymongo.errors import AutoReconnect

from agents.runs.repository import AgentRunConflict, AgentRunRepository
from agents.runs.slots import stable_slot_id
from agents.structured_output import retry_call
from agents.runs.validators import (
    ValidationFailure,
    validate_model_contract,
    validate_recommended_model,
    validate_task_spec,
)


class FakeDatabase:
    def __init__(self):
        self.collections = {"agentRuns": MagicMock()}

    def __getitem__(self, name):
        return self.collections[name]


class AgentRunRepositoryTests(unittest.TestCase):
    def test_slot_finish_is_idempotent_after_committed_response_loss(self):
        database = FakeDatabase()
        repository = AgentRunRepository(database)
        slot = {
            "binding": {"revision": 2, "input_hash": "sha256:file"},
            "status": "running",
            "revision": 0,
            "attempt": 1,
            "profile": {},
            "error": None,
        }
        current = {"_id": "run-1", "work": {"slots": {"items": {"slot-1": slot}}}}
        database.collections["agentRuns"].find_one.side_effect = lambda *_args, **_kwargs: current

        def commit_then_lose_response(*_args, **_kwargs):
            current["work"]["slots"]["items"]["slot-1"] = {
                **slot,
                "status": "succeeded",
                "revision": 1,
                "profile": {"Form": "Raster"},
            }
            raise AutoReconnect("response lost after slot commit")

        database.collections["agentRuns"].find_one_and_update.side_effect = commit_then_lose_response

        def immediate_retry(call, **kwargs):
            return retry_call(call, sleep=lambda _delay: None, **kwargs)

        with patch("agents.runs.repository.retry_call", side_effect=immediate_retry):
            finished = repository.finish_slot(
                run_id="run-1",
                slot_id="slot-1",
                input_binding_revision=2,
                input_hash="sha256:file",
                attempt=1,
                expected_revision=0,
                status="succeeded",
                profile={"Form": "Raster"},
            )

        self.assertEqual(finished["status"], "succeeded")
        self.assertEqual(database.collections["agentRuns"].find_one_and_update.call_count, 1)

    def test_event_append_is_idempotent_after_committed_response_loss(self):
        database = FakeDatabase()
        database.collections["agentRunEvents"] = MagicMock()
        database.collections["agentRunEventCounters"] = MagicMock()
        repository = AgentRunRepository(database)
        database.collections["agentRuns"].find_one.return_value = {
            "_id": "run-1",
            "schema_version": 2,
        }
        database.collections["agentRunEventCounters"].find_one_and_update.return_value = {
            "_id": "run-1",
            "seq": 1,
        }
        committed = {}

        def find_event(_query):
            return dict(committed) if committed else None

        def insert_then_lose_response(document):
            committed.update(document)
            raise AutoReconnect("response lost after commit")

        database.collections["agentRunEvents"].find_one.side_effect = find_event
        database.collections["agentRunEvents"].insert_one.side_effect = insert_then_lose_response

        def immediate_retry(call, **kwargs):
            return retry_call(call, sleep=lambda _delay: None, **kwargs)

        with patch("agents.runs.repository.retry_call", side_effect=immediate_retry):
            event = repository.append_event(
                "run-1",
                event_type="stage_started",
                stage="task-spec",
            )

        self.assertEqual(event["seq"], 1)
        self.assertEqual(database.collections["agentRunEvents"].insert_one.call_count, 1)
        self.assertEqual(
            database.collections["agentRunEventCounters"].find_one_and_update.call_count,
            1,
        )

    def test_event_sequence_is_allocated_and_persisted_by_mongo(self):
        database = FakeDatabase()
        database.collections["agentRunEvents"] = MagicMock()
        database.collections["agentRunEventCounters"] = MagicMock()
        repository = AgentRunRepository(database)
        database.collections["agentRuns"].find_one.return_value = {
            "_id": "run-1",
            "schema_version": 2,
        }
        database.collections["agentRunEventCounters"].find_one_and_update.return_value = {
            "_id": "run-1",
            "seq": 42,
        }

        event = repository.append_event(
            "run-1",
            event_type="token",
            stage="model-recommend",
            data={"text": "hello"},
        )

        self.assertEqual(event["seq"], 42)
        self.assertEqual(event["runId"], "run-1")
        inserted = database.collections["agentRunEvents"].insert_one.call_args.args[0]
        self.assertEqual(inserted["seq"], 42)
        self.assertEqual(inserted["data"], {"text": "hello"})

    def test_event_reads_use_the_persisted_run_id_field(self):
        database = FakeDatabase()
        database.collections["agentRunEvents"] = MagicMock()
        database.collections["agentRunEvents"].find.return_value.sort.return_value.limit.return_value = []
        repository = AgentRunRepository(database)
        database.collections["agentRuns"].find_one.return_value = {
            "_id": "run-1",
            "schema_version": 2,
        }

        repository.list_events("run-1", after_seq=4)
        repository.latest_event("run-1")

        database.collections["agentRunEvents"].find.assert_called_once_with(
            {"runId": "run-1", "seq": {"$gt": 4}},
            {"_id": 0, "created_at": 0},
        )
        database.collections["agentRunEvents"].find_one.assert_called_with(
            {"runId": "run-1"},
            {"_id": 0, "created_at": 0},
            sort=[("seq", -1)],
        )

    def test_event_index_uses_run_id_field_and_removes_legacy_index(self):
        database = FakeDatabase()
        database.collections["agentRunEvents"] = MagicMock()
        database.collections["agentRunUsageRecords"] = MagicMock()
        database.collections["agentRunEvents"].index_information.return_value = {
            "run_id_1_seq_1": {"key": [("run_id", 1), ("seq", 1)]},
        }
        repository = AgentRunRepository(database)

        repository.ensure_indexes()

        database.collections["agentRunEvents"].drop_index.assert_called_once_with("run_id_1_seq_1")
        database.collections["agentRunEvents"].create_index.assert_any_call(
            [("runId", 1), ("seq", 1)],
            name="runId_1_seq_1",
            unique=True,
        )

    def test_usage_is_stored_once_in_dedicated_records_and_read_by_run_id(self):
        database = FakeDatabase()
        database.collections["agentRunUsageRecords"] = MagicMock()
        repository = AgentRunRepository(database)
        database.collections["agentRuns"].find_one.return_value = {
            "_id": "run-1",
            "schema_version": 2,
        }

        repository.add_usage(
            "run-1",
            {
                "record_id": "usage-1",
                "scope": "model-recommend",
                "llm_calls": 1,
                "input_tokens": 12,
                "by_model": [],
            },
        )
        repository.list_usage_records("run-1")

        database.collections["agentRuns"].find_one_and_update.assert_not_called()
        database.collections["agentRunUsageRecords"].update_one.assert_called_once()
        inserted = database.collections["agentRunUsageRecords"].update_one.call_args.args[1]["$setOnInsert"]
        self.assertEqual(inserted["runId"], "run-1")
        database.collections["agentRunUsageRecords"].find.assert_called_with(
            {"runId": "run-1"},
            {"_id": 0},
        )

    def test_usage_summary_aggregates_dedicated_records(self):
        repository = AgentRunRepository(FakeDatabase())
        summary = repository.get_usage_summary(
            "run-1",
            records=[
                {
                    "totals": {"llm_calls": 1, "input_tokens": 100, "cost": 0.1},
                    "by_model": [{"kind": "llm", "model": "model-a", "calls": 1, "input_tokens": 100, "cost": 0.1}],
                },
                {
                    "totals": {"llm_calls": 2, "input_tokens": 30, "cost": 0.02},
                    "by_model": [{"kind": "llm", "model": "model-a", "calls": 2, "input_tokens": 30, "cost": 0.02}],
                },
            ],
        )

        self.assertEqual(summary["llm_calls"], 3)
        self.assertEqual(summary["input_tokens"], 130)
        self.assertEqual(summary["by_model"][0]["calls"], 3)
        self.assertAlmostEqual(summary["cost"], 0.12)

    def test_transition_uses_revision_and_allowed_source_status(self):
        database = FakeDatabase()
        repository = AgentRunRepository(database)
        database.collections["agentRuns"].find_one_and_update.return_value = {
            "_id": "run-1", "revision": 2, "status": "waiting_for_data"
        }
        repository.transition(
            "run-1",
            expected_revision=1,
            from_statuses={"running"},
            to_status="waiting_for_data",
            stage="waiting-for-data",
        )
        query = database.collections["agentRuns"].find_one_and_update.call_args.args[0]
        self.assertEqual(query, {"_id": "run-1", "revision": 1, "status": {"$in": ["running"]}})

    def test_terminal_state_cannot_transition(self):
        repository = AgentRunRepository(FakeDatabase())
        with self.assertRaisesRegex(ValueError, "terminal"):
            repository.transition(
                "run-1",
                expected_revision=3,
                from_statuses={"succeeded"},
                to_status="running",
            )

    def test_revision_conflict_is_explicit(self):
        database = FakeDatabase()
        repository = AgentRunRepository(database)
        database.collections["agentRuns"].find_one_and_update.return_value = None
        database.collections["agentRuns"].find_one.return_value = {"revision": 4, "status": "running"}
        with self.assertRaisesRegex(AgentRunConflict, "revision=4"):
            repository.transition(
                "run-1",
                expected_revision=3,
                from_statuses={"running"},
                to_status="waiting_for_data",
            )

    def test_late_slot_result_is_version_bound(self):
        database = FakeDatabase()
        repository = AgentRunRepository(database)
        database.collections["agentRuns"].find_one_and_update.return_value = None
        with self.assertRaises(AgentRunConflict):
            repository.finish_slot(
                run_id="run-1",
                slot_id="slot-1",
                input_binding_revision=2,
                input_hash="sha256:new",
                attempt=3,
                expected_revision=0,
                status="succeeded",
                profile={"Form": "Raster"},
            )
        query = database.collections["agentRuns"].find_one_and_update.call_args.args[0]
        self.assertEqual(query["work.slots.items.slot-1.binding.revision"], 2)
        self.assertEqual(query["work.slots.items.slot-1.binding.input_hash"], "sha256:new")
        self.assertEqual(query["work.slots.items.slot-1.revision"], 0)

    def test_segment_lease_is_revision_and_stage_bound(self):
        database = FakeDatabase()
        repository = AgentRunRepository(database)
        database.collections["agentRuns"].find_one_and_update.return_value = {
            "_id": "run-1", "revision": 5, "status": "running"
        }
        repository.acquire_lease(
            "run-1",
            expected_revision=4,
            stage="data-scan",
            lease_id="lease-1",
            ttl_seconds=630,
        )
        query = database.collections["agentRuns"].find_one_and_update.call_args.args[0]
        self.assertEqual(query["revision"], 4)
        self.assertEqual(query["status"], "running")
        self.assertEqual(query["stage"], "data-scan")


class ContractValidatorTests(unittest.TestCase):
    def test_task_spec_requires_typed_core_fields(self):
        with self.assertRaisesRegex(ValidationFailure, "Target_object"):
            validate_task_spec({
                "Domain": "hydrology",
                "Target_object": 42,
                "Spatial_scope": "basin",
                "Temporal_scope": "2025",
                "Resolution_requirements": "daily",
            })

    def test_stable_slot_id_keeps_duplicate_names_distinct(self):
        first = stable_slot_id("model", "state-a", "event-a", 0, "rainfall")
        second = stable_slot_id("model", "state-a", "event-b", 0, "rainfall")
        self.assertEqual(len(first), 24)
        self.assertNotEqual(first, second)
        self.assertEqual(first, stable_slot_id("model", "state-a", "event-a", 0, "rainfall"))

    def test_model_validator_requires_evidence_and_exact_slots(self):
        with self.assertRaisesRegex(ValidationFailure, "模型工作流"):
            validate_recommended_model(
                {"name": "invented", "md5": "invented"},
                {"search_relevant_models": {"models": [{"modelMd5": "invented"}]}},
            )
        validate_recommended_model(
            {
                "name": "runoff",
                "md5": "real",
                "workflow": [{
                    "stateName": "prepare",
                    "events": [{"eventName": "run", "inputs": [{"name": "rainfall"}]}],
                }],
            },
            {"search_relevant_models": {"models": [{"modelMd5": "real"}]}},
        )
        workflow = [{"slot_id": "slot-a"}, {"slot_id": "slot-b"}]
        with self.assertRaisesRegex(ValidationFailure, "缺少槽位"):
            validate_model_contract({"Required_slots": [{"Slot_id": "slot-a"}]}, workflow)

    def test_contract_slot_identity_matches_workflow_exactly(self):
        workflow = [{
            "slot_id": "slot-a",
            "state_name": "prepare",
            "event_name": "run",
            "input_index": 0,
            "name": "rainfall",
            "required": True,
        }]
        validate_model_contract({"Required_slots": [{
            "Slot_id": "slot-a",
            "State_name": "prepare",
            "Event_name": "run",
            "Input_index": 0,
            "Input_name": "rainfall",
            "Required": True,
        }]}, workflow)


if __name__ == "__main__":
    unittest.main()
