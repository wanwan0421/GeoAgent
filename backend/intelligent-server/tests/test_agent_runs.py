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
        with self.assertRaisesRegex(ValidationFailure, "detailed model workflow"):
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
        with self.assertRaisesRegex(ValidationFailure, "missing slots"):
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
