import sys
import unittest
from pathlib import Path

from pydantic import BaseModel, ValidationError
from pymongo.errors import AutoReconnect, DuplicateKeyError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.structured_output import (
    StageExecutionError,
    async_retry_call,
    invoke_structured,
    invoke_structured_with_repair,
    retry_call,
)


class _Response:
    def __init__(self, status_code, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


class _HttpError(RuntimeError):
    def __init__(self, status_code, headers=None):
        self.response = _Response(status_code, headers)
        super().__init__(f"HTTP {status_code}")


class _Envelope(BaseModel):
    value: str


class _StructuredModel:
    def __init__(self, result):
        self.result = result

    def invoke(self, messages, **kwargs):
        return self.result


class _Model:
    def __init__(self, result):
        self.result = result
        self.include_raw = None

    def with_structured_output(self, schema, include_raw=False):
        self.include_raw = include_raw
        return _StructuredModel(self.result)


class StructuredOutputPolicyTests(unittest.TestCase):
    def test_429_uses_one_transport_owner_and_three_total_attempts(self):
        calls = 0
        delays = []
        events = []

        def fail():
            nonlocal calls
            calls += 1
            raise _HttpError(429, {"Retry-After": "0"})

        with self.assertRaises(StageExecutionError) as raised:
            retry_call(
                fail,
                owner="transport_retry",
                operation="test.429",
                retry_events=events,
                sleep=delays.append,
            )

        self.assertEqual(calls, 3)
        self.assertEqual(len(events), 2)
        self.assertEqual(raised.exception.owner, "transport_retry")
        self.assertEqual(raised.exception.attempts, 3)
        self.assertTrue(raised.exception.retryable)

    def test_non_retryable_400_is_called_once(self):
        calls = 0

        def fail():
            nonlocal calls
            calls += 1
            raise _HttpError(400)

        with self.assertRaises(StageExecutionError) as raised:
            retry_call(
                fail,
                owner="transport_retry",
                operation="test.400",
                sleep=lambda _: None,
            )

        self.assertEqual(calls, 1)
        self.assertFalse(raised.exception.retryable)

    def test_transport_status_matrix_has_exact_attempt_counts(self):
        for status, expected_calls in ((408, 3), (500, 3), (401, 1), (403, 1), (409, 1)):
            with self.subTest(status=status):
                calls = 0

                def fail():
                    nonlocal calls
                    calls += 1
                    raise _HttpError(status)

                with self.assertRaises(StageExecutionError) as raised:
                    retry_call(
                        fail,
                        owner="transport_retry",
                        operation=f"test.{status}",
                        sleep=lambda _: None,
                    )
                self.assertEqual(calls, expected_calls)
                self.assertEqual(raised.exception.retryable, expected_calls == 3)

    def test_mongo_transient_retries_but_duplicate_key_does_not(self):
        for error, expected_calls in ((AutoReconnect("lost"), 3), (DuplicateKeyError("duplicate"), 1)):
            with self.subTest(error=type(error).__name__):
                calls = 0

                def fail():
                    nonlocal calls
                    calls += 1
                    raise error

                with self.assertRaises(StageExecutionError):
                    retry_call(
                        fail,
                        owner="database_retry",
                        operation="test.mongo",
                        sleep=lambda _: None,
                    )
                self.assertEqual(calls, expected_calls)

    def test_pydantic_validation_is_not_treated_as_transport_retry(self):
        try:
            _Envelope.model_validate({})
        except ValidationError as validation_error:
            error = validation_error
        with self.assertRaises(ValidationError):
            retry_call(
                lambda: (_ for _ in ()).throw(error),
                owner="transport_retry",
                operation="test.schema",
                sleep=lambda _: None,
            )

    def test_structured_invocation_requests_raw_output(self):
        model = _Model(
            {
                "raw": "raw-json",
                "parsed": _Envelope(value="ok"),
                "parsing_error": None,
            }
        )

        result = invoke_structured(
            model,
            _Envelope,
            [],
            owner="schema_generate",
            operation="test.structured",
        )

        self.assertTrue(model.include_raw)
        self.assertEqual(result.parsed, {"value": "ok"})
        self.assertEqual(result.raw, "raw-json")

    def test_schema_repair_is_reused_without_graph_nodes(self):
        initial = _Model(
            {
                "raw": "bad-json",
                "parsed": None,
                "parsing_error": ValueError("无法解析"),
            }
        )
        repair = _Model(
            {
                "raw": "fixed-json",
                "parsed": _Envelope(value="ok"),
                "parsing_error": None,
            }
        )
        repair_attempts = []

        result, count = invoke_structured_with_repair(
            initial,
            _Envelope,
            [],
            repair_model=repair,
            build_repair_messages=lambda _result, issues, attempt: repair_attempts.append(
                (issues, attempt)
            ) or [],
            owner="test_structured_output",
            operation="test.schema-repair",
        )

        self.assertEqual(count, 1)
        self.assertEqual(result.parsed, {"value": "ok"})
        self.assertEqual(repair_attempts[0][1], 1)
        self.assertEqual(repair_attempts[0][0][0].category, "schema")

    def test_schema_repair_exhaustion_is_not_marked_retryable(self):
        invalid = {
            "raw": "bad-json",
            "parsed": None,
            "parsing_error": ValueError("无法解析"),
        }

        with self.assertRaises(StageExecutionError) as raised:
            invoke_structured_with_repair(
                _Model(invalid),
                _Envelope,
                [],
                repair_model=_Model(invalid),
                build_repair_messages=lambda _result, _issues, _attempt: [],
                owner="test_structured_output",
                operation="test.schema-repair-exhausted",
                max_repairs=2,
            )

        self.assertEqual(raised.exception.attempts, 3)
        self.assertFalse(raised.exception.retryable)
        self.assertEqual(raised.exception.category, "schema")


class AsyncStructuredOutputPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_retry_uses_three_total_attempts_without_blocking_sleep(self):
        calls = 0
        events = []

        async def fail():
            nonlocal calls
            calls += 1
            raise _HttpError(429, {"Retry-After": "0"})

        with self.assertRaises(StageExecutionError) as raised:
            await async_retry_call(
                fail,
                owner="async_transport_retry",
                operation="test.async-429",
                retry_events=events,
            )

        self.assertEqual(calls, 3)
        self.assertEqual(len(events), 2)
        self.assertEqual(raised.exception.attempts, 3)


if __name__ == "__main__":
    unittest.main()
