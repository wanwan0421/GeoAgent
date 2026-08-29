import os
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from agents.usage import (
    ProviderUsageAccumulator,
    ProviderUsageCallback,
    calculate_cost,
    record_embedding_error,
    usage_scope,
)


class ProviderUsageTests(unittest.TestCase):
    def test_provider_reported_tokens_and_cached_price_are_aggregated(self):
        pricing = (
            '{"gpt-4o-mini":{"input_per_1m":1,'
            '"cached_input_per_1m":0.2,"output_per_1m":2}}'
        )
        with patch.dict(os.environ, {"LLM_PRICING_JSON": pricing}):
            accumulator = ProviderUsageAccumulator()
            callback = ProviderUsageCallback(accumulator, "gpt-4o-mini")
            callback.on_llm_end(
                LLMResult(
                    generations=[[
                        ChatGeneration(
                            message=AIMessage(
                                content="done",
                                usage_metadata={
                                    "input_tokens": 100,
                                    "output_tokens": 50,
                                    "total_tokens": 150,
                                    "input_token_details": {"cache_read": 20},
                                },
                            )
                        )
                    ]]
                )
            )

            delta = accumulator.as_delta()
            self.assertEqual(delta["input_tokens"], 100)
            self.assertEqual(delta["output_tokens"], 50)
            self.assertEqual(delta["cached_tokens"], 20)
            self.assertEqual(delta["reported_calls"], 1)
            self.assertEqual(delta["priced_calls"], 1)
            self.assertEqual(delta["unpriced_calls"], 0)
            self.assertAlmostEqual(delta["cost"], 0.000184)
            self.assertEqual(delta["by_model"][0]["model"], "gpt-4o-mini")
            self.assertTrue(delta["by_model"][0]["priced"])

    def test_usage_without_configured_supplier_rate_is_explicitly_unpriced(self):
        with patch.dict(os.environ, {"LLM_PRICING_JSON": "{}"}):
            accumulator = ProviderUsageAccumulator()
            accumulator.add_call(
                "supplier-model",
                {"input_tokens": 12, "output_tokens": 3, "cached_tokens": 0},
            )
            self.assertEqual(accumulator.input_tokens, 12)
            self.assertEqual(accumulator.unpriced_calls, 1)
            self.assertEqual(accumulator.cost, 0)

    def test_cost_never_charges_cached_input_twice(self):
        pricing = (
            '{"default":{"input_per_1m":2,'
            '"cached_input_per_1m":0.5,"output_per_1m":4}}'
        )
        with patch.dict(os.environ, {"LLM_PRICING_JSON": pricing}):
            self.assertAlmostEqual(
                calculate_cost(
                    "unknown-model",
                    input_tokens=1_000_000,
                    cached_tokens=250_000,
                    output_tokens=100_000,
                ),
                2.025,
            )

    def test_supplier_reported_cost_overrides_configured_rate_calculation(self):
        pricing = (
            '{"supplier-model":{"input_per_1m":100,'
            '"cached_input_per_1m":100,"output_per_1m":100}}'
        )
        with patch.dict(os.environ, {"LLM_PRICING_JSON": pricing}):
            accumulator = ProviderUsageAccumulator()
            accumulator.add_call(
                "supplier-model",
                {
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "cached_tokens": 0,
                    "provider_cost": 0.0123,
                },
            )
            self.assertEqual(accumulator.cost, 0.0123)
            self.assertEqual(
                accumulator.as_delta()["by_model"][0]["cost_source"],
                "provider",
            )

    def test_failed_embedding_call_is_reported_as_unreported(self):
        accumulator = ProviderUsageAccumulator()
        with usage_scope(accumulator):
            record_embedding_error("embedding-model")
        self.assertEqual(accumulator.embedding_calls, 1)
        self.assertEqual(accumulator.unreported_calls, 1)


if __name__ == "__main__":
    unittest.main()
