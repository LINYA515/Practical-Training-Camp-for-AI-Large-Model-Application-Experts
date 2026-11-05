"""Offline HTTP fixtures: these tests never contact a model or cloud service."""

import io
import http.client
import json
import sqlite3
import tempfile
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

from table_solver.budget import BudgetError, BudgetExceeded, BudgetLedger
from table_solver.provider import ProviderAuthenticationError, ProviderError, QwenClient, _cost


class FakeResponse(io.BytesIO):
    status = 200


def event(value):
    return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode("utf-8")


def stream(*, done=True, finish="stop", usage=True, secret_reasoning=False):
    result = event({"choices": [{"index": 0, "delta": {
        "reasoning_content": "PRIVATE_REASONING_MUST_NOT_BE_PERSISTED" if secret_reasoning else "",
    }}]})
    result += event({"choices": [{"index": 0, "delta": {"content": '{"answer":'}}]})
    result += event({"choices": [{"index": 0, "delta": {"content": '42}'}, "finish_reason": finish}]})
    if usage:
        result += event({"choices": [], "usage": {
            "prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130,
            "prompt_tokens_details": {"cached_tokens": 50},
            "completion_tokens_details": {"reasoning_tokens": 20},
        }})
    return result + (b"data: [DONE]\n\n" if done else b"")


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "budget.sqlite"
        self.ledger = BudgetLedger(self.path)

    def test_recovery_counts_inflight_and_unknown_without_refund(self):
        self.ledger.reserve("primary", 20, "inflight")
        self.ledger.reserve("review", 10, "timeout")
        self.ledger.settle("timeout", None)
        recovered = BudgetLedger(self.path)
        self.assertEqual(recovered.summary()["model_committed_cny"], 30)
        self.assertEqual(recovered.summary()["in_flight_count"], 1)
        self.assertEqual(recovered.summary()["unknown_count"], 1)
        recovered.settle("timeout", 1, {"prompt_tokens": 1})
        self.assertEqual(recovered.summary()["model_committed_cny"], 30)
        recovered.settle("inflight", 2)
        self.assertEqual(recovered.summary()["model_committed_cny"], 12)

    def test_reservation_is_atomic_across_concurrent_connections(self):
        def attempt(index):
            try:
                BudgetLedger(self.path).reserve("primary", 20, f"attempt-{index}")
                return True
            except BudgetExceeded:
                return False
        with ThreadPoolExecutor(max_workers=10) as pool:
            success = list(pool.map(attempt, range(20)))
        self.assertEqual(sum(success), 7)
        self.assertEqual(self.ledger.summary()["model_committed_cny"], 140)

    def test_duplicate_attempt_id_cannot_resend(self):
        self.ledger.reserve("primary", 1, "once")
        with self.assertRaises(BudgetError):
            self.ledger.reserve("primary", 1, "once")
        self.ledger.settle("once", 0.5)
        self.ledger.settle("once", 0.5)
        with self.assertRaises(BudgetError):
            self.ledger.settle("once", 0)
        self.assertEqual(self.ledger.summary()["model_committed_cny"], 0.5)

    def test_limits_preserve_non_model_reserves(self):
        for kwargs in ({"total_limit": 301}, {"model_limit": 241}, {"infra_reserve": 29}, {"phase_limits": {"primary": 151, "review": 90}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BudgetLedger(self.path, **kwargs)
        with self.assertRaises(BudgetError):
            BudgetLedger(self.path, phase_limits={"primary": 149, "review": 90})
        self.ledger.reserve("primary", 150, "primary")
        self.ledger.reserve("review", 90, "review")
        with self.assertRaises(BudgetExceeded):
            self.ledger.reserve("review", 0.000001, "exceeds")
        self.assertEqual(self.ledger.summary()["available_model_cny"], 0)

    def test_unexpected_overrun_is_persisted_and_halts_future_calls(self):
        self.ledger.reserve("primary", 1, "overrun")
        with self.assertRaises(BudgetExceeded):
            self.ledger.settle("overrun", 1.5)
        recovered = BudgetLedger(self.path)
        self.assertTrue(recovered.summary()["halted"])
        self.assertEqual(recovered.summary()["model_committed_cny"], 1.5)
        with self.assertRaises(BudgetExceeded):
            recovered.reserve("review", 0.01, "after-overrun")

    def test_currency_rounding_does_not_free_fractional_spend(self):
        self.ledger.reserve("primary", 0.0000001, "fraction")
        self.assertEqual(self.ledger.summary()["model_committed_cny"], 0.000001)


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "budget.sqlite"
        self.ledger = BudgetLedger(self.path)
        self.client = QwenClient("https://dashscope.aliyuncs.com/compatible-mode/v1", "test-key-never-send", self.ledger, {})
        self.client._opener = Mock()
        self.messages = [{"role": "user", "content": "请读取这张表"}]
        self.schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"], "additionalProperties": False}

    def complete(self, request_id="attempt-1"):
        return self.client.complete(self.messages, "qwen3.8-max", "primary", request_id, self.schema)

    def test_complete_stream_settles_actual_usage_without_reasoning(self):
        self.client._opener.open.return_value = FakeResponse(stream(secret_reasoning=True))
        result = self.complete()
        self.assertEqual(result["content"], '{"answer":42}')
        self.assertIsNone(result["model"])
        self.assertEqual(result["requested_model"], "qwen3.8-max")
        self.assertIsNone(result["provider_request_id"])
        self.assertEqual(result["cost_cny"], 0.00228)
        self.assertEqual(self.ledger.summary()["model_committed_cny"], 0.00228)
        self.assertEqual(self.ledger.summary()["in_flight_count"], 0)
        self.assertNotIn("PRIVATE_REASONING", json.dumps(result))
        with closing(sqlite3.connect(self.path)) as db:
            stored = db.execute("SELECT usage FROM reservations").fetchone()[0]
        self.assertNotIn("PRIVATE_REASONING", stored)
        request = self.client._opener.open.call_args.args[0]
        body = json.loads(request.data)
        self.assertTrue(body["stream_options"]["include_usage"])
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertEqual(body["max_completion_tokens"], 8192)
        self.assertEqual(body["thinking_budget"], 4096)
        self.assertFalse(body["vl_high_resolution_images"])

    def test_incomplete_stream_keeps_full_reservation(self):
        for fixture in (stream(done=False), stream(finish="length"), stream(usage=False)):
            with self.subTest(fixture=fixture[-40:]):
                before = self.ledger.summary()["model_committed_cny"]
                self.client._opener.open.return_value = FakeResponse(fixture)
                request_id = "bad-" + str(self.ledger.summary()["request_count"])
                with self.assertRaises(ProviderError):
                    self.complete(request_id)
                self.assertGreater(self.ledger.summary()["model_committed_cny"], before)
        self.assertEqual(self.ledger.summary()["unknown_count"], 3)

    def test_timeout_is_not_retried_and_does_not_leak_transport_error(self):
        self.client._opener.open.side_effect = TimeoutError("SECRET_RAW_ERROR")
        with self.assertRaises(ProviderError) as caught:
            self.complete()
        self.assertNotIn("SECRET_RAW_ERROR", str(caught.exception))
        self.assertEqual(self.client._opener.open.call_count, 1)
        self.assertEqual(self.ledger.summary()["unknown_count"], 1)

    def test_authentication_and_model_permission_failures_stop(self):
        for status in (401, 403, 404):
            self.client._opener.open.side_effect = urllib.error.HTTPError("https://invalid", status, "SECRET_ERROR", {}, io.BytesIO(b"RAW_SECRET"))
            with self.subTest(status=status), self.assertRaises(ProviderAuthenticationError) as caught:
                self.complete(f"http-{status}")
            self.assertNotIn("SECRET", str(caught.exception))
        self.assertEqual(self.client._opener.open.call_count, 3)

    def test_endpoint_allowlist_rejects_lookalikes_and_embedded_credentials(self):
        for base_url in (
            "http://dashscope.aliyuncs.com/compatible-mode/v1",
            "https://dashscope.aliyuncs.com.attacker.example/compatible-mode/v1",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            "https://dashscope.aliyuncs.com/compatible-mode/v1?target=evil",
            "https://user@dashscope.aliyuncs.com/compatible-mode/v1",
            "https://abc.cn-shanghai.maas.aliyuncs.com/compatible-mode/v1",
        ):
            with self.subTest(url=base_url), self.assertRaises(ValueError):
                QwenClient(base_url, "test", self.ledger, {})
        QwenClient("https://workspace-123.cn-beijing.maas.aliyuncs.com/compatible-mode/v1", "test", self.ledger, {})

    def test_image_bound_honours_each_images_pixel_limit_and_counts_chinese_bytes(self):
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}, "max_pixels": 65536}
        self.messages = [{"role": "user", "content": [image, {"type": "text", "text": "财务"}]}]
        payload, bound = self.client._payload(self.messages, "qwen3.8-max", self.schema)
        self.assertEqual(payload["messages"][0]["content"][0]["max_pixels"], 65536)
        self.assertEqual(payload["messages"][0]["content"][0]["min_pixels"], 65536)
        english = [{"role": "user", "content": [image, {"type": "text", "text": "ab"}]}]
        _, english_bound = self.client._payload(english, "qwen3.8-max", self.schema)
        self.assertEqual(bound - english_bound, 4)
        self.assertNotIn("min_pixels", image)

    def test_local_validation_failure_does_not_reserve_or_call_http(self):
        self.client.input_token_cap = 100
        with self.assertRaises(ProviderError):
            self.complete()
        self.assertEqual(self.ledger.summary()["request_count"], 0)
        self.client._opener.open.assert_not_called()
        with self.assertRaises(ValueError):
            self.client.complete(self.messages, "unapproved-model", "primary", "bad-model", self.schema)

    def test_each_http_attempt_requires_a_unique_reservation(self):
        self.client._opener.open.return_value = FakeResponse(stream())
        self.complete()
        with self.assertRaises(BudgetError):
            self.complete()
        self.assertEqual(self.client._opener.open.call_count, 1)

    def test_review_price_tier_and_reasoning_are_not_discounted(self):
        self.assertEqual(_cost("qwen3.7-plus-2026-05-26", 256_000, 1000), 0.52)
        self.assertEqual(_cost("qwen3.7-plus-2026-05-26", 256_001, 1000), 1.560006)

    def test_malformed_api_error_is_sanitised(self):
        self.client._opener.open.return_value = FakeResponse(event({"error": {"message": "PRIVATE_KEY"}}))
        with self.assertRaises(ProviderError) as caught:
            self.complete()
        self.assertNotIn("PRIVATE_KEY", str(caught.exception))

    def test_broken_chunked_transport_retains_reservation(self):
        self.client._opener.open.side_effect = http.client.IncompleteRead(b"SECRET_RESPONSE")
        with self.assertRaises(ProviderError) as caught:
            self.complete()
        self.assertNotIn("SECRET_RESPONSE", str(caught.exception))
        self.assertEqual(self.ledger.summary()["unknown_count"], 1)

    def test_zero_or_conflicting_usage_is_rejected(self):
        for value in (
            {"prompt_tokens": 0, "completion_tokens": 0},
            {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 1},
            {"prompt_tokens": True, "completion_tokens": 1},
        ):
            with self.subTest(value=value), self.assertRaises(ProviderError):
                self.client._usage(value)

    def test_documented_ten_token_output_tolerance_is_reserved(self):
        fixture = stream().replace(b'"completion_tokens": 30', b'"completion_tokens": 8202').replace(b'"total_tokens": 130', b'"total_tokens": 8302')
        self.client._opener.open.return_value = FakeResponse(fixture)
        result = self.complete()
        self.assertEqual(result["usage"]["completion_tokens"], 8202)
        with closing(sqlite3.connect(self.path)) as db:
            reserved = db.execute("SELECT reserved FROM reservations").fetchone()[0] / 1_000_000
        _, input_bound = self.client._payload(self.messages, "qwen3.8-max", self.schema)
        self.assertEqual(reserved, _cost("qwen3.8-max", input_bound, 8202))

    def test_redirect_handler_does_not_forward_authorization(self):
        from table_solver.provider import _NoRedirect
        handler = _NoRedirect()
        self.assertIsNone(handler.redirect_request(None, None, 302, "redirect", {}, "https://attacker.example"))

    def test_actual_model_and_provider_id_are_recorded_separately(self):
        metadata = {"model": "qwen3.8-max-0902", "id": "chatcmpl-provider-123", "choices": []}
        self.client._opener.open.return_value = FakeResponse(event(metadata) + event(metadata) + stream())
        result = self.complete("local-attempt-123")
        self.assertEqual(result["model"], "qwen3.8-max-0902")
        self.assertEqual(result["requested_model"], "qwen3.8-max")
        self.assertEqual(result["provider_request_id"], "chatcmpl-provider-123")
        self.assertEqual(result["request_id"], "local-attempt-123")

    def test_stream_identifier_changes_are_rejected(self):
        for key in ("model", "id"):
            fixture = event({key: "first", "choices": []}) + event({key: "second", "choices": []}) + stream()
            self.client._opener.open.return_value = FakeResponse(fixture)
            with self.subTest(key=key), self.assertRaises(ProviderError):
                self.complete("mismatch-" + key)
        self.assertEqual(self.ledger.summary()["unknown_count"], 2)

    def test_base64_limit_applies_after_encoding(self):
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 10_000_000}, "max_pixels": 65536}
        self.messages = [{"role": "user", "content": [image]}]
        self.client._payload(self.messages, "qwen3.8-max", self.schema)
        image["image_url"]["url"] += "A"
        with self.assertRaises(ValueError):
            self.complete()
        self.client._opener.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
