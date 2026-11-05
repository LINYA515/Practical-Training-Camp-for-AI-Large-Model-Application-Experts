"""Offline regression checks for portable budget-bound model checkpoints."""

from contextlib import ExitStack, closing, redirect_stdout
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from table_solver import pipeline
from table_solver.budget import BudgetError, BudgetLedger
from table_solver.runtime import atomic_json


class BudgetResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "outputs" / "run-one"
        self.ledger_path = self.root / ".runtime" / "budget.sqlite3"
        self.config = {
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "primary_model": "qwen3.8-max", "review_model": "qwen3.7-plus-2026-05-26",
            "batch_size": 8, "concurrency": 1, "pdf_dpi": 200, "max_pixels": 65536,
            "total_limit": 300, "model_limit": 240, "infra_reserve": 30, "safety_reserve": 30,
            "phase_limits": {"primary": 150, "review": 90},
        }
        self.questions = [{"id": "synthetic-one", "file_name": "fixture.png",
            "resolved_file": str(self.root / "fixture.png"), "question_type": "thinking",
            "question": "Synthetic fixture count", "table_hint": "", "answer_format": "number"}]
        self.calls = []
        self.initial_binding_seen = []
        owner = self

        class FakeClient:
            def __init__(self, base_url, api_key, ledger, config):
                self.ledger = ledger

            def complete(self, messages, *, model, phase, request_id, response_schema):
                saved = pipeline.load_state(owner.output)
                owner.initial_binding_seen.append(saved["budget_checkpoint"]["ledger_id"] == self.ledger.summary()["ledger_id"])
                self.ledger.reserve(phase, 10, request_id)
                self.ledger.settle(request_id, 2)
                owner.calls.append(request_id)
                entries = [{"id": q["id"], "answer": "7", "calculation": None,
                    "evidence": [{"page": 1, "text": "Synthetic cell"}],
                    "scope": {"kind": "none", "rows": [], "cols": []}} for q in owner.questions]
                return {"content": json.dumps({"answers": entries}), "model": model, "request_id": request_id}

        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        for name, value in (
            ("require_ecs", {"instance-id": "i-synthetic", "region-id": "cn-beijing"}),
            ("load_questions", self.questions), ("audit_questions", {"missing_files": []}),
            ("fingerprint", "synthetic-stable-fingerprint"), ("campaign_ledger_path", self.ledger_path),
            ("prepare_pages", [self.root / "page.png"]),
        ):
            self.patches.enter_context(patch.object(pipeline, name, return_value=value))
        self.patches.enter_context(patch.object(pipeline, "page_messages", side_effect=lambda *args: []))
        self.patches.enter_context(patch.object(pipeline, "QwenClient", FakeClient))
        self.patches.enter_context(patch.dict("os.environ", {"DASHSCOPE_API_KEY": "offline-fixture-only"}))

    def run_stage(self, output=None):
        with redirect_stdout(io.StringIO()):
            return pipeline.run_pipeline(self.root, output or self.output, self.config, "full", "i-synthetic")

    def test_first_http_attempt_has_a_persisted_ledger_identity(self):
        result = self.run_stage()
        saved = pipeline.load_state(self.output)
        self.assertEqual(self.initial_binding_seen, [True])
        self.assertEqual(saved["budget_checkpoint"]["ledger_id"], result["budget"]["ledger_id"])
        self.assertEqual(saved["budget_checkpoint"]["model_committed_cny"], 2)
        self.assertEqual(saved["budget_checkpoint"]["model_finalized_cny"], 2)

    def test_missing_ledger_is_rejected_before_it_can_be_recreated(self):
        self.run_stage()
        self.ledger_path.unlink()
        with self.assertRaisesRegex(BudgetError, "missing"):
            self.run_stage()
        self.assertFalse(self.ledger_path.exists())
        self.assertEqual(len(self.calls), 1)

    def test_substituted_fresh_ledger_is_rejected(self):
        self.run_stage()
        original_id = pipeline.load_state(self.output)["budget_checkpoint"]["ledger_id"]
        self.ledger_path.unlink()
        replacement = BudgetLedger(self.ledger_path)
        self.assertNotEqual(replacement.summary()["ledger_id"], original_id)
        with self.assertRaisesRegex(BudgetError, "identity"):
            self.run_stage()
        self.assertEqual(len(self.calls), 1)

    def test_older_copy_of_same_ledger_is_rejected(self):
        ledger = BudgetLedger(self.ledger_path)
        original_id = ledger.summary()["ledger_id"]
        before_calls = self.ledger_path.read_bytes()
        self.run_stage()
        self.ledger_path.write_bytes(before_calls)
        self.assertEqual(BudgetLedger(self.ledger_path).summary()["ledger_id"], original_id)
        with self.assertRaisesRegex(BudgetError, "older"):
            self.run_stage()
        self.assertEqual(len(self.calls), 1)

    def test_missing_successful_request_is_rejected_even_when_totals_match(self):
        self.run_stage()
        with closing(sqlite3.connect(self.ledger_path)) as db, db:
            db.execute("UPDATE reservations SET request_id='different-attempt'")
        with self.assertRaisesRegex(BudgetError, "completed model request"):
            self.run_stage()
        self.assertEqual(len(self.calls), 1)

    def test_successful_request_must_still_be_settled(self):
        self.run_stage()
        # Keep aggregate finalized cost and count unchanged: the ID-level check must catch this.
        with closing(sqlite3.connect(self.ledger_path)) as db, db:
            db.execute("UPDATE reservations SET status='unknown'")
        with self.assertRaisesRegex(BudgetError, "unsettled"):
            self.run_stage()

    def test_valid_resume_preserves_cost_and_skips_completed_answers(self):
        first = self.run_stage()
        second = self.run_stage()
        self.assertEqual(first["budget"]["ledger_id"], second["budget"]["ledger_id"])
        self.assertEqual(second["budget"]["model_committed_cny"], 2)
        self.assertEqual(second["covered"], 1)
        self.assertEqual(len(self.calls), 1)

    def test_normal_inflight_settlement_does_not_look_like_a_rollback(self):
        self.run_stage()
        ledger = BudgetLedger(self.ledger_path)
        ledger.reserve("primary", 10, "inflight-at-checkpoint")
        saved = pipeline.load_state(self.output)
        summary = ledger.summary()
        saved["budget_checkpoint"] = {key: summary[key] for key in saved["budget_checkpoint"]}
        atomic_json(self.output / "state.json", saved)
        self.assertEqual(saved["budget_checkpoint"]["model_committed_cny"], 12)
        ledger.settle("inflight-at-checkpoint", 1)
        result = self.run_stage()
        self.assertEqual(result["budget"]["model_committed_cny"], 3)
        self.assertEqual(len(self.calls), 1)

    def test_new_run_folder_cannot_reset_a_siblings_budget(self):
        self.run_stage()
        self.ledger_path.unlink()
        with self.assertRaisesRegex(BudgetError, "missing"):
            self.run_stage(self.root / "outputs" / "run-two")
        self.assertFalse(self.ledger_path.exists())
        self.assertEqual(len(self.calls), 1)

    def test_manifest_without_state_still_prevents_silent_new_budget(self):
        self.run_stage()
        (self.output / "state.json").unlink()
        self.ledger_path.unlink()
        with self.assertRaisesRegex(BudgetError, "missing"):
            self.run_stage()
        self.assertFalse(self.ledger_path.exists())

    def test_legacy_checkpoint_without_budget_identity_fails_closed(self):
        self.run_stage()
        saved = pipeline.load_state(self.output)
        del saved["budget_checkpoint"]
        atomic_json(self.output / "state.json", saved)
        with self.assertRaisesRegex(BudgetError, "lacks its budget identity"):
            self.run_stage()


if __name__ == "__main__":
    unittest.main()
