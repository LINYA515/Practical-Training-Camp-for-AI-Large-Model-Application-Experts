"""Cloud-free checks for retries, review ordering, and portable checkpoints."""

from collections import Counter
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from table_solver import pipeline
from table_solver.runtime import atomic_json


class PipelineReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.output = self.root / "outputs" / "test-run"
        self.questions = [self.question("1", "a.png"), self.question("2", "b.png")]
        self.calls = []
        self.attempts = Counter()
        self.config = {
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "primary_model": "qwen3.8-max", "review_model": "qwen3.7-plus-2026-05-26",
            "batch_size": 1, "concurrency": 1, "pdf_dpi": 200, "max_pixels": 65536,
            "total_limit": 300, "model_limit": 240, "infra_reserve": 30, "safety_reserve": 30,
            "phase_limits": {"primary": 150, "review": 90},
        }
        self.answer_for = lambda question_id, model, phase, attempt: "10"
        outer = self

        class FakeClient:
            def __init__(self, base_url, api_key, ledger, config):
                self.ledger = ledger

            def complete(self, messages, *, model, phase, request_id, response_schema):
                prompt = messages[-1]["content"][-1]["text"]
                batch = json.loads(prompt.split("\n", 1)[1])
                self.ledger.reserve(phase, 1, request_id)
                outer.calls.append((model, phase, [question["id"] for question in batch]))
                entries = []
                for question in batch:
                    key = (question["id"], model, phase)
                    outer.attempts[key] += 1
                    entries.append({"id": question["id"],
                        "answer": outer.answer_for(question["id"], model, phase, outer.attempts[key]),
                        "evidence": [{"page": 1, "text": "Synthetic fixture operand"}],
                        "calculation": None, "scope": {"kind": "none", "rows": [], "cols": []}})
                self.ledger.settle(request_id, 1, {"prompt_tokens": 1, "completion_tokens": 1})
                return {"content": json.dumps({"answers": entries}), "model": model, "request_id": request_id}

        self.patches = ExitStack()
        self.patches.enter_context(patch.dict("os.environ", {"DASHSCOPE_API_KEY": "unit-test-only"}))
        self.patches.enter_context(patch.object(pipeline, "require_ecs", return_value={"instance-id": "i-test", "region-id": "cn-beijing"}))
        self.patches.enter_context(patch.object(pipeline, "load_questions", side_effect=lambda _: self.questions))
        self.patches.enter_context(patch.object(pipeline, "audit_questions", return_value={"missing_files": []}))
        self.patches.enter_context(patch.object(pipeline, "campaign_ledger_path", return_value=self.root / "budget.sqlite3"))
        self.patches.enter_context(patch.object(pipeline, "prepare_pages", return_value=[self.root / "page.png"]))
        self.patches.enter_context(patch.object(pipeline, "page_messages", side_effect=lambda *args: []))
        self.patches.enter_context(patch.object(pipeline, "QwenClient", FakeClient))
        self.patches.enter_context(patch.object(pipeline, "fingerprint", return_value="synthetic-checkpoint"))

    def tearDown(self):
        self.patches.close()
        self.temporary.cleanup()

    def question(self, question_id, file_name):
        return {"id": question_id, "file_name": file_name, "resolved_file": str(self.root / file_name),
                "question_type": "thinking", "question": "Synthetic count question",
                "table_hint": "", "answer_format": "number", "original_question_type": "thinking"}

    def run_stage(self, stage):
        with redirect_stdout(io.StringIO()):
            return pipeline.run_pipeline(self.root, self.output, self.config, stage, "i-test")

    def test_invalid_and_empty_answers_retry_but_valid_answers_are_skipped(self):
        def answer(question_id, model, phase, attempt):
            if question_id == "1" and attempt == 1:
                return "not a number"
            if question_id == "2" and attempt == 1:
                return ""
            return "3"
        self.answer_for = answer
        first = self.run_stage("pilot")
        self.assertEqual(first["empty"], 2)
        self.assertEqual(first["budget"]["request_count"], 2)
        second = self.run_stage("full")
        self.assertEqual(second["empty"], 0)
        self.assertEqual(second["budget"]["request_count"], 4)
        self.assertEqual(second["budget"]["known_actual_cny"], 4)
        third = self.run_stage("full")
        self.assertEqual(third["budget"]["request_count"], 4)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual({key: value["answer"] for key, value in pipeline.load_state(self.output)["primary"].items()},
                         {"1": "3", "2": "3"})

    def test_review_batch_is_adjudicated_before_next_review_consumes_budget(self):
        self.config["phase_limits"]["review"] = 2
        self.answer_for = lambda question_id, model, phase, attempt: (
            "10" if phase == "primary" else "11" if model == self.config["review_model"] else "12")
        self.run_stage("full")
        result = self.run_stage("review")
        state = pipeline.load_state(self.output)
        self.assertTrue(result["stopped"])
        self.assertEqual(state["adjudicated"]["1"]["answer"], "12")
        self.assertNotIn("2", state["review"])
        self.assertEqual(result["budget"]["phase_committed_cny"]["review"], 2)
        self.assertEqual([model for model, phase, _ in self.calls if phase == "review"],
                         [self.config["review_model"], self.config["primary_model"]])
        self.assertEqual(pipeline.chosen_records(state)["2"]["answer"], "10")

    def test_resume_adjudicates_completed_reviews_and_retries_invalid_adjudication(self):
        self.questions = self.questions[:1]
        self.run_stage("full")
        state = pipeline.load_state(self.output)
        state["review"]["1"] = {"answer": "11", "valid": True, "warnings": []}
        state["adjudicated"]["1"] = {"answer": "", "valid": False, "warnings": ["missing"]}
        atomic_json(self.output / "state.json", state)
        self.answer_for = lambda *args: "12"
        self.run_stage("review")
        self.assertEqual(self.calls[-1], (self.config["primary_model"], "review", ["1"]))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(pipeline.load_state(self.output)["adjudicated"]["1"]["answer"], "12")
        self.run_stage("review")
        self.assertEqual(len(self.calls), 2)


class FingerprintPortabilityTests(unittest.TestCase):
    def test_source_line_endings_and_host_paths_do_not_invalidate_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / "package"
            package.mkdir()
            source = package / "pipeline.py"
            source.write_bytes(b"x = 1\ny = 2\n")
            first_asset, moved_asset = root / "local.png", root / "cloud.png"
            first_asset.write_bytes(b"synthetic image bytes")
            moved_asset.write_bytes(first_asset.read_bytes())
            question = {"id": "1", "file_name": "sample.png", "question": "Fixture",
                        "resolved_file": str(first_asset)}
            with patch.object(pipeline, "__file__", str(source)):
                original = pipeline.fingerprint([question], {"fixed": True})
                source.write_bytes(b"x = 1\r\ny = 2\r\n")
                relocated = pipeline.fingerprint([{**question, "resolved_file": str(moved_asset)}], {"fixed": True})
                self.assertEqual(original, relocated)
                source.write_bytes(b"x = 2\r\ny = 2\r\n")
                self.assertNotEqual(original, pipeline.fingerprint([question], {"fixed": True}))


if __name__ == "__main__":
    unittest.main()
