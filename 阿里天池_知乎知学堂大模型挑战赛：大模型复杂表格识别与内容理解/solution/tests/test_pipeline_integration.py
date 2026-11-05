import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openpyxl import Workbook
from PIL import Image

from table_solver.__main__ import main
from table_solver.data import load_questions, read_submission
from table_solver.media import image_item, page_messages, prepare_pages
from table_solver.pipeline import chosen_records, decode_response, normalize_record, run_pipeline, validate_scope
from table_solver.runtime import require_ecs


ROOT = Path(__file__).resolve().parents[1]


class FakeClient:
    calls = []

    def __init__(self, base_url, api_key, ledger, config):
        self.ledger = ledger

    def complete(self, messages, model, phase, request_id, response_schema):
        questions = json.loads(messages[-1]["content"][-1]["text"].split("\n", 1)[1])
        self.calls.extend(q["id"] for q in questions)
        self.ledger.reserve(phase, .1, request_id)
        answers = []
        for question in questions:
            if question["question_type"] == "structure":
                answer = json.dumps({"row_count": 1, "col_count": 1, "cells": [
                    {"text": "合计", "row": 0, "col": 0, "rowspan": 1, "colspan": 1}]}, ensure_ascii=False)
                scope = {"kind": "full", "rows": [], "cols": []}
            else:
                answer = {"string": "测试值", "number": "1200", "json_array": '["测试值"]'}[question["answer_format"]]
                scope = {"kind": "none", "rows": [], "cols": []}
            answers.append({"id": question["id"], "answer": answer, "evidence": [{"page": 1, "text": "测试证据"}],
                "calculation": None, "scope": scope})
        self.ledger.settle(request_id, .02, {"prompt_tokens": 100, "completion_tokens": 100})
        return {"content": json.dumps({"answers": answers}), "model": "test-model", "usage": {}, "cost_cny": .02}


class PipelineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        (self.data / "files").mkdir(parents=True)
        Image.new("RGB", (64, 64), "white").save(self.data / "files" / "synthetic.png")
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["id", "file_name", "question_type", "question", "table_hint", "answer_format", "answer"])
        for index in range(30):
            kind, fmt = [("structure", "json"), ("extract", "string"), ("thinking", "number"), ("extract", "json_array")][index % 4]
            sheet.append([str(index + 1), "synthetic.png", kind, "独立程序测试数据", "", fmt, ""])
        workbook.save(self.data / "tests.xlsx")
        self.output = self.root / "runs" / "one"
        self.config = json.loads((ROOT / "config/default.json").read_text())
        self.config["concurrency"] = 1
        FakeClient.calls = []
        self.addCleanup(patch.stopall)
        patch("table_solver.pipeline.require_ecs", return_value={"instance-id": "i-test", "region-id": "cn-beijing"}).start()
        patch("table_solver.pipeline.campaign_ledger_path", return_value=self.root / "budget.sqlite3").start()
        patch("table_solver.pipeline.QwenClient", FakeClient).start()
        patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-placeholder"}).start()

    def run_stage(self, stage):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_pipeline(self.data, self.output, self.config, stage, "i-test")

    def test_pilot_resume_full_and_export_round_trip(self):
        self.assertEqual(self.run_stage("pilot")["covered"], 24)
        self.assertEqual(len(FakeClient.calls), 24)
        self.assertEqual(self.run_stage("pilot")["covered"], 24)
        self.assertEqual(len(FakeClient.calls), 24)
        self.assertEqual(self.run_stage("full")["covered"], 30)
        self.assertEqual(len(FakeClient.calls), 30)
        target = self.root / "submission.xlsx"
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["export", "--data-dir", str(self.data), "--run-dir", str(self.output), "--output", str(target)])
        self.assertEqual(code, 0)
        self.assertEqual(len(read_submission(target)), 30)

    def test_partial_export_is_explicit_and_stale_data_is_rejected(self):
        self.run_stage("pilot")
        args = ["export", "--data-dir", str(self.data), "--run-dir", str(self.output), "--output", str(self.root / "partial.xlsx")]
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 2)
            self.assertEqual(main(args + ["--allow-empty"]), 0)
            Image.new("RGB", (64, 64), "red").save(self.data / "files/synthetic.png")
            self.assertEqual(main(args + ["--allow-empty"]), 2)

    def test_changed_run_config_preserves_campaign_budget_and_rejects_resume(self):
        first = self.run_stage("pilot")["budget"]["model_committed_cny"]
        changed = copy.deepcopy(self.config)
        changed["thinking_budget"] += 1
        with self.assertRaisesRegex(ValueError, "differs"):
            run_pipeline(self.data, self.output, changed, "full", "i-test")
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_pipeline(self.data, self.root / "runs/two", changed, "pilot", "i-test")
        self.assertGreater(result["budget"]["model_committed_cny"], first)

    def test_valid_original_survives_empty_adjudication(self):
        state = {"primary": {"1": {"answer": "42", "valid": True}},
                 "adjudicated": {"1": {"answer": "", "valid": False}}}
        self.assertEqual(chosen_records(state)["1"]["answer"], "42")

    def test_invalid_array_shape_and_duplicate_response_keys_are_rejected(self):
        question = {"id": "x", "answer_format": "json_array", "question_type": "extract"}
        base = {"answer": '[{"blank":null}]', "evidence": [{"page": 1, "text": "test"}], "calculation": None,
            "scope": {"kind": "none", "rows": [], "cols": []}}
        with self.assertRaises(ValueError):
            normalize_record(question, base, 1)
        base["answer"] = '[1,null,"x"]'
        self.assertEqual(normalize_record(question, base, 1)["answer"], '[1,"","x"]')
        with self.assertRaises(ValueError):
            decode_response('{"answers":[],"answers":[]}')

    def test_program_calculation_can_repair_invalid_model_number(self):
        question = {"id": "x", "answer_format": "number", "question_type": "thinking"}
        record = normalize_record(question, {"answer": "amount 1,000", "calculation": {
            "op": "sum", "values": ["900", "100"], "scale": "1", "digits": None, "percent": False},
            "evidence": [{"page": 1, "text": "900;100"}], "scope": {"kind": "none", "rows": [], "cols": []}}, 1)
        self.assertEqual(record["answer"], "1000")
        self.assertTrue(record["valid"])

    def test_scope_checks_requested_union_not_entire_table(self):
        table = {"row_count": 3, "col_count": 2, "cells": [
            {"text": "A", "row": 0, "col": 0, "rowspan": 1, "colspan": 2},
            {"text": "B", "row": 1, "col": 0, "rowspan": 2, "colspan": 1}]}
        scope = {"kind": "rows_columns", "rows": [0], "cols": [0]}
        self.assertEqual(validate_scope(json.dumps(table), scope), [])
        self.assertEqual(validate_scope(json.dumps(table), {"kind": "full", "rows": [], "cols": []}), ["requested_scope_incomplete"])


class MediaAndGateTests(unittest.TestCase):
    def test_pdf_renders_every_page_and_reuses_cache(self):
        import pymupdf
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "synthetic.pdf"
            with pymupdf.open() as document:
                for label in ("PAGE ONE", "PAGE TWO"):
                    page = document.new_page(width=200, height=100)
                    page.insert_text((20, 30), label)
                document.save(source)
            pages = prepare_pages(source, Path(temp) / "cache", dpi=144)
            self.assertEqual(len(pages), 2)
            with Image.open(pages[0]) as first:
                self.assertEqual(first.size, (400, 200))
            self.assertNotEqual(pages[0].read_bytes(), pages[1].read_bytes())
            self.assertEqual(pages, prepare_pages(source, Path(temp) / "cache", dpi=144))

    def test_palette_transparency_uses_white_background_and_safe_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.png"
            Image.new("RGBA", (80, 60), (255, 0, 0, 0)).save(source)
            pages = prepare_pages(source, Path(temp) / "cache")
            with Image.open(pages[0]) as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
                part = image_item(image)
            self.assertEqual(part["max_pixels"], 65536)
            self.assertEqual(len(page_messages(pages)), 2)
            self.assertEqual(pages, prepare_pages(source, Path(temp) / "cache"))

    def test_local_machine_cannot_invoke_model_pipeline(self):
        with patch("table_solver.runtime.urllib.request.build_opener") as opener:
            opener.return_value.open.side_effect = OSError("offline")
            with self.assertRaisesRegex(RuntimeError, "No model call"):
                require_ecs("i-test")


if __name__ == "__main__":
    unittest.main()
