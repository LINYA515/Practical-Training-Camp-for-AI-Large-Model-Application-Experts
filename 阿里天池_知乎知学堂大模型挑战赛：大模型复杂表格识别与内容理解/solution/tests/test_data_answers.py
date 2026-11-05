"""Independent synthetic fixtures: never substitute model answers for ground truth."""

from decimal import Decimal
import hashlib
import json
import re
from pathlib import Path
import tempfile
import unittest
import zipfile

from openpyxl import Workbook, load_workbook

from table_solver.answers import calculate, normalize_answer, validate_answer
from table_solver.data import (audit_questions, export_submission, load_questions,
                               read_submission, select_pilot)


def question(question_id="1", kind="extract", answer_format="string", file_name="sample.png"):
    return {"id": question_id, "file_name": file_name, "question_type": kind,
            "question": "Independent test question", "table_hint": "", "answer_format": answer_format}


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "files").mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def write_questions(self, questions):
        workbook = Workbook()
        sheet = workbook.active
        fields = ["id", "file_name", "question_type", "question", "table_hint", "answer_format"]
        sheet.append(fields + ["answer"])
        for item in questions:
            sheet.append([item[field] for field in fields] + [""])
        workbook.save(self.root / "tests.xlsx")
        workbook.close()

    def test_explicit_corrections_preserve_original_and_hashes(self):
        fixtures = [question("001", file_name="58.pdf"), question("2", file_name="59.pdf"),
                    question("3", file_name="0060.pdf"), question("63", kind="polluted question text")]
        self.write_questions(fixtures)
        for name in ("058.pdf", "059.pdf", "060.pdf", "sample.png"):
            (self.root / "files" / name).write_bytes(b"synthetic asset")
        before = hashlib.sha256((self.root / "tests.xlsx").read_bytes()).hexdigest()
        loaded = load_questions(self.root)
        self.assertEqual([item["id"] for item in loaded], ["001", "2", "3", "63"])
        self.assertEqual(loaded[0]["file_name"], "58.pdf")
        self.assertEqual(Path(loaded[0]["resolved_file"]).name, "058.pdf")
        self.assertEqual(loaded[-1]["original_question_type"], "polluted question text")
        self.assertEqual(loaded[-1]["question_type"], "extract")
        report = audit_questions(self.root)
        self.assertEqual(report["counts"]["questions"], 4)
        self.assertEqual(report["counts"]["files"], 4)
        self.assertEqual(len(report["corrections"]), 4)
        self.assertEqual(report["missing_files"], [])
        self.assertEqual(report["sha256"]["tests.xlsx"], before)
        self.assertEqual(hashlib.sha256((self.root / "tests.xlsx").read_bytes()).hexdigest(), before)

    def test_missing_assets_and_unlisted_alias_are_not_guessed(self):
        self.write_questions([question("1", file_name="7.pdf"), question("2", file_name="7.pdf")])
        (self.root / "files" / "007.pdf").write_bytes(b"synthetic asset")
        report = audit_questions(self.root)
        self.assertEqual(report["missing_files"][0]["ids"], ["1", "2"])
        self.assertEqual(report["missing_files"][0]["file_name"], "7.pdf")

    def test_reported_json_format_correction_preserves_source_and_is_audited(self):
        self.write_questions([question("243"), question("244")])
        before = hashlib.sha256((self.root / "tests.xlsx").read_bytes()).hexdigest()
        corrected, unchanged = load_questions(self.root)
        self.assertEqual(corrected["original_answer_format"], "string")
        self.assertEqual(corrected["answer_format"], "json_array")
        self.assertEqual(unchanged["original_answer_format"], "string")
        self.assertEqual(unchanged["answer_format"], "string")
        self.assertEqual(normalize_answer(corrected, ["synthetic A", "synthetic B"]),
                         '["synthetic A","synthetic B"]')
        self.assertTrue(validate_answer(corrected, "synthetic A; synthetic B"))
        report = audit_questions(self.root)
        self.assertEqual(report["counts"]["answer_formats"], {"json_array": 1, "string": 1})
        self.assertEqual(len(report["corrections"]), 1)
        correction = report["corrections"][0]
        self.assertEqual({key: correction[key] for key in ("id", "field", "original", "corrected")},
                         {"id": "243", "field": "answer_format", "original": "string", "corrected": "json_array"})
        self.assertIn("User-reported Tianchi evaluation on 2026-09-20 requires JSON", correction["reason"])
        self.assertEqual(report["sha256"]["tests.xlsx"], before)
        self.assertEqual(hashlib.sha256((self.root / "tests.xlsx").read_bytes()).hexdigest(), before)

    def test_reported_json_correction_only_overrides_original_string(self):
        self.write_questions([question("243", answer_format="json_array")])
        loaded = load_questions(self.root)[0]
        self.assertEqual(loaded["original_answer_format"], "json_array")
        self.assertEqual(loaded["answer_format"], "json_array")
        self.assertEqual(audit_questions(self.root)["corrections"], [])
        self.write_questions([question("243", answer_format="unknown")])
        with self.assertRaises(ValueError):
            load_questions(self.root)

    def test_second_reported_json_correction_is_independent(self):
        self.write_questions([question("243"), question("489"), question("490")])
        before = hashlib.sha256((self.root / "tests.xlsx").read_bytes()).hexdigest()
        loaded = load_questions(self.root)
        self.assertEqual([q["answer_format"] for q in loaded], ["json_array", "json_array", "string"])
        self.assertTrue(all(q["original_answer_format"] == "string" for q in loaded))
        report = audit_questions(self.root)
        self.assertEqual([c["id"] for c in report["corrections"]], ["243", "489"])
        self.assertIn("requires JSON for ID 489;", report["corrections"][1]["reason"])
        self.assertEqual(hashlib.sha256((self.root / "tests.xlsx").read_bytes()).hexdigest(), before)
        self.write_questions([question("489", answer_format="unknown")])
        with self.assertRaises(ValueError):
            load_questions(self.root)

    def test_reviewed_multivalue_overrides_do_not_claim_server_confirmation(self):
        ids = ["704", "788", "817", "903", "904"]
        self.write_questions([question(identifier) for identifier in ids] + [question("705")])
        before = hashlib.sha256((self.root / "tests.xlsx").read_bytes()).hexdigest()
        loaded = load_questions(self.root)
        self.assertTrue(all(q["answer_format"] == "json_array" for q in loaded[:-1]))
        self.assertEqual(loaded[-1]["answer_format"], "string")
        report = audit_questions(self.root)
        self.assertEqual([c["id"] for c in report["corrections"]], ids)
        self.assertTrue(all("not confirmed by a server error" in c["reason"] for c in report["corrections"]))
        self.assertEqual(hashlib.sha256((self.root / "tests.xlsx").read_bytes()).hexdigest(), before)

    def test_pilot_covers_dimensions_and_diverse_documents_deterministically(self):
        fixtures = [question("1", "structure", "json", "a.png"),
                    question("2", "extract", "string", "a.png"),
                    question("3", "thinking", "number", "b.png"),
                    question("4", "extract", "json_array", "c.png")]
        fixtures += [question(str(index), file_name=f"{index}.png") for index in range(5, 35)]
        pilot = select_pilot(fixtures)
        self.assertEqual(len(pilot), 24)
        self.assertEqual({item["question_type"] for item in pilot}, {"structure", "extract", "thinking"})
        self.assertEqual({item["answer_format"] for item in pilot}, {"json", "number", "string", "json_array"})
        self.assertEqual(len({item["file_name"] for item in pilot}), 24)
        self.assertEqual(pilot, select_pilot(fixtures))
        self.assertEqual(select_pilot(fixtures, 0), [])

    def test_invalid_inputs_reject_duplicate_id_unknown_type_and_escape(self):
        for fixtures in ([question(), question()], [question(kind="unknown")],
                         [question(file_name="../../outside.png")], [question(question_id=123)]):
            with self.subTest(fixtures=fixtures):
                self.write_questions(fixtures)
                with self.assertRaises(ValueError):
                    load_questions(self.root)

    def test_pilot_exercises_pdf_and_image_formats(self):
        fixtures = [question(str(index), file_name=f"{index}.pdf") for index in range(30)]
        fixtures.extend([question("31", file_name="image.png"), question("32", file_name="photo.jpg"),
                         question("33", file_name="compressed.webp")])
        pilot = select_pilot(fixtures)
        self.assertEqual({Path(item["file_name"]).suffix for item in pilot}, {".pdf", ".png", ".jpg", ".webp"})

    def test_export_exact_columns_preserves_text_and_empty_values(self):
        fixtures = [question("001"), question("2"), question("3"), question("4")]
        answers = {"001": '=HYPERLINK("https://example.com")', "2": "+12", "3": "-0.25"}
        output = self.root / "submission.xlsx"
        export_submission(fixtures, answers, output)
        self.assertEqual(read_submission(output), {**answers, "4": ""})
        workbook = load_workbook(output, data_only=False)
        sheet = workbook.active
        self.assertEqual(sheet.max_column, 2)
        self.assertEqual([cell.value for cell in sheet[1]], ["id", "answer"])
        self.assertEqual(sheet["A2"].value, "001")
        self.assertEqual(sheet["A2"].data_type, "s")
        self.assertEqual(sheet["B2"].data_type, "s")
        workbook.close()

    def test_export_rejects_long_answers_unknown_ids_and_control_characters(self):
        fixtures = [question()]
        for answers in ({"1": "x" * 32768}, {"9": "unexpected"}, {"1": "bad\x01text"}, {"1": 5}):
            with self.subTest(answers=str(answers)[:50]):
                with self.assertRaises(ValueError):
                    export_submission(fixtures, answers, self.root / "submission.xlsx")
        export_submission(fixtures, {"1": "x" * 32767}, self.root / "valid.xlsx")
        self.assertEqual(len(read_submission(self.root / "valid.xlsx")["1"]), 32767)

    def test_read_accepts_optional_dimension_omission_without_changing_text(self):
        original = self.root / "original.xlsx"
        expected = {"001": "123456789.125", "2": "-0.250"}
        export_submission([question("001"), question("2")], expected, original)
        output = self.root / "without_dimension.xlsx"
        with zipfile.ZipFile(original) as source, zipfile.ZipFile(output, "w") as target:
            for entry in source.infolist():
                content = source.read(entry.filename)
                if entry.filename == "xl/worksheets/sheet1.xml":
                    content, count = re.subn(rb"<dimension [^>]*/>", b"", content)
                    self.assertEqual(count, 1)
                target.writestr(entry, content)
        self.assertEqual(read_submission(output), expected)

    def test_read_rejects_formula_duplicate_id_numeric_id_and_extra_column(self):
        fixtures = [(["id", "answer"], [["1", "=1+1"]]),
                    (["id", "answer"], [["1", "a"], ["1", "b"]]),
                    (["id", "answer"], [[1, "a"]]),
                    (["id", "answer", "extra"], [["1", "a", "b"]])]
        for headers, rows in fixtures:
            with self.subTest(headers=headers, rows=rows):
                workbook = Workbook()
                workbook.active.append(headers)
                for row in rows:
                    workbook.active.append(row)
                path = self.root / "invalid.xlsx"
                workbook.save(path)
                workbook.close()
                with self.assertRaises(ValueError):
                    read_submission(path)


class AnswerTests(unittest.TestCase):
    def test_normalization_preserves_text_and_decimal_precision(self):
        self.assertEqual(normalize_answer(question(), "  合并 表头\n下一行  "), "合并 表头\n下一行")
        self.assertEqual(normalize_answer(question(answer_format="number"), "00012.3400"), "12.34")
        self.assertEqual(normalize_answer(question(answer_format="json_array"),
                                          '[123456789.123456789123456789,"001",null]'),
                         '[123456789.123456789123456789,"001",""]')
        self.assertEqual(normalize_answer(question(answer_format="json"), '```json\n{"x":1}\n```'), '{"x":1}')
        self.assertEqual(normalize_answer(question(), None), "")
        self.assertEqual(validate_answer(question(), ""), ["missing"])

    def test_invalid_formats_are_rejected_without_unit_guessing(self):
        for value in ("1,23", "12%", "9万元", True, "NaN", "Infinity", "1+2"):
            with self.subTest(value=value):
                self.assertTrue(validate_answer(question(answer_format="number"), str(value)))
                with self.assertRaises(ValueError):
                    normalize_answer(question(answer_format="number"), value)
        for value in ('{"a":1,"a":2}', '{"x":NaN}'):
            self.assertTrue(validate_answer(question(answer_format="json"), value))
        self.assertTrue(validate_answer(question(answer_format="json_array"), '{"x":1}'))

    def test_json_array_accepts_official_flat_value_example(self):
        item = question(answer_format="json_array")
        example = '[1,"销售额","产品销售表"]'
        self.assertEqual(normalize_answer(item, example), example)
        self.assertEqual(validate_answer(item, example), [])
        scalars = [Decimal("0.125"), True, False, ""]
        self.assertEqual(normalize_answer(item, scalars), '[0.125,true,false,""]')
        self.assertEqual(validate_answer(item, '[0.125,true,false,""]'), [])

    def test_json_array_rejects_nested_values_and_requires_empty_strings(self):
        item = question(answer_format="json_array")
        for value in ('[{"销售额":1}]', '[[1,"销售额"]]'):
            with self.subTest(value=value):
                self.assertTrue(validate_answer(item, value))
                with self.assertRaises(ValueError):
                    normalize_answer(item, value)
        self.assertTrue(validate_answer(item, '[1,null]'))
        self.assertEqual(normalize_answer(item, '[1,null]'), '[1,""]')
        self.assertEqual(validate_answer(item, '[1,""]'), [])

    def test_number_normalization_only_removes_strict_thousands_groups(self):
        item = question(answer_format="number")
        for original, expected in (("1,000", "1000"), ("-12,345.670", "-12345.67"),
                                   ("123,456,789", "123456789")):
            self.assertEqual(normalize_answer(item, original), expected)
        for original in ("1,23", "1234,567", "1,,000", "1,000%", "1,000万元", "1,000,00"):
            with self.subTest(original=original):
                with self.assertRaises(ValueError):
                    normalize_answer(item, original)

    def test_partial_structure_allows_sparse_cells_and_multilevel_headers(self):
        fixture = {"row_count": 12, "col_count": 5, "cells": [
            {"text": "项目", "row": 0, "col": 0, "rowspan": 2, "colspan": 1},
            {"text": "本期", "row": 0, "col": 1, "rowspan": 1, "colspan": 2},
            {"text": "上期", "row": 0, "col": 3, "rowspan": 1, "colspan": 2},
            {"text": "收入", "row": 2, "col": 0, "rowspan": 1, "colspan": 1},
        ]}
        item = question(kind="structure", answer_format="json")
        self.assertEqual(validate_answer(item, normalize_answer(item, fixture)), [])

    def test_structure_rejects_overlap_bounds_spans_and_missing_dimensions(self):
        item = question(kind="structure", answer_format="json")
        cell = {"text": "A", "row": 0, "col": 0, "rowspan": 1, "colspan": 2}
        fixtures = [
            {"row_count": 2, "col_count": 3, "cells": [cell, {**cell, "col": 1}]},
            {"row_count": 2, "col_count": 3, "cells": [{**cell, "row": 2}]},
            {"row_count": 2, "col_count": 3, "cells": [{**cell, "rowspan": 0}]},
            {"row_count": 2, "col_count": 3, "cells": [{**cell, "col": -1}]},
            {"row_count": 2, "col_count": 3, "cells": [{**cell, "row": True}]},
            {"row_count": 2, "cells": [cell]},
        ]
        for fixture in fixtures:
            with self.subTest(fixture=fixture):
                self.assertTrue(validate_answer(item, json.dumps(fixture)))

    def test_859_is_numeric_count_not_structure(self):
        item = question("859", "thinking", "json")
        self.assertEqual(normalize_answer(item, 7), "7")
        self.assertEqual(validate_answer(item, "7"), [])
        for value in ('{"cells":[]}', "true", "-1", "2.5", '"7"'):
            self.assertTrue(validate_answer(item, value))

    def test_arithmetic_units_percent_and_explicit_rounding(self):
        self.assertEqual(calculate({"op": "sum", "values": ["0.1", "0.2"]}), "0.3")
        self.assertEqual(calculate({"op": "sum", "values": ["15000", "5000"], "scale": "0.0001"}), "2")
        self.assertEqual(calculate({"op": "difference", "values": ["4", "6"]}), "-2")
        self.assertEqual(calculate({"op": "product", "values": ["1.20", "2.5"]}), "3")
        self.assertEqual(calculate({"op": "ratio", "values": ["1", "8"], "percent": True}), "12.5")
        self.assertEqual(calculate({"op": "growth_rate", "values": ["125", "100"], "percent": True}), "25")
        self.assertEqual(calculate({"op": "ratio", "values": ["1", "3"], "scale": "3"}), "1")
        self.assertEqual(calculate({"op": "ratio", "values": ["1", "3"], "digits": 4}), "0.3333")
        self.assertEqual(calculate({"op": "sum", "values": ["1.235"], "digits": 2}), "1.24")
        self.assertEqual(calculate({"op": "sum", "values": [Decimal("2")], "digits": 2}), "2.00")

    def test_arithmetic_refuses_undeclared_precision_and_invalid_operands(self):
        for spec in ({"op": "ratio", "values": ["1", "3"]},
                     {"op": "ratio", "values": ["1", "0"]},
                     {"op": "sum", "values": []},
                     {"op": "difference", "values": ["1", "2", "3"]},
                     {"op": "sum", "values": ["__import__('os').system('echo no')"]},
                     {"op": "sum", "values": ["1万元"]},
                     {"op": "sum", "values": ["1"], "digits": True},
                     {"op": "sum", "values": ["1"], "percent": "yes"}):
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    calculate(spec)


if __name__ == "__main__":
    unittest.main()
