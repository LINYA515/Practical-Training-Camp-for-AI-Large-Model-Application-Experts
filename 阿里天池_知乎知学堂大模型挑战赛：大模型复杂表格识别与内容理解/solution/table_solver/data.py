"""Read the competition inputs without changing them and export plain-text answers."""

from collections import Counter
import hashlib
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


FILE_ALIASES = {"58.pdf": "058.pdf", "59.pdf": "059.pdf", "0060.pdf": "060.pdf"}
QUESTION_FIELDS = ("id", "file_name", "question_type", "question", "table_hint", "answer_format")
REPORTED_JSON_IDS = {"243", "489"}
REVIEWED_MULTIVALUE_IDS = {"704", "788", "817", "903", "904"}


def _file_path(data_dir, file_name):
    files_dir = (data_dir / "files").resolve()
    path = (files_dir / FILE_ALIASES.get(file_name, file_name)).resolve()
    if not path.is_relative_to(files_dir):
        raise ValueError(f"Input reference escapes files directory: {file_name!r}")
    return path


def load_questions(data_dir: Path) -> list[dict]:
    """Load source IDs verbatim, recording narrowly documented metadata fixes."""
    data_dir = Path(data_dir)
    workbook = load_workbook(data_dir / "tests.xlsx", read_only=True, data_only=False)
    try:
        sheet = workbook.active
        rows = sheet.iter_rows()
        header = next(rows, ())
        names = [cell.value for cell in header]
        if len(names) != len(set(names)) or not set(QUESTION_FIELDS).issubset(names):
            raise ValueError("tests.xlsx has missing or duplicate required columns")
        indexes = {name: names.index(name) for name in QUESTION_FIELDS}
        questions, seen = [], set()
        for source_row, cells in enumerate(rows, start=2):
            if all(cell.value is None for cell in cells):
                continue
            question = {}
            for name, index in indexes.items():
                cell = cells[index]
                if cell.data_type == "f":
                    raise ValueError(f"Formula found in input row {source_row}, column {name}")
                value = cell.value
                if value is None and name == "table_hint":
                    value = ""
                if not isinstance(value, str):
                    raise ValueError(f"Expected text in input row {source_row}, column {name}")
                question[name] = value
            question_id = question["id"]
            if not question_id or question_id in seen:
                raise ValueError(f"Missing or duplicate question ID: {question_id!r}")
            seen.add(question_id)
            question["original_question_type"] = question["question_type"]
            question["original_answer_format"] = question["answer_format"]
            if question_id == "63":
                question["question_type"] = "extract"
            if question_id in REPORTED_JSON_IDS | REVIEWED_MULTIVALUE_IDS and question["answer_format"] == "string":
                question["answer_format"] = "json_array"
            if question["question_type"] not in {"structure", "extract", "thinking"}:
                raise ValueError(f"Unknown question type for ID {question_id}")
            if question["answer_format"] not in {"string", "number", "json", "json_array"}:
                raise ValueError(f"Unknown answer format for ID {question_id}")
            question["resolved_file"] = str(_file_path(data_dir, question["file_name"]))
            questions.append(question)
        return questions
    finally:
        workbook.close()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_questions(data_dir: Path) -> dict:
    """Describe corrected routing, missing assets, and hashes of immutable sources."""
    data_dir = Path(data_dir).resolve()
    questions = load_questions(data_dir)
    corrections, missing, assets = [], {}, {}
    for question in questions:
        question_id = question["id"]
        file_name = question["file_name"]
        if file_name in FILE_ALIASES:
            corrections.append({"id": question_id, "field": "file_name", "original": file_name,
                                "corrected": FILE_ALIASES[file_name],
                                "reason": "Explicit alias to an existing supplied asset; source workbook unchanged."})
        if question["original_question_type"] != question["question_type"]:
            corrections.append({"id": question_id, "field": "question_type",
                                "original": question["original_question_type"], "corrected": "extract",
                                "reason": "ID 63 repeats its extraction question in question_type."})
        if question["original_answer_format"] != question["answer_format"]:
            reason = (f"User-reported Tianchi evaluation on 2026-09-20 requires JSON for ID {question_id}; "
                      if question_id in REPORTED_JSON_IDS else
                      "Source review on 2026-09-20 identified multiple independently requested values; "
                      "array format inferred from the multi-value rule, not confirmed by a server error. ")
            corrections.append({"id": question_id, "field": "answer_format",
                                "original": question["original_answer_format"],
                                "corrected": question["answer_format"],
                                "reason": reason +
                                          "represent its multiple requested values as an array. Source workbook unchanged."})
        path = Path(question["resolved_file"])
        if not path.is_file():
            key = str(path)
            missing.setdefault(key, {"file_name": file_name, "resolved_file": key, "ids": []})["ids"].append(question_id)
        else:
            assets[str(path.relative_to(data_dir))] = path
    for name in ("tests.xlsx", "submit-template.xlsx"):
        path = data_dir / name
        if path.is_file():
            assets[name] = path
    return {
        "counts": {"questions": len(questions),
                   "files": len({q["resolved_file"] for q in questions}),
                   "question_types": dict(Counter(q["question_type"] for q in questions)),
                   "answer_formats": dict(Counter(q["answer_format"] for q in questions))},
        "corrections": corrections,
        "missing_files": list(missing.values()),
        "sha256": {name: _sha256(path) for name, path in sorted(assets.items())},
    }


def select_pilot(questions: list[dict], count=24) -> list[dict]:
    """Cover types/formats first, then input formats and distinct documents."""
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("Pilot count must be a nonnegative integer")
    remaining = list(questions)
    selected, covered, documents, suffixes = [], set(), set(), set()
    while remaining and len(selected) < count:
        def priority(question):
            features = {("type", question["question_type"]), ("format", question["answer_format"])}
            document = question.get("resolved_file", question["file_name"])
            return len(features - covered), Path(document).suffix.lower() not in suffixes, document not in documents

        best = max(range(len(remaining)), key=lambda index: priority(remaining[index]))
        question = remaining.pop(best)
        selected.append(question)
        covered.update({("type", question["question_type"]), ("format", question["answer_format"])})
        document = question.get("resolved_file", question["file_name"])
        documents.add(document)
        suffixes.add(Path(document).suffix.lower())
    return selected


def _check_text(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    if len(value) > 32767:
        raise ValueError(f"{label} exceeds the Excel limit of 32767 characters")
    if ILLEGAL_CHARACTERS_RE.search(value):
        raise ValueError(f"{label} contains an XML-incompatible control character")


def export_submission(questions: list[dict], answers: dict[str, str], output: Path) -> None:
    """Emit exactly id,answer; absent answers stay empty and formulas stay text."""
    ids = [question["id"] for question in questions]
    if len(set(ids)) != len(ids) or any(not question_id for question_id in ids):
        raise ValueError("Question IDs must be nonempty and unique")
    unknown = set(answers) - set(ids)
    if unknown:
        raise ValueError(f"Answers contain unknown IDs: {sorted(unknown)!r}")
    for question_id in ids:
        _check_text(question_id, "ID")
        _check_text(answers.get(question_id, ""), f"Answer {question_id}")
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "submission"
    sheet.append(["id", "answer"])
    for row, question_id in enumerate(ids, start=2):
        for column, value in enumerate((question_id, answers.get(question_id, "")), start=1):
            cell = sheet.cell(row, column, value)
            cell.data_type = "s"
            cell.number_format = "@"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)
    workbook.close()
    expected = {question_id: answers.get(question_id, "") for question_id in ids}
    if read_submission(output) != expected:
        raise ValueError("Export round-trip verification failed")


def read_submission(path: Path) -> dict[str, str]:
    """Read a strict two-column submission and reject formulas and duplicate IDs."""
    workbook = load_workbook(Path(path), read_only=True, data_only=False)
    try:
        if len(workbook.worksheets) != 1:
            raise ValueError("Submission must have exactly one worksheet")
        sheet = workbook.active
        # Valid XLSX writers may omit the optional worksheet dimension element.
        if sheet.max_column is None or sheet.max_row is None:
            sheet.calculate_dimension(force=True)
        rows = sheet.iter_rows()
        header = next(rows, ())
        if sheet.max_column != 2 or [cell.value for cell in header] != ["id", "answer"]:
            raise ValueError("Submission must have exactly the columns id,answer")
        answers = {}
        for cells in rows:
            if any(cell.data_type == "f" for cell in cells):
                raise ValueError("Submission contains an Excel formula")
            question_id, answer = (cell.value for cell in cells)
            if not isinstance(question_id, str) or not question_id or question_id in answers:
                raise ValueError(f"Missing, non-text, or duplicate ID: {question_id!r}")
            answer = "" if answer is None else answer
            _check_text(question_id, "ID")
            _check_text(answer, f"Answer {question_id}")
            answers[question_id] = answer
        return answers
    finally:
        workbook.close()
