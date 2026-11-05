import argparse
import hashlib
import json
import sys
from pathlib import Path

from .answers import validate_answer
from .data import audit_questions, export_submission, load_questions, read_submission, select_pilot
from .runtime import atomic_json


ROOT = Path(__file__).resolve().parent.parent


def config_from(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not 1 <= value["batch_size"] <= 8 or not 1 <= value["concurrency"] <= 2:
        raise ValueError("batch_size must be 1..8 and concurrency 1..2.")
    if value["primary_model"] != "qwen3.8-max" or value["review_model"] != "qwen3.7-plus-2026-05-26":
        raise ValueError("Only the approved Qwen model configuration is enabled.")
    if any("key" in key.lower() or "token" == key.lower() for key in value):
        raise ValueError("Secrets belong in environment variables, never configuration files.")
    return value


def validate_submission(questions, answers):
    ids = {q["id"] for q in questions}
    issues = []
    for value in sorted(ids - answers.keys()):
        issues.append({"id": value, "errors": ["missing_id"]})
    for value in sorted(answers.keys() - ids):
        issues.append({"id": value, "errors": ["unexpected_id"]})
    for question in questions:
        if question["id"] in answers:
            errors = validate_answer(question, answers[question["id"]])
            if errors:
                issues.append({"id": question["id"], "errors": errors})
    return {"questions": len(questions), "rows": len(answers),
        "empty_answers": sum(not answer for answer in answers.values()), "issues": issues,
        "valid": not issues}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tianchi 532510: cloud Qwen table solver")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "run", "validate", "export"):
        command = sub.add_parser(name)
        command.add_argument("--data-dir", type=Path, required=True)
        if name == "audit":
            command.add_argument("--output", type=Path)
        elif name == "run":
            command.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "run-01")
            command.add_argument("--config", type=Path, default=ROOT / "config" / "default.json")
            command.add_argument("--stage", choices=("pilot", "full", "review"), default="pilot")
            command.add_argument("--instance-id", required=True)
        elif name == "validate":
            command.add_argument("--submission", type=Path, required=True)
            command.add_argument("--report", type=Path)
        else:
            command.add_argument("--run-dir", type=Path, default=ROOT / "outputs" / "run-01")
            command.add_argument("--output", type=Path, default=ROOT / "outputs" / "submission.xlsx")
            command.add_argument("--allow-empty", action="store_true", help="Explicitly export partial results; still reports missing answers.")
    score = sub.add_parser("record-score", help="Record an actual Tianchi result, never an inferred local score")
    score.add_argument("--submission", type=Path, required=True)
    score.add_argument("--score", type=float, required=True)
    score.add_argument("--evaluation-id", required=True)
    score.add_argument("--evidence", type=Path, required=True, help="Saved official result evidence, kept outside Git")
    score.add_argument("--output", type=Path, default=ROOT / "outputs" / "evaluations.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            result = audit_questions(args.data_dir)
            pilot = select_pilot(load_questions(args.data_dir), 24)
            result["pilot"] = {"count": len(pilot), "ids": [q["id"] for q in pilot],
                "question_types": sorted({q["question_type"] for q in pilot}),
                "answer_formats": sorted({q["answer_format"] for q in pilot})}
            if args.output:
                atomic_json(args.output, result)
            print(json.dumps({"counts": result["counts"], "corrections": len(result["corrections"]),
                "missing_files": len(result["missing_files"]), "pilot": result["pilot"]}, ensure_ascii=False, indent=2))
            return int(bool(result["missing_files"]))
        if args.command == "run":
            from .pipeline import run_pipeline
            result = run_pipeline(args.data_dir, args.output_dir, config_from(args.config), args.stage, args.instance_id)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 2 if result["stopped"] else 0
        if args.command == "validate":
            result = validate_submission(load_questions(args.data_dir), read_submission(args.submission))
            if args.report:
                atomic_json(args.report, result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return int(not result["valid"])
        if args.command == "export":
            from .pipeline import chosen_records, fingerprint, load_state
            questions = load_questions(args.data_dir)
            state = load_state(args.run_dir)
            if not state.get("fingerprint"):
                raise ValueError("No completed model run exists. Refusing to create a placeholder submission.")
            manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
            if fingerprint(questions, manifest["config"]) != state["fingerprint"]:
                raise ValueError("Source data or code changed since this checkpoint; refusing stale answers.")
            records = chosen_records(state)
            answers = {q["id"]: records.get(q["id"], {}).get("answer", "") for q in questions}
            result = validate_submission(questions, answers)
            blocking = [issue for issue in result["issues"] if issue["errors"] != ["missing"]]
            blocking.extend({"id": i, "errors": r["validation_errors"]} for i, r in records.items()
                            if r.get("answer") and r.get("validation_errors"))
            if blocking or (result["empty_answers"] and not args.allow_empty):
                atomic_json(args.run_dir / "validation.json", result)
                raise ValueError("Submission has invalid or missing answers. See validation.json; no workbook was exported.")
            # Scope and evidence warnings are reported separately; never silently call them correctness.
            result["review_warnings"] = {i: r["warnings"] for i, r in records.items() if r.get("warnings")}
            export_submission(questions, answers, args.output)
            reread = read_submission(args.output)
            if reread != answers:
                raise ValueError("Exported workbook failed the round-trip check.")
            result["submission_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
            atomic_json(args.run_dir / "validation.json", result)
            print(json.dumps({"output": str(args.output.resolve()), "rows": len(reread),
                "empty_answers": result["empty_answers"], "review_warning_count": len(result["review_warnings"]),
                "sha256": result["submission_sha256"]}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "record-score":
            import math
            import subprocess
            from datetime import datetime, timezone
            if not math.isfinite(args.score) or not 0 <= args.score <= 100:
                raise ValueError("Official score must be finite and in [0,100].")
            if not args.evidence.is_file():
                raise ValueError("Official evaluation evidence file is required.")
            history = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else []
            if any(row["evaluation_id"] == args.evaluation_id for row in history):
                raise ValueError("Evaluation ID already recorded.")
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
            history.append({"evaluation_id": args.evaluation_id, "official_score": args.score,
                "submission_sha256": hashlib.sha256(args.submission.read_bytes()).hexdigest(),
                "evidence_sha256": hashlib.sha256(args.evidence.read_bytes()).hexdigest(), "commit": commit,
                "recorded_at": datetime.now(timezone.utc).isoformat()})
            atomic_json(args.output, history)
            print(json.dumps({"evaluations": len(history), "best_score": max(r["official_score"] for r in history)}))
            return 0
    except Exception as error:
        # CLI errors are authored messages or local validation, never raw cloud response bodies.
        safe = str(error) if isinstance(error, (ValueError, RuntimeError)) else type(error).__name__
        print(json.dumps({"error": safe}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
