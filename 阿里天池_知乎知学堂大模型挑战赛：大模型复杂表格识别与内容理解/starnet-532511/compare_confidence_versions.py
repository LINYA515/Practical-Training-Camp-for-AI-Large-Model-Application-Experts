"""Reproduce the 30 fixed confidence-ablation cases with three frozen policies.

    python -I -X utf8 compare_confidence_versions.py

All planners, the simulator, and candidate-zero/pending-shield runner are read
from pinned local Git objects. Current planner.py is never imported. The fixed
candidate blob belongs to the delivered planner history; fetch that history
before running. Raw and LF-normalized SHA256 values are recorded and checked.
These invented networks are not official evaluations or Commander/LLM runs.
The report includes all three traces and preserves partial results on failure.
Existing reports are never replaced.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback
import types


ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = ROOT.parent.parent if ROOT.parent.name == "competitions" else ROOT.parent / "starnet-delivery"
BASELINE = "4fbba6b3d94760859c947def5bd62782781f7cde"
PRIOR = "b669b005fb75fe59000489d9c998c68b7de33564"
CANDIDATE_BLOB = "8f2832295a3d2a577a59becfd594d5825365e620"
GIT_OBJECTS = {
    "baseline": BASELINE + ":competitions/532511/planner.py",
    "prior53e": PRIOR + ":competitions/532511/planner.py",
    "candidate": CANDIDATE_BLOB,
    "simulator": PRIOR + ":competitions/532511/local_eval.py",
    "runner": PRIOR + ":competitions/532511/compare_joint_versions.py",
}
EXPECTED = {
    "baseline": "5e207823f8a48cbff228a91ce7370f2ccd17850be60340b25189be4632ffa7be",
    "prior53e": "53e3ee18d2d437f1bd4c63dc2584bc8bfa4f224ddb788514d2b674fe48f4e967",
    "candidate": "1ba08d25fd9d9b757305091a8d19b86e12fdcf81e8680ecbc1278e67867673c1",
    "simulator": "4d3294cd20c86a8473000e92e59fbbf1ad0299e97118f2592bda3a2455ff58d3",
    "runner": "7402111f2199bcd8ea934e49323f1c4ffd1afa3babd0939352b9c3bd20e25e52",
}
PARTITIONS = (("development", 37727), ("holdout", 47727))


def digest(source):
    return hashlib.sha256(source).hexdigest()


def load_module(source, name):
    module = types.ModuleType(name)
    module.__file__ = str(ROOT / (name + ".py"))
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output-name", default="confidence-reproduction-py312-20260927.json")
    args = parser.parse_args(argv)
    if Path(args.output_name).name != args.output_name or not args.output_name.endswith(".json"):
        parser.error("--output-name must be a JSON filename without directories")
    output = ROOT / "outputs" / args.output_name
    if output.exists():
        parser.error("Output exists; choose a new --output-name to preserve it")
    report = {"status": "running", "official_score": None,
              "scope": "Reproduction of fixed invented networks: three planners, candidate zero plus pending second shield; no Commander, LLM or official evaluation.",
              "git_objects": GIT_OBJECTS, "expected_source_lf_sha256": EXPECTED,
              "hash_policy": "Record raw Git bytes; normalize CRLF to LF before hash validation and compilation.",
              "script_sha256": digest(Path(__file__).read_bytes()),
              "python": {"version": platform.python_version(), "executable": sys.executable,
                         "isolated": sys.flags.isolated, "utf8_mode": sys.flags.utf8_mode},
              "sample": {"partitions": dict(PARTITIONS), "node_count": 50, "budget": 100,
                         "step_limit": 119}, "cases": []}
    output.parent.mkdir(exist_ok=True)

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        raw = {}
        for name, git_object in GIT_OBJECTS.items():
            result = subprocess.run(["git", "-C", str(args.repo), "cat-file", "blob", git_object],
                                    capture_output=True, timeout=30, check=True)
            raw[name] = result.stdout
        report["source_sha256"] = {name: digest(source) for name, source in raw.items()}
        sources = {name: source.replace(b"\r\n", b"\n") for name, source in raw.items()}
        report["source_lf_sha256"] = {name: digest(source) for name, source in sources.items()}
        for name, expected in EXPECTED.items():
            if report["source_lf_sha256"][name] != expected:
                raise AssertionError("Pinned source hash mismatch: " + name)
        runner = load_module(sources["runner"], "pinned_confidence_runner")
        simulator = load_module(sources["simulator"], "pinned_confidence_simulator")
        planners = {name: load_module(sources[name], "pinned_confidence_" + name).Planner
                    for name in ("baseline", "prior53e", "candidate")}
        report["sample"].update(topologies=runner.TOPOLOGIES, profiles=runner.PROFILES)
        save()
        for partition, seed in PARTITIONS:
            for topology in runner.TOPOLOGIES:
                for profile in runner.PROFILES:
                    row = {"partition": partition, "seed": seed, "topology": topology,
                           "profile": profile, "results": {}}
                    report["cases"].append(row)
                    for name, planner in planners.items():
                        result = row["results"][name] = {"trace": []}
                        result.update(runner.run_one(simulator, planner, seed, topology, profile, result["trace"]))
                        save()
                    if len({r["synthetic_seed_sha256"] for r in row["results"].values()}) != 1:
                        raise AssertionError("Versions received different synthetic networks")
                    a, b = row["results"]["baseline"], row["results"]["candidate"]
                    row["delta"] = round(b["score"] - a["score"], 2)
                    row["delta_vs53e"] = round(b["score"] - row["results"]["prior53e"]["score"], 2)
                    row["same_public_event_trace"] = a["action_trace_sha256"] == b["action_trace_sha256"]
                    save()
                    print(json.dumps({"completed": len(report["cases"]), "partition": partition,
                                      "topology": topology, "profile": profile, "delta": row["delta"],
                                      "delta_vs53e": row["delta_vs53e"]}), flush=True)
        report["summary"], report["summary_vs53e"] = {}, {}
        for partition in (*dict(PARTITIONS), "overall"):
            rows = [r for r in report["cases"] if partition == "overall" or r["partition"] == partition]
            report["summary"][partition] = runner.summarize(rows)
            report["summary_vs53e"][partition] = runner.summarize([dict(r, delta=r["delta_vs53e"]) for r in rows])
            report["summary"][partition]["changed_public_traces"] = sum(not r["same_public_event_trace"] for r in rows)
        report["runtime_seconds"] = {name: sum(r["results"][name]["runtime_seconds"] for r in report["cases"])
                                     for name in planners}
        report["status"] = "complete"
        save()
    except Exception:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        save()
        raise
    print(json.dumps({"file": str(output), "summary": report["summary"],
                      "summary_vs53e": report["summary_vs53e"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
