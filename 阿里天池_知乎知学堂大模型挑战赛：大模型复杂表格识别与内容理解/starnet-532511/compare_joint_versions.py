"""Reproduce 30 fixed synthetic pairs, without LLM calls or official scoring.

Run from either the development or delivered project directory:
    python -I -X utf8 compare_joint_versions.py

Both planners come from fixed local Git commits; the planners and common
simulator must match their pinned LF-normalized SHA256 values. Raw hashes are
also recorded, so Windows checkout line endings are explicit. Both policies select candidate
zero and complete a pending second shield. Only invented networks are used.
Outputs, including partial traces on failure, stay under ignored outputs/.
The optional historical JSON is compared only after computing new scores.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback
import types


ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = ROOT.parent.parent if ROOT.parent.name == "competitions" else ROOT.parent / "starnet-delivery"
BASELINE = "4fbba6b3d94760859c947def5bd62782781f7cde"
CANDIDATE = "b669b005fb75fe59000489d9c998c68b7de33564"
EXPECTED = {
    "baseline_planner": "5e207823f8a48cbff228a91ce7370f2ccd17850be60340b25189be4632ffa7be",
    "candidate_planner": "53e3ee18d2d437f1bd4c63dc2584bc8bfa4f224ddb788514d2b674fe48f4e967",
    "local_eval": "4d3294cd20c86a8473000e92e59fbbf1ad0299e97118f2592bda3a2455ff58d3",
}
PARTITIONS = (("development", 7127), ("holdout", 10127))
TOPOLOGIES = ("ba", "er", "ws", "path", "two_clusters")
PROFILES = ("balanced", "negative", "shuffled_persona")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def json_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def load_module(source, name):
    module = types.ModuleType(name)
    module.__file__ = name
    exec(compile(source, name, "exec"), module.__dict__)
    return module


def run_one(simulator, planner_type, seed, topology, profile, trace):
    env = simulator.SyntheticEnvironment(seed, 50, budget=100, topology=topology, profile=profile)
    seed_hash = json_digest(env.to_seed())  # Evaluator-only; never provided to policy.
    public, observed = simulator.PublicOnlyEnvironment(env), simulator._Observation()
    planner = planner_type(node_count=50)
    pending = None
    pairs_started = pairs_completed = 0
    termination = "step_limit"
    start = time.perf_counter()
    for step in range(119):
        budget = public.get_remaining_budget()
        if budget < 0.5:
            termination = "budget_exhausted"
            break
        second = pending in observed.nodes and budget >= 5
        record = {"step": step, "budget_before": budget, "pending_second_shield": second}
        trace.append(record)  # Remains available if planning or execution raises.
        choice = ({"action": "shield", "target_node_1": pending} if second else
                  planner.candidates(observed.nodes, observed.edges, observed.blocked,
                                     budget, limit=8, steps_left=119-step)[0])
        pending = None
        record["choice"] = dict(choice)
        if choice["action"] == "stop":
            termination = "planner_stop"
            record["budget_after"] = budget
            break
        event_start = len(env._events)
        observed.execute(public, choice, planner)
        record["events"] = env._events[event_start:]
        record["budget_after"] = public.get_remaining_budget()
        target = choice.get("target_node_1")
        if target in observed.nodes:
            observation = dict(observed.nodes[target])
            observation["neighbors"] = sorted(observation["neighbors"])
            record["target_observation_after"] = observation
        record["target_blocked_after"] = target in observed.blocked
        if env._invalid_calls or record["budget_after"] < 0:
            raise AssertionError("Illegal or overbudget action; inspect preserved trace")
        if len(record["events"]) != 1:
            raise AssertionError("Action did not produce exactly one valid environment event")
        shield_succeeded = choice["action"] == "shield" and target not in observed.nodes
        if second and shield_succeeded:
            pairs_completed += 1
        if shield_succeeded and choice.get("pair_target_node") in observed.nodes:
            pending = choice["pair_target_node"]
            pairs_started += 1
    if pairs_started != pairs_completed:
        raise AssertionError("A planned second shield was not completed")
    return {"score": simulator.score_50_rounds(env), "executed_steps": len(env._events),
            "termination": termination, "budget_remaining": public.get_remaining_budget(),
            "invalid_calls": env._invalid_calls, "committed_pairs": pairs_completed,
            "actions": dict(Counter(event["action"] for event in env._events)),
            "synthetic_seed_sha256": seed_hash, "action_trace_sha256": json_digest(env._events),
            "runtime_seconds": time.perf_counter()-start}


def summarize(rows):
    deltas = [row["delta"] for row in rows]
    return {"cases": len(rows), "mean_delta": statistics.mean(deltas),
            "median_delta": statistics.median(deltas), "min_delta": min(deltas), "max_delta": max(deltas),
            "wins": sum(d > 0 for d in deltas), "losses": sum(d < 0 for d in deltas),
            "ties": sum(d == 0 for d in deltas),
            "invalid_calls": sum(result["invalid_calls"] for row in rows for result in row["results"].values()),
            "worst_cases": [{key: row[key] for key in ("seed", "topology", "profile", "delta")}
                            for row in rows if row["delta"] == min(deltas)]}


def compare_reference(rows, path):
    if not path.is_file():
        return {"available": False, "note": "Historical generated JSON is optional and is not in Git."}
    raw = path.read_bytes()
    previous = json.loads(raw)
    index = {(r["seed"], r["topology"], r["profile"]): r for r in previous["cases"]}
    missing, mismatches = [], []
    for row in rows:
        key = (row["seed"], row["topology"], row["profile"])
        if key not in index:
            missing.append(key)
            continue
        old = index[key]
        expected = [old["results"]["baseline"]["score"], old["results"]["joint_candidate"]["score"], old["delta"]]
        actual = [row["results"]["baseline"]["score"], row["results"]["candidate"]["score"], row["delta"]]
        if expected != actual:
            mismatches.append({"case": key, "expected": expected, "actual": actual})
    return {"available": True, "file": path.name, "sha256": digest(raw),
            "compared_cases": len(rows)-len(missing), "missing_cases": missing, "mismatches": mismatches,
            "note": "Checks both scores and delta; original instrumentation and runtime are not reproduced."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output-name", default="joint-reproduction-py312-20260926.json")
    parser.add_argument("--reference", type=Path, default=ROOT/"outputs/joint-portfolio-diagnostic-20260926.json")
    args = parser.parse_args(argv)
    if Path(args.output_name).name != args.output_name or not args.output_name.endswith(".json"):
        parser.error("--output-name must be a JSON filename without directories")
    output = ROOT / "outputs" / args.output_name
    if output.exists():
        parser.error("Output exists; choose a new --output-name to preserve it")
    report = {"status": "running", "official_score": None,
              "scope": "Synthetic paired planner test, candidate zero plus pending second shield; no LLM, Casevo or official evaluation.",
              "baseline_commit": BASELINE, "candidate_commit": CANDIDATE,
              "expected_source_lf_sha256": EXPECTED,
              "hash_policy": "Record raw bytes; normalize CRLF to LF before validation and compilation.",
              "runner_sha256": digest(Path(__file__).read_bytes()),
              "python": {"version": platform.python_version(), "executable": sys.executable,
                         "isolated": sys.flags.isolated, "utf8_mode": sys.flags.utf8_mode},
              "sample": {"partitions": dict(PARTITIONS), "node_count": 50, "budget": 100,
                         "step_limit": 119, "topologies": TOPOLOGIES, "profiles": PROFILES}, "cases": []}
    output.parent.mkdir(exist_ok=True)

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        result = subprocess.run(["git", "-C", str(args.repo), "show", BASELINE+":competitions/532511/planner.py"],
                                capture_output=True, timeout=30, check=True)
        candidate_result = subprocess.run(["git", "-C", str(args.repo), "show", CANDIDATE+":competitions/532511/planner.py"],
                                          capture_output=True, timeout=30, check=True)
        sources = {"baseline_planner": result.stdout, "candidate_planner": candidate_result.stdout,
                   "local_eval": (ROOT/"local_eval.py").read_bytes()}
        report["source_sha256"] = {key: digest(source) for key, source in sources.items()}
        sources = {key: source.replace(b"\r\n", b"\n") for key, source in sources.items()}
        report["source_lf_sha256"] = {key: digest(source) for key, source in sources.items()}
        for key, expected in EXPECTED.items():
            if report["source_lf_sha256"][key] != expected:
                raise AssertionError(f"Pinned source hash mismatch: {key}")
        simulator = load_module(sources["local_eval"], "pinned_local_eval")
        planners = {name: load_module(sources[name+"_planner"], "pinned_"+name).Planner
                    for name in ("baseline", "candidate")}
        for partition, seed in PARTITIONS:
            for topology in TOPOLOGIES:
                for profile in PROFILES:
                    row = {"partition": partition, "seed": seed, "topology": topology, "profile": profile, "results": {}}
                    report["cases"].append(row)
                    for name, planner in planners.items():
                        run = row["results"][name] = {"trace": []}
                        run.update(run_one(simulator, planner, seed, topology, profile, run["trace"]))
                    a, b = row["results"]["baseline"], row["results"]["candidate"]
                    if a["synthetic_seed_sha256"] != b["synthetic_seed_sha256"]:
                        raise AssertionError("Versions received different synthetic networks")
                    row["delta"] = round(b["score"]-a["score"], 2)
                    save()
                    print(json.dumps({"completed": len(report["cases"]), "seed": seed, "topology": topology,
                                      "profile": profile, "delta": row["delta"]}), flush=True)
        report["summary"] = {p: summarize([r for r in report["cases"] if r["partition"] == p]) for p, _ in PARTITIONS}
        report["summary"]["overall"] = summarize(report["cases"])
        alignment = report["historical_comparison"] = compare_reference(report["cases"], args.reference)
        report["status"] = "complete"
        save()
    except Exception:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        save()
        raise
    print(json.dumps({"file": str(output), "summary": report["summary"], "historical_comparison": alignment}, indent=2))
    return int(bool(alignment["available"] and (alignment["missing_cases"] or alignment["mismatches"])))


if __name__ == "__main__":
    raise SystemExit(main())
