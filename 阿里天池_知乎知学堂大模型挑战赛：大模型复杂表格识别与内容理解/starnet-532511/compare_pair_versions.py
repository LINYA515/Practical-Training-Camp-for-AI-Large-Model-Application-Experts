"""Reproduce the 2026-09-26 synthetic paired-planner diagnostic, version 1.

From this directory:
    python compare_pair_versions.py
Small sample:
    python compare_pair_versions.py --seeds 3001 \
        --topologies ba --profiles balanced --output-name pair-smoke.json

Both planners and the common synthetic environment come from fixed local Git
commits, never the working tree. Every decision selects candidate zero; the
revision completes its planned second shield. This is NOT a Casevo/Commander,
real-LLM, official-SDK or leaderboard evaluation. No network calls are made.
The optional historical JSON is only a comparison target, not a score input.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time
import types


BASELINE = "2ea8f6d068f750f28afdd2c96dd877e4e2fa8bbe"
REVISION = "05b3cd496b0e89a772974a73c2d775c43ffde864"
PREFIX = "competitions/532511/"
ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = ROOT.parent.parent if ROOT.parent.name == "competitions" else ROOT.parent / "starnet-delivery"


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def json_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def git_source(repo, revision, name):
    result = subprocess.run(["git", "-C", str(repo), "show", revision + ":" + PREFIX + name],
                            capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f"Local Git object unavailable: {revision}:{PREFIX}{name}")
    return result.stdout


def load_module(source, name):
    module = types.ModuleType(name)
    module.__file__ = name
    exec(compile(source, name, "exec"), module.__dict__)
    return module


def run_one(simulator, planner_type, seed, topology, profile, commit_pairs):
    env = simulator.SyntheticEnvironment(seed, 50, topology=topology, profile=profile)
    seed_hash = json_hash(env.to_seed())  # Evaluator-only access, not given to planner.
    public = simulator.PublicOnlyEnvironment(env)
    observed = simulator._Observation()
    planner = planner_type(node_count=50)
    pending = None
    pairs_started = completed_pairs = 0
    step_limit = 119
    start = time.perf_counter()
    for step in range(step_limit):
        budget = public.get_remaining_budget()
        if budget < 0.5:
            break
        second_shield = pending in observed.nodes and budget >= 5
        if second_shield:
            choice = {"action": "shield", "target_node_1": pending}
        else:
            choice = planner.candidates(observed.nodes, observed.edges, observed.blocked,
                                        budget, limit=8, steps_left=step_limit - step)[0]
        pending = None
        if choice["action"] == "stop":
            break
        observed.execute(public, choice, planner)
        target = choice.get("target_node_1")
        shield_succeeded = choice["action"] == "shield" and target not in observed.nodes
        if second_shield and shield_succeeded:
            completed_pairs += 1
        if (commit_pairs and shield_succeeded
                and choice.get("pair_target_node") in observed.nodes):
            pending = choice["pair_target_node"]
            pairs_started += 1
    if env._invalid_calls or env.get_remaining_budget() < 0:
        raise AssertionError("Synthetic diagnostic produced an illegal or overbudget action")
    if pairs_started != completed_pairs:
        raise AssertionError("A two-shield commitment did not finish")
    return {"score": simulator.score_50_rounds(env),
            "steps": len(env._events), "budget_remaining": env.get_remaining_budget(),
            "actions": dict(Counter(event["action"] for event in env._events)),
            "committed_pairs": completed_pairs, "invalid_calls": env._invalid_calls,
            "synthetic_seed_sha256": seed_hash, "action_trace_sha256": json_hash(env._events),
            "runtime_seconds": round(time.perf_counter() - start, 3)}


def compare_reference(rows, reference, candidate_hash):
    if not reference.is_file():
        return {"available": False, "note": "Historical local JSON is optional and is not in Git."}
    raw = reference.read_bytes()
    historical = json.loads(raw)
    indexed = {(row["seed"], row["topology"], row["profile"]): row for row in historical["cases"]}
    mismatches, missing = [], []
    compared = 0
    for row in rows:
        key = (row["seed"], row["topology"], row["profile"])
        previous = indexed.get(key)
        if previous is None:
            missing.append(list(key))
            continue
        compared += 1
        expected = {"baseline_score": round(previous["score"] - previous["delta"], 2),
                    "revision_score": previous["score"], "delta": previous["delta"],
                    "committed_pairs": previous["committed_pairs"]}
        actual = {"baseline_score": row["results"]["baseline"]["score"],
                  "revision_score": row["results"]["revision"]["score"], "delta": row["delta"],
                  "committed_pairs": row["results"]["revision"]["committed_pairs"]}
        if actual != expected:
            mismatches.append({"case": list(key), "expected": expected, "actual": actual})
    return {"available": True, "file": reference.name, "sha256": sha256(raw),
            "candidate_source_matches": historical.get("source_sha256") == candidate_hash,
            "historical_cases": len(indexed), "compared_cases": compared,
            "missing_cases": missing, "mismatches": mismatches,
            "note": "Scores, deltas and completed pairs checked; wall time is not reproducible."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO,
                        help="Local repository containing both pinned commits; no fetch is attempted")
    parser.add_argument("--seeds", type=int, nargs="+", default=[3001, 3002])
    parser.add_argument("--topologies", nargs="+", choices=("ba", "er", "ws", "path", "two_clusters"),
                        default=["ba", "er", "ws", "path", "two_clusters"])
    parser.add_argument("--profiles", nargs="+", choices=("balanced", "negative", "shuffled_persona"),
                        default=["balanced", "negative", "shuffled_persona"])
    parser.add_argument("--output-name", default="pair-reproduction-20260926.json")
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "outputs/pair-commitment-ablation-20260926.json")
    args = parser.parse_args(argv)
    if Path(args.output_name).name != args.output_name or not args.output_name.endswith(".json"):
        parser.error("--output-name must be a JSON filename without directories")
    output = ROOT / "outputs" / args.output_name
    if output.exists():
        parser.error("Output already exists; choose another --output-name to preserve earlier results")
    sources = {label: {name: git_source(args.repo, commit, name) for name in ("planner.py", "local_eval.py")}
               for label, commit in (("baseline", BASELINE), ("revision", REVISION))}
    if sources["baseline"]["local_eval.py"] != sources["revision"]["local_eval.py"]:
        raise RuntimeError("Pinned versions must use exactly the same synthetic environment")
    simulator = load_module(sources["baseline"]["local_eval.py"], "pinned_synthetic_environment")
    planners = {label: load_module(source["planner.py"], "pinned_" + label).Planner
                for label, source in sources.items()}
    rows = []
    for seed in args.seeds:
        for topology in args.topologies:
            for profile in args.profiles:
                results = {label: run_one(simulator, planner, seed, topology, profile, label == "revision")
                           for label, planner in planners.items()}
                if results["baseline"]["synthetic_seed_sha256"] != results["revision"]["synthetic_seed_sha256"]:
                    raise AssertionError("Paired versions received different synthetic networks")
                row = {"seed": seed, "node_count": 50, "topology": topology, "profile": profile,
                       "delta": round(results["revision"]["score"] - results["baseline"]["score"], 2),
                       "results": results}
                rows.append(row)
                print(json.dumps({"completed": len(rows), "seed": seed, "topology": topology,
                                  "profile": profile, "delta": row["delta"]}), flush=True)
    deltas = [row["delta"] for row in rows]
    summary = {"cases": len(rows), "mean_delta": statistics.mean(deltas),
               "median_delta": statistics.median(deltas), "min_delta": min(deltas), "max_delta": max(deltas),
               "wins": sum(d > 0 for d in deltas), "losses": sum(d < 0 for d in deltas),
               "ties": sum(d == 0 for d in deltas),
               "total_committed_pairs": sum(row["results"]["revision"]["committed_pairs"] for row in rows)}
    hashes = {label: {name: sha256(source) for name, source in files.items()} for label, files in sources.items()}
    alignment = compare_reference(rows, args.reference, hashes["revision"]["planner.py"])
    report = {"diagnostic_version": 1, "official_score": None,
              "scope": "Synthetic paired planner diagnostic; candidate zero plus committed second shield. No LLM/Casevo/official-score validation.",
              "baseline_commit": BASELINE, "revision_commit": REVISION,
              "source_sha256": hashes, "runner_sha256": sha256(Path(__file__).read_bytes()),
              "python": platform.python_version(),
              "sample": {"seeds": args.seeds, "node_count": 50, "budget": 100, "step_limit": 119,
                         "topologies": args.topologies, "profiles": args.profiles},
              "summary": summary, "historical_comparison": alignment, "cases": rows}
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"file": str(output), "summary": summary, "historical_comparison": alignment}, indent=2))
    return int(bool(alignment["available"] and (alignment["mismatches"] or not alignment["candidate_source_matches"])))


if __name__ == "__main__":
    raise SystemExit(main())
