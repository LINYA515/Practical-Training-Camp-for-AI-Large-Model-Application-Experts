"""Development-only exploration ablation; no official-score claims."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import time

from local_eval import SyntheticEnvironment, _Observation, score_50_rounds, TOPOLOGIES, PROFILES
from planner import Planner


def compare(seeds, sizes, fractions, profiles):
    root = Path(__file__).parent
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in ("planner.py", "local_eval.py", "compare_exploration.py")}
    rows = []
    for seed in seeds:
        for size in sizes:
            for topology in TOPOLOGIES:
                for profile in profiles:
                    for fraction in fractions:
                        env = SyntheticEnvironment(seed, size, topology=topology, profile=profile)
                        natural = score_50_rounds(env)
                        planner = Planner(size, exploration_fraction=fraction)
                        observed = _Observation()
                        limit = 249 if size > 50 else 119
                        start = time.perf_counter()
                        for step in range(limit):
                            action = planner.candidates(observed.nodes, observed.edges, observed.blocked,
                                                        env.get_remaining_budget(), steps_left=limit - step)[0]
                            if action["action"] == "stop":
                                break
                            observed.execute(env, action, planner)
                        score = score_50_rounds(env)
                        row = {"seed": seed, "node_count": size, "topology": topology,
                               "profile": profile, "exploration_fraction": fraction,
                               "score": score, "gain": score - natural,
                               "actions": dict(Counter(e["action"] for e in env._events)),
                               "runtime_seconds": round(time.perf_counter() - start, 3)}
                        rows.append(row)
                        print(json.dumps(row), flush=True)
    summary = {str(f): {"cases": len([r for r in rows if r["exploration_fraction"] == f]),
                       "mean_gain": statistics.mean(r["gain"] for r in rows if r["exploration_fraction"] == f)}
               for f in fractions}
    return {"scope": "Synthetic development ablation; not official performance or independent holdout.",
            "official_score": None, "source_sha256": hashes, "summary": summary, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--sizes", type=int, nargs="+", default=[50])
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.2, 0.25])
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=["balanced"])
    parser.add_argument("--output-name", default="exploration-development.json")
    args = parser.parse_args()
    if Path(args.output_name).name != args.output_name or not args.output_name.endswith(".json"):
        parser.error("--output-name must be a JSON filename without directories")
    report = compare(args.seeds, args.sizes, args.fractions, args.profiles)
    target = Path(__file__).parent / "outputs" / args.output_name
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
