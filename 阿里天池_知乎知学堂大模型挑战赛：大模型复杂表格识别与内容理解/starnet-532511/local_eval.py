"""Reproducible synthetic evaluations; all scores are local, never official.

Graph/persona distributions are invented test distributions, not hidden contest
data. The dynamics/costs mirror public sandbox observations. Requiring a scan
before mutation and rejecting other invalid operations without charge are local
test assumptions, not claims about unprobed server behavior.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics


TOPOLOGIES = ("ba", "er", "ws", "path", "two_clusters")
PROFILES = ("balanced", "negative", "shuffled_persona")
COSTS = {"scan": 0.5, "comm": 2.0, "cut": 3.0, "shield": 5.0}


class NoEmbedding:
    """Chroma-compatible local adapter; no embedding calls are permitted."""

    calls = 0

    def __call__(self, input):
        self.calls += 1
        raise AssertionError("This policy must not request any embedding")

    @staticmethod
    def name():
        return "offline-no-embedding-test"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return NoEmbedding()

    def is_legacy(self):
        return False

    def default_space(self):
        return "l2"

    def supported_spaces(self):
        return ["l2", "cosine", "ip"]


class OfflineLLM:
    """Deterministic test double: exercises chains without model/API costs."""

    def __init__(self, response='{"choice": 0}'):
        self.response = response
        self.calls = 0
        self.embedding = NoEmbedding()

    def send_message(self, prompt, json_flag=False):
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def get_lang_embedding(self):
        return self.embedding


class PublicOnlyEnvironment:
    """Reject participant access to graphs, hidden weights, and internals."""

    def __init__(self, target):
        object.__setattr__(self, "_target", target)

    def __getattribute__(self, name):
        if name not in {"get_remaining_budget", "scan_node", "communicate", "cut_link", "shield_node"}:
            raise AssertionError(f"Forbidden environment access: {name}")
        return getattr(object.__getattribute__(self, "_target"), name)


def _make_edges(rng, n, topology):
    edges = set()

    def add(a, b):
        if a != b:
            edges.add(tuple(sorted((a, b))))

    if topology == "path":
        for node in range(1, n):
            add(node, node + 1)
    elif topology == "er":
        for a in range(1, n + 1):
            for b in range(a + 1, n + 1):
                if rng.random() < min(1.0, 4 / n):
                    add(a, b)
    elif topology == "ba":
        degree = Counter()
        for node in range(2, n + 1):
            candidates = list(range(1, node))
            for _ in range(min(2, len(candidates))):
                target = rng.choices(candidates, weights=[degree[x] + 1 for x in candidates])[0]
                add(node, target)
                degree[node] += 1
                degree[target] += 1
                candidates.remove(target)
    elif topology == "ws":
        for node in range(1, n + 1):
            for offset in range(1, min(3, (n + 1) // 2)):
                target = (node - 1 + offset) % n + 1
                if rng.random() < 0.15:
                    available = [x for x in range(1, n + 1)
                                 if x != node and tuple(sorted((x, node))) not in edges]
                    if available:
                        target = rng.choice(available)
                add(node, target)
    elif topology == "two_clusters":
        split = n // 2
        for start, end in ((1, split), (split + 1, n)):
            for node in range(start, end):
                add(node, node + 1)
            for a in range(start, end + 1):
                for b in range(a + 1, end + 1):
                    if rng.random() < 0.2:
                        add(a, b)
        if split:
            add(split, split + 1)
    else:
        raise ValueError(f"Unknown topology: {topology}")
    return edges


class SyntheticEnvironment:
    """Evaluator-owned state. Participants receive PublicOnlyEnvironment."""

    def __init__(self, seed=0, node_count=50, budget=None, topology="ba", profile="balanced"):
        if node_count < 1 or profile not in PROFILES:
            raise ValueError("Invalid synthetic configuration")
        rng = random.Random(seed)
        self._budget = float(budget if budget is not None else 2 * node_count)
        self._initial_budget = self._budget
        self._edges = _make_edges(rng, node_count, topology)
        self._nodes = {}
        for node in range(1, node_count + 1):
            persona = rng.choice(("和平", "暴力", "中立"))
            center, response = {"和平": (35, 1.3), "暴力": (-45, 0.3), "中立": (0, 0.9)}[persona]
            weight = max(-100, min(100, rng.gauss(center - (25 if profile == "negative" else 0), 20)))
            responsiveness = max(0.05, min(2.0, rng.gauss(response, 0.25)))
            self._nodes[node] = {"w": weight, "r": responsiveness, "persona": persona, "used": 0}
        if profile == "shuffled_persona":
            personas = [record["persona"] for record in self._nodes.values()]
            rng.shuffle(personas)
            for record, persona in zip(self._nodes.values(), personas):
                record["persona"] = persona
        self._seen = set()
        self._events = []
        self._invalid_calls = 0

    def to_seed(self):
        """Evaluator-only export of invented data for public sandbox checks."""
        return {"global_setting": {"max_budget": self._budget,
                                    "max_api_calls": 250 if len(self._nodes) > 50 else 120},
                "original_total": sum(record["w"] for record in self._nodes.values()),
                "nodes": [{"id": node, "w": record["w"], "persona": record["persona"],
                           "r": record["r"] * 0.5 ** record["used"], "comm_left": 3 - record["used"]}
                          for node, record in sorted(self._nodes.items())],
                "edges": [list(edge) for edge in sorted(self._edges)],
                "prompts": {"1": 15.0, "2": 10.0, "3": -5.0}}

    def _neighbors(self, node):
        return sorted(b if a == node else a for a, b in self._edges if node in (a, b))

    def _valid(self, node):
        return type(node) is int and node in self._nodes

    def _charge(self, action, *targets):
        cost = COSTS[action]
        if self._budget < cost:
            self._invalid_calls += 1
            return False
        self._budget -= cost
        self._events.append({"action": action, "targets": targets, "cost": cost})
        return True

    def get_remaining_budget(self):
        return self._budget

    def scan_node(self, node_id):
        if not self._valid(node_id):
            self._invalid_calls += 1
            return None
        if not self._charge("scan", node_id):
            return None
        self._seen.add(node_id)
        record = self._nodes[node_id]
        return {"w": record["w"], "persona": record["persona"],
                "neighbors": self._neighbors(node_id), "comm_left": 3 - record["used"]}

    def communicate(self, node_id, prompt_id):
        if (not self._valid(node_id) or node_id not in self._seen
                or type(prompt_id) is not int or prompt_id not in (1, 2, 3)):
            self._invalid_calls += 1
            return {"status": "invalid_action"}
        record = self._nodes[node_id]
        if record["used"] >= 3:
            self._invalid_calls += 1
            return {"status": "max_comm_reached"}
        if not self._charge("comm", node_id, prompt_id):
            return {"status": "insufficient_budget"}
        delta = {1: 15, 2: 10, 3: -5}[prompt_id] * record["r"] * 0.5 ** record["used"]
        record["w"] = max(-100.0, min(100.0, record["w"] + delta))
        record["used"] += 1
        return {"status": "success", "new_w": record["w"]}

    def cut_link(self, u, v):
        if (not self._valid(u) or not self._valid(v) or u == v
                or u not in self._seen or v not in self._seen
                or tuple(sorted((u, v))) not in self._edges):
            self._invalid_calls += 1
            return False
        if not self._charge("cut", u, v):
            return False
        self._edges.remove(tuple(sorted((u, v))))
        return True

    def shield_node(self, node_id):
        if not self._valid(node_id) or node_id not in self._seen:
            self._invalid_calls += 1
            return False
        if not self._charge("shield", node_id):
            return False
        del self._nodes[node_id]
        self._edges = {edge for edge in self._edges if node_id not in edge}
        return True


def score_50_rounds(env):
    """Evaluator-only access: synchronous self+neighbor means, then total."""
    weights = {node: record["w"] for node, record in env._nodes.items()}
    neighbors = {node: env._neighbors(node) for node in weights}
    for _ in range(50):
        weights = {node: (weights[node] + sum(weights[x] for x in neighbors[node])) / (1 + len(neighbors[node]))
                   for node in weights}
    return round(sum(weights.values()), 2)


class _Observation:
    def __init__(self):
        self.nodes, self.edges, self.blocked = {}, set(), set()

    def execute(self, env, choice, planner=None):
        action, node = choice["action"], choice.get("target_node_1")
        if action == "scan":
            result = env.scan_node(node)
            if result is None:
                self.blocked.add(node)
                return
            result["neighbors"] = set(result["neighbors"])
            self.nodes[node] = result
            self.edges.update(tuple(sorted((node, other))) for other in result["neighbors"])
        elif action == "comm":
            record = self.nodes[node]
            result = env.communicate(node, choice["prompt_id"])
            if result["status"] == "success":
                if planner is not None:
                    planner.observe_communication(node, record["persona"], choice["prompt_id"],
                                                  record["w"], result["new_w"], used_before=3 - record["comm_left"])
                record["w"] = result["new_w"]
                record["comm_left"] -= 1
        elif action == "shield" and env.shield_node(node):
            self.nodes.pop(node)
            self.blocked.add(node)
            self.edges = {edge for edge in self.edges if node not in edge}
            for record in self.nodes.values():
                record["neighbors"].discard(node)
        elif action == "cut":
            other = choice["target_node_2"]
            if env.cut_link(node, other):
                self.edges.discard(tuple(sorted((node, other))))
                self.nodes[node]["neighbors"].discard(other)
                self.nodes[other]["neighbors"].discard(node)


def _legal_choices(observed, n, budget):
    choices = []
    if budget >= 0.5:
        choices.extend({"action": "scan", "target_node_1": node} for node in range(1, n + 1)
                       if node not in observed.nodes and node not in observed.blocked)
    for node, record in sorted(observed.nodes.items()):
        if budget >= 2 and record["comm_left"] > 0:
            choices.append({"action": "comm", "target_node_1": node, "prompt_id": 1})
        if budget >= 5:
            choices.append({"action": "shield", "target_node_1": node})
    if budget >= 3:
        choices.extend({"action": "cut", "target_node_1": a, "target_node_2": b}
                       for a, b in sorted(observed.edges) if a in observed.nodes and b in observed.nodes)
    return choices


def run_policy(env, policy, node_count, seed=0):
    """Only observations obtained by the five public methods inform actions."""
    env = PublicOnlyEnvironment(env)
    if policy == "natural":
        return
    planner = None
    if policy == "planner":
        from planner import Planner
        planner = Planner(node_count=node_count)
    elif policy not in ("random_legal", "sdk_approx"):
        raise ValueError(f"Unknown policy: {policy}")
    rng, observed = random.Random(seed), _Observation()
    step_limit = 249 if node_count > 50 else 119
    for step in range(step_limit):
        budget = env.get_remaining_budget()
        if planner is not None:
            choices = planner.candidates(observed.nodes, observed.edges, observed.blocked, budget,
                                         limit=8, steps_left=step_limit - step)
            choice = choices[0]
        else:
            choices = _legal_choices(observed, node_count, budget)
            if not choices:
                break
            if policy == "random_legal":
                choice = rng.choice(choices)
            else:
                # Deterministic approximation to the SDK's prose strategy;
                # explicitly NOT the SDK's original LLM baseline.
                shields = [c for c in choices if c["action"] == "shield"
                           and observed.nodes[c["target_node_1"]]["w"] < -30]
                comms = [c for c in choices if c["action"] == "comm"
                         and observed.nodes[c["target_node_1"]]["persona"] != "暴力"
                         and observed.nodes[c["target_node_1"]]["w"] < 85]
                scans = [c for c in choices if c["action"] == "scan"]
                if shields:
                    choice = min(shields, key=lambda c: observed.nodes[c["target_node_1"]]["w"])
                elif scans and (len(observed.nodes) < node_count // 3 or not comms):
                    choice = scans[0]
                elif comms:
                    choice = max(comms, key=lambda c: len(observed.nodes[c["target_node_1"]]["neighbors"]))
                elif scans:
                    choice = scans[0]
                else:
                    break
        if choice["action"] == "stop":
            break
        observed.execute(env, choice, planner)


def run_experiment(seeds, sizes=(50, 100), topologies=TOPOLOGIES, profiles=PROFILES):
    seeds, sizes, topologies, profiles = list(seeds), list(sizes), list(topologies), list(profiles)
    root = Path(__file__).resolve().parent
    source_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                     for name in ("planner.py", "starnet_model.py", "local_eval.py")}
    rows = []
    policies = ("natural", "random_legal", "sdk_approx", "planner")
    for seed in seeds:
        for n in sizes:
            for topology in topologies:
                for profile in profiles:
                    baseline = None
                    for policy in policies:
                        env = SyntheticEnvironment(seed, n, topology=topology, profile=profile)
                        run_policy(env, policy, n, seed + 10000)
                        score = score_50_rounds(env)
                        if baseline is None:
                            baseline = score
                        rows.append({"seed": seed, "node_count": n, "topology": topology, "profile": profile,
                                     "policy": policy, "local_score": score, "gain_over_natural": round(score - baseline, 2),
                                     "budget_spent": env._initial_budget - env.get_remaining_budget(),
                                     "actions": dict(Counter(event["action"] for event in env._events)),
                                     "invalid_calls": env._invalid_calls})
    summary = {}
    for policy in policies:
        selected = [row for row in rows if row["policy"] == policy]
        gains = [row["gain_over_natural"] for row in selected]
        summary[policy] = {"cases": len(selected), "mean_gain": statistics.mean(gains),
                           "median_gain": statistics.median(gains), "min_gain": min(gains),
                           "mean_budget_spent": statistics.mean(row["budget_spent"] for row in selected),
                           "invalid_calls": sum(row["invalid_calls"] for row in selected)}
    return {"official_score": None, "scope": "Synthetic local evidence; not official evaluation or hidden-data performance.",
            "source_sha256": source_hashes,
            "sample": {"seeds": seeds, "sizes": sizes, "topologies": topologies, "profiles": profiles},
            "baseline_note": "sdk_approx is deterministic prose-strategy approximation, not original SDK LLM baseline.",
            "dynamics": "50 synchronous self+neighbor averaging rounds; rounded sum of surviving nodes.",
            "assumptions": "Invented topologies, weights, responsiveness and personas; scan required before mutation; invalid operations are free.",
            "summary": summary, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--topologies", choices=TOPOLOGIES, nargs="+", default=list(TOPOLOGIES))
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=list(PROFILES))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs/local-evaluation.json")
    args = parser.parse_args()
    allowed = (Path(__file__).parent / "outputs").resolve()
    target = args.output.resolve()
    if not target.is_relative_to(allowed):
        parser.error("Evaluation JSON must remain inside this project's ignored outputs directory")
    report = run_experiment(args.seeds, args.sizes, args.topologies, args.profiles)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"file": str(target), "official_score": None, "summary": report["summary"]}, ensure_ascii=False, indent=2))
