"""Validate public synthetic seeds against the official development sandbox.

Uses the offline decision double, not a live GLM model. This is neither a
Tianchi submission nor a leaderboard score. Mutating requests are not retried.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request


class SandboxEnvironment:
    def __init__(self, seed, url="http://127.0.0.1:5000"):
        self.url = url.rstrip("/")
        self.session = None
        self.requests = 0
        result = self._post("start_session", {"seed": seed})
        self.session = result["session_id"]

    def _post(self, endpoint, payload=None):
        data = dict(payload or {})
        if self.session is not None:
            data["session_id"] = self.session
        request = urllib.request.Request(
            self.url + "/api/" + endpoint,
            json.dumps(data).encode(), {"Content-Type": "application/json"}
        )
        # Official SDK is an unauthenticated public HTTP sandbox. Send only
        # self-generated synthetic nodes, never credentials or private inputs.
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            request, timeout=30
        ) as response:
            result = json.load(response)
        self.requests += 1
        return result

    def get_remaining_budget(self):
        return self._post("get_budget")["budget"]

    def scan_node(self, node_id):
        return self._post("scan", {"node_id": node_id}).get("data")

    def communicate(self, node_id, prompt_id):
        return self._post("communicate", {"node_id": node_id, "prompt_id": prompt_id})

    def cut_link(self, u, v):
        return self._post("cut", {"u": u, "v": v}).get("success", False)

    def shield_node(self, node_id):
        return self._post("shield", {"node_id": node_id}).get("success", False)

    def evaluate(self):
        return self._post("evaluate")["final_score"]


def run(seed, count, output):
    from local_eval import OfflineLLM
    from starnet_model import ParticipantSquadModel

    root = Path(__file__).resolve().parent
    people = json.loads((root / "config.json").read_text(encoding="utf-8"))["person"]
    baseline_env = SandboxEnvironment(seed)
    baseline = baseline_env.evaluate()
    env = SandboxEnvironment(seed)
    llm = OfflineLLM()
    model = ParticipantSquadModel(env, people, llm, node_count=count)
    start = time.monotonic()
    while not model.step():
        pass
    remaining = env.get_remaining_budget()
    score = env.evaluate()  # The server disposes the session here.
    result = {
        "kind": "official_public_sandbox_with_synthetic_seed_and_offline_llm",
        "leaderboard_score": None,
        "seed_sha256": hashlib.sha256(json.dumps(seed, sort_keys=True).encode()).hexdigest(),
        "baseline": baseline, "player": score, "improvement": score - baseline,
        "steps": model.schedule.time, "llm_double_calls": model.llm_calls,
        "invalid_decisions": model.invalid_decisions, "budget_remaining": remaining,
        "seconds": round(time.monotonic() - start, 3), "history": model.history,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "history"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True, help="Self-generated public test network")
    parser.add_argument("--output", type=Path, default=Path("outputs/sandbox.json"))
    args = parser.parse_args()
    seed = json.loads(args.seed.read_text(encoding="utf-8"))
    run(seed, len(seed["nodes"]), args.output)
