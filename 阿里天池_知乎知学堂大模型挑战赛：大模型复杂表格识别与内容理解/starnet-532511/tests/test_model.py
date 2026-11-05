"""Offline API-contract and genuine casevo integration tests; no paid calls."""

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from local_eval import (OfflineLLM, PublicOnlyEnvironment, SyntheticEnvironment,
                        TOPOLOGIES, score_50_rounds)


class SyntheticTests(unittest.TestCase):
    def test_reproducible_topologies_and_score(self):
        for topology in TOPOLOGIES:
            a = SyntheticEnvironment(19, 50, topology=topology)
            b = SyntheticEnvironment(19, 50, topology=topology)
            self.assertEqual(a._nodes, b._nodes)
            self.assertEqual(a._edges, b._edges)
            self.assertEqual(score_50_rounds(a), score_50_rounds(b))
            self.assertEqual(len(a._nodes), 50)
            self.assertTrue(all(1 <= x <= 50 for edge in a._edges for x in edge))

    def test_costs_diminishing_returns_and_limit(self):
        env = SyntheticEnvironment(1, 1, budget=100)
        env._nodes[1].update(w=10, r=1.5)
        result = env.scan_node(1)
        self.assertNotIn("r", result)
        self.assertEqual(env.get_remaining_budget(), 99.5)
        for prompt, expected in ((1, 32.5), (2, 40.0), (3, 38.125)):
            self.assertAlmostEqual(env.communicate(1, prompt)["new_w"], expected)
        self.assertEqual(env.get_remaining_budget(), 93.5)
        self.assertEqual(env.communicate(1, 1)["status"], "max_comm_reached")
        self.assertEqual(env.get_remaining_budget(), 93.5)

    def test_caps_unknown_nodes_and_insufficient_budget(self):
        env = SyntheticEnvironment(1, 2, budget=10)
        env._nodes[1].update(w=99, r=2)
        env._nodes[2].update(w=-99, r=2)
        self.assertIsNone(env.scan_node(999))
        self.assertIsNone(env.scan_node(True))
        self.assertEqual(env.get_remaining_budget(), 10)
        env.scan_node(1)
        env.scan_node(2)
        self.assertEqual(env.communicate(1, 1)["new_w"], 100)
        self.assertEqual(env.communicate(2, 3)["new_w"], -100)
        self.assertFalse(env.cut_link(1, 999))
        env._budget = 1
        self.assertEqual(env.communicate(1, 1)["status"], "insufficient_budget")
        self.assertFalse(env.shield_node(1))
        self.assertEqual(env.get_remaining_budget(), 1)

    def test_synchronous_dynamics_and_shield_removal(self):
        env = SyntheticEnvironment(1, 3, budget=100, topology="path")
        for node, value in ((1, -60), (2, 20), (3, 20)):
            env._nodes[node]["w"] = value
        # Stationary influence for path3 is proportional to degree+1: 2,3,2.
        self.assertAlmostEqual(score_50_rounds(env), -60 / 7, places=2)
        env.scan_node(1)
        self.assertTrue(env.shield_node(1))
        self.assertEqual(score_50_rounds(env), 40)
        self.assertEqual(env.scan_node(2)["neighbors"], [3])
        env.scan_node(3)
        self.assertTrue(env.cut_link(2, 3))
        self.assertEqual(env.scan_node(2)["neighbors"], [])

    def test_private_attributes_are_inaccessible_to_participant(self):
        public = PublicOnlyEnvironment(SyntheticEnvironment())
        for name in ("_nodes", "graph", "G", "__dict__", "get_score", "to_seed"):
            with self.assertRaises(AssertionError):
                getattr(public, name)
        self.assertEqual(public.get_remaining_budget(), 100)

    def test_seed_export_is_detached_and_tracks_diminished_response(self):
        env = SyntheticEnvironment(7, 50)
        exported = env.to_seed()
        self.assertEqual(exported["global_setting"]["max_budget"], 100)
        self.assertEqual(len(exported["nodes"]), 50)
        initial_r = exported["nodes"][0]["r"]
        exported["nodes"][0]["w"] = 999
        self.assertNotEqual(env._nodes[1]["w"], 999)
        env.scan_node(1)
        env.communicate(1, 1)
        resumed = env.to_seed()
        self.assertEqual(resumed["nodes"][0]["r"], initial_r / 2)
        self.assertEqual(resumed["nodes"][0]["comm_left"], 2)


HAS_CASEVO = all(importlib.util.find_spec(name) is not None for name in ("casevo", "mesa", "chromadb"))


@unittest.skipUnless(HAS_CASEVO, "Install real casevo and compatible mesa to run integration tests")
class CasevoIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Offline tests forbid network access")))
        self.enterContext(patch("socket.create_connection", side_effect=AssertionError("Offline tests forbid network access")))

    def make_model(self, node_count=50, response='{"choice": 0}', budget=None):
        from starnet_model import ParticipantSquadModel
        env = SyntheticEnvironment(481, node_count, budget=budget, topology="path")
        llm = OfflineLLM(response)
        people = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["person"]
        model = ParticipantSquadModel(PublicOnlyEnvironment(env), people, llm, node_count=node_count)
        return model, env, llm

    def test_real_casevo_inheritance_agents_and_public_api_only(self):
        from casevo import AgentBase, ModelBase
        for n in (50, 100):
            model, env, llm = self.make_model(n)
            self.assertIsInstance(model, ModelBase)
            self.assertEqual(len(model.agent_list), 3)
            self.assertTrue(all(isinstance(agent, AgentBase) for agent in model.agent_list))
            steps = 0
            while not model.step():
                steps += 1
                self.assertLessEqual(steps, model.step_limit)
            self.assertGreater(len(env._events), 0)
            self.assertGreater(llm.calls, 0)
            self.assertEqual(llm.calls, model.llm_calls)
            self.assertLessEqual(llm.calls, 40)
            self.assertEqual(llm.embedding.calls, 0)
            self.assertEqual(env._invalid_calls, 0)
            self.assertGreaterEqual(env.get_remaining_budget(), 0)
            self.assertAlmostEqual(sum(event["cost"] for event in env._events), env._initial_budget - env.get_remaining_budget())
            self.assertTrue(math.isfinite(score_50_rounds(env)))

    def test_executor_rejects_unknown_nodes_overbudget_and_fourth_communication(self):
        model, env, _ = self.make_model()
        executor = model.executor
        for choice in ({"action": "comm", "target_node_1": 1, "prompt_id": 1},
                       {"action": "scan", "target_node_1": 999},
                       {"action": "scan", "target_node_1": True},
                       {"action": "shield", "target_node_1": 1},
                       {"action": "unrecognized", "target_node_1": 1}):
            self.assertFalse(executor.execute(choice, env.get_remaining_budget()))
        self.assertEqual(env._events, [])
        scan = {"action": "scan", "target_node_1": 1}
        self.assertFalse(executor.execute(scan, 0))
        self.assertTrue(executor.execute(scan, env.get_remaining_budget()))
        self.assertFalse(executor.execute(scan, env.get_remaining_budget()))
        for prompt_id in (True, 1.0, "1", 0, 4):
            self.assertFalse(executor.execute({"action": "comm", "target_node_1": 1,
                                               "prompt_id": prompt_id}, env.get_remaining_budget()))
        comm = {"action": "comm", "target_node_1": 1, "prompt_id": 1}
        for _ in range(3):
            self.assertTrue(executor.execute(comm, env.get_remaining_budget()))
        self.assertFalse(executor.execute(comm, env.get_remaining_budget()))
        self.assertEqual(sum(event["action"] == "comm" for event in env._events), 3)
        self.assertEqual(env._invalid_calls, 0)

    def test_missing_scan_is_blocked_and_not_repeated(self):
        model, env, _ = self.make_model()
        del env._nodes[1]
        choice = {"action": "scan", "target_node_1": 1}
        self.assertTrue(model.executor.execute(choice, 100))
        self.assertIn(1, model.blocked)
        self.assertFalse(model.executor.execute(choice, 100))
        self.assertEqual(env._invalid_calls, 1)

    def test_pair_plan_completes_second_shield(self):
        from starnet_model import ParticipantSquadModel
        env = SyntheticEnvironment(481, 4, budget=12, topology="path")
        env._edges = {(1, 2), (2, 3), (3, 4), (1, 4)}
        for n, w in ((1, -60), (2, 100), (3, -60), (4, 100)):
            env._nodes[n].update(w=w, r=1.0, persona="中立")
        people = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["person"]
        model = ParticipantSquadModel(PublicOnlyEnvironment(env), people,
                                      OfflineLLM(), node_count=4)
        for node in range(1, 5):
            self.assertTrue(model.executor.execute({"action": "scan", "target_node_1": node},
                                                   env.get_remaining_budget()))
        self.assertEqual(env.get_remaining_budget(), 10)
        self.assertEqual(model.step(), 0)
        self.assertEqual(model.history[-1]["action"], "shield")
        with patch.object(model.scout, "make_candidates",
                          side_effect=AssertionError("planned second shield was skipped")):
            self.assertEqual(model.step(), 0)
        self.assertEqual(set(env._nodes), {2, 4})
        self.assertEqual(score_50_rounds(env), 200)

    def test_llm_only_reorders_comparable_interventions(self):
        model, _, llm = self.make_model(response='{"choice": 1}')
        scan = {"action": "scan", "target_node_1": 1,
                "cost": 0.5, "gain": None, "score": 33.0}
        shield = {"action": "shield", "target_node_1": 2,
                  "cost": 5.0, "gain": 160.0, "score": 32.0}
        self.assertIs(model.commander.choose([scan, shield], 99.0), scan)
        self.assertEqual(llm.calls, 0)

        first = {"action": "comm", "target_node_1": 1,
                 "prompt_id": 1, "cost": 2.0, "gain": 20.0, "score": 10.0}
        second = {"action": "comm", "target_node_1": 2,
                  "prompt_id": 1, "cost": 2.0, "gain": 19.0, "score": 9.5}
        self.assertIs(model.commander.choose([first, second], 99.0), second)
        self.assertEqual(llm.calls, 1)

        pair = {"action": "shield", "target_node_1": 1, "pair_target_node": 3,
                "cost": 5.0, "gain": 20.0, "score": 25.0}
        alternative = {"action": "comm", "target_node_1": 2,
                       "prompt_id": 1, "cost": 2.0, "gain": 19.0, "score": 24.0}
        self.assertIs(model.commander.choose([pair, alternative], 99.0), pair)
        self.assertEqual(llm.calls, 1)

    def test_malformed_and_exceptional_llm_outputs_have_no_hidden_retries(self):
        responses = ("not JSON", '{"choice": 999}', '{"choice": true}', '[]', RuntimeError("offline failure"))
        for response in responses:
            with self.subTest(response=str(response)):
                model, env, llm = self.make_model(response=response, budget=8)
                comparable = [{"action": "comm", "target_node_1": n,
                               "prompt_id": 1, "cost": 2.0, "gain": 20.0 - n,
                               "score": 10.0 - n * 0.1} for n in (1, 2)]
                model.commander.choose(comparable, 8)
                for _ in range(model.step_limit + 1):
                    before = llm.calls
                    stopped = model.step()
                    self.assertLessEqual(llm.calls - before, 1)
                    if stopped:
                        break
                else:
                    self.fail("Model did not terminate")
                self.assertEqual(llm.calls, model.llm_calls)
                self.assertLessEqual(llm.calls, 40)
                self.assertEqual(llm.embedding.calls, 0)
                self.assertEqual(env._invalid_calls, 0)
                self.assertGreater(model.llm_failures + model.invalid_decisions, 0)

    def test_interface_errors_are_sanitized_and_not_retried_inside_casevo(self):
        for error in (TypeError("secret-like diagnostic"), AttributeError("secret-like diagnostic")):
            model, env, llm = self.make_model(response=error)
            comparable = [{"action": "comm", "target_node_1": n,
                           "prompt_id": 1, "cost": 2.0, "gain": 20.0 - n,
                           "score": 10.0 - n * 0.1} for n in (1, 2)]
            with self.assertRaisesRegex(TypeError, "Incompatible official LLM or casevo interface") as caught:
                model.commander.choose(comparable, 100)
            self.assertNotIn("secret-like diagnostic", str(caught.exception))
            self.assertEqual(llm.calls, 1)
            self.assertEqual(model.llm_calls, 1)
            self.assertEqual(env._events, [])

    def test_zip_is_reproducible_and_imports_without_source_planner(self):
        from build_submission import build
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = build(root / "one.zip"), build(root / "two.zip")
            self.assertEqual(a["sha256"], b["sha256"])
            unpacked = root / "unpacked"
            with zipfile.ZipFile(root / "one.zip") as archive:
                names = archive.namelist()
                self.assertEqual({Path(name).parts[0] for name in names}, {"starnet_model.py", "config.json", "prompt"})
                self.assertNotIn("planner.py", names)
                archive.extractall(unpacked)
            code = ("import sys;sys.path.insert(0,sys.argv[1]);import starnet_model;"
                    "from casevo import ModelBase;"
                    "assert issubclass(starnet_model.ParticipantSquadModel,ModelBase);"
                    "assert 'planner' not in sys.modules;print('isolated_import_ok')")
            result = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(unpacked)],
                                    cwd=unpacked, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("isolated_import_ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
