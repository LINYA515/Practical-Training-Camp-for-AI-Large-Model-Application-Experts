import importlib.util
import pathlib
import unittest
from unittest.mock import patch


_SPEC = importlib.util.spec_from_file_location("starnet_planner_test", pathlib.Path(__file__).parents[1] / "planner.py")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
Planner = _MODULE.Planner


def public_node(w, persona="中立", left=3, neighbors=()):
    return {"w": w, "persona": persona, "comm_left": left, "neighbors": list(neighbors)}


class PlannerTests(unittest.TestCase):
    def test_required_scan_skips_unused_intervention_planning(self):
        planner = Planner(50)
        nodes = {1: public_node(-90), 2: public_node(50)}
        edges = {(1, 3), (2, 3), (2, 4)}
        with patch.object(planner, "influence", side_effect=AssertionError("unused intervention work")):
            choice = planner.candidates(nodes, edges, set(), 100, steps_left=119)[0]
        self.assertEqual((choice["action"], choice["target_node_1"]), ("scan", 3))

    def test_scan_respects_intervention_budget_and_step_reserve(self):
        nodes = {1: public_node(-60)}
        for budget, steps in ((4, 119), (100, 2)):
            with self.subTest(budget=budget, steps=steps):
                choice = Planner(50).candidates(nodes, {(1, 2)}, set(), budget, steps_left=steps)[0]
                self.assertNotEqual(choice["action"], "scan")

    def test_linear_coefficients_match_direct_diffusion(self):
        weights = {i: (-100 if i == 1 else 10) for i in range(1, 31)}
        edges = {(i, i + 1) for i in range(1, 30)}
        neighbors = {i: {i} for i in weights}
        for u, v in edges:
            neighbors[u].add(v)
            neighbors[v].add(u)
        direct = dict(weights)
        for _ in range(50):
            direct = {i: sum(direct[j] for j in ns) / len(ns) for i, ns in neighbors.items()}
        planner = Planner(30)
        self.assertAlmostEqual(planner.predict_score(weights, edges), sum(direct.values()), places=10)
        self.assertAlmostEqual(planner.predict_score(weights, edges), 223.30395548639308, places=9)
        self.assertAlmostEqual(sum(planner.influence(weights, edges).values()), 30, places=10)

    def test_cut_can_reduce_total_despite_negative_endpoint(self):
        planner = Planner(3)
        nodes = {1: public_node(-60, left=0), 2: public_node(20, left=0), 3: public_node(20, left=0)}
        candidates = planner.candidates(nodes, {(1, 2), (2, 3)}, set(), 5)
        self.assertEqual(candidates[0]["action"], "shield")
        self.assertEqual(candidates[0]["target_node_1"], 1)
        self.assertFalse(any(a["action"] == "cut" and {a["target_node_1"], a["target_node_2"]} == {1, 2} for a in candidates))

    def test_two_shields_can_outperform_individual_gains(self):
        planner = Planner(4)
        nodes = {1: public_node(-60), 2: public_node(100),
                 3: public_node(-60), 4: public_node(100)}
        edges = {(1, 2), (2, 3), (3, 4), (1, 4)}
        first = planner.candidates(nodes, edges, set(), 10, steps_left=20)[0]
        self.assertEqual(first["action"], "shield")
        self.assertIn(first["target_node_1"], {1, 3})
        self.assertEqual({first["target_node_1"], first["pair_target_node"]}, {1, 3})
        removed = first["target_node_1"]
        remaining = {n: data for n, data in nodes.items() if n != removed}
        second = planner.candidates(remaining, {e for e in edges if removed not in e},
                                    {removed}, 5, steps_left=19)[0]
        self.assertEqual(second["action"], "shield")
        self.assertEqual({removed, second["target_node_1"]}, {1, 3})

    def test_joint_shield_gain_is_not_sum_of_single_removals(self):
        planner = Planner(4)
        nodes = {1: public_node(-60, left=0), 2: public_node(-70, left=0),
                 3: public_node(-100, left=0), 4: public_node(80, left=0)}
        edges = {(1, 3), (2, 4), (3, 4)}
        first = planner.candidates(nodes, edges, set(), 10, steps_left=2)[0]
        self.assertEqual(first["action"], "shield")
        self.assertEqual({first["target_node_1"], first.get("pair_target_node")}, {2, 3})
        survivors = {n: data["w"] for n, data in nodes.items() if n not in {2, 3}}
        self.assertAlmostEqual(planner.predict_score(survivors, edges), 20.0)

    def test_response_learning_and_saturation(self):
        planner = Planner(1)
        planner.observe_communication(1, "invented persona", 1, 0, 30, used_before=0)
        self.assertAlmostEqual(planner.responsiveness(1, "invented persona"), 2)
        options = planner._communication(1, public_node(30, "invented persona", left=2), 1)
        self.assertAlmostEqual(options[0]["gain"], 15)
        self.assertAlmostEqual(options[1]["gain"], 22.5)
        planner.observe_communication(2, "invented persona", 1, 99, 100, used_before=0)
        self.assertNotIn(2, planner.responses)
        self.assertGreater(planner.responsiveness(2, "invented persona"), 1)
        self.assertEqual(planner._communication(1, public_node(100), 1), [])

    def test_public_json_prompt_keys_are_normalized(self):
        planner = Planner(1, prompt_values={"1": 15, "2": 10, "3": -5})
        planner.observe_communication(1, "中立", 1, 0, 30)
        self.assertEqual(planner.responsiveness(1, "中立"), 2)

    def test_portfolio_respects_budget_steps_and_node_exclusion(self):
        groups = [
            [{"gain": 20, "cost": 2, "steps": 1, "action": {"action": "comm", "target_node_1": 1}},
             {"gain": 35, "cost": 4, "steps": 2, "action": {"action": "comm", "target_node_1": 1}},
             {"gain": 40, "cost": 5, "steps": 1, "action": {"action": "shield", "target_node_1": 1}}],
            [{"gain": 15, "cost": 2, "steps": 1, "action": {"action": "comm", "target_node_1": 2}}],
        ]
        plan, gain = Planner._portfolio(groups, 6, 2)
        self.assertLessEqual(sum(a["cost"] for a in plan), 6)
        self.assertLessEqual(sum(a["steps"] for a in plan), 2)
        self.assertEqual(len({a["action"]["target_node_1"] for a in plan}), len(plan))
        self.assertGreaterEqual(gain, 35)
        self.assertEqual(Planner._portfolio(groups, 20, 0), ([], 0.0))

    def test_no_unaffordable_or_blocked_action(self):
        planner = Planner(4)
        nodes = {1: public_node(-40), 2: public_node(10)}
        candidates = planner.candidates(nodes, {(1, 2), (2, 3)}, {3}, 2)
        for action in candidates:
            self.assertLessEqual(action["cost"], 2)
            self.assertNotEqual(action.get("target_node_1"), 3)
            self.assertNotEqual(action.get("target_node_2"), 3)
        self.assertEqual(candidates[-1]["action"], "stop")

    def test_node_labels_do_not_change_numerical_gain(self):
        planner = Planner(3)
        first = {1: public_node(-70, left=0), 2: public_node(30, left=0), 3: public_node(20, left=0)}
        second = {3: first[1], 1: first[2], 2: first[3]}
        a = planner.candidates(first, {(1, 2), (1, 3)}, set(), 5)[0]
        b = planner.candidates(second, {(3, 1), (3, 2)}, set(), 5)[0]
        self.assertEqual(a["action"], b["action"])
        self.assertEqual(b["target_node_1"], 3)
        self.assertAlmostEqual(a["gain"], b["gain"])

    def test_out_of_range_nodes_are_never_proposed(self):
        planner = Planner(3)
        candidates = planner.candidates({1: public_node(10), 0: public_node(-90)}, {(1, 0), (1, 99)}, set(), 20)
        for action in candidates:
            for field in ("target_node_1", "target_node_2"):
                if field in action:
                    self.assertIn(action[field], range(1, 4))


if __name__ == "__main__":
    unittest.main()
