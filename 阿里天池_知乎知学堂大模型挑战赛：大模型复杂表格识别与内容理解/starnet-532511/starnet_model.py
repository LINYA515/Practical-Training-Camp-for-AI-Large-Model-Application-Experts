"""Casevo agents for Tianchi 532511; observe only the documented environment API."""

import json
import math
from pathlib import Path

import networkx as nx

try:
    from agent_mesa import AgentBase, JsonStep, ModelBase
except ModuleNotFoundError as exc:
    if exc.name != "agent_mesa":
        raise
    from casevo import AgentBase, JsonStep, ModelBase

from planner import Planner


class BoundedDecisionStep(JsonStep):
    """One actual LLM call, including on malformed output; no hidden chain retries."""

    def action(self, data, agent=None, model=None):
        model.llm_calls += 1
        try:
            return self.prompt.send_prompt(data, agent, model)
        except (AttributeError, TypeError) as exc:
            # Raise outside ThoughtChain, whose built-in retry loop would
            # otherwise repeat a broken interface three times.
            model.interface_error = type(exc).__name__
            return "{}"
        except Exception as exc:
            model.llm_failures += 1
            model.llm_error_types.append(type(exc).__name__)
            return "{}"

    def after_process(self, data, response, agent=None, model=None):
        try:
            text = str(response)
            start, end = text.index("{"), text.rindex("}") + 1
            decision = json.loads(text[start:end])
            if not isinstance(decision, dict):
                decision = {}
        except (ValueError, TypeError):
            model.invalid_decisions += 1
            decision = {}
        return {"json": decision}


class ScoutAgent(AgentBase):
    def make_candidates(self, budget):
        model = self.model
        return model.planner.candidates(
            model.nodes, model.edges, model.blocked, budget, limit=8,
            steps_left=model.step_limit - model.schedule.time
        )


class CommanderAgent(AgentBase):
    def __init__(self, unique_id, model, description, context):
        super().__init__(unique_id, model, description, context)
        self.setup_chain({"decide": [BoundedDecisionStep(
            0, model.prompt_factory.get_template("commander.txt")
        )]})

    def choose(self, candidates, budget):
        model = self.model
        best = candidates[0]
        # Preserve graph-planned scans and structural sequences. LLM alternatives
        # must have comparable actual gain per budget, not just priority bonuses.
        if best["action"] in ("scan", "cut", "stop") or best.get("pair_target_node") is not None:
            return best
        best_rate = best["gain"] / best["cost"]
        choices = [best]
        for candidate in candidates[1:]:
            if candidate["action"] in ("scan", "cut", "stop"):
                continue
            if (candidate.get("score", 0) >= best.get("score", 0) * 0.90
                    and candidate["gain"] / candidate["cost"] >= best_rate * 0.90):
                choices.append(candidate)
        if len(choices) == 1:
            return best
        should_consult = (model.llm_calls == 0 or
                          model.schedule.time - model.last_consult >= 6 or
                          best["action"] == "shield" and model.last_action != "shield")
        if (not should_consult or model.llm_calls >= model.call_limit
                or model.llm_failures >= 2):
            return best
        model.last_consult = model.schedule.time
        payload = {
            "budget": budget, "known": len(model.nodes),
            "node_count": model.node_count,
            "candidates": json.dumps(choices, ensure_ascii=False),
            "recent": json.dumps(model.history[-4:], ensure_ascii=False),
        }
        chain = self.chains["decide"]
        chain.set_input(payload)
        chain.run_step()
        if model.interface_error:
            raise TypeError("Incompatible official LLM or casevo interface: "
                            + model.interface_error)
        decision = chain.get_output()["json"]
        index = decision.get("choice")
        if type(index) is int and 0 <= index < len(choices):
            return choices[index]
        model.invalid_decisions += 1
        return best


class ExecutorAgent(AgentBase):
    def execute(self, choice, budget):
        model = self.model
        action = choice["action"]
        node = choice.get("target_node_1")
        other = choice.get("target_node_2")
        costs = {"scan": 0.5, "comm": 2.0, "cut": 3.0, "shield": 5.0}
        if action not in costs or budget < costs[action]:
            return False
        if type(node) is not int or not 1 <= node <= model.node_count:
            return False
        if node in model.blocked:
            return False
        if action == "scan":
            if node in model.nodes:
                return False
            result = model.env.scan_node(node)
            if result is None:
                model.blocked.add(node)
                return True
            w = float(result["w"])
            if not math.isfinite(w):
                raise ValueError("Non-finite observed node weight")
            neighbors = {int(n) for n in result["neighbors"]
                         if int(n) != node and int(n) not in model.blocked}
            model.nodes[node] = {
                "w": w, "persona": str(result["persona"]),
                "comm_left": int(result.get("comm_left", 3)),
                "neighbors": neighbors,
            }
            for neighbor in neighbors:
                model.edges.add(tuple(sorted((node, neighbor))))
            return True
        if node not in model.nodes:
            return False
        if action == "comm":
            record = model.nodes[node]
            prompt_id = choice.get("prompt_id")
            if type(prompt_id) is not int or prompt_id not in (1, 2, 3) or record["comm_left"] <= 0:
                return False
            result = model.env.communicate(node, prompt_id)
            if not isinstance(result, dict) or result.get("status") != "success":
                if isinstance(result, dict) and result.get("status") == "max_comm_reached":
                    record["comm_left"] = 0
                return False
            new_w = float(result["new_w"])
            if not math.isfinite(new_w):
                raise ValueError("Non-finite communication result")
            model.planner.observe_communication(
                node, record["persona"], prompt_id,
                record["w"], new_w, used_before=3 - record["comm_left"]
            )
            record["w"] = new_w
            record["comm_left"] = max(0, record["comm_left"] - 1)
            return True
        if action == "cut":
            if type(other) is not int or other not in model.nodes or node == other:
                return False
            edge = tuple(sorted((node, other)))
            if edge not in model.edges or not model.env.cut_link(node, other):
                return False
            model.edges.discard(edge)
            model.nodes[node]["neighbors"].discard(other)
            model.nodes[other]["neighbors"].discard(node)
            return True
        if not model.env.shield_node(node):
            return False
        model.nodes.pop(node)
        model.blocked.add(node)
        model.edges = {edge for edge in model.edges if node not in edge}
        for record in model.nodes.values():
            record["neighbors"].discard(node)
        return True


class ParticipantSquadModel(ModelBase):
    def __init__(self, host_env, person_list, llm, node_count=None):
        graph = nx.Graph([(0, 1), (0, 2)])
        # Both public package names share this constructor. Keep the supplied
        # LLM unchanged and let casevo own the agents, prompt factory and chains.
        super().__init__(graph, llm, prompt_path=str(Path(__file__).parent / "prompt"))
        self.env = host_env
        initial_budget = float(host_env.get_remaining_budget())
        self.node_count = node_count or (100 if initial_budget > 100 else 50)
        self.step_limit = 249 if self.node_count > 50 else 119
        self.call_limit = 40
        self.nodes, self.edges, self.blocked = {}, set(), set()
        self.planner = Planner(node_count=self.node_count)
        self.history = []
        self.llm_calls = self.llm_failures = self.invalid_decisions = 0
        self.llm_error_types = []
        self.interface_error = None
        self.last_consult, self.last_action = -100, None
        self.pending_shield = None
        self.failed_actions = 0
        self.scout = ScoutAgent(0, self, person_list[0], None)
        self.commander = CommanderAgent(1, self, person_list[1], None)
        self.executor = ExecutorAgent(2, self, person_list[2], None)
        for index, agent in enumerate((self.scout, self.commander, self.executor)):
            self.add_agent(agent, index)

    def step(self):
        budget = float(self.env.get_remaining_budget())
        if budget < 0.5 or self.schedule.time >= self.step_limit or self.failed_actions >= 2:
            return 1
        follow_up = self.pending_shield
        self.pending_shield = None
        if follow_up in self.nodes and budget >= 5:
            choice = {"action": "shield", "target_node_1": follow_up}
        else:
            choices = self.scout.make_candidates(budget)
            choice = self.commander.choose(choices, budget)
        if choice["action"] == "stop":
            return 1
        success = self.executor.execute(choice, budget)
        if success and choice.get("pair_target_node") in self.nodes:
            self.pending_shield = choice["pair_target_node"]
        self.failed_actions = 0 if success else self.failed_actions + 1
        self.last_action = choice["action"]
        self.history.append({"action": choice["action"],
                             "node": choice.get("target_node_1"), "success": success})
        self.schedule.time += 1
        return 0
