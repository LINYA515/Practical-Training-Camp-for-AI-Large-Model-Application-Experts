"""Observation-only planning for the SMP StarNet environment.

The numerical model is inferred from the public sandbox, not from hidden
environment state. This module performs no I/O and needs only Python's stdlib.
"""

from collections import OrderedDict
from math import ceil


class Planner:
    COSTS = {"scan": 0.5, "comm": 2.0, "cut": 3.0, "shield": 5.0}

    def __init__(self, node_count=100, prompt_values=None, diffusion_rounds=50,
                 exploration_fraction=0.2):
        self.node_count = max(0, int(node_count))
        self.prompt_values = {int(key): float(value) for key, value in
                              (prompt_values or {1: 15.0, 2: 10.0, 3: -5.0}).items()}
        self.diffusion_rounds = int(diffusion_rounds)
        self.exploration_fraction = float(exploration_fraction)
        self.responses = {}
        self.response_personas = {}
        self.lower_bounds = {}
        self._coefficient_cache = OrderedDict()
        self._initial_budget = 0.0
        self._initial_steps = 0

    def observe_communication(self, node_id, persona, prompt_id, old_w, new_w,
                              used_before=0):
        """Learn base responsiveness from a *successful* public API response.

        Saturation gives a lower bound, not an unbiased point observation.
        An existing uncensored node observation takes precedence over priors.
        """
        scale = float(self.prompt_values.get(int(prompt_id), 0.0)) * 0.5 ** used_before
        if not scale:
            return
        observed = (float(new_w) - float(old_w)) / scale
        if abs(float(new_w)) >= 100.0 - 1e-9:
            if observed >= 0:
                self.lower_bounds[node_id] = max(self.lower_bounds.get(node_id, 0), observed)
            return
        self.responses[node_id] = observed
        self.response_personas[node_id] = str(persona)

    def responsiveness(self, node_id, persona):
        if node_id in self.responses:
            return self.responses[node_id]
        # Weak SDK-derived priors: persona does not reveal the actual hidden r.
        prior = {"和平": 1.2, "暴力": 0.2, "中立": 1.0}.get(str(persona), 1.0)
        matched = [r for n, r in self.responses.items()
                   if self.response_personas.get(n) == str(persona)]
        if matched:
            prior = (prior + sum(matched)) / (1 + len(matched))
        elif self.responses:
            prior = 0.5 * prior + 0.5 * sum(self.responses.values()) / len(self.responses)
        return max(self.lower_bounds.get(node_id, float("-inf")), prior)

    def influence(self, node_ids, edges):
        """Return exact 50-round linear coefficients for the observed graph.

        If x' = D^-1(A+I)x, total final weight is c*x with
        c = ((D^-1(A+I))^T)^50 1. No equilibrium approximation is needed.
        """
        ids = frozenset(node_ids)
        clean_edges = frozenset((min(u, v), max(u, v)) for u, v in edges
                                if u != v and u in ids and v in ids)
        key = (ids, clean_edges)
        cached = self._coefficient_cache.get(key)
        if cached is not None:
            self._coefficient_cache.move_to_end(key)
            return dict(cached)
        neighbors = {n: [] for n in ids}
        for u, v in clean_edges:
            neighbors[u].append(v)
            neighbors[v].append(u)
        coefficients = {n: 1.0 for n in ids}
        for _ in range(self.diffusion_rounds):
            updated = {n: 0.0 for n in ids}
            for n, adjacent in neighbors.items():
                share = coefficients[n] / (len(adjacent) + 1)
                updated[n] += share
                for other in adjacent:
                    updated[other] += share
            coefficients = updated
        self._coefficient_cache[key] = coefficients
        if len(self._coefficient_cache) > 512:
            self._coefficient_cache.popitem(last=False)
        return dict(coefficients)

    def predict_score(self, weights, edges):
        coefficients = self.influence(weights, edges)
        return sum(coefficients[n] * float(w) for n, w in weights.items())

    def _communication(self, node_id, node, coefficient):
        left = max(0, min(3, int(node.get("comm_left", 3))))
        if not left:
            return []
        response = self.responsiveness(node_id, node.get("persona", ""))
        prompt_id, prompt_value = max(self.prompt_values.items(), key=lambda item: item[1] * response)
        headroom = max(0.0, 100.0 - float(node.get("w", 0.0)))
        options = []
        total = 0.0
        for extra in range(left):
            delta = min(headroom, max(0.0, prompt_value * response * 0.5 ** (3 - left + extra)))
            if delta <= 1e-10:
                break
            headroom -= delta
            total += coefficient * delta
            action = {"action": "comm", "target_node_1": node_id,
                      "prompt_id": int(prompt_id), "cost": 2.0,
                      "gain": options[0]["action"]["gain"] if options else coefficient * delta,
                      "reason": "Positive communication marginal; calibrated response, diminishing return and cap included."}
            options.append({"gain": total, "cost": 2.0 * (extra + 1),
                            "steps": extra + 1, "action": action})
        return options

    @staticmethod
    def _portfolio(groups, budget, steps_left):
        """Multiple-choice knapsack: communicate a node OR shield that node.

        With a step constraint, conservative normalized resource costs enforce
        both limits. This can leave slack; replanning releases it next turn.
        """
        if not groups or budget < 2 or (steps_left is not None and steps_left <= 0):
            return [], 0.0
        capacity = min(600, max(1, int(budget * 2)))
        values = [float("-inf")] * (capacity + 1)
        values[0] = 0.0
        backtrace = []
        for group in groups:
            updated = list(values)
            picks = [-1] * (capacity + 1)
            costs = []
            for option_index, option in enumerate(group):
                fraction = option["cost"] / budget
                if steps_left is not None:
                    fraction = max(fraction, option["steps"] / max(1, steps_left))
                cost = max(1, int(ceil(fraction * capacity - 1e-9)))
                costs.append(cost)
                for spent in range(cost, capacity + 1):
                    candidate = values[spent - cost] + option["gain"]
                    if candidate > updated[spent] + 1e-10:
                        updated[spent] = candidate
                        picks[spent] = option_index
            values = updated
            backtrace.append((picks, costs))
        spent = max(range(capacity + 1), key=lambda i: values[i])
        best_value = values[spent]
        selected = []
        for group, (picks, costs) in zip(reversed(groups), reversed(backtrace)):
            option_index = picks[spent]
            if option_index >= 0:
                selected.append(group[option_index])
                spent -= costs[option_index]
        return selected, best_value

    def candidates(self, nodes, edges, blocked, budget, limit=8,
                   node_count=None, steps_left=None):
        """Rank valid candidate dicts; all state comes from caller observations.

        ``edges`` is authoritative after cuts. Unknown edge endpoints are
        imputed with the observed mean, explicitly making these estimates.
        """
        budget = max(0.0, float(budget))
        stop = {"action": "stop", "cost": 0.0, "gain": 0.0, "score": 0.0,
                "reason": "No affordable positive action remains, or reserve the remaining budget."}
        if budget < 0.5 or (steps_left is not None and steps_left <= 0):
            return [stop]
        self._initial_budget = max(self._initial_budget, budget)
        if steps_left is not None:
            self._initial_steps = max(self._initial_steps, int(steps_left))
        node_count = self.node_count if node_count is None else max(0, int(node_count))
        blocked = set(blocked)
        known = {n: data for n, data in nodes.items()
                 if n not in blocked and 1 <= n <= node_count}
        edges = {(min(u, v), max(u, v)) for u, v in edges
                 if u != v and u not in blocked and v not in blocked
                 and 1 <= u <= node_count and 1 <= v <= node_count}
        graph_ids = set(known)
        for u, v in edges:
            graph_ids.update((u, v))
        mean_weight = sum(float(v.get("w", 0.0)) for v in known.values()) / max(1, len(known))
        weights = {n: float(known[n].get("w", 0.0)) if n in known else mean_weight for n in graph_ids}
        adjacency = {n: set() for n in graph_ids}
        for u, v in edges:
            adjacency[u].add(v)
            adjacency[v].add(u)

        explored = set(known) | blocked
        frontier = graph_ids - explored
        # IDs supply only the documented search space, never response priors.
        unseen = frontier or (set(range(1, node_count + 1)) - explored)
        scan = None
        if unseen and budget >= 2.5 and (steps_left is None or steps_left >= 2):
            def scan_priority(n):
                adjacent = adjacency.get(n, ())
                return (len(adjacent), sum(abs(weights.get(v, 0.0)) for v in adjacent), -n)
            target = max(unseen, key=scan_priority)
            quota = min(node_count, max(1, int(self._initial_budget * self.exploration_fraction / 0.5)))
            if self._initial_steps:
                quota = min(quota, max(1, int(self._initial_steps * 0.5)))
            enough_reserve = budget >= 4.5 and (steps_left is None or steps_left >= 3)
            scan = {"action": "scan", "target_node_1": target,
                    "cost": 0.5, "gain": None, "score": 1.0,
                    "reason": "Reveal a frontier node within the reserved exploration budget and step quota."}
            if len(explored) < quota and enough_reserve:
                # Commander always executes required exploration, so defer
                # intervention planning until its candidates can be used.
                return [scan, stop]

        coefficients = self.influence(graph_ids, edges)
        baseline = sum(coefficients[n] * weights[n] for n in graph_ids)
        groups, actions, shield_gains, shield_confidence = [], [], {}, {}
        for node_id, node in known.items():
            choices = self._communication(node_id, node, coefficients[node_id])
            if choices and budget >= 2:
                actions.append(dict(choices[0]["action"]))
            if budget >= 5:
                surviving = {n: w for n, w in weights.items() if n != node_id}
                gain = self.predict_score(surviving, edges) - baseline
                unknown_neighbors = sum(n not in known for n in adjacency[node_id])
                # Destructive actions are discounted if their neighborhood is uncertain.
                confidence = 1.0 - 0.3 * unknown_neighbors / max(1, len(adjacency[node_id]))
                gain *= confidence
                shield_gains[node_id] = gain
                shield_confidence[node_id] = confidence
                if gain > 1e-9:
                    shield = {"action": "shield", "target_node_1": node_id,
                              "cost": 5.0, "gain": gain,
                              "reason": "Recomputed diffusion gains exceed removal of the node's own contribution."}
                    choices.append({"gain": gain, "cost": 5.0, "steps": 1, "action": shield})
                    actions.append(dict(shield))
            if choices:
                groups.append(choices)

        selected, portfolio_gain = self._portfolio(groups, budget, steps_left)
        planned_shields = {p["action"]["target_node_1"] for p in selected
                           if p["action"]["action"] == "shield"}
        if len(planned_shields) >= 2:
            # Single removals are not additive; compare alternatives against
            # this plan's joint topology, including its communication gains.
            surviving = {n: w for n, w in weights.items() if n not in planned_shields}
            revised = self.influence(surviving, edges)
            joint_gain = sum(revised[n] * w for n, w in surviving.items()) - baseline
            communication_gain = sum(revised[p["action"]["target_node_1"]] * p["gain"]
                                     / coefficients[p["action"]["target_node_1"]]
                                     for p in selected if p["action"]["action"] == "comm")
            portfolio_gain = max(0.0, joint_gain + communication_gain)
        selected_keys = {(p["action"]["action"], p["action"]["target_node_1"]) for p in selected}
        best_rate = max((a["gain"] / a["cost"] for a in actions), default=0.0)
        for action in actions:
            rate = action["gain"] / action["cost"]
            in_plan = (action["action"], action["target_node_1"]) in selected_keys
            action["score"] = rate + (best_rate + 1e-6 if in_plan else 0.0)
            action["in_budget_plan"] = in_plan

        if budget >= 3:
            # Evaluate cuts by complete topology, not by endpoint signs. They
            # can destroy favorable influence even next to a negative node.
            cut_actions = []
            for u, v in edges:
                if u not in known or v not in known:
                    continue
                revised_edges = edges - {(u, v)}
                gain = self.predict_score(weights, revised_edges) - baseline
                if gain > 1e-9:
                    cut_actions.append({"action": "cut", "target_node_1": u,
                                        "target_node_2": v, "cost": 3.0, "gain": gain,
                                        "reason": "Positive whole-graph diffusion marginal after removing this edge."})
            # A communication-only lookahead includes the cut's effect on future
            # influence. It also avoids planning to cut and then shield an endpoint.
            communication_groups = [[p for p in group if p["action"]["action"] == "comm"] for group in groups]
            communication_groups = [group for group in communication_groups if group]
            _, comm_value = self._portfolio(communication_groups, budget, steps_left)
            for action in sorted(cut_actions, key=lambda a: a["gain"] / a["cost"], reverse=True)[:6]:
                pair = (action["target_node_1"], action["target_node_2"])
                revised = self.influence(graph_ids, edges - {pair})
                remaining_groups = [self._communication(n, node, revised[n]) for n, node in known.items()]
                remaining_groups = [group for group in remaining_groups if group]
                next_steps = None if steps_left is None else steps_left - 1
                _, remaining = self._portfolio(remaining_groups, budget - 3, next_steps)
                advantage = action["gain"] + remaining - comm_value
                action["score"] = action["gain"] / 3
                # A cut must also compete with the stronger shield/comm portfolio.
                if advantage > 1e-9 and action["gain"] + remaining >= portfolio_gain - 1e-9:
                    action["score"] += best_rate + 1e-6
                actions.append(action)

        if budget >= 10 and (steps_left is None or steps_left >= 2):
            # Two shields can be worth far more than their separate gains:
            # removing the first node changes the diffusion after removing the second.
            first_shields = sorted((a for a in actions if a["action"] == "shield"),
                                   key=lambda a: a["gain"], reverse=True)[:6]
            second_nodes = sorted(shield_gains, key=shield_gains.get, reverse=True)[:10]
            seen_pairs = set()
            best_pair_value, preferred, follow_up = portfolio_gain, None, None
            for first in first_shields:
                for second in second_nodes:
                    pair = frozenset((first["target_node_1"], second))
                    if len(pair) != 2 or pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    surviving = {n: w for n, w in weights.items() if n not in pair}
                    revised = self.influence(surviving, edges)
                    pair_gain = (sum(revised[n] * surviving[n] for n in surviving) - baseline)
                    pair_gain *= shield_confidence[first["target_node_1"]] * shield_confidence[second]
                    remaining_groups = [self._communication(n, node, revised[n])
                                        for n, node in known.items() if n not in pair]
                    remaining_groups = [group for group in remaining_groups if group]
                    next_steps = None if steps_left is None else steps_left - 2
                    _, remaining_gain = self._portfolio(remaining_groups, budget - 10, next_steps)
                    pair_value = pair_gain + remaining_gain
                    if pair_value > best_pair_value + 1e-9:
                        best_pair_value, preferred, follow_up = pair_value, first, second
            if preferred is not None:
                preferred["score"] = max(a["score"] for a in actions) + 1 + (best_pair_value - portfolio_gain) / budget
                preferred["reason"] = "Two-shield lookahead improves the whole-graph budget plan."
                preferred["pair_target_node"] = follow_up

        if scan is not None:
            scan["score"] = 0.1 * best_rate if actions else 1.0
            actions.append(scan)

        actions.sort(key=lambda a: (a["score"], a["gain"] or 0.0), reverse=True)
        return actions[:max(1, int(limit) - 1)] + [stop]
