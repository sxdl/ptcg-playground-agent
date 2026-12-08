"""Policy-guided, multi-observer information-set tree search for CG."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

from .ismcts_belief import RootWorlds
from cg import api


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 64
    depth: int = 48
    rollout_depth: int = 384
    exploration: float = 1.5
    temperature_turns: int = 12
    noise: float = 0.25


@dataclass
class Edge:
    trials: int = 0
    visits: int = 0
    total: float = 0.0


@dataclass
class Decision:
    options: int
    minimum: int
    maximum: int
    logits: list[float]
    branches: dict = field(default_factory=dict)

    @classmethod
    def from_observation(cls, obs, logits):
        select = obs["select"]
        return cls(len(select["option"]), select["minCount"], select["maxCount"], list(logits))

    def choices(self, prefix):
        if len(prefix) == self.maximum:
            return []
        moves = [i for i in range(self.options) if i not in prefix]
        if len(prefix) >= self.minimum:
            moves.append(self.options)  # stop choosing and commit the engine action
        return moves

    def priors(self, moves):
        logits = [self.logits[i] if i < self.options else 0.0 for i in moves]
        maximum = max(logits)
        weights = [math.exp(value - maximum) for value in logits]
        total = sum(weights)
        return [weight / total for weight in weights]

    def edges(self, prefix, rng, noise):
        if prefix not in self.branches:
            moves = self.choices(prefix)
            priors = self.priors(moves)
            if noise and len(moves) > 1:
                random_weights = [rng.gammavariate(0.3, 1.0) for _ in moves]
                total = sum(random_weights)
                priors = [(1 - noise) * p + noise * w / total for p, w in zip(priors, random_weights)]
            self.branches[prefix] = {i: (Edge(), p) for i, p in zip(moves, priors)}
        return self.branches[prefix]

    def complete(self, choose):
        prefix = ()
        while len(prefix) < self.maximum:
            move = choose(prefix)
            if move == self.options:
                break
            prefix += (move,)
        return list(prefix)


def observation_dict(state):
    return asdict(state.observation)


def visible_view(obs):
    """Project an engine observation to the actor's observable information."""
    current = obs["current"]
    actor = current["yourIndex"]
    players = [dict(player) for player in current["players"]]
    players[1 - actor].pop("hand", None)
    logs = [log for log in obs.get("logs", ())
            if not (log["type"] == api.LogType.DRAW and log.get("playerIndex") != actor)]
    return {"current": {**current, "players": players}, "select": obs["select"], "logs": logs}


def semantic_view(value):
    if isinstance(value, dict):
        return {k: semantic_view(v) for k, v in value.items()
                if v is not None and not k.startswith("serial")}
    if isinstance(value, (list, tuple)):
        return [semantic_view(item) for item in value]
    return value


def information_key(obs, history=b""):
    encoded = json.dumps(semantic_view(visible_view(obs)), sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(history + encoded.encode(), digest_size=16).digest()


def remember_action(history, action):
    return hashlib.blake2b(history + json.dumps(action).encode(), digest_size=16).digest()


def terminal(obs):
    result = obs["current"]["result"]
    return result if result in (0, 1, 2) else None


def game_value(winner, seat):
    return 0.0 if winner == 2 else 1.0 if winner == seat else -1.0


def uniform_action(obs, rng):
    select = obs["select"]
    count = rng.randint(select["minCount"], select["maxCount"])
    return rng.sample(range(len(select["option"])), count)


@dataclass
class SearchResult:
    action: list[int]
    targets: list
    visits: int
    worlds: int = 0
    rejected_worlds: int = 0


class Search:
    def __init__(self, beliefs, evaluate, rng, config: SearchConfig):
        self.beliefs, self.evaluate, self.rng, self.config = beliefs, evaluate, rng, config

    def _decision(self, obs, cold):
        logits = [0.0] * len(obs["select"]["option"]) if cold else self.evaluate(visible_view(obs))[0]
        return Decision.from_observation(obs, logits)

    def choose(self, obs, own_deck, knowledge, *, cold=False, training=True, history=b""):
        select = obs["select"]
        if select["maxCount"] == 0:
            return SearchResult([], [], 0)
        if len(select["option"]) == select["minCount"] == 1:
            return SearchResult([0], [], 0)

        actor = obs["current"]["yourIndex"]
        root = self._decision(obs, cold)
        root_options = semantic_view(select["option"])
        raw = api.to_observation_class(obs)
        worlds = RootWorlds(obs, own_deck, knowledge, self.beliefs)
        explored = {}
        visits = accepted = rejected = 0
        for _ in range(self.config.simulations):
            sample = worlds.sample(self.rng)
            if sample is None:
                rejected += 1
                continue
            try:
                try:
                    state = api.search_begin(raw, *sample)
                except ValueError as exc:
                    if str(exc) not in ("Invalid Card ID.", "Active card must be the ID of a Pokémon card."):
                        raise
                    rejected += 1
                    continue
                simulated = observation_dict(state)
                if (not simulated["select"] or simulated["current"]["yourIndex"] != actor
                        or semantic_view(simulated["select"]["option"]) != root_options):
                    rejected += 1
                    continue
                accepted += 1
                histories = [b"", b""]
                histories[actor] = history
                visits += self._simulate(state, simulated, root, explored, actor, histories, cold, training)
            finally:
                api.search_end()

        targets = []

        def choose_root(prefix):
            edges = root.edges(prefix, self.rng, self.config.noise if training else 0.0)
            moves = list(edges)
            counts = [edges[i][0].visits for i in moves]
            if any(counts):
                if len(moves) > 1:
                    targets.append((prefix, tuple(zip(moves, counts))))
                if training and obs["current"]["turn"] <= self.config.temperature_turns:
                    return self.rng.choices(moves, weights=counts)[0]
                return max(moves, key=lambda i: (edges[i][0].visits, edges[i][0].total, edges[i][1]))
            return self.rng.choices(moves, weights=[prior for _, prior in edges.values()])[0]

        return SearchResult(root.complete(choose_root), targets, visits, accepted, rejected)

    def _simulate(self, state, obs, root, tree, root_actor, histories, cold, training):
        path = []
        node = root
        root_turn = obs["current"]["turn"]
        for depth in range(self.config.depth):
            actor = obs["current"]["yourIndex"]
            histories[actor] = information_key(obs, histories[actor])
            if depth:
                key = histories[actor]
                node = tree.get(key)
                if node is None:
                    node = tree[key] = self._decision(obs, cold)
                    if actor == root_actor:
                        break

            def choose(prefix):
                noise = self.config.noise if training and depth == 0 else 0.0
                edges = node.edges(prefix, self.rng, noise)
                scale = self.config.exploration * math.sqrt(1 + sum(edge.trials for edge, _ in edges.values()))
                def score(move):
                    edge, prior = edges[move]
                    value = edge.total / edge.visits if edge.visits else 0.0
                    return value + scale * prior / (1 + edge.trials)
                move = max(edges, key=score)
                edge = edges[move][0]
                edge.trials += 1
                path.append((edge, actor))
                return move

            action = node.complete(choose)
            histories[actor] = remember_action(histories[actor], action)
            state, obs = self._step(state, action)
            if terminal(obs) is not None or not obs["select"]:
                break

        value = self._leaf_value(state, obs, root_actor, root_turn, cold)
        if value is None:
            return 0
        for edge, actor in path:
            edge.visits += 1
            edge.total += value if actor == root_actor else -value
        return 1

    @staticmethod
    def _step(state, action):
        child = api.search_step(state.searchId, action)
        api.search_release(state.searchId)
        return child, observation_dict(child)

    def _leaf_value(self, state, obs, root_actor, root_turn, cold):
        for ply in range(self.config.rollout_depth + 1):
            winner = terminal(obs)
            if winner is not None:
                return game_value(winner, root_actor)
            if not obs["select"]:
                return None
            actor = obs["current"]["yourIndex"]
            if not cold:
                logits, value = self.evaluate(visible_view(obs))
                current = obs["current"]
                # Evaluate from the root viewpoint on its next turn. This
                # avoids negating a critic conditioned on the other hand and
                # comparing ending a turn with making one more in-turn play.
                turn_owner = current["firstPlayer"] ^ (1 - current["turn"] % 2)
                if actor == root_actor == turn_owner and current["turn"] > root_turn:
                    return value
            if ply == self.config.rollout_depth:
                return None
            if cold:
                action = uniform_action(obs, self.rng)
            else:
                decision = Decision.from_observation(obs, logits)
                def choose(prefix):
                    moves = decision.choices(prefix)
                    return self.rng.choices(moves, weights=decision.priors(moves))[0]
                action = decision.complete(choose)
            state, obs = self._step(state, action)
