"""Complete-game self-play for Stage 1 search training."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch

from .decks import sample_stage1_pair
from .encode import encode_decision
from .envs.cg_env import CGGame
from .ismcts import (Decision, Search, SearchConfig, game_value, information_key, remember_action, terminal,
                     uniform_action, visible_view)
from .ismcts_belief import DeckBeliefs, Knowledge
from .model import PolicyValueNet


@dataclass(frozen=True)
class SelfPlayConfig:
    deck_mode: str
    max_decisions: int
    search: SearchConfig
    arena_opponent: str | None = None


class SelfPlay:
    def __init__(self, model, pool, config):
        self.model, self.pool, self.config = model, pool, config
        self.beliefs = DeckBeliefs(pool)
        self.arena_model = None

    @torch.inference_mode()
    def evaluate(self, obs):
        return self.predict(self.model, obs)

    @staticmethod
    @torch.inference_mode()
    def predict(model, obs):
        features = encode_decision(obs)
        inputs = PolicyValueNet.collate_inputs([features])
        logits, value, _ = model(inputs)
        return logits[0, :int(features["n_opt"])].tolist(), value.item()

    def arena_action(self, obs, rng):
        if self.config.arena_opponent is None:
            return uniform_action(obs, rng)
        if self.arena_model is None:
            self.arena_model = PolicyValueNet().eval()
            saved = torch.load(self.config.arena_opponent, map_location="cpu", weights_only=True)
            self.arena_model.load_state_dict(saved["model"])
        logits, _ = self.predict(self.arena_model, visible_view(obs))
        decision = Decision.from_observation(obs, logits)
        return decision.complete(lambda prefix: max(decision.choices(prefix),
                                                    key=lambda move: logits[move] if move < len(logits) else 0))

    def decks(self, rng):
        return sample_stage1_pair(self.pool, rng, self.config.deck_mode)

    def start(self, rng):
        # All bundled pool entries are legal. Randomly constructed decks may
        # still be rejected by the engine's full legality checks.
        attempts = 30 if self.config.deck_mode == "random" else 1
        for _ in range(attempts):
            decks = self.decks(rng)
            game = CGGame(*decks, max_decisions=self.config.max_decisions)
            try:
                return game, game.reset(), decks
            except RuntimeError:
                game.close()
                if self.config.deck_mode != "random":
                    raise
        raise RuntimeError("engine rejected 30 randomly constructed matchups")

    def play(self, task):
        seed, cold, arena_seat = task
        rng = random.Random(seed)
        search = Search(self.beliefs, self.evaluate, rng, self.config.search)
        knowledge = [Knowledge(), Knowledge()]
        history = [b"", b""]
        samples, stats = [], Counter()
        game, obs, decks = self.start(rng)
        try:
            while obs["select"] and terminal(obs) is None:
                seat = obs["current"]["yourIndex"]
                knowledge[seat].observe(obs)
                if arena_seat is not None and seat != arena_seat:
                    action = self.arena_action(obs, rng)
                else:
                    decision = search.choose(obs, decks[seat], knowledge[seat], cold=cold,
                                             training=arena_seat is None, history=history[seat])
                    action = decision.action
                    stats.update(search_visits=decision.visits, search_worlds=decision.worlds,
                                 rejected_worlds=decision.rejected_worlds)
                    stats["fallback_decisions"] += bool(decision.worlds + decision.rejected_worlds and not decision.visits)
                    if arena_seat is None:
                        samples.append(dict(features=encode_decision(visible_view(obs)),
                                            policy=decision.targets, seat=seat))
                knowledge[seat].played(obs, action)
                history[seat] = remember_action(information_key(obs, history[seat]), action)
                result = game.step(action)
                obs = result.obs
                if result.done:
                    break
            winner = terminal(obs)
            stats["decisions"] = game._decisions
            if winner is None:
                stats["stalls" if game._decisions >= game.max_decisions else "unresolved"] += 1
                return [], stats
            stats["completed"] += 1
            if arena_seat is not None:
                stats["arena_wins" if winner == arena_seat else "arena_draws" if winner == 2 else "arena_losses"] += 1
                return [], stats
            stats["draws" if winner == 2 else f"seat_{winner}_wins"] += 1
            for sample in samples:
                sample["value"] = game_value(winner, sample.pop("seat"))
            stats["policy_samples"] = sum(bool(sample["policy"]) for sample in samples)
            return samples, stats
        finally:
            game.close()


_worker = None
_model_path = None
_loaded_generation = -1


def init_worker(model_path, pool, config):
    global _worker, _model_path
    torch.set_num_threads(1)
    _worker = SelfPlay(PolicyValueNet().eval(), pool, config)
    _model_path = model_path


def play_game(task):
    global _loaded_generation
    generation, game = task
    if generation != _loaded_generation:
        _worker.model.load_state_dict(torch.load(_model_path, map_location="cpu", weights_only=True))
        _loaded_generation = generation
    return _worker.play(game)


class GameCollector:
    def __init__(self, pool, config, workers):
        self.workers = workers
        self.generation = 0
        self.local = SelfPlay(PolicyValueNet().eval(), pool, config) if workers == 1 else None
        self.executor = None
        if self.local is None:
            self.temporary = TemporaryDirectory(prefix="ptcg-ismcts-")
            self.model_path = Path(self.temporary.name) / "model.pt"
            self.executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                                initializer=init_worker, initargs=(self.model_path, pool, config))

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(cancel_futures=True)
            self.temporary.cleanup()

    def collect(self, model, games, target, seed, *, cold, arena=False):
        if self.local is not None:
            self.local.model.load_state_dict(model.state_dict())
        else:
            self.generation += 1
            torch.save({key: value.cpu() for key, value in model.state_dict().items()}, self.model_path)
        samples, stats = [], Counter()
        for start in range(0, games, self.workers):
            stop = min(games, start + self.workers)
            tasks = [(seed + index, cold, index % 2 if arena else None) for index in range(start, stop)]
            if self.local is not None:
                results = map(self.local.play, tasks)
            else:
                results = self.executor.map(play_game, [(self.generation, task) for task in tasks])
            for trajectory, game_stats in results:
                samples.extend(trajectory)
                stats.update(game_stats)
                stats["games"] += 1
            if not arena and len(samples) >= target:
                break
        return samples, dict(stats)
