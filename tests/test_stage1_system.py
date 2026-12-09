from collections import Counter
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ptcg.ppo import ppo_update
from ptcg.stage1_actions import sample_selection
from ptcg.stage1_data import RolloutRows, ShardedRolloutRows
from ptcg.stage1_eval import evaluate
from ptcg.stage1_opponents import HistoricalPool
from ptcg.stage1_sampling import DeckSampler, SamplingConfig


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.1))

    def collate(self, rows):
        return {"x": torch.tensor([row["x"] for row in rows])}

    def forward(self, batch):
        value = batch["x"] * self.weight
        return value.sigmoid().log(), value

    @staticmethod
    def statistics(scores, batch):
        return scores, scores * 0


def _update(rank, world, directory):
    torch.set_num_threads(1)
    if world > 1:
        torch.distributed.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(),
                                             rank=rank, world_size=world)
    raw = TinyPolicy()
    net = torch.nn.parallel.DistributedDataParallel(raw) if world > 1 else raw
    optimizer = torch.optim.AdamW(raw.parameters(), lr=0.01)
    shards = [RolloutRows(path=path) for path in sorted(directory.glob("shard-*.bin"))] if world > 1 else []
    rows = ShardedRolloutRows(shards) if shards else RolloutRows(path=directory / "rows.bin")
    try:
        metrics, per_deck = ppo_update(raw, net, optimizer, rows, "cpu", world=world, rank=rank, epochs=2,
                                       minibatch=3, seed=12)
        if rank == 0:
            torch.save((raw.weight.detach(), metrics, per_deck), directory / f"result_{world}.pt")
    finally:
        for shard in shards or [rows]:
            shard.close()
        if world > 1:
            torch.distributed.destroy_process_group()


class SystemTests(unittest.TestCase):
    def test_entropy_normalization_and_adaptive_floor(self):
        rng = np.random.default_rng(2)
        self.assertEqual(sample_selection([0, 0], 0, 1, rng)[2:], (1, 1))
        self.assertEqual(sample_selection([0, 0], 1, 1, rng)[2:], (0, 0))
        decks = [dict(cards=[i] * 60, archetype=arch, matches=matches)
                 for i, arch, matches in ((1, "A", 9), (2, "A", 1), (3, "B", 0))]
        sampler = DeckSampler(decks, SamplingConfig(learner_sampling="entropy", opponent_sampling="archetype",
                                                   entropy_warmup=2, entropy_min_decisions=1))
        keys = [deck["id"] for deck in sampler.pool]
        sampler.update({keys[0]: (0, 2, 1), keys[1]: (0.5, 1, 1), keys[2]: (1, 1, 1)})
        sampler.update({keys[0]: (1, 1, 1), keys[1]: (0, 0, 0)})
        self.assertAlmostEqual(sampler.ema[keys[0]], 0.1)
        self.assertAlmostEqual(sampler.ema[keys[1]], 0.5)
        sampler.prepare(2)
        np.testing.assert_allclose(sampler.learner, [1/3] * 3)
        sampler.prepare(3)
        weights = np.array([0.11, 0.51, 1.01])
        np.testing.assert_allclose(sampler.learner, 1/6 + 0.5 * weights / weights.sum())
        np.testing.assert_allclose(sampler.opponent, [0.25, 0.25, 0.5])
        matches = DeckSampler(decks, SamplingConfig(learner_sampling="matches"))
        np.testing.assert_allclose(matches.learner, [9/11, 1/11, 1/11])

    def test_history_buckets_and_active_snapshot_survive_eviction(self):
        with tempfile.TemporaryDirectory() as temp:
            pool = HistoricalPool(temp, 2, [0, 1, 0], None, "cpu")
            rng = random.Random(1)
            self.assertIsNone(pool.choose(rng))
            paths = [Path(temp) / f"iter_{i:08d}.pt" for i in (1, 2, 3)]
            for path in paths:
                path.touch()
                pool.add(path)
            self.assertEqual(pool.latest, paths[1:])
            self.assertTrue(paths[0].exists())
            self.assertEqual(pool.choose(rng), paths[-1])
            pool.weights = [0, 0, 1]
            self.assertEqual(pool.choose(rng), paths[1])

    def test_evaluation_balances_seat_and_first_and_preserves_draws(self):
        deck = dict(id="a", cards=[1] * 60)
        panel = dict(candidate_decks=[deck], opponents=[dict(id="opp", decks=[deck])],
                     seed=1, inference="greedy", blocks_per_deck=2, max_decisions=1000)
        seen = []

        def play(*args, seat, first, seed, **kwargs):
            seen.append((seat, first, seed))
            return dict(result=2, candidate_seat=seat, decisions=9)

        with patch("ptcg.stage1_eval.play", side_effect=play):
            report = evaluate(None, panel, {"opp": None})
            previous = list(seen)
            seen.clear()
            evaluate(None, panel, {"opp": None})
            self.assertEqual(seen, previous)
        self.assertEqual(Counter((seat, first) for seat, first, _ in seen), {(0, 0): 2, (0, 1): 2, (1, 0): 2, (1, 1): 2})
        self.assertEqual(report["evaluation_draws"], 8)
        self.assertEqual(report["evaluation_win_rate"], 0)
        self.assertAlmostEqual(report["evaluation_elo"], 1500)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "Gloo is unavailable")
    def test_two_rank_gradients_match_single_rank_with_short_tail(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            samples = [dict(x=x, adv=x - 1, ret=x / 5, old_logp=-0.65, value=x / 10, deck_id=str(i % 2))
                       for i, x in enumerate((1., 2., -1., 0.5))]
            RolloutRows(samples).write(directory / "rows.bin")
            for i, rows in enumerate((samples[:1], [], samples[1:])):
                RolloutRows(rows).write(directory / f"shard-{i}.bin")
            _update(0, 1, directory)
            torch.multiprocessing.spawn(_update, args=(2, directory), nprocs=2)
            one = torch.load(directory / "result_1.pt", weights_only=True)
            two = torch.load(directory / "result_2.pt", weights_only=True)
            torch.testing.assert_close(one[0], two[0])
            for key in one[1]:
                self.assertAlmostEqual(one[1][key], two[1][key], places=6)
            self.assertEqual(one[2].keys(), two[2].keys())
            for deck, metrics in one[2].items():
                for key, value in metrics.items():
                    self.assertAlmostEqual(value, two[2][deck][key], places=6)
