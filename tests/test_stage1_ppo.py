import math
import unittest
from itertools import permutations

import numpy as np
import torch

from ptcg.ppo import PPOConfig, compute_gae
from ptcg.stage1_actions import sample_selection, selection_statistics


class SelectionTests(unittest.TestCase):
    def evaluate(self, scores, picks, length, minimum, maximum, valid=None):
        scores = torch.tensor(np.asarray([scores]), requires_grad=True, dtype=torch.float64)
        if valid is None:
            valid = [True] * (scores.shape[1] - 1)
        joint, entropy = selection_statistics(scores, torch.tensor([valid], dtype=torch.bool), torch.tensor([picks], dtype=torch.long),
                                              torch.tensor([length]), torch.tensor([minimum]), torch.tensor([maximum]))
        (joint + entropy).sum().backward()
        self.assertTrue(scores.grad.isfinite().all())
        return joint.item(), entropy.item()

    def test_ordered_without_replacement(self):
        scores = np.log([1, 2, 3, 7])
        for picks, expected in [([2, 1], 3 / 6 * 2 / 3), ([1, 2], 2 / 6 * 3 / 4)]:
            joint, _ = self.evaluate(scores, picks, 2, 2, 2)
            self.assertAlmostEqual(joint, math.log(expected))

    def test_single_and_padding(self):
        scores = np.log([1, 2, 3, 7])
        reference = self.evaluate(scores, [1], 1, 1, 1)
        self.assertAlmostEqual(reference[0], math.log(2 / 6))
        self.assertEqual(reference, self.evaluate([*scores[:3], 200, scores[-1]], [1, -1, -1],
                                                   1, 1, 1, [True, True, True, False]))

    def test_explicit_and_automatic_stop(self):
        rng = np.random.default_rng(10)
        for scores, bounds, expected in [([0, 0, 20], (0, 2), []), ([2, -2, 0], (1, 2), [0]),
                                         ([2, 1, -2], (1, 2), [0, 1]), ([0], (0, 0), [])]:
            action, old, _, _ = sample_selection(scores, *bounds, rng, deterministic=True)
            self.assertEqual(action, expected)
            new, _ = self.evaluate(scores, action + [-1, -1], len(action), *bounds)
            self.assertAlmostEqual(math.exp(new - old), 1)
        self.assertAlmostEqual(self.evaluate([0, 0, 0], [], 0, 0, 2)[0], -math.log(3))

    def test_random_rollout_likelihood_in_mixed_lengths(self):
        rng = np.random.default_rng(10)
        results = [sample_selection([0, 0, 0, 0], 0, 3, rng) for _ in range(32)]
        self.assertEqual({len(result[0]) for result in results}, {0, 1, 2, 3})
        actions = torch.tensor([action + [-1] * (5 - len(action)) for action, *_ in results])
        lengths = (actions >= 0).sum(1)
        joint, _ = selection_statistics(torch.zeros(32, 4), torch.ones(32, 3, dtype=torch.bool), actions,
                                        lengths, torch.zeros(32), torch.full((32,), 3))
        np.testing.assert_allclose(np.exp(joint.numpy() - [x[1] for x in results]), 1.0, atol=1e-12)

    def test_all_ordered_actions_in_small_menus(self):
        class OrderedDraw:
            def __init__(self, choices):
                self.choices = iter(choices)

            def gumbel(self, size):
                noise = np.zeros(size)
                noise[next(self.choices)] = 100
                return noise

        scores = [2.0, 1.0, -2.0, 0.5]
        for minimum, maximum in ((0, 0), (0, 3), (1, 1), (1, 3), (3, 3)):
            mass = 0.0
            for count in range(minimum, maximum + 1):
                for order in permutations(range(3), count):
                    path = [*order, 3] if count < maximum else order
                    action, old, _, _ = sample_selection(scores, minimum, maximum, OrderedDraw(path))
                    self.assertEqual(action, list(order))
                    new, _ = self.evaluate(scores, action + [-1] * (4 - count), count, minimum, maximum)
                    self.assertAlmostEqual(math.exp(new - old), 1.0)
                    mass += math.exp(old)
            self.assertAlmostEqual(mass, 1.0)


class ReturnTests(unittest.TestCase):
    def compute(self, seats, values, finish=None, tail=None, advantage="gae"):
        samples = [dict(gid=1, seat=seat, value=value) for seat, value in zip(seats, values)]
        compute_gae(samples, {} if finish is None else {1: finish}, {} if tail is None else {1: tail},
                    PPOConfig(gamma=0.5, gae_lambda=0.5, advantage=advantage))
        return [(sample["adv"], sample["ret"]) for sample in samples]

    def test_terminal_same_and_switching_players(self):
        result = self.compute([0, 0, 1], [0.25, 0.5, -0.5], dict(terminated=True, result=0))
        self.assertEqual(result, [(-0.03125, 0.21875), (-0.125, 0.375), (-0.5, -1)])

    def test_draw_discounted_ablation_and_reward_once(self):
        self.assertEqual(self.compute([1, 0], [0.25, -0.25], dict(terminated=True, result=2),
                                      advantage="discounted"), [(-0.25, 0), (0.25, 0)])
        self.assertEqual(self.compute([1, 0], [0, 0], dict(terminated=True, result=1),
                                      advantage="discounted"), [(0.5, 0.5), (-1, -1)])

    def test_bootstraps_actual_next_state_at_both_boundaries(self):
        kwargs = dict(tail=(1, 0.75))
        expected = [(-0.21875, 0.03125), (-0.875, -0.375)]
        self.assertEqual(self.compute([0, 0], [0.25, 0.5], **kwargs), expected)
        self.assertEqual(self.compute([0, 0], [0.25, 0.5], dict(terminated=False, result=None), **kwargs), expected)


if __name__ == "__main__":
    unittest.main()
