import copy
import random
import unittest

import torch

from ptcg.decks import load_sample_deck
from ptcg.envs.cg_env import CGGame
from ptcg.ismcts import Decision, Search, SearchConfig, information_key, uniform_action, visible_view
from ptcg.ismcts_belief import DeckBeliefs, Knowledge, RootWorlds
from ptcg.scripts.train_ismcts import policy_loss


class SearchTests(unittest.TestCase):
    def test_information_key_ignores_other_hand_and_engine_blob(self):
        base = dict(current=dict(yourIndex=0, players=[{"hand": [{"id": 12}]}, {}]), select={}, logs=[])
        changed = copy.deepcopy(base)
        changed["search_begin_input"] = "engine state"
        changed["current"]["players"][1]["hand"] = [{"id": 23}]
        self.assertEqual(information_key(base), information_key(changed))
        changed["current"]["players"][0]["hand"] = [{"id": 24}]
        self.assertNotEqual(information_key(base), information_key(changed))

    def test_multi_selection_respects_order_and_optional_stop(self):
        decision = Decision(4, 1, 3, [0.0] * 4)
        self.assertEqual(decision.choices(()), [0, 1, 2, 3])
        self.assertEqual(decision.choices((2,)), [0, 1, 3, 4])
        picks = iter([2, 0, 4])
        self.assertEqual(decision.complete(lambda prefix: next(picks)), [2, 0])

    def test_policy_loss_masks_forbidden_choices_and_includes_stop(self):
        logits = torch.tensor([[100.0, 0.0, 100.0]], requires_grad=True)
        samples = [{"features": {"n_opt": 2}, "policy": [((0,), ((1, 0), (2, 4)))]}]
        loss = policy_loss(logits, samples)
        self.assertAlmostEqual(loss.item(), 0.693147, places=5)
        loss.backward()
        self.assertEqual(logits.grad.tolist()[0], [0.0, 0.5, 0.0])

    def test_native_search_branches_and_preserves_live_game(self):
        rng = random.Random(303)
        deck = load_sample_deck()
        knowledge = [Knowledge(), Knowledge()]
        beliefs = DeckBeliefs([{"cards": deck, "archetype": "Sample"}])
        actors = set()

        def evaluate(obs):
            actor = obs["current"]["yourIndex"]
            actors.add(actor)
            self.assertNotIn("hand", visible_view(obs)["current"]["players"][1 - actor])
            return [0.0] * len(obs["select"]["option"]), 0.2

        with CGGame(deck, deck) as game:
            obs = game.reset()
            while obs["current"]["turn"] == 0:
                memory = knowledge[obs["current"]["yourIndex"]]
                memory.observe(obs)
                action = uniform_action(obs, rng)
                memory.played(obs, action)
                obs = game.step(action).obs
            actor = obs["current"]["yourIndex"]
            memory = knowledge[actor]
            memory.observe(obs)
            worlds = RootWorlds(obs, deck, memory, beliefs)
            first, second = worlds.sample(rng), worlds.sample(rng)
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertNotEqual(first, second)
            search = Search(beliefs, evaluate, rng, SearchConfig(simulations=8, depth=4, rollout_depth=64))
            result = search.choose(obs, deck, memory)
            self.assertGreater(result.worlds, 0)
            self.assertGreater(result.visits, 0)
            self.assertEqual(actors, {0, 1})
            self.assertEqual(game.step(result.action).obs["current"]["result"], -1)


if __name__ == "__main__":
    unittest.main()
