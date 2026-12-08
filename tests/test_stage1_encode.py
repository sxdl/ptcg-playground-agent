import copy
import unittest

import numpy as np
import torch

from ptcg import stage1_encode as E
from ptcg.stage1_model import ModelConfig, StageOneNet


def observation():
    return dict(current=dict(turn=3, yourIndex=0, firstPlayer=1, players=[
        dict(hand=[dict(id=i) for i in range(10, 35)], discard=[dict(id=53)] * 15,
             active=[dict(id=2, hp=40, maxHp=110, energies=[2, 4], energyCards=[dict(id=3)],
                          tools=[dict(id=5)], preEvolution=[dict(id=6)])], prize=[None]),
        dict(hand=[dict(id=999)], handCount=1, discard=[dict(id=i) for i in range(100, 128)], prize=[None])]),
        select=dict(type=0, context=0, minCount=0, maxCount=2, option=[dict(type=7, index=i) for i in range(70)]))


class EncodingTests(unittest.TestCase):
    def test_dynamic_zones_and_hidden_inputs(self):
        obs = observation()
        deck = [55] * 40 + [56] * 20
        history = E.VisibleHistory()
        encoded = E.encode_decision(obs, deck, history)
        cards = encoded["token_cards"][:, 0]
        regions = encoded["token_meta"][:, 1]
        np.testing.assert_array_equal(cards[regions == E.HAND], range(10, 35))
        np.testing.assert_array_equal(cards[regions == E.DISCARD], [53, *range(100, 128)])
        np.testing.assert_array_equal(cards[regions == E.BUILD], [55, 56])
        np.testing.assert_allclose(encoded["token_feat"][regions == E.BUILD, 0], [2/3, 1/3])
        self.assertEqual(encoded["n_opt"], 70)
        self.assertEqual(encoded["opt_cards"][24, 0], 34)
        for region, card in [(E.TOOL, 5), (E.EVOLUTION, 6), (E.ENERGY, 3)]:
            self.assertIn(card, cards[regions == region])
        hidden_changed = copy.deepcopy(obs)
        hidden_changed["current"]["players"][1]["hand"] = [dict(id=1001)]
        hidden_changed["current"]["players"][1]["deck"] = [dict(id=1002)]
        hidden_changed["search_begin_input"] = "full private engine snapshot"
        updated = E.encode_decision(hidden_changed, list(reversed(deck)), history)
        for key in encoded:
            np.testing.assert_array_equal(encoded[key], updated[key])

    def test_history_has_per_seat_visibility_and_replay_merge(self):
        history = E.VisibleHistory(2)
        start = dict(type=2, playerIndex=0)
        draw = dict(type=4, playerIndex=0, cardId=444)
        attach = dict(type=11, playerIndex=0, cardId=333, cardIdTarget=99)
        history.observe(dict(current=dict(turn=1, yourIndex=0), logs=[start, draw, attach]))
        events = list(history.events(0))
        self.assertEqual(len(events), 3)  # whole current turn even with window=2
        self.assertEqual(events[1][-1][0], 444)
        self.assertEqual(list(history.events(1))[1][-1][0], 0)
        replay = [start, dict(type=5, playerIndex=0, cardId=444), attach, dict(type=3, playerIndex=0),
                  dict(type=2, playerIndex=1), dict(type=4, playerIndex=1, cardId=555)]
        history.recent_events = 20
        history.observe(dict(current=dict(turn=2, yourIndex=1), logs=replay))
        self.assertEqual(len(list(history.events(0))), 6)
        self.assertEqual([row[-1][0] for row in history.events(0)], [0, 444, 333, 0, 0, 0])
        self.assertEqual([row[-1][0] for row in history.events(1)], [0, 0, 333, 0, 0, 555])
        history.observe(dict(current=dict(turn=3, yourIndex=0), logs=[replay[3], replay[4],
                             dict(type=5, playerIndex=1), dict(type=3, playerIndex=1), start]))
        self.assertEqual(len(list(history.events(0))), 8)
        private = dict(type=6, playerIndex=0, fromArea=E.HAND, toArea=E.DECK, cardId=999)
        self.assertEqual(E.project_log(private, 1, 2).cards, ((0, 0, 0), (0, 0, 0)))

    def test_padding_does_not_change_forward_or_rollout_logp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        net = StageOneNet(ModelConfig(layers=1, hidden_dim=32, ffn_dim=64, card_embedding_dim=8)).eval()
        large = observation()
        small = copy.deepcopy(large)
        small["select"]["option"] = small["select"]["option"][:2]
        small["current"]["players"][0]["hand"] = small["current"]["players"][0]["hand"][:2]
        rows = [E.encode_decision(obs, [55] * 60, E.VisibleHistory()) for obs in (small, large)]
        for row in rows:
            action, _, old, _, _ = net.infer([row], "cpu", np.random.default_rng(2))[0]
            row.update(action=action, selection_length=len(action), old_logp=old)
        batch = net.collate(rows)
        scores, _ = net(batch)
        logp, _ = net.statistics(scores, batch)
        np.testing.assert_allclose(np.exp(logp.detach().numpy() - [r["old_logp"] for r in rows]), 1, atol=2e-5)
