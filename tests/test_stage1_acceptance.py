from dataclasses import asdict
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from ptcg import stage1_encode as E
from ptcg.decks import load_stage1_training_pool, stage1_deck_id
from ptcg.ppo import PPOConfig, compute_gae
from ptcg.rollout import RolloutCollector
from ptcg.stage1_actions import sample_selection
from ptcg.stage1_eval import EvaluationPolicy, freeze_panel
from ptcg.stage1_metrics import sampling_summary, training_metrics
from ptcg.stage1_model import CHECKPOINT_FORMAT, ModelConfig, StageOneNet
from ptcg.stage1_opponents import HistoricalPool
from ptcg.stage1_sampling import DeckSampler, SamplingConfig


def observation():
    return dict(current=dict(turn=2, yourIndex=0, firstPlayer=1, players=[
        dict(hand=[dict(id=8), dict(id=9)], handCount=2, deckCount=50, prize=[None, dict(id=30)]),
        dict(hand=None, handCount=2, deckCount=50, prize=[None, None])]),
        select=dict(type=1, context=7, minCount=0, maxCount=2, option=[
            dict(type=3, area=E.DECK, index=11, playerIndex=0),
            dict(type=3, area=E.PRIZE, index=0, playerIndex=0),
            dict(type=3, area=E.HAND, index=0, playerIndex=1),
            dict(type=3, area=E.PRIZE, index=1, playerIndex=0),
            dict(type=3, area=E.HAND, index=1, playerIndex=0)],
            effect=dict(id=61, playerIndex=0), contextCard=dict(id=62, playerIndex=0)))


class AcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_bootstrap_inference_splits_padded_batches_and_retries_cuda_oom(self):
        net = StageOneNet()
        requests = [dict(row=i, token_feat=range(state), opt_feat=range(options))
                    for i, (state, options) in enumerate([(1300, 100), (1200, 100), (100, 1300), (100, 1200)])]
        net.collate = Mock(side_effect=lambda rows: {"row": torch.tensor([row["row"] for row in rows])})
        attempted = []

        def forward(batch):
            rows = batch["row"].tolist()
            attempted.append(rows)
            if len(rows) > 1:
                raise torch.cuda.OutOfMemoryError("simulated CUDA allocation failure")
            return None, batch["row"].float()

        net.forward = Mock(side_effect=forward)
        profile = Mock()
        self.assertEqual(net.infer(requests, "cpu", np.random.default_rng(1), values_only=True, profile=profile),
                         [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(attempted, [[0, 1], [0], [1], [2, 3], [2], [3]])
        self.assertEqual([call.args[0] for call in profile.observe.call_args_list], [[row] for row in requests])

        net.forward.side_effect = torch.cuda.OutOfMemoryError("single request exceeded memory")
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            net.infer(requests[:1], "cpu", np.random.default_rng(1), values_only=True)

    def test_historical_timeline_with_two_windows_and_frozen_opponent(self):
        collector = RolloutCollector.__new__(RolloutCollector)
        collector.offset, collector.profile = 0, False
        collector.action_rng = np.random.default_rng(1)
        main, historical = Mock(), Mock()
        collector.opponents = Mock()
        collector.opponents.get.return_value = historical
        seats = [0, 0, 1, 1, 0, 1, 1, 0]
        values = [0.25, 0.5, -0.25, 0.25, 0.125, 0.5, -0.25, 0.25]
        requests = [dict(seat=seat, turn_step=step) for step, seat in enumerate(seats)]
        collector.slots = [dict(gid=22, opponent="frozen-7", learner=0, request=requests[0],
                               deck_ids=("learner", "opponent"), decisions=0)]
        generation = 0

        def infer(rows, device, rng, values_only=False):
            estimates = [-0.5 if generation == 0 and r["turn_step"] == 2 else values[r["turn_step"]] for r in rows]
            return estimates if values_only else [([0], v, -0.125 - generation, 0.5, 1) for v in estimates]

        main.infer.side_effect = infer
        historical.infer.side_effect = lambda rows, *_: [([1], 0.999, -7.0, 0.0, 0) for _ in rows]
        collector._start = Mock()
        replies = [(request, None) for request in requests[1:]] + [
            (None, dict(terminated=True, result=0, decisions=8, reason="terminal"))]
        collector._exchange = Mock(side_effect=[{0: reply} for reply in replies])
        config = PPOConfig(gamma=0.5, gae_lambda=0.5)
        first, finishes, boot = collector.collect(main, "cpu", 2)
        self.assertEqual(boot, {22: (1, -0.5)})
        self.assertEqual(finishes, [])
        compute_gae(first, {}, boot, config)
        self.assertEqual([s["ret"] for s in first], [0.1875, 0.25])
        generation = 1
        second, finishes, boot = collector.collect(main, "cpu", 2)
        compute_gae(second, {f["gid"]: f for f in finishes}, boot, config)
        self.assertEqual(boot, {})
        self.assertEqual([s["value"] for s in second], values[2:])
        self.assertEqual([s["adv"] for s in second],
                         [0.310302734375, -0.2587890625, -0.21484375, -0.640625, -0.0625, 0.75])
        self.assertEqual([s["ret"] for s in second if s["on_policy"]], [-0.08984375, 1.0])
        self.assertEqual([s["old_logp"] for s in first + second if s["on_policy"]], [-0.125, -0.125, -1.125, -1.125])
        self.assertEqual([c.args[0] for c in collector.opponents.get.call_args_list], ["frozen-7"] * 4)
        self.assertEqual([c.args[0][0] for c in collector._exchange.call_args_list],
                         [("step", [0]), ("step", [0]), ("step", [1]), ("step", [1]),
                          ("step", [0]), ("step", [1]), ("step", [1]), ("step", [0])])

    def test_discount_across_two_opponent_steps_and_truncation(self):
        for result, bootstrap, expected in [(dict(terminated=True, result=0), {}, 0.25),
                                             (dict(terminated=False, reason="decision_limit"), {1: (1, -0.5)}, 0.0625)]:
            timeline = [dict(gid=1, seat=seat, value=0.0, on_policy=seat == 0) for seat in [0, 1, 1]]
            compute_gae(timeline, {1: result}, bootstrap, PPOConfig(gamma=0.5, gae_lambda=1.0))
            self.assertEqual(timeline[0]["ret"], expected)

    def test_private_state_and_history_leave_policy_and_value_unchanged(self):
        original = observation()
        hidden_changed = copy.deepcopy(original)
        for obs, secret in ((original, 77), (hidden_changed, 733)):
            players = obs["current"]["players"]
            players[1].update(hand=[dict(id=secret), dict(id=secret + 1)], deck=[secret, 51, 52], prize_ids=[secret, 12])
            players[0].update(deck=[51, secret, 52], prize_ids=[secret, 30])
            obs["search_begin_input"] = f"opaque:{secret}"
            for option in obs["select"]["option"][:3]:
                option.update(cardId=secret, serial=10000 + secret)
            history = E.VisibleHistory()
            history.observe(dict(current=dict(turn=1, yourIndex=1), logs=[dict(type=2, playerIndex=1),
                                 dict(type=4, playerIndex=1, cardId=secret, serial=secret, value=secret),
                                 dict(type=6, playerIndex=1, fromArea=E.HAND, toArea=E.DECK, cardId=secret)]))
            obs["logs"] = [dict(type=2, playerIndex=1), dict(type=5, playerIndex=1, cardId=secret, value=secret),
                           dict(type=7, playerIndex=1, fromArea=E.HAND, toArea=E.DECK, cardId=secret),
                           dict(type=2, playerIndex=0), dict(type=4, playerIndex=0, cardId=8)]
            history.observe(obs)
            obs["encoded"] = E.encode_decision(obs, [8] * 60, history)
            events = list(history.events(0))
            self.assertEqual([row[0] for row in events], [1, 1, 1, 2, 2])
            self.assertEqual([row[1] for row in events], [1, 2, 3, 4, 5])
            self.assertEqual([E.relative(row[3][1], 0) for row in events], [2, 2, 2, 1, 1])
            self.assertEqual([row[-1][0] for row in events], [0, 0, 0, 0, 8])
            self.assertEqual(list(history.events(1))[1][-1][0], secret)
        left, right = (obs["encoded"] for obs in (original, hidden_changed))
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])
        np.testing.assert_array_equal(left["opt_cards"][:, 0], [0, 0, 0, 30, 9])
        net = StageOneNet(ModelConfig(layers=1, hidden_dim=32, ffn_dim=64, card_embedding_dim=8)).eval()
        with torch.inference_mode():
            for a, b in zip(net(net.collate([left])), net(net.collate([right]))):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_revealed_search_lookup_ignores_physical_order(self):
        obs = observation()
        obs["select"]["deck"] = [dict(id=10), dict(id=11), dict(id=12)]
        obs["select"]["option"][0]["index"] = 0
        before = E.encode_decision(obs, [8] * 60, E.VisibleHistory())
        obs["select"]["deck"].reverse()
        obs["select"]["option"][0]["index"] = 2
        after = E.encode_decision(obs, [8] * 60, E.VisibleHistory())
        self.assertEqual(after["opt_cards"][0, 0], 10)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])

    def test_masked_padding_and_menu_reindexing_leave_logits_and_value_invariant(self):
        obs = observation()
        deck = [8] * 60
        row = E.encode_decision(obs, deck, E.VisibleHistory())
        order = [4, 1, 0, 3, 2]
        obs["select"]["option"] = [obs["select"]["option"][i] for i in order]
        permuted = E.encode_decision(obs, deck, E.VisibleHistory())
        obs["current"]["players"][0]["hand"] = [dict(id=4)] * 30
        obs["select"].update(option=[dict(type=0, number=i) for i in range(48)])
        wide = E.encode_decision(obs, deck, E.VisibleHistory())
        net = StageOneNet(ModelConfig(layers=1, hidden_dim=32, ffn_dim=64, card_embedding_dim=8)).eval()
        mixed = net.collate([row, wide])
        for prefix in ("token", "opt"):
            padding = ~mixed[prefix + "_valid"][0]
            mixed[prefix + "_cards"][0, padding] = 999
            mixed[prefix + "_feat"][0, padding] = 7
            mixed[prefix + "_meta"][0, padding] = 2
        with torch.inference_mode():
            original, original_value = net(net.collate([row]))
            packed, packed_values = net(mixed)
            shuffled, shuffled_value = net(net.collate([permuted]))
        torch.testing.assert_close(packed[0, [0, 1, 2, 3, 4, -1]], original[0], atol=2e-5, rtol=0)
        torch.testing.assert_close(packed_values[0], original_value[0], atol=2e-5, rtol=0)
        torch.testing.assert_close(shuffled[0], original[0, [*order, -1]], atol=2e-5, rtol=0)
        torch.testing.assert_close(shuffled_value, original_value, atol=2e-5, rtol=0)

    def test_probability_shift_stress_and_saved_deployment_path(self):
        rng = np.random.default_rng(9)
        draws = [sample_selection([1e30] * 5, 1, 1, rng) for _ in range(64)]
        self.assertEqual({a[0] for a, *_ in draws}, set(range(4)))
        for _, lp, h, steps in draws:
            self.assertAlmostEqual(lp, -math.log(4))
            self.assertEqual((h, steps), (1.0, 1))
        cfg = ModelConfig(layers=1, hidden_dim=32, ffn_dim=64, card_embedding_dim=8)
        net = StageOneNet(cfg).eval()
        deck = [8] * 60
        rows = []
        for n, low, high in [(0, 0, 0), (1, 1, 1), (1, 0, 1), (6, 0, 3), (9, 9, 9), (48, 4, 10)]:
            obs = observation()
            obs["select"].update(option=[dict(type=0, number=i) for i in range(n)], minCount=low, maxCount=high)
            obs["current"]["players"][0]["hand"] = [dict(id=i + 1) for i in range(n)]
            rows.append((obs, E.encode_decision(obs, deck, E.VisibleHistory())))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "policy.pt"
            torch.save(dict(format=CHECKPOINT_FORMAT, model_config=asdict(cfg), model=net.state_dict()), path)
            deployed = EvaluationPolicy.load(path, "cpu")
            for seed in range(16):
                records = []
                for obs, features in rows:
                    action, _, old, _, _ = net.infer([features], "cpu", np.random.default_rng(seed))[0]
                    deployed_action = deployed.act(obs, deck, E.VisibleHistory(), np.random.default_rng(seed), False)
                    self.assertEqual(action, deployed_action)
                    self.assertEqual(len(set(action)), len(action))
                    self.assertTrue(all(0 <= index < features["n_opt"] for index in action))
                    self.assertLessEqual(features["min_count"], len(action))
                    self.assertLessEqual(len(action), features["max_count"])
                    records.append(dict(features, action=action, selection_length=len(action), old=old))
                for combo in (records, list(reversed(records)), records[:2], records[-2:]):
                    batch = net.collate(combo)
                    with torch.inference_mode():
                        logits, values = net(batch)
                        lp, entropy = net.statistics(logits, batch)
                    self.assertTrue(torch.isfinite(values).all() and torch.isfinite(entropy).all())
                    np.testing.assert_allclose(np.exp(lp.numpy() - [r["old"] for r in combo]), 1.0, atol=4e-5, rtol=0)

    def test_full_deck_pool_and_sparse_entropy_estimates(self):
        decks = load_stage1_training_pool("pool", include_metadata=True)
        self.assertEqual(len(decks), 969)
        self.assertEqual(len({tuple(sorted(d["cards"])) for d in decks}), 969)
        self.assertEqual(len({d["id"] for d in decks}), 969)
        self.assertTrue(all(d["id"] == stage1_deck_id(reversed(d["cards"])) for d in decks))
        sampler = DeckSampler(decks, SamplingConfig(learner_sampling="entropy", entropy_warmup=1))
        keys = [d["id"] for d in decks]
        sampler.update({key: (0.0, 32, 32) for key in keys[:-2]})
        sampler.update({keys[-2]: (1.0, 1, 1)})
        sampler.prepare(2)
        np.testing.assert_allclose(sampler.learner, np.full(969, 1 / 969))
        sampler.update({keys[-2]: (31.0, 31, 31)})
        sampler.prepare(3)
        probs = sampler.probabilities()
        summary = sampling_summary(probs)
        self.assertAlmostEqual(sum(p[0] for p in probs.values()), 1.0)
        self.assertGreaterEqual(summary["learner"]["min"], 0.5 / 969)
        self.assertAlmostEqual(summary["opponent"]["max"], 1 / 969)
        self.assertGreater(probs[keys[-2]][0], probs[keys[-1]][0])

    def test_entropy_decision_and_completed_game_averages_span_windows(self):
        def row(gid, deck, total, steps):
            return dict(gid=gid, deck_id=deck, normalized_entropy_sum=total, entropy_steps=steps)

        def finish(gid, ended):
            return dict(gid=gid, learner_decks=("a",), deck_ids=("a", "b"), terminated=ended,
                        historical_opponent=True, learner=0, result=0 if ended else None, decisions=7,
                        reason="terminal" if ended else "decision_limit")

        active = {}
        _, _, first, _ = training_metrics([row(1, "a", 2.0, 2)], [], {}, {}, active)
        self.assertIsNone(first["normalized_entropy_per_game"])
        samples = [row(1, "a", 0.0, 1), row(2, "a", 0.25, 1), row(2, "a", 0, 0), row(3, "a", 1, 1)]
        by_deck, counts, metrics, _ = training_metrics(samples, [finish(1, True), finish(2, True), finish(3, False)], {}, {}, active)
        self.assertEqual(active, {})
        self.assertEqual(counts["a"], [1.25, 3, 3])
        self.assertEqual(metrics["normalized_entropy_per_decision"], 1.25 / 3)
        self.assertEqual(metrics["normalized_entropy_per_game"], 0.375)
        self.assertEqual(by_deck["a"]["training_decisions"], 4)
        self.assertEqual(by_deck["a"]["completed_games"], 2)

    def test_historical_cache_reload_and_evaluation_pool_isolation(self):
        cfg = ModelConfig(layers=1, hidden_dim=32, ffn_dim=64, card_embedding_dim=8)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "run"
            archive = run / "checkpoints"
            pool = HistoricalPool(archive, 2, [0, 1, 0], cfg, "cpu", cache_size=1)
            paths = [archive / f"iter_{i:08d}.pt" for i in (1, 2)]
            for path in paths:
                torch.save(dict(format=CHECKPOINT_FORMAT, model_config=asdict(cfg), model=StageOneNet(cfg).state_dict()), path)
                pool.add(path)
            old = pool.get(paths[0])
            pool.get(paths[1])
            restored = pool.get(paths[0])
            self.assertIsNot(old, restored)
            self.assertEqual(len(pool.cache), 1)
            self.assertFalse(restored.training or any(x.requires_grad for x in restored.parameters()))
            for a, b in zip(old.parameters(), restored.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            deck = dict(id="deck", cards=[1] * 60)
            panel = root / "panel.json"
            spec = dict(candidate_decks=[deck], opponents=[dict(id="in-run", checkpoint=str(paths[0]), decks=[deck])])
            panel.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "current training run"):
                freeze_panel(panel, run / "evaluation_pool")
            spec["opponents"][0].update(id="independent", checkpoint=str(root / "independent.pt"))
            (root / "independent.pt").write_bytes(paths[0].read_bytes())
            panel.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "current training run"):
                freeze_panel(panel, run / "evaluation_pool")
            torch.save(dict(format=CHECKPOINT_FORMAT, model_config=asdict(cfg), model=StageOneNet(cfg).state_dict()),
                       root / "independent.pt")
            frozen = freeze_panel(panel, run / "evaluation_pool")
            self.assertEqual(len(pool.latest), 2)
            path = Path(frozen["opponents"][0]["checkpoint"])
            self.assertTrue(path.is_relative_to(run / "evaluation_pool"))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                freeze_panel(panel, run / "evaluation_pool")
