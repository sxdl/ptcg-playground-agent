from collections import Counter
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ptcg.decks import load_sample_deck, load_stage1_training_pool
from ptcg.ppo import ppo_update
from ptcg.rollout import RolloutCollector, _worker
from ptcg.scripts.stage1_ddp_check import _samples
from ptcg.scripts.stage1_league_human import play_human
from ptcg.scripts.train_stage1_league import train_league
from ptcg.stage1_data import RolloutRows
from ptcg.stage1_encode import VisibleHistory, encode_decision
from ptcg.stage1_eval import fingerprint
from ptcg.stage1_league import (
    LEAGUE_EXPLOITER, MAIN, MAIN_EXPLOITER, Payoff, Version, budget_choice, choose_opponent,
    import_round_robin, pfsp_probabilities, policy_digest, save_checkpoint,
)
from ptcg.stage1_league_config import DEFAULT_LEARNERS, LeagueConfig
from ptcg.stage1_league_deck_log import FILENAME, append_record, deck_result, deck_standings, start_session
from ptcg.stage1_league_eval import evaluate_pair, matrix_report, summarize_pair
from ptcg.stage1_league_train import LeagueTrainer, MatchWindow
from ptcg.stage1_model import ModelConfig
from ptcg.stage1_sampling import DeckSampler


def version(id, kind="historical", role=MAIN, generation=0, update=0):
    return Version(id, kind, role, role, generation, update, id)


def config(**overrides):
    return replace(LeagueConfig(model=ModelConfig(layers=1, hidden_dim=32, attention_heads=4,
                                                  ffn_dim=64, card_embedding_dim=8),
                                deck_mode="sample", workers=2, max_decisions=32,
                                interactions_per_update=72, epochs=1, minibatch=32, torch_threads=1),
                   **overrides)


def ddp_league_worker(rank, directory):
    args = SimpleNamespace(config=directory / "config.json", resume=False,
                           run_dir=directory / "run", windows=5, save_every=2, opponent_cache_size=None,
                           deck_sampling=None, keep_windows=[3, 6])
    init_group = torch.distributed.init_process_group
    update = LeagueTrainer.update

    def check_replicas(league):
        assert league.store.cache_size == (24 if args.resume else league.config.cache_size)
        mode = "archetype" if args.resume else "uniform"
        for learner in league.learners:
            assert learner.sampler.config.learner_sampling == learner.sampler.config.opponent_sampling == mode
        result = update(league)
        digest = sha256()
        for learner in league.learners:
            for weight in learner.net.state_dict().values():
                digest.update(weight.detach().contiguous().numpy().tobytes())
        snapshots = league.parallel.gather((digest.hexdigest(), league.history, league.promotions,
                                            league.main_publications))
        assert snapshots[0] == snapshots[1]
        return result

    with patch.object(LeagueTrainer, "update", check_replicas):
        for index, windows in enumerate((5, 2)):
            args.resume = index > 0
            args.opponent_cache_size = 24 if args.resume else None
            args.deck_sampling = "archetype" if args.resume else None
            args.windows = windows
            method = (directory / f"rendezvous-{index}").as_uri()
            with patch.object(torch.distributed, "init_process_group",
                              partial(init_group, init_method=method, rank=rank, world_size=2)):
                train_league(args, "cpu", 2)


class MatchmakingTests(unittest.TestCase):
    def test_pfsp(self):
        rates = [0.1, 0.5, 0.9]
        known = [True] * 3
        for mode, expected in (("squared", [0.81, 0.25, 0.01]), ("variance", [0.09, 0.25, 0.09]),
                               ("capped_linear", [0.5, 0.5, 0.1]), ("uniform", [1, 1, 1])):
            weights = np.array(expected)
            np.testing.assert_allclose(pfsp_probabilities(rates, known, mode, 0, 0), weights / weights.sum())
        np.testing.assert_allclose(pfsp_probabilities([1, 1], [True, True], "squared", 0), [0.5, 0.5])
        np.testing.assert_allclose(pfsp_probabilities([1, 0], [True, False], "squared", 0.25, 0.2), [4/15, 11/15])
        self.assertEqual(pfsp_probabilities([], [], "squared").size, 0)

    def test_matchmaking_roles_and_fallbacks(self):
        main = version("main", "live")
        latest = version("latest", "published")
        mirror = version("mirror", "self_play")
        exploiter = version("me", "live", MAIN_EXPLOITER)
        league_exploiter = version("le", "live", LEAGUE_EXPLOITER)
        history = [version("old"), version("strong", role=MAIN_EXPLOITER)]
        rng = random.Random(413)
        best = {"old": 0.8}
        cfg = config()
        rates = lambda _: (0.1, True)
        counts = Counter(choose_opponent(main, latest, history, rates, best, rng, cfg, self_play=mirror)[1]
                         for _ in range(10000))
        for mode, expected in (("self_play", 0.35), ("historical", 0.5), ("verification", 0.15)):
            self.assertAlmostEqual(counts[mode] / 10000, expected, delta=0.015)
        me = [choose_opponent(exploiter, latest, history, rates, best, rng, cfg) for _ in range(1000)]
        self.assertAlmostEqual(me.count(("old", "historical_main")) / 1000, 0.5, delta=0.06)
        self.assertEqual(choose_opponent(exploiter, latest, history, lambda _: (0.2, True), best, rng, cfg),
                         ("latest", "latest_main"))
        self.assertEqual(choose_opponent(league_exploiter, latest, [], rates, best, rng, cfg),
                         ("latest", "league_history_fallback"))
        self.assertEqual(choose_opponent(main, latest, history, lambda _: (0.1, False), best, rng,
                                         replace(cfg, main_self_play=0, main_historical=0), self_play=mirror),
                         ("mirror", "verification_fallback"))

    def test_budget(self):
        learners = [SimpleNamespace(id=spec.id, interactions=0) for spec in DEFAULT_LEARNERS]
        shares = {spec.id: spec.share for spec in DEFAULT_LEARNERS}
        for _ in range(20):
            budget_choice(learners, shares, 100).interactions += 100
        self.assertEqual([learner.interactions for learner in learners], [800, 600, 300, 300])

    def test_payoff_decay_versions_round_robin_and_nash(self):
        payoff = Payoff(half_life=2, prior=2, min_effective=2)
        a, b, c = [version(i) for i in "abc"]
        live_a, live_b = version("l0", "live"), version("l1", "live", update=1)
        next_gen = version("l2", "live", generation=1)
        self.assertEqual(payoff.estimate(live_a, b, 0), (0.5, False))
        payoff.record(live_a, b, 8, 8, 0)
        payoff.record(live_b, b, 0, 2, 2, independent=True)
        self.assertEqual(payoff.estimate(live_b, b, 2), (5 / 8, True))
        self.assertEqual(payoff.estimate(live_b, b, 6), (0.5, False))
        self.assertEqual(payoff.estimate(next_gen, b, 2), (0.5, False))
        self.assertEqual(payoff.dynamic[("b", live_a.lineage)].last_versions, ("b", live_b.id))
        self.assertEqual(payoff.independent[("l1", "b")].games, 2)
        self.assertEqual(Payoff(2, 2, 2, payoff.state()).state(), payoff.state())
        payoff.clear_generation(MAIN, 0)
        self.assertFalse(payoff.dynamic)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round_robin.jsonl"
            records = [dict(block=i, games=[dict(a=x.id, b=y.id, result=k, candidate_seat=0)
                                           for k in (0, 0, 2, -2)])
                       for i, (x, y) in enumerate(combinations((a, b, c), 2))]
            path.write_text("\n".join(map(json.dumps, records + records)), encoding="utf-8")
            self.assertEqual(import_round_robin(path, {item.id: item for item in (a, b, c)}, payoff), 3)
        matrix = matrix_report([a, b, c], payoff)
        self.assertEqual(matrix["sample_counts"][0], [0, 3, 3])
        self.assertAlmostEqual(matrix["score_matrix"][0][1], 2.5 / 3)
        self.assertGreater(matrix["nash"]["distribution"]["a"], 0.99)
        self.assertEqual(payoff.estimate(live_a, b, 2, a), (0.7, True))


class TrainerTests(unittest.TestCase):
    def test_main_only_collects_both_seats_and_resumes(self):
        cfg = config(learners=DEFAULT_LEARNERS[:1], main_self_play=1, main_historical=0,
                     mirror_probability=1, train_both_seats=True, max_decisions=1000)
        cfg.validate()
        with tempfile.TemporaryDirectory() as directory:
            with LeagueTrainer(directory, "cpu", cfg) as league:
                update = league.update()
                self.assertEqual(update["transitions_by_rank"], [cfg.interactions_per_update])
                self.assertIsNone(league.main_exploiter)
                league.save()
            with LeagueTrainer(directory, "cpu", cfg, resume=True) as league:
                self.assertEqual(league.main.transitions, cfg.interactions_per_update)
                self.assertEqual(league.select_learner(), league.main)
                league.main.buffer = RolloutRows([])
                window = MatchWindow(league, league.main)
                games = [dict(learner=0, deck_ids=("a", "b"), result=1, terminated=True,
                              opponent_id=op.id) for op in (window.self_play, window.latest)]
                terminal, *_ = league.summarize_rollout(league.main, window, games)
                self.assertEqual(terminal, 2)
                self.assertEqual(league.last_deck_metrics["decks"]["b"]["wins"], 1)
                self.assertEqual(league.last_deck_metrics["decks"]["a"]["losses"], 2)

    def test_generalist_validation(self):
        for cfg in (config(mirror_probability=1.1), config(train_both_seats="false"),
                    config(learners=DEFAULT_LEARNERS[1:])):
            with self.assertRaises(ValueError):
                cfg.validate()

    def test_deck_metrics_use_learner_seat_and_exclude_incomplete_games(self):
        with tempfile.TemporaryDirectory() as directory, LeagueTrainer(directory, "cpu", config()) as league:
            learner = league.main
            window = MatchWindow(league, learner)
            learner.buffer = RolloutRows([])
            finishes = [
                dict(learner=seat, deck_ids=decks, result=result, terminated=terminated, opponent_id=window.self_play.id)
                for seat, decks, result, terminated in (
                    (0, ("tested", "opponent"), 0, True),
                    (1, ("opponent", "tested"), 0, True),
                    (1, ("opponent", "tested"), 2, True),
                    (1, ("opponent", "tested"), None, False),
                )
            ]
            terminal, *_ = league.summarize_rollout(learner, window, finishes)
            self.assertEqual(terminal, 3)
            self.assertEqual(league.last_deck_metrics["learner_version"], "live:main:0:0")
            self.assertEqual(league.last_deck_metrics["decks"], {
                "tested": dict(wins=1, losses=1, draws=1, incomplete_games=1, training_decisions=0,
                               completed_games=3, win_rate=1 / 3, score_rate=0.5),
            })

    def test_deck_standings_follow_resume_timeline_and_ignore_partial_appends(self):
        def row(window, learner, **counts):
            return dict(window=window, learner=learner, decks={"a": deck_result(counts)})

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / FILENAME
            pool = [dict(id="a", archetype="A"), dict(id="never_finished", archetype="B")]
            with log.open("a+b") as stream:
                start_session(stream, 0, pool)
                append_record(stream, row(1, "main", wins=1, training_decisions=20))
                append_record(stream, row(2, "main_exploiter", wins=8))
                append_record(stream, row(3, "main", wins=9))
                stream.write(b"{")
            with log.open("a+b") as stream:
                start_session(stream, 2, pool)
                append_record(stream, row(3, "main", draws=1, losses=1, incomplete_games=2, training_decisions=40))
                stream.write(b"{")
            rows, windows = deck_standings(log, "main")
            self.assertEqual(windows, 2)
            self.assertEqual(rows[0], dict(deck_id="a", archetype="A", wins=1, losses=1, draws=1,
                                           incomplete_games=2, training_decisions=60, completed_games=3,
                                           win_rate=1 / 3, score_rate=0.5))
            self.assertIsNone(rows[1]["score_rate"])
            recent, windows = deck_standings(log, "main", last_windows=1)
            self.assertEqual(windows, 1)
            self.assertEqual(recent[0]["score_rate"], 0.25)

    def test_rollout_batches_critic_values_across_frozen_opponents(self):
        def collect(batch, widths=(4, 4, 4, 4), self_play_id=None):
            collector = RolloutCollector.__new__(RolloutCollector)
            collector.offset, collector.profile = 0, False
            collector.action_rng = np.random.default_rng(17)
            collector.slots = [
                dict(gid=i, learner=0, opponent=opponent, deck_ids=("live", opponent), decisions=0,
                     request=dict(seat=seat, option_id=i, token_feat=[None] * widths[i], opt_feat=[None]))
                for i, (opponent, seat) in enumerate((("a", 1), ("b", 0), ("b", 1), ("a", 1)))
            ]
            collector._exchange = lambda commands: {
                i: (None, dict(terminated=True, result=0, reason="terminal")) for i in commands
            }
            critic_batches = []

            def infer(requests, _device, _rng, *, values_only=False):
                ids = [request["option_id"] for request in requests]
                if values_only:
                    critic_batches.append(ids)
                    return [i / 10 for i in ids]
                return [([i], 0.5, -0.5, 0.25, 1) for i in ids]

            model = SimpleNamespace(infer=infer)
            collector.opponents = SimpleNamespace(get=lambda _: model)
            rows, finishes, bootstrap = collector.collect(model, "cpu", 4, interaction_budget=4,
                                                           batch_opponent_values=batch, self_play_id=self_play_id)
            return critic_batches, rows, finishes, bootstrap

        separate, *baseline = collect(False)
        merged, *optimized = collect(True)
        self.assertEqual(separate, [[0, 3], [2]])
        self.assertEqual(merged, [[0, 2, 3]])
        self.assertEqual(optimized, baseline)
        rows = optimized[0]
        self.assertEqual([row["value"] for row in rows], [0, 0.5, 0.2, 0.3])
        self.assertEqual([row["action"] for row in rows if row["on_policy"]], [[1]])
        uneven = (4, 4, 80, 4)
        self.assertEqual(collect(True, uneven), collect(False, uneven))
        _, rows, finishes, _ = collect(True, self_play_id="a")
        self.assertEqual([row["action"] for row in rows if row["on_policy"]], [[0], [1], [3]])
        self.assertEqual([len(f["learner_decks"]) for f in finishes], [2, 1, 1, 2])

    def test_production_history_manifest_uses_numbered_archives(self):
        root = Path(__file__).resolve().parents[1]
        cfg = LeagueConfig.read(root / "configs" / "stage1-league.json")
        self.assertEqual(cfg.sampling.learner_sampling, "archetype")
        self.assertEqual(cfg.sampling.opponent_sampling, "archetype")
        self.assertEqual(len(cfg.historical), 15)
        for entry in cfg.historical:
            self.assertEqual(Path(entry["checkpoint"]),
                             root / "runs" / "stage1" / "checkpoints" / f"iter_{int(entry['id']):08d}.pt")

    def test_two_rank_native_training_synchronizes_models_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learners = (*DEFAULT_LEARNERS[:3], replace(DEFAULT_LEARNERS[3], reset="random", reset_probability=1.0))
            cfg = config(min_cycle=1, max_cycle=1, publish_every=1, main_snapshot_every=2,
                         interactions_per_update=145, learners=learners)
            (root / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf-8")
            torch.multiprocessing.spawn(ddp_league_worker, args=(root,), nprocs=2)
            run = root / "run"
            result = torch.load(run / "league_latest.pt", weights_only=True)
            kept = sorted((run / "checkpoints").glob("*.pt"))
            self.assertEqual([f.name for f in kept], ["w000003.pt", "w000006.pt"])
            for path, expected in zip(kept, (3, 6)):
                saved = torch.load(path, weights_only=True)
                self.assertEqual(saved["tick"], expected)
                self.assertEqual(len(saved["rank_rollouts"]), 2)
                self.assertIn("optimizer", saved["learners"]["main"])
            self.assertEqual(result["config"]["sampling"]["learner_sampling"], "archetype")
            self.assertEqual(result["config"]["sampling"]["opponent_sampling"], "archetype")
            self.assertEqual(result["rollout_world"], 2)
            self.assertEqual(result["tick"], 7)
            self.assertEqual([row["update"] for row in result["main_publications"]], [1, 2, 3])
            self.assertEqual(result["interactions"], 7 * cfg.interactions_per_update)
            self.assertEqual({row["version"]["learner"] for row in result["promotions"]},
                             {"main_exploiter", "league_exploiter_a", "league_exploiter_b"})
            self.assertIn({"mode": "random", "source": None}, [row["reset"] for row in result["promotions"]])
            states = [rank["main"] for rank in result["rank_rollouts"]]
            self.assertNotEqual(states[0]["deck_rng"], states[1]["deck_rng"])
            self.assertEqual([state["next_gid"] % 2 for state in states], [0, 1])
            self.assertTrue(all(result["last_update"]["transitions_by_rank"]))
            lines = [json.loads(line) for line in (run / FILENAME).read_text(encoding="utf-8").splitlines()]
            self.assertEqual([line["resume_from_window"] for line in lines if "resume_from_window" in line], [0, 5])
            self.assertEqual([line["window"] for line in lines if "window" in line], list(range(1, 8)))
            pool = json.loads((run / "deck_pool.json").read_text(encoding="utf-8"))
            self.assertEqual(lines[0]["archetypes"], {deck["id"]: deck["archetype"] for deck in pool})
            decks = lines[-1]["decks"]
            self.assertEqual(sum(row["completed_games"] for row in decks.values()), result["last_update"]["terminal_games"])
            self.assertEqual(sum(row["training_decisions"] for row in decks.values()),
                             sum(result["last_update"]["transitions_by_rank"]))
            with LeagueTrainer(run, "cpu", resume=True) as inspection:
                with self.assertRaisesRegex(ValueError, "requires 2 ranks"):
                    inspection.check_training_topology()

    def assertSameNet(self, model, weights):
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, weights[key]), key)

    def test_checkpoint_manifest_initialization_and_held_out(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "checkpoints"
            archive.mkdir()
            with LeagueTrainer(root / "source", "cpu", config()) as source:
                manifest = {}
                for i, learner in enumerate(source.learners, start=1):
                    file = archive / f"seed-{i}.pt"
                    save_checkpoint(file, learner.payload())
                    if i < 3:
                        manifest[str(i)] = dict(file=file.name, sha256=fingerprint(file))
                old_latest = root / "ckpt_latest.pt"
                payload = source.main.payload()
                save_checkpoint(old_latest, dict(payload, optimizer=source.main.optimizer.state_dict()))
                self.assertNotEqual(fingerprint(old_latest), manifest["1"]["sha256"])
                manifest["1"].update(sha256=fingerprint(old_latest), policy_sha256=policy_digest(payload))
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            games = [dict(a=1, b=2, result=0, candidate_seat=0) for _ in range(8)]
            (root / "games.jsonl").write_text(json.dumps(dict(block=0, games=games)), encoding="utf-8")
            definitions = [dict(id=spec.id, role=spec.role, share=spec.share) for spec in DEFAULT_LEARNERS]
            definitions[0]["checkpoint"] = "checkpoints/seed-1.pt"
            definitions[1]["checkpoint"] = "checkpoints/seed-2.pt"
            cfg = LeagueConfig.from_dict(dict(learners=definitions, deck_mode="sample", torch_threads=1, seed=99,
                                              history_manifest="manifest.json", round_robin="games.jsonl",
                                              held_out=[dict(id="held", checkpoint="checkpoints/seed-3.pt")]), root)
            with LeagueTrainer(root / "run", "cpu", cfg) as league:
                self.assertEqual(league.model_config, config().model)
                self.assertEqual([x.id for x in league.history], ["historical:import:1", "historical:import:2"])
                self.assertEqual(league.estimate(league.main, league.history[1]), (10 / 12, True))
                self.assertNotIn(league.held_out[0].digest, {v.digest for v in league.history})
                league.save()
            (archive / "seed-1.pt").unlink()
            with LeagueTrainer(root / "run", "cpu", resume=True) as restored:
                self.assertEqual(restored.estimate(restored.main, restored.history[1]), (10 / 12, True))
                self.assertEqual(len(restored.policy(restored.held_out[0]).model.state_dict()),
                                 len(restored.main.net.state_dict()))
            save_checkpoint(archive / "seed-1.pt", payload | {"history_events": payload["history_events"] + 1})
            with self.assertRaisesRegex(ValueError, "checkpoint policy hash mismatch"):
                LeagueTrainer(root / "mismatch", "cpu", cfg)

    def test_native_rollout_and_different_learner_gradients(self):
        with tempfile.TemporaryDirectory() as directory, LeagueTrainer(directory, "cpu", config()) as league:
            initial = {learner.id: {key: value.clone() for key, value in learner.net.state_dict().items()}
                       for learner in league.learners}
            tested = set()

            def inspect(raw, net, optim, rows, device, **kwargs):
                owner = next(item for item in league.learners if item.net is net)
                tested.add(owner.id)
                self.assertIs(rows, owner.buffer)
                self.assertIs(optim, owner.optimizer)
                self.assertTrue(all(row["on_policy"] and "action" in row for row in rows))
                for other in league.learners:
                    if other is not owner:
                        self.assertIsNone(other.buffer)
                        self.assertTrue(all(parameter.grad is None for parameter in other.net.parameters()))
                updated = ppo_update(raw, net, optim, rows, device, **kwargs)
                self.assertLess(updated[0]["first_minibatch_ratio_max_abs_error"], 2e-5)
                return updated

            with patch("ptcg.stage1_league_train.ppo_update", side_effect=inspect):
                league.update()
                self.assertEqual(tested, {"main"})
                for other in league.learners[1:]:
                    self.assertSameNet(other.net, initial[other.id])
                for _ in range(6):
                    league.update()
            self.assertEqual(tested, set(initial))
            self.assertEqual(league.interactions, 7 * 72)
            for learner in league.learners:
                frozen = league.store.get(league.initial[learner.id])
                self.assertTrue(all(not parameter.requires_grad for parameter in frozen.parameters()))
                self.assertSameNet(frozen, initial[learner.id])

    def test_qualification_and_promotion_resets(self):
        cfg = config(min_cycle=2, max_cycle=4, qualification_games=8, qualification_every=1, publish_every=1)
        with tempfile.TemporaryDirectory() as directory, LeagueTrainer(directory, "cpu", cfg) as league:
            main, me, lea, leb = league.learners
            me.updates = 1
            with patch.object(league, "compare") as compare:
                league.advance(me)
                compare.assert_not_called()
            me.updates = 2
            with patch.object(league, "compare", return_value=dict(valid_games=8, points=5.6, win_rate=.7, decisions=80)):
                league.advance(me)
            self.assertFalse(league.history)
            first = next(me.net.parameters())
            with torch.no_grad():
                first.add_(0.5)
            altered = first.detach().clone()
            old_optimizer = me.optimizer
            me.updates = 3
            with patch.object(league, "compare", return_value=dict(valid_games=8, points=6, win_rate=.75, decisions=80)):
                league.advance(me)
            promoted = league.history[0]
            self.assertTrue(torch.equal(next(league.store.get(promoted).parameters()), altered))
            self.assertFalse(torch.equal(next(me.net.parameters()), altered))
            self.assertIsNot(me.optimizer, old_optimizer)
            self.assertFalse(me.optimizer.state)
            self.assertEqual((me.generation, me.cycle_start), (1, 3))
            self.assertFalse(league.payoff.dynamic)
            self.assertEqual(league.promotions[-1]["reset"]["mode"], "fixed_initial")
            main.updates = 50
            league.advance(main)
            lea.updates = 2
            lea.spec = replace(lea.spec, reset_probability=0)
            with patch.object(league, "compare", side_effect=[dict(valid_games=8, points=8, win_rate=1, decisions=80),
                                                             dict(valid_games=8, points=2, win_rate=.25, decisions=80)]):
                league.advance(lea)
            self.assertEqual(len(league.history), 2)
            lea.updates = 4
            before = lea.optimizer
            league.advance(lea)
            self.assertIs(lea.optimizer, before)
            self.assertEqual((lea.generation, lea.cycle_start), (1, 4))
            self.assertEqual(league.promotions[-1]["reason"], "cycle_limit")
            for mode in ("recent_main", "historical", "random", "hybrid"):
                leb.spec = replace(leb.spec, reset=mode, hybrid={"recent_main": 1})
                actual = league.reset_learner(leb)
                self.assertEqual(actual["mode"], "recent_main" if mode == "hybrid" else mode)
                if mode in {"recent_main", "hybrid"}:
                    self.assertSameNet(leb.net, main.net.state_dict())

    def test_resume_matches_continuous_updates_with_deterministic_engine_fixture(self):
        cfg = config(min_cycle=2, max_cycle=2, publish_every=1, main_snapshot_every=1)

        def deterministic_rollout(league, learner, window):
            opponent = window.choose(learner.match_rng)
            learner.sampler.prepare(learner.updates + 1)
            learner.sampler.draw(learner.deck_rng, True)
            points = int(learner.action_rng.random() > 0.5)
            if opponent != window.self_play.id:
                league.payoff.record(window.live, window.versions[opponent], points, 1, league.tick)
            learner.opponent_rng.random()
            learner.interactions += cfg.interactions_per_update
            league.interactions += cfg.interactions_per_update
            learner.windows += 1
            samples = _samples(learner.net, "cpu")
            for row in samples:
                row.update(normalized_entropy_sum=1.0, entropy_steps=1, on_policy=True)
            learner.buffer = RolloutRows(samples)
            return []

        with tempfile.TemporaryDirectory() as directory, patch.object(LeagueTrainer, "rollout", deterministic_rollout):
            a = Path(directory) / "a"
            b = Path(directory) / "b"
            with LeagueTrainer(a, "cpu", cfg) as uninterrupted, LeagueTrainer(b, "cpu", cfg) as first:
                for _ in range(4):
                    self.assertEqual(uninterrupted.update(), first.update())
                first.save()
                with LeagueTrainer(b, "cpu", cfg, resume=True) as restored:
                    for _ in range(5):
                        self.assertEqual(uninterrupted.update(), restored.update())
                    self.assertEqual(uninterrupted.history, restored.history)
                    self.assertEqual(uninterrupted.payoff.state(), restored.payoff.state())
                    self.assertEqual(uninterrupted.promotions, restored.promotions)
                    for expected, actual in zip(uninterrupted.learners, restored.learners):
                        self.assertSameNet(actual.net, expected.net.state_dict())
                        self.assertEqual(actual.samples, expected.samples)
                        self.assertEqual(actual.ppo_rng.bit_generator.state, expected.ppo_rng.bit_generator.state)

    def test_deck_distribution_matches_stage_one_sampler(self):
        cfg = config(deck_mode="pool", sampling=replace(config().sampling, opponent_sampling="archetype"))
        with tempfile.TemporaryDirectory() as directory, LeagueTrainer(directory, "cpu", cfg) as league:
            baseline = DeckSampler(load_stage1_training_pool("pool", include_metadata=True), cfg.sampling)
            baseline.prepare(1)
            for learner in league.learners:
                learner.sampler.prepare(1)
                self.assertEqual(learner.sampler.probabilities(), baseline.probabilities())
                rng1, rng2 = random.Random(318), random.Random(318)
                for i in range(500):
                    self.assertEqual(learner.sampler.draw(rng1, i % 2)["id"],
                                     baseline.draw(rng2, i % 2)["id"])


class EvaluationTests(unittest.TestCase):
    def test_balanced_schedule_and_uncertainty(self):
        seen = []

        def play(_a, _b, left, right, *, seat, first, seed, **kwargs):
            seen.append((left[0], right[0], seat, first, seed))
            return dict(result=seat, decisions=5, candidate_seat=seat)

        decks = [dict(id=str(i), cards=[i] * 60) for i in (1, 2)]
        with patch("ptcg.stage1_league_eval.play", side_effect=play):
            result = evaluate_pair(None, None, decks, games=16, seed=42, max_decisions=100)
        self.assertEqual(len(set(seen)), 16)
        self.assertEqual(result["valid_blocks"], 2)
        self.assertLess(result["score_ci95"][0], 1)
        self.assertEqual(result["win_rate"], 1)
        self.assertIsNone(summarize_pair([dict(result=-2, candidate_seat=0, block=1)])["score_rate"])

    def test_native_worker_and_inference_use_same_observation_mask_and_action(self):
        model_cfg = config()
        deck = load_sample_deck()
        with tempfile.TemporaryDirectory() as directory, LeagueTrainer(directory, "cpu", model_cfg) as league:
            policy = league.frozen_live(league.main)
            histories = [VisibleHistory(league.history_events) for _ in range(2)]
            commands = [("start", (deck, deck))]
            seen = []
            rng = np.random.default_rng(44)

            def inspect(obs, cards, history):
                actual = encode_decision(obs, cards, history)
                seat = obs["current"]["yourIndex"]
                deployment_history = histories[seat]
                deployment_history.observe(obs)
                expected = encode_decision(obs, cards, deployment_history)
                for key in expected:
                    np.testing.assert_array_equal(actual[key], expected[key])
                action = policy.act(obs, cards, deployment_history, rng, True)
                self.assertEqual(action, policy.model.infer([actual], "cpu", rng, True)[0][0])
                batch = policy.model.collate([dict(actual, action=action, selection_length=len(action))])
                self.assertEqual(int(batch["opt_valid"].sum()), len(obs["select"]["option"]))
                seen.append((seat, action))
                return actual

            def send(response):
                request, _ = response
                commands.append(("step", seen[-1][1]) if request is not None and len(seen) < 20 else ("close", None))

            connection = SimpleNamespace(recv=lambda: commands.pop(0), send=send, close=lambda: None)
            with patch("ptcg.rollout.encode_decision", side_effect=inspect):
                _worker(connection, 21, league.history_events, per_seat_history=True)
            self.assertGreater(len(seen), 5)
            self.assertEqual({seat for seat, _ in seen}, {0, 1})
            replay = {}

            def human(obs, annotate):
                annotate("review this decision")
                return list(range(obs["select"]["minCount"]))

            play_human(policy, [deck, deck], 0, 17, 8, True, replay, human)
            self.assertEqual(len(replay["decisions"]), 8)
            self.assertEqual(replay["reason"], "decision_limit")
            self.assertTrue(replay["annotations"])


if __name__ == "__main__":
    unittest.main()
