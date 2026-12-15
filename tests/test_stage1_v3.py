from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from ptcg.scripts.stage1_ddp_check import _samples
from ptcg.scripts.stage1_capacity import load_teacher, training_metrics
from ptcg.scripts.stage1_generalist_eval import panels
from ptcg.scripts.stage1_v3_compare import compare
from ptcg.scripts.stage1_v3_data import EVENTS, split_pool, transitions
from ptcg.scripts.stage1_v3_pretrain import Dynamics, batch_loss, first_logp
from ptcg.stage1_encode import VisibleHistory, encode_decision
from ptcg.stage1_growth import inherit
from ptcg.stage1_league_train import FORMAT
from ptcg.stage1_model import ModelConfig, StageOneNet


class V3Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(1, 32, 4, 64, 8)

    def test_capacity_uses_saved_main_between_publications(self):
        with TemporaryDirectory() as directory:
            league = Path(directory)
            state = dict(format=FORMAT, tick=1234, model_config={}, history_events=128,
                         config=dict(learners=[dict(id="other", role="main_exploiter"),
                                               dict(id="champion", role="main")]),
                         learners=dict(other=dict(updates=700, model={}),
                                       champion=dict(updates=413, model={"w": torch.tensor([5.])})),
                         published=dict(champion=dict(update=410)))
            torch.save(state, league / "league_latest.pt")
            policy, source = load_teacher(league)
            self.assertEqual(source["window"], 1234)
            self.assertEqual(policy["iter"], 413)
            self.assertEqual(policy["model"]["w"].item(), 5.)
            self.assertEqual(policy["history_events"], 128)
            state["config"]["learners"].pop()
            torch.save(state, league / "league_latest.pt")
            with self.assertRaisesRegex(ValueError, "Main"):
                load_teacher(league)
            with self.assertRaisesRegex(FileNotFoundError, "league_latest.pt"):
                load_teacher(league / "missing")

    def test_widen_preserves_trained_affine_norms_and_attention(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            teacher = StageOneNet(self.cfg).eval()
            with torch.no_grad():
                for name, param in teacher.named_parameters():
                    if "norm" in name or "bias" in name or "stop_head" in name:
                        param.add_(torch.randn_like(param) * .15)
            cfg = replace(self.cfg, hidden_dim=80, layers=2, ffn_dim=112, card_embedding_dim=16)
            wide = inherit(teacher, StageOneNet(cfg)).eval()
            batch = teacher.collate(_samples(teacher, "cpu"))
            for name in ("token_cards", "opt_cards"):
                batch[name].random_(1, 100)
            expected, actual = teacher(batch), wide(batch)
            for a, b in zip(expected, actual, strict=True):
                torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-5)
            actual[0].sum().backward()
            first, last = wide.encoder.layers
            grad = first.self_attn.in_proj_weight.grad.view(3, 4, 20, 80)
            self.assertGreater(grad[1, :, 8:].abs().sum().item(), 0.)
            self.assertGreater(last.linear2.weight.grad.abs().sum().item(), 0.)
            with self.assertRaises(ValueError):
                inherit(teacher, StageOneNet(replace(cfg, attention_heads=8)))

    def test_capacity_summary_checks_complete_windows(self):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "large.log"
            ppo = dict(approximate_kl=.002, clip_fraction=.1, first_minibatch_ratio_max_abs_error=1e-5)
            rows = [dict(window=i, ppo=ppo, seconds=2., peak_allocated_mib=i * 10,
                         transitions_by_rank=[10, 20], terminal_games=1, interactions=i * 40)
                    for i in (1, 2)]
            log.write_text("startup\n" + "\n".join(map(json.dumps, rows)))
            stats = training_metrics(log, 2)
            self.assertEqual(stats["samples_per_second"], 15.)
            self.assertEqual(stats["peak_allocated_mib"], 20)
            with self.assertRaises(ValueError):
                training_metrics(log, 3)

    def test_growth_preserves_policy_value_and_all_card_slots(self):
        teacher = StageOneNet(self.cfg).eval()
        student = StageOneNet(replace(self.cfg, layers=3, ffn_dim=128, card_embedding_dim=16)).eval()
        batch = teacher.collate(_samples(teacher, "cpu"))
        for name in ("token_cards", "opt_cards"):
            batch[name].random_(1, 100)
        inherit(teacher, student)
        expected, actual = teacher(batch), student(batch)
        for a, b in zip(expected, actual, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        actual[0].sum().backward()
        self.assertGreater(student.encoder.layers[-1].linear2.weight.grad.abs().sum().item(), 0.)
        with self.assertRaises(ValueError):
            inherit(student, teacher)

    def test_detached_probe_and_legal_stop(self):
        net = StageOneNet(self.cfg)
        teacher = StageOneNet(self.cfg).eval()
        aux = Dynamics(self.cfg.hidden_dim)
        samples = _samples(teacher, "cpu")[1:5]
        batch = net.collate(samples)
        weights = first_logp(torch.zeros(len(samples), batch["opt_valid"].size(1) + 1), batch).exp()
        self.assertEqual(weights[~torch.cat([batch["opt_valid"], (batch["min_count"] == 0)[:, None]], 1)].sum(), 0)
        self.assertTrue((weights[batch["min_count"] == 0, -1] > 0).all())

        def grad(aux_weight, label):
            net.zero_grad()
            rows = [dict(s, events=np.full(len(EVENTS), label, np.float32)) for s in samples]
            loss, _ = batch_loss(net, aux, teacher, rows, SimpleNamespace(aux_weight=aux_weight, bf16=False),
                                 torch.device("cpu"), True)
            loss.backward()
            return net.glob_proj.weight.grad.clone()

        torch.testing.assert_close(grad(0, 1), grad(0, 0))
        self.assertFalse(torch.allclose(grad(1, 1), grad(1, 0)))

    def test_transitions_follow_game_and_original_seat(self):
        def row(seat, hand, gid):
            current = dict(turn=3, yourIndex=seat, players=[dict(handCount=hand), dict(handCount=1)])
            select = dict(type=0, context=0, minCount=1, maxCount=1, option=[dict(type=13), dict(type=14)])
            sample = encode_decision(dict(current=current, select=select), [1] * 60, VisibleHistory())
            return dict(sample, gid=gid, seat=seat, entropy_steps=1)
        data = [row(0, 3, 0), row(0, 2, 1), row(1, 4, 0)]
        entry, = transitions(data)
        expected = {"hand_up", "switch_seat", "main_menu", "can_attack"}
        self.assertEqual({k for k, v in zip(EVENTS, entry["events"]) if v}, expected)
        self.assertNotIn("events", data[0])

    def test_family_split(self):
        pool = [dict(archetype=str(i % 6)) for i in range(30)]
        a, b = split_pool(pool, 7, 2)
        self.assertEqual(len(b), 10)
        self.assertFalse({d["archetype"] for d in a} & {d["archetype"] for d in b})
        self.assertEqual([a, b], split_pool(pool, 7, 2))

    def test_paired_panel_uses_same_matchups(self):
        pool = [dict(id=str(i), archetype=str(i)) for i in range(4)]
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for prefix, seed in (("00", 5), ("01", 5), ("02", 6)):
                for mode, jobs in panels(pool, seed).items():
                    games = [dict(candidate_deck=a["id"], opponent_deck=b["id"], candidate_seat=seat,
                                  candidate_first=first, seed=s, block=block, result=2 if prefix == "00" else seat)
                             for a, b, seat, first, s, block in jobs]
                    report = dict(mode=mode, opponent_sha256="opponent", candidate_sha256=prefix,
                                  seed=seed, inference="greedy", max_decisions=1000, games_detail=games)
                    (folder / f"{prefix}-{mode}.json").write_text(json.dumps(report))
            results = compare(folder)
            self.assertEqual(next(results)["delta_ci95"], [0., 0.])
            self.assertEqual(next(results)["delta_ci95"], [.5, .5])
            with self.assertRaises(ValueError):
                next(results)
