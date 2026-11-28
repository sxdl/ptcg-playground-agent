"""Multiprocess self-play rollout: worker processes own games, master batches inference."""
from __future__ import annotations

import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np

from . import encode as E
from .decks import generate_random_deck, load_sample_deck


def _random_action(obs: dict) -> list[int]:
    sel = obs["select"]
    n = len(sel["option"])
    k = min(int(sel["maxCount"]), n)
    return random.sample(range(n), k)


def _workerproc(worker_id: int, games: int, deck_mode: str, sample_deck: list[int],
                max_decisions: int, conn, seed: int):
    """Own games SEQUENTIALLY (engine supports one active battle per process).

    Parallelism comes from the number of worker processes. Per tick the worker
    sends at most ONE decision request (its single active game).
    """
    rng = random.Random(seed + worker_id * 9176)
    from ptcg.envs.cg_env import CGGame  # engine import inside worker

    def make_deck():
        if deck_mode == "random":
            return generate_random_deck(rng)
        return list(sample_deck)

    def new_game():
        while True:
            d = make_deck()
            g = CGGame(d, d, max_decisions=max_decisions)
            try:
                obs = g.reset()
                return g, obs
            except RuntimeError:
                continue

    game, obs = new_game()
    gid = worker_id * games  # stable id space per worker
    local = 0
    pending_fins: list[dict] = []   # step-phase finishes, flushed next tick
    try:
        while True:
            msg = conn.recv()
            if msg == "close":
                break
            reqs: list = []
            fins = pending_fins      # flush step-phase finishes
            pending_fins = []
            cur = obs.get("current") or {}
            if obs.get("select") is None or cur.get("result", -1) != -1:
                fins.append(dict(gid=gid, seat=cur.get("yourIndex", 0),
                                 result=cur.get("result", -1), done=True))
                game.close()
                game, obs = new_game()
                gid += 1
            else:
                feats = E.encode_decision(obs)
                feats["gid"] = gid
                feats["seat"] = int(cur.get("yourIndex", 0))
                feats["action"] = []
                reqs.append(feats)
            conn.send({"req": reqs, "fin": fins})
            rep = conn.recv()
            if rep == "close":
                return
            acts = rep["act"]
            for action in acts.values():
                try:
                    res = game.step(action)
                except (IndexError, ValueError):
                    res = None
                    try:
                        res = game.step(_random_action(obs))
                    except Exception:
                        res = None
                if res is None:
                    cur2 = obs.get("current") or {}
                    pending_fins.append(dict(gid=gid, seat=cur2.get("yourIndex", 0),
                                     result=2, done=True))
                    game.close()
                    game, obs = new_game()
                    gid += 1
                    continue
                obs = res.obs
                if res.done:
                    pending_fins.append(dict(gid=gid, seat=res.current_player,
                                     result=res.winner, done=True))
                    game.close()
                    game, obs = new_game()
                    gid += 1
            local += 1
            if local % 200 == 0:
                sel = obs.get("select") or {}
                cur = obs.get("current") or {}
                print(f"[w{worker_id}] tick={local} gid={gid} turn={cur.get('turn')} "
                      f"n_opt={len(sel.get('option') or [])} type={sel.get('type')} "
                      f"minC={sel.get('minCount')} maxC={sel.get('maxCount')} "
                      f"decisions={game._decisions}", flush=True)
    finally:
        game.close()


class RolloutCollector:
    """Master-side collector: drives workers, returns (samples, finish_reports)."""

    def __init__(self, n_workers: int, games_per_worker: int, deck_mode: str = "sample",
                  max_decisions: int = 1000, seed: int = 0):
        ctx = mp.get_context("spawn")
        sample_deck = load_sample_deck()
        self.conns, self.procs = [], []
        for w in range(n_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_workerproc,
                args=(w, games_per_worker, deck_mode, sample_deck, max_decisions, child,
                      seed + 1000 * w),
                daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self.n_games = n_workers * games_per_worker
        for c in self.conns:
            c.send({"tick": 0})  # kick off the first collection round

    def close(self):
        for c in self.conns:
            try:
                c.send("close")
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3)

    def collect(self, net, device, target_samples: int, deterministic: bool = False):
        """Drive workers until target_samples decisions are collected (plus finishes).

        Returns samples: list of dicts with feature arrays + action + seat + value.
        """
        samples: list[dict] = []
        fins: list[dict] = []
        ticks = 0
        t0 = time.time()
        while len(samples) < target_samples:
            for c in self.conns:
                while c.poll():
                    ticks += 1
                    try:
                        msg = c.recv()
                    except EOFError:
                        raise RuntimeError("a worker process died; check worker logs")
                    for f in msg["fin"]:
                        fins.append(f)
                    if msg["req"]:
                        batch = {k: [s[k] for s in msg["req"]] for k in
                                 ("global", "token_feat", "token_cid", "token_mask",
                                  "opt_feat", "opt_cid", "n_opt", "min_count", "max_count")}
                        tb = {k: torch_stack(v) for k, v in batch.items()}
                        tb = to_device(tb, device)
                        acts, vals = net.act(tb, deterministic=deterministic)
                        out = {}
                        for i, s in enumerate(msg["req"]):
                            s2 = dict(s)
                            s2["action"] = acts[i]
                            s2["value"] = float(vals[i])
                            samples.append(s2)
                            out[s2["gid"]] = acts[i]
                        c.send({"act": out})
                        c.send({"tick": 1})  # worker loops back to recv
            if time.time() - t0 > 900:
                break
        self.last_debug = dict(ticks=ticks, fins=len(fins), samples=len(samples),
                               t=round(time.time() - t0, 1))
        return samples, fins


def torch_stack(xs):
    import torch
    return torch.from_numpy(np.stack(xs))


def to_device(tb, device):
    return {k: v.to(device) for k, v in tb.items()}
