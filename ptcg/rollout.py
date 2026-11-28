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
    """Own `games` CGGame objects; talk to master via conn.

    Protocol per tick:
      worker -> master: {"req": [per-game encoded decision], "fin": [per-game finish report]}
      master -> worker: {"act": {gid: [option indices]}}
    """
    rng = random.Random(seed + worker_id * 9176)
    from ptcg.envs.cg_env import CGGame  # engine import inside worker

    def make_deck():
        if deck_mode == "random":
            return generate_random_deck(rng)
        return list(sample_deck)

    state: dict[int, dict] = {}
    next_gid = 0

    def new_game() -> dict:
        nonlocal next_gid
        while True:
            d = make_deck()
            g = CGGame(d, d, max_decisions=max_decisions)  # mirror for v1
            try:
                obs = g.reset()
                break
            except RuntimeError:
                continue
        st = dict(game=g, obs=obs, alive=True)
        state[next_gid] = st
        next_gid += 1
        return st

    for _ in range(games):
        new_game()

    try:
        while True:
            msg = conn.recv()
            if msg == "close":
                break
            # msg = {"tick": n}
            reqs, fins = [], []
            for gid, st in state.items():
                if not st["alive"]:
                    continue
                obs = st["obs"]
                cur = obs.get("current") or {}
                if obs.get("select") is None or cur.get("result", -1) != -1:
                    fins.append(dict(gid=gid, seat=cur.get("yourIndex", 0),
                                     result=cur.get("result", -1), done=True))
                    new_game()  # keep pool width constant
                    continue
                feats = E.encode_decision(obs)
                feats["gid"] = gid
                feats["seat"] = int(cur.get("yourIndex", 0))
                feats["action"] = []
                reqs.append(feats)
            conn.send({"req": reqs, "fin": fins})
            acts = conn.recv()["act"]
            for gid, action in acts.items():
                st = state[gid]
                try:
                    res = st["game"].step(action)
                except (IndexError, ValueError):
                    # illegal combo -> fallback random legal subset
                    res = None
                    try:
                        res = st["game"].step(_random_action(st["obs"]))
                    except Exception:
                        res = None
                if res is None:
                    cur = st["obs"].get("current") or {}
                    fins.append(dict(gid=gid, seat=cur.get("yourIndex", 0),
                                     result=2, done=True))  # count as draw
                    new_game()
                    continue
                st["obs"] = res.obs
                if res.done:
                    fins.append(dict(gid=gid, seat=res.current_player,
                                     result=res.winner, done=True))
                    new_game()
    finally:
        for st in state.values():
            st["game"].close()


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
        pending = {id(c): 0 for c in self.conns}
        t0 = time.time()
        while len(samples) < target_samples:
            for c in self.conns:
                if c.poll():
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
            if time.time() - t0 > 600:
                break
        return samples, fins


def torch_stack(xs):
    import torch
    return torch.from_numpy(np.stack(xs))


def to_device(tb, device):
    return {k: v.to(device) for k, v in tb.items()}
