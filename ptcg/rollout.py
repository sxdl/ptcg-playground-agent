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
                max_decisions: int, conn, seed: int, gid_base: int = 0, pool: list = None):
    """Own games SEQUENTIALLY (engine supports one active battle per process).

    Parallelism comes from the number of worker processes. Per tick the worker
    sends at most ONE decision request (its single active game).
    """
    rng = random.Random(seed + worker_id * 9176)
    from ptcg.envs.cg_env import CGGame  # engine import inside worker

    from ptcg.decks import sample_pool_pair, top_ladder_decks
    ladder_subset = None
    def make_deck():
        """returns (deck0, deck1)"""
        if deck_mode == "ladder":
            nonlocal ladder_subset
            if ladder_subset is None:
                ladder_subset = top_ladder_decks(30)
            weights = [max(int(d.get("matches", 0)), 0) + 1 for d in ladder_subset]
            d0 = rng.choices(ladder_subset, weights=weights)[0]["cards"]
            d1 = rng.choices(ladder_subset, weights=weights)[0]["cards"]
            return d0, d1
        if deck_mode == "pool":
            return sample_pool_pair(pool, rng)
        if deck_mode == "random":
            return generate_random_deck(rng), generate_random_deck(rng)
        d = list(sample_deck)
        return d, d

    def new_game():
        attempts = 0
        while True:
            attempts += 1
            d0, d1 = make_deck()
            g = CGGame(d0, d1, max_decisions=max_decisions)
            try:
                obs = g.reset()
                return g, obs
            except RuntimeError:
                if attempts >= 30:  # hopeless pool entry -> sample deck fallback
                    g = CGGame(sample_deck, sample_deck, max_decisions=max_decisions)
                    return g, g.reset()

    game, obs = new_game()
    gid = gid_base  # unique per worker, unique across respawns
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
    """Master-side collector with a watchdog.

    Workers each own ONE active game (engine constraint). The master batches
    inference across workers. A watchdog respawns workers that stop responding
    (e.g. engine native hang inside battle_select), so a single stuck game can
    never freeze the whole training run.
    """

    WORKER_TIMEOUT = 120.0     # seconds without a reply -> respawn worker
    HEARTBEAT = 60.0           # master progress print interval

    def __init__(self, n_workers: int, games_per_worker: int, deck_mode: str = "pool",
                  max_decisions: int = 1000, seed: int = 0, deck_pool: list | None = None):
        ctx = mp.get_context("spawn")
        sample_deck = load_sample_deck()
        if deck_pool is None:
            from ptcg.decks import load_deck_pool
            deck_pool = load_deck_pool()
        self.deck_pool = deck_pool
        self.n_slots = n_workers
        self.games_per_worker = games_per_worker
        self.deck_mode = deck_mode
        self.sample_deck = sample_deck
        self.max_decisions = max_decisions
        self.seed = seed
        self.gid_base_counter = 1_000_000   # respawned workers get unique gid spaces
        self.slots: list[dict] = []
        for w in range(n_workers):
            self.slots.append(self._spawn_slot(w))
        self.n_games = n_workers * games_per_worker
        for s in self.slots:
            s["conn"].send({"tick": 0})

    # -- worker lifecycle --------------------------------------------------
    def _spawn_slot(self, slot_id: int) -> dict:
        ctx = mp.get_context("spawn")
        gid_base = self.gid_base_counter
        self.gid_base_counter += 1_000_000
        parent, child = ctx.Pipe()
        proc = ctx.Process(
            target=_workerproc,
            args=(slot_id, self.games_per_worker, self.deck_mode, self.sample_deck,
                  self.max_decisions, child, self.seed + 1000 * slot_id, gid_base,
                  self.deck_pool),
            daemon=True)
        proc.start()
        child.close()
        return dict(slot=slot_id, conn=parent, proc=proc,
                    last_seen=time.time(), outstanding=False, req_time=None)

    def _kill_slot(self, s: dict):
        try:
            s["proc"].terminate()
        except Exception:
            pass
        try:
            s["conn"].close()
        except Exception:
            pass

    def _respawn_slot(self, s: dict):
        print(f"[master] worker slot {s['slot']} unresponsive {self.WORKER_TIMEOUT:.0f}s "
              f"(last gid={s.get('last_gid')}) -> respawning", flush=True)
        self._kill_slot(s)
        new = self._spawn_slot(s["slot"])
        new["conn"].send({"tick": 0})
        self.slots[s["slot"]] = new

    def close(self):
        for s in self.slots:
            try:
                s["conn"].send("close")
            except Exception:
                pass
        for s in self.slots:
            s["proc"].join(timeout=3)
            if s["proc"].is_alive():
                s["proc"].terminate()

    # -- collection --------------------------------------------------------
    def collect(self, net, device, target_samples: int, deterministic: bool = False):
        """Drive workers until target_samples decisions are collected (plus finishes)."""
        samples: list[dict] = []
        fins: list[dict] = []
        ticks = 0
        t0 = time.time()
        last_hb = t0
        stalled = False
        while len(samples) < target_samples:
            now = time.time()
            # watchdog: respawn unresponsive workers
            for s in self.slots:
                if s["outstanding"] and now - s["req_time"] > self.WORKER_TIMEOUT:
                    self._respawn_slot(s)
            # heartbeat (+ master RSS memory watch: OOM/leak detector)
            if now - last_hb > self.HEARTBEAT:
                outst = sum(1 for s in self.slots if s["outstanding"])
                rss = ""
                try:
                    for line in open("/proc/self/status"):
                        if line.startswith("VmRSS"):
                            rss = " rss=" + line.split(":")[1].strip()
                            break
                except Exception:
                    pass
                print(f"[master] t={now - t0:.0f}s samples={len(samples)} fins={len(fins)} "
                      f"ticks={ticks} outstanding={outst}/{len(self.slots)}{rss}", flush=True)
                last_hb = now
            # 1) drain all pending messages, accumulate cross-connection batch
            msg_by_conn = []
            for s in self.slots:
                c = s["conn"]
                while c.poll():
                    ticks += 1
                    s["last_seen"] = time.time()
                    s["outstanding"] = False   # worker spoke -> responsive again
                    try:
                        msg = c.recv()
                    except (EOFError, ConnectionResetError):
                        print(f"[master] worker slot {s['slot']} died -> respawning", flush=True)
                        self._respawn_slot(s)
                        break
                    for f in msg["fin"]:
                        fins.append(f)
                    if msg["req"]:
                        msg_by_conn.append((s, msg["req"]))
            if not msg_by_conn:
                time.sleep(0.002)
                continue
            # 2) one batched forward for all accumulated decisions
            all_reqs = [rq for _, rl in msg_by_conn for rq in rl]
            batch = {k: [rq[k] for rq in all_reqs] for k in
                     ("global", "token_feat", "token_cid", "token_mask",
                      "opt_feat", "opt_cid", "n_opt", "min_count", "max_count")}
            tb = {k: torch_stack(v) for k, v in batch.items()}
            tb = to_device(tb, device)
            acts, vals = net.act(tb, deterministic=deterministic)
            # 3) split actions back per connection and reply
            i0 = 0
            for s, rl in msg_by_conn:
                out = {}
                for rq in rl:
                    a = acts[i0]
                    rq["action"] = a
                    rq["value"] = float(vals[i0])
                    samples.append(rq)
                    out[rq["gid"]] = a
                    s["last_gid"] = rq["gid"]
                    i0 += 1
                s["outstanding"] = True
                s["req_time"] = time.time()
                s["conn"].send({"act": out})
                s["conn"].send({"tick": 1})
            if time.time() - t0 > 1800 and len(samples) > 0:
                break
        self.last_debug = dict(ticks=ticks, fins=len(fins), samples=len(samples),
                               t=round(time.time() - t0, 1))
        return samples, fins


def torch_stack(xs):
    import torch
    return torch.from_numpy(np.stack(xs))


def to_device(tb, device):
    return {k: v.to(device) for k, v in tb.items()}
