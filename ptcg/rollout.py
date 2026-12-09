"""Stage One rollout windows. Every transition has a known successor or outcome."""
from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import wait
import random
import time

import numpy as np

from .stage1_encode import VisibleHistory, encode_decision
from .stage1_metrics import TokenProfile


def _worker(conn, max_decisions, history_events):
    from .envs.cg_env import CGGame

    game = None
    try:
        while True:
            command, payload = conn.recv()
            if command == "close":
                break
            if command == "start":
                if game is not None:
                    game.close()
                game = CGGame(*payload, max_decisions=max_decisions)
                decks = payload
                history = VisibleHistory(history_events)
                try:
                    obs = game.reset()
                except RuntimeError as exc:
                    conn.send((None, {"reason": "deck_rejected", "error": str(exc)}))
                    continue
                result, decisions = -1, 0
            else:
                try:
                    step = game.step(payload)
                except (IndexError, ValueError) as exc:
                    conn.send((None, dict(reason="engine_rejected_action", error=repr(exc))))
                    continue
                obs, result, decisions = step.obs, step.winner, step.decisions
            current = obs.get("current") or {}
            request = None
            if obs.get("select") is not None and result not in (0, 1, 2):
                history.observe(obs)
                request = encode_decision(obs, decks[current["yourIndex"]], history)
                request["seat"] = int(current["yourIndex"])
            finish = None
            if result in (0, 1, 2):
                finish = dict(terminated=True, result=result, decisions=decisions, reason="terminal")
            elif result == -2 or request is None:
                finish = dict(terminated=False, result=None, decisions=decisions,
                              reason="decision_limit" if result == -2 else "no_successor")
            conn.send((request, finish))
    except EOFError:
        pass
    finally:
        if game is not None:
            game.close()
        conn.close()


class RolloutCollector:
    WORKER_TIMEOUT = 120.0

    def __init__(self, n_workers, max_decisions, seed, sampler, history_events=128, opponents=None, profile=False,
                 *, rank=0, world=1):
        self.ctx = mp.get_context("spawn")
        self.rng = random.Random(seed)
        self.action_rng = np.random.default_rng(seed)
        self.max_decisions, self.sampler = max_decisions, sampler
        self.history_events = history_events
        self.opponents = opponents
        self.profile = profile
        self.next_gid, self.gid_stride = rank, world
        self.offset = 0
        self.slots = [self._spawn() for _ in range(n_workers)]

    def _spawn(self):
        parent, child = self.ctx.Pipe()
        proc = self.ctx.Process(target=_worker, args=(child, self.max_decisions, self.history_events), daemon=True)
        proc.start()
        child.close()
        return dict(conn=parent, proc=proc, request=None, decisions=0)

    @staticmethod
    def _stop(slot):
        proc, conn = slot["proc"], slot["conn"]
        try:
            conn.send(("close", None))
        except OSError:
            pass
        conn.close()
        proc.join(timeout=0.3)
        if proc.is_alive():
            proc.terminate()
            proc.join()

    def close(self):
        for slot in self.slots:
            self._stop(slot)

    def _exchange(self, commands):
        if not commands:
            return {}
        started = time.perf_counter()
        pending = {self.slots[i]["conn"]: i for i in commands}
        responses = {}
        for conn, i in list(pending.items()):
            try:
                conn.send(commands[i])
            except OSError:
                responses[i] = (None, None)
                del pending[conn]
        deadline = time.monotonic() + self.WORKER_TIMEOUT
        while pending:
            ready = wait(list(pending), timeout=max(0, deadline - time.monotonic()))
            if not ready:
                break
            for conn in ready:
                i = pending.pop(conn)
                try:
                    responses[i] = conn.recv()
                except OSError:
                    responses[i] = (None, None)
                except EOFError:
                    responses[i] = (None, None)
        responses.update({i: (None, None) for i in pending.values()})
        self.diagnostics["worker_wait_seconds"] += time.perf_counter() - started
        self.diagnostics["worker_commands"] += len(commands)
        self.diagnostics["worker_exchange_failures"] += sum(request is None and finish is None
                                                           for request, finish in responses.values())
        return responses

    def _start(self, indices):
        pending = indices
        for _ in range(30):
            commands = {}
            for i in pending:
                opponent = self.opponents.choose(self.rng) if self.opponents is not None else None
                learner = self.rng.randrange(2)
                pair = [self.sampler.draw(self.rng, learner == seat) for seat in range(2)]
                self.slots[i].update(gid=self.next_gid, decisions=0, opponent=opponent, learner=learner,
                                     deck_ids=tuple(deck["id"] for deck in pair))
                self.next_gid += self.gid_stride
                commands[i] = ("start", tuple(deck["cards"] for deck in pair))
            pending = []
            for i, (request, finish) in self._exchange(commands).items():
                if finish is None and request is not None:
                    self.slots[i]["request"] = request
                else:
                    pending.append(i)
                    if finish is None:
                        self._stop(self.slots[i])
                        self.slots[i] = self._spawn()
                    else:
                        self.diagnostics["deck_rejections"] += finish["reason"] == "deck_rejected"
                        print(f"[rollout] start failed: {finish}", flush=True)
            if not pending:
                return
        raise RuntimeError("could not start legal Stage One games after 30 attempts")

    def collect(self, net, device, target_samples):
        samples, finishes, tails = [], [], {}
        self.diagnostics = dict(worker_wait_seconds=0.0, worker_commands=0, worker_exchange_failures=0, deck_rejections=0)
        tokens = TokenProfile() if self.profile else None
        learned = 0
        failures = 0
        while learned < target_samples:
            size = min(len(self.slots), target_samples - learned)
            indices = [(self.offset + j) % len(self.slots) for j in range(size)]
            self.offset = (self.offset + size) % len(self.slots)
            self._start([i for i in indices if self.slots[i]["request"] is None])
            groups = {}
            for i in indices:
                slot = self.slots[i]
                key = slot["opponent"] if slot["learner"] != slot["request"]["seat"] else None
                groups.setdefault(key, []).append(i)
            inferences, on_policy = {}, set(groups.get(None, ()))
            for key, group in groups.items():
                requests = [self.slots[i]["request"] for i in group]
                if tokens is not None:
                    tokens.observe(requests)
                actor = net if key is None else self.opponents.get(key)
                results = actor.infer(requests, device, self.action_rng)
                if key is not None:
                    # GAE crosses opponent actions using the main critic's legal observation.
                    if tokens is not None:
                        tokens.observe(requests)
                    values = net.infer(requests, device, self.action_rng, values_only=True)
                    results = [(action, value, logp, ent, steps)
                               for (action, _, logp, ent, steps), value in zip(results, values)]
                inferences.update(zip(group, results))
            responses = self._exchange({i: ("step", inferences[i][0]) for i in indices})
            for i in indices:
                slot = self.slots[i]
                gid = slot["gid"]
                request, finish = responses[i]
                before = slot["request"]
                action, value, logp, ent, ent_steps = inferences[i]
                deck_ids = slot["deck_ids"]
                learner_decks = deck_ids if slot["opponent"] is None else (deck_ids[slot["learner"]],)
                context = dict(gid=gid, historical_opponent=slot["opponent"] is not None, deck_ids=deck_ids,
                               learner_decks=learner_decks, learner=slot["learner"])
                if finish is not None and finish["reason"] == "engine_rejected_action":
                    raise RuntimeError(f"engine rejected legal selection {action}: {finish['error']}")
                if request is None and (finish is None or not finish["terminated"]):
                    # No verified successor for this action. The last verified state
                    # can still bootstrap earlier decisions in this window.
                    tails[gid] = before
                    finishes.append(dict(context, terminated=False, result=None, decisions=slot["decisions"],
                                         reason="worker_failure" if finish is None else finish["reason"]))
                    self._stop(slot)
                    self.slots[i] = self._spawn()
                    failures += 1
                    if failures > max(8, 2 * len(self.slots)):
                        raise RuntimeError("repeated engine failures in Stage One rollout")
                    continue
                if i in on_policy:
                    samples.append(dict(before, gid=gid, action=action, selection_length=len(action), value=value,
                                        old_logp=logp, normalized_entropy_sum=ent, entropy_steps=ent_steps,
                                        on_policy=True, deck_id=deck_ids[before["seat"]]))
                else:
                    samples.append(dict(gid=gid, seat=before["seat"], value=value, on_policy=False))
                learned += i in on_policy
                slot["decisions"] += 1
                slot["request"] = request if finish is None else None
                if finish is not None:
                    finishes.append(dict(finish, **context))
                if request is None:
                    tails.pop(gid, None)
                else:
                    tails[gid] = request
        # Only trajectories collected in this window need values. The successor
        # requests remain waiting for the next rollout version to act on them.
        active = {sample["gid"] for sample in samples}
        tails = {gid: request for gid, request in tails.items() if gid in active}
        if tokens is not None and tails:
            tokens.observe(list(tails.values()))
        values = net.infer(list(tails.values()), device, self.action_rng, values_only=True) if tails else []
        bootstrap = {gid: (request["seat"], value) for (gid, request), value in zip(tails.items(), values)}
        self.token_profile = tokens
        return samples, finishes, bootstrap
