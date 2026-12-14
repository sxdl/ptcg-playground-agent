"""Batched fixed-policy deck evaluation with one native engine per worker."""
from contextlib import contextmanager
import itertools
import multiprocessing as mp
import time


class RemoteGreedyPolicy:
    def __init__(self, conn, history_events):
        self.conn, self.history_events = conn, history_events

    def act(self, obs, deck, history, rng, deterministic):
        from .stage1_encode import encode_decision

        menu = obs["select"]
        if menu["maxCount"] == 0:
            return []
        if menu["minCount"] == menu["maxCount"] == len(menu["option"]) == 1:
            return [0]
        self.conn.send(("decision", encode_decision(obs, deck, history)))
        return self.conn.recv()


def worker(conn, history_events, max_decisions):
    from .stage1_eval import play

    policy = RemoteGreedyPolicy(conn, history_events)
    with conn:
        while True:
            try:
                task = conn.recv()
            except EOFError:
                return
            if task is None:
                return
            cards, opponent, seat, first, seed = task
            try:
                game = play(policy, policy, cards, opponent, seat=seat, first=first, seed=seed,
                            deterministic=True, max_decisions=max_decisions, per_seat_history=True)
                winner = game["result"]
                outcome = (2 if winner == 2 else int(winner == seat)) if winner in (0, 1, 2) else -1
            except RuntimeError as exc:
                if not str(exc).startswith("engine rejected deck:"):
                    conn.send(("error", repr(exc)))
                    return
                outcome = -1
            except Exception as exc:
                conn.send(("error", repr(exc)))
                return
            conn.send(("result", outcome))


@contextmanager
def engine_workers(workers, history_events, max_decisions, *, target=worker):
    context = mp.get_context("spawn")
    slots = []
    try:
        for _ in range(workers):
            parent, child = context.Pipe()
            proc = context.Process(target=target, args=(child, history_events, max_decisions), daemon=True)
            try:
                proc.start()
            except Exception:
                parent.close()
                raise
            finally:
                child.close()
            slots.append((parent, proc))
        yield [parent for parent, _ in slots]
    finally:
        for parent, proc in slots:
            parent.close()
            if proc.is_alive():
                proc.terminate()
        for _, proc in slots:
            proc.join()
            proc.close()


def tasks(candidates, opponents, games, seed, seen):
    for c, o in itertools.product(range(len(candidates)), range(len(opponents))):
        for game in range(games):
            key = (c, o, game)
            if key in seen:
                continue
            seat, first_relative = divmod((c + o + game) % 4, 2)
            first = seat if first_relative == 0 else 1 - seat
            task_seed = seed + (c * len(opponents) + o) * 2**20 + game
            yield key, (candidates[c]["cards"], opponents[o]["cards"], seat, first, task_seed)


def evaluate(policy, slots, database, version, candidates, opponents, games, seed):
    import numpy as np

    query = "SELECT candidate, opponent, game FROM games WHERE version = ? AND game < ?"
    seen = set(database.execute(query, (version, games)))
    total = len(candidates) * len(opponents) * games
    pending = iter(tasks(candidates, opponents, games, seed, seen))
    active = {}

    def start(conn):
        item = next(pending, None)
        if item is not None:
            key, request = item
            conn.send(request)
            active[conn] = key

    print(f"{version}: {len(seen)}/{total} games", flush=True)
    for conn in slots:
        start(conn)
    count, started = len(seen), time.monotonic()
    rng = np.random.default_rng(seed)
    results = []
    while active:
        decisions = []
        for conn, key in list(active.items()):
            if not conn.poll(120):
                raise TimeoutError(f"engine worker timed out for {version} matchup {key}")
            kind, value = conn.recv()
            if kind == "decision":
                decisions.append((conn, value))
            elif kind == "result":
                results.append((version, *key, value))
                del active[conn]
                start(conn)
            else:
                raise RuntimeError(f"{version} matchup {key}: {value}")
        if len(results) >= 200 or (results and not active):
            with database:
                database.executemany("INSERT INTO games VALUES (?, ?, ?, ?, ?)", results)
            count += len(results)
            rate = (count - len(seen)) / max(time.monotonic() - started, 0.01)
            print(f"{version}: {count}/{total} games ({rate:.1f}/s)", flush=True)
            results.clear()
        if decisions:
            batch = [request for _, request in decisions]
            for (conn, _), result in zip(decisions, policy.model.infer(batch, policy.device, rng, True), strict=True):
                conn.send(result[0])
    if count != total:
        raise RuntimeError(f"expected {total} games for {version}, got {count}")
