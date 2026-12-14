"""Train independent Stage One Exploiters against a frozen Main u400."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def append(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def read_evaluations(path):
    if not path.is_file():
        return {}
    rows = {}
    with path.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            row = json.loads(line)
            rows[(row["learner"], row["update"], row["phase"])] = row
    return rows


def evaluate_checkpoint(league, learner, frozen, slots, evaluations, args):
    from ptcg.stage1_exploiter_eval import evaluate
    from ptcg.stage1_league import save_checkpoint
    from ptcg.stage1_league_eval import summarize_pair

    update = learner.updates
    directory = league.directory / "evaluations"
    directory.mkdir(exist_ok=True)

    def measure(phase, games, seed):
        key = (learner.id, update, phase)
        if key not in evaluations:
            rows = evaluate(learner, frozen, slots, games, seed, league.device)
            summary = summarize_pair(rows)
            passed = (summary["valid_games"] >= games * league.config.qualification_valid_fraction
                      and summary["win_rate"] is not None and summary["win_rate"] > .70)
            row = dict(event="evaluation", learner=learner.id, update=update, window=league.tick,
                       training_interactions=learner.interactions, phase=phase, eval_seed=seed,
                       main_update=league.main.updates, at=datetime.now(timezone.utc).isoformat(),
                       **summary, over_70=passed)
            atomic_json(directory / f"{learner.id}-u{update}-{phase}.json", rows)
            append(league.directory / "evaluation.jsonl", row)
            evaluations[key] = row
            print(json.dumps(row), flush=True)
        return evaluations[key]

    if (learner.id, update, "probe") not in evaluations:
        save_checkpoint(directory / f"{learner.id}-u{update}.pt", learner.payload())
    probe = measure("probe", args.eval_games, league.config.eval_seed)
    if probe["over_70"]:
        measure("confirm", args.confirm_games, league.config.eval_seed + 100_000 + update)


def status(league, exploiters, evaluations, args):
    learners = {}
    for learner in exploiters:
        scores = [row for row in evaluations.values() if row["learner"] == learner.id]
        first = next((row for row in scores if row["phase"] == "probe" and row["over_70"]), None)
        confirmed = next((row for row in scores if row["phase"] == "confirm" and row["over_70"]), None)
        learners[learner.id] = dict(updates=learner.updates, interactions=learner.interactions,
                                    first_over_70=first, confirmed_over_70=confirmed,
                                    latest_eval=scores[-1] if scores else None,
                                    paused=args.only is not None and learner.id != args.only,
                                    capped=learner.updates >= args.max_updates)
    atomic_json(league.directory / "progress.json", dict(window=league.tick, main_update=league.main.updates,
                                                        main_digest=league.published[league.main.id].digest,
                                                        learners=learners))
    stopped = ("paused", "capped") if args.continue_after_threshold else ("confirmed_over_70", "paused", "capped")
    return [learner for learner in exploiters if not any(learners[learner.id][field] for field in stopped)]


def run(args):
    from ptcg.stage1_deck_matchups import engine_workers
    from ptcg.stage1_exploiter_eval import evaluation_worker
    from ptcg.stage1_frozen_main import FrozenMainTrainer
    from ptcg.stage1_league import MAIN, policy_digest, read_policy, run_writer
    from ptcg.stage1_league_config import LeagueConfig

    config = LeagueConfig.read(args.config)
    initial_main = read_policy(next(spec.checkpoint for spec in config.learners if spec.role == MAIN))
    if initial_main["iter"] != 400:
        raise ValueError("the experiment requires Main u400 as the initializer")
    digest = policy_digest(initial_main)
    with ExitStack() as stack:
        stack.enter_context(run_writer(args.run_dir))
        league = stack.enter_context(FrozenMainTrainer(args.run_dir, args.device, config, resume=args.resume))
        reference = league.published[league.main.id]
        if reference.update != 400 or reference.digest != digest or policy_digest(league.main.payload()) != digest:
            raise ValueError("the frozen Main policy does not match u400")
        league.main.net.eval().requires_grad_(False)
        frozen = league.store.get(reference)
        exploiters = [learner for learner in league.learners if learner.role != MAIN]
        selected = [learner for learner in exploiters if args.only is None or learner.id == args.only]
        if not selected:
            raise ValueError(f"unknown Exploiter {args.only!r}")
        path = args.run_dir / "evaluation.jsonl"
        evaluations = read_evaluations(path)
        slots = stack.enter_context(engine_workers(args.eval_workers, league.history_events, config.max_decisions,
                                                  target=evaluation_worker))
        if not args.resume:
            league.save()
        for learner in selected:
            if learner.updates % args.eval_every == 0 or learner.updates == args.max_updates:
                evaluate_checkpoint(league, learner, frozen, slots, evaluations, args)
        league.active = status(league, exploiters, evaluations, args)
        while league.active:
            started = perf_counter()
            update = league.update()
            update_seconds = perf_counter() - started
            totals = Counter()
            for row in league.last_deck_metrics["decks"].values():
                totals.update({key: row[key] for key in ("wins", "losses", "draws", "completed_games",
                                                         "incomplete_games", "training_decisions")})
            metrics = dict(event="training", **update, **totals, rollout_seconds=league.rollout_seconds,
                           update_seconds=update_seconds)
            append(args.run_dir / "training.jsonl", metrics)
            print(json.dumps(metrics, allow_nan=False), flush=True)
            learner = next(item for item in exploiters if item.id == update["learner"])
            due = update["ppo"] is not None and (learner.updates % args.eval_every == 0
                                                or learner.updates == args.max_updates)
            if due or league.tick % 3 == 0:
                if any(param.requires_grad for param in league.main.net.parameters()):
                    raise RuntimeError("Main parameters are not frozen")
                league.save()
            if due:
                evaluate_checkpoint(league, learner, frozen, slots, evaluations, args)
            league.active = status(league, exploiters, evaluations, args)
        if policy_digest(league.main.payload()) != digest:
            raise RuntimeError("Main u400 changed during the experiment")
        league.save()
        print((args.run_dir / "progress.json").read_text(encoding="utf-8"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", metavar="LEARNER_ID", help="give all training windows to one Exploiter")
    parser.add_argument("--continue-after-threshold", action="store_true",
                        help="keep training to the update cap even after confirming 70 percent")
    parser.add_argument("--max-updates", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-games", type=int, default=256)
    parser.add_argument("--confirm-games", type=int, default=512)
    parser.add_argument("--eval-workers", type=int, default=48)
    args = parser.parse_args()
    if min(args.max_updates, args.eval_every, args.eval_workers) < 1:
        parser.error("update, check interval and worker counts must be positive")
    if any(n < 8 or n % 8 for n in (args.eval_games, args.confirm_games)):
        parser.error("evaluation game counts must be positive multiples of eight")
    run(args)


if __name__ == "__main__":
    main()
