"""Evaluate frozen Stage One checkpoints or export per-deck learning curves."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path


def learning_curves(run, output, only=None, plot=False):
    def index(source):
        offsets = {}
        while True:
            offset = source.tell()
            line = source.readline()
            if not line or not line.endswith(b"\n"):
                return offsets
            offsets[json.loads(line)["iter"]] = offset

    def rows_at(source, offset):
        source.seek(offset)
        return json.loads(source.readline())["decks"]
    fields = ("iter", "deck_id", "training_games", "training_decisions", "cumulative_training_decisions",
              "evaluation_games", "evaluation_win_rate", "evaluation_elo", "normalized_policy_entropy",
              "normalized_policy_entropy_ema", "value_loss", "explained_variance", "approximate_kl",
              "clip_fraction", "gradient_norm", "average_game_length", "stall_rate", "sampling_probability",
              "opponent_sampling_probability")
    totals = {}
    points = {}
    with ExitStack() as stack:
        training_log = stack.enter_context((run / "deck_metrics.jsonl").open("rb"))
        training_offsets = index(training_log)
        eval_path = run / "evaluation.jsonl"
        evaluation_log = stack.enter_context(eval_path.open("rb")) if eval_path.exists() else None
        evaluation_offsets = index(evaluation_log) if evaluation_log is not None else {}
        stream = stack.enter_context(output.open("w", encoding="utf-8", newline=""))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for iteration, offset in sorted(training_offsets.items()):
            training = rows_at(training_log, offset)
            evaluation = rows_at(evaluation_log, evaluation_offsets[iteration]) if iteration in evaluation_offsets else {}
            for deck in sorted(training.keys() | evaluation.keys()):
                if only and deck not in only:
                    continue
                train = training.get(deck, {})
                ev = evaluation.get(deck, {})
                totals[deck] = totals.get(deck, 0) + train.get("training_decisions", 0)
                row = dict(iter=iteration, deck_id=deck, cumulative_training_decisions=totals[deck], **train)
                row.update({key: ev.get(key) for key in ("evaluation_games", "evaluation_elo", "evaluation_win_rate")})
                writer.writerow({key: row.get(key) for key in fields})
                if plot and ev.get("evaluation_win_rate") is not None:
                    points.setdefault(deck, []).append((totals[deck], ev["evaluation_win_rate"]))
    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(layout="constrained")
        for deck, values in points.items():
            x, y = zip(*values)
            ax.plot(x, y, marker=".", label=deck)
        ax.set(xlabel="Cumulative training decisions", ylabel="Fixed-pool win rate", ylim=(0, 1))
        if points:
            ax.legend()
        fig.savefig(output.with_suffix(".png"), dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    curves = commands.add_parser("curves")
    curves.add_argument("--run-dir", required=True, type=Path)
    curves.add_argument("--out", required=True, type=Path)
    curves.add_argument("--deck-id", action="append")
    curves.add_argument("--plot", action="store_true")
    for command in ("evaluate", "matrix"):
        tests = commands.add_parser(command)
        tests.add_argument("--panel", required=True, type=Path)
        tests.add_argument("--checkpoint", required=True, nargs="+", type=Path)
        tests.add_argument("--out", required=True, type=Path)
        tests.add_argument("--device", default="cpu")
        tests.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args()
    if args.command == "curves":
        return learning_curves(args.run_dir, args.out, args.deck_id, args.plot)

    import torch

    from ptcg.stage1_eval import EvaluationPolicy, evaluate, load_opponents, read_panel

    torch.set_num_threads(args.torch_threads)
    panel = read_panel(args.panel)
    paths = {f"{i:03d}_{path.stem}": path for i, path in enumerate(args.checkpoint)}
    if args.command == "matrix":
        if len(paths) < 2:
            parser.error("matrix requires at least two checkpoints")
        panel["opponents"] = [dict(id=key, checkpoint=str(path), decks=panel["candidate_decks"])
                              for key, path in paths.items()]
    opponents = load_opponents(panel, args.device)
    matrix = []
    for key, path in paths.items():
        candidate = opponents[key] if args.command == "matrix" else EvaluationPolicy.load(path, args.device)
        report = evaluate(candidate, panel, opponents, log_path=args.out.with_name(f"{args.out.stem}_{key}_games.csv"))
        summary = args.out if args.command == "evaluate" and len(paths) == 1 else args.out.with_name(f"{args.out.stem}_{key}.json")
        summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.command == "matrix":
            columns = {}
            for matchup in report["matchup_win_rates"]:
                wins, games = columns.get(matchup["opponent_id"], (0, 0))
                columns[matchup["opponent_id"]] = (wins + matchup["evaluation_wins"],
                                                    games + matchup["evaluation_completed_games"])
            matrix.append(dict(checkpoint=str(path), **{k: wins / games if games else None
                                                        for k, (wins, games) in columns.items()}))
    if matrix:
        with args.out.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["checkpoint", *paths])
            writer.writeheader()
            writer.writerows(matrix)


if __name__ == "__main__":
    main()
