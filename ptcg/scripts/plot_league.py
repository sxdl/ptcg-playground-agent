"""Plot or export per-policy Stage 2 training histories."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from ptcg.league_metrics import read_policy_metrics, write_policy_csv


def metric(row, key):
    value = row.get(key)
    return float(value) if value not in ("", None) else math.nan


def plot_policy(path, rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    figure = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 2, sharex=True)
    rounds = [int(row["round"]) for row in rows]
    panels = (
        ("Game results", (("Win", "wins"), ("Loss", "losses"), ("Draw", "draws"),
                          ("Stall", "stalls"), ("Unresolved", "unresolved"))),
        ("Reward and return", (("Mean reward/game", "reward_mean"), ("Mean return", "mean_return"),
                               ("Mean value estimate", "mean_value"))),
        ("PPO losses", (("Policy loss", "pi_loss"), ("Value loss", "v_loss"))),
        ("Policy entropy", (("Entropy", "entropy"),)),
        ("Approximate KL", (("Approx. KL", "approx_kl"),)),
        ("Clipped PPO updates", (("Clip fraction", "clip_fraction"),)),
    )
    for index, (ax, (title, series)) in enumerate(zip(axes.flat, panels)):
        plotted = 0
        for label, key in series:
            values = [metric(row, key) if index < 2 or metric(row, "steps") != 0 else math.nan
                      for row in rows]
            if index == 0:
                values = [value / metric(row, "games") if metric(row, "games") > 0 else math.nan
                          for value, row in zip(values, rows)]
            if any(math.isfinite(value) for value in values):
                ax.plot(rounds, values, label=label, marker="o" if len(rounds) <= 15 else None,
                        markersize=3, linewidth=1.5)
                plotted += 1
        if plotted > 1:
            ax.legend(loc="best", fontsize=8)
        elif not plotted:
            ax.text(0.5, 0.5, "Unavailable in this log", ha="center", va="center", transform=ax.transAxes)
        if index in (0, 5):
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        if index == 0:
            ax.set_ylim(-0.02, 1.02)
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.22)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes[-1]:
        ax.set_xlabel("League round")
    name = rows[-1].get("archetype") or ""
    figure.suptitle(f"Policy {int(rows[-1]['policy']):02d}" + (f" — {name}" if name else ""))
    figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="run directory or a directory of policy CSV files")
    parser.add_argument("--policy", type=int, action="append", help="policy ID; repeat for multiple IDs")
    parser.add_argument("--out-dir", type=Path, help="defaults to plots or policy_csv under the input directory")
    parser.add_argument("--format", choices=("png", "csv"), default="png")
    args = parser.parse_args()
    try:
        histories = read_policy_metrics(args.run_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"could not read policy metrics: {exc}")
    if not histories:
        parser.error(f"no completed rounds with per-policy metrics in {args.run_dir}")
    selected = sorted(set(args.policy) if args.policy else histories)
    missing = set(selected) - histories.keys()
    if missing:
        parser.error(f"policy IDs not found: {', '.join(map(str, sorted(missing)))}")
    output = args.out_dir or args.run_dir / ("plots" if args.format == "png" else "policy_csv")
    if args.format == "csv" and output.resolve() in (
        args.run_dir.resolve(), (args.run_dir / "policies").resolve()
    ):
        parser.error("choose a separate output directory for CSV exports")
    output.mkdir(parents=True, exist_ok=True)
    for policy in selected:
        rows = histories[policy]
        if args.format == "csv":
            path = write_policy_csv(output, rows)
        else:
            path = output / f"policy_{policy:02d}.png"
            try:
                plot_policy(path, rows)
            except ImportError as exc:
                parser.error(f"plotting requires Matplotlib ({exc}); install with pip install '.[plot]'")
        print(f"Policy {policy:02d} | {len(rows)} rounds | {path}")


if __name__ == "__main__":
    main()
