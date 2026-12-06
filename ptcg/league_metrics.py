"""Per-policy Stage 2 metrics and access to historical league logs."""
from __future__ import annotations

import csv
import json


POLICY_FIELDS = (
    "round", "policy", "archetype", "device", "elapsed_secs",
    "games", "wins", "losses", "draws", "stalls", "unresolved", "win_rate",
    "reward_sum", "reward_mean", "mean_return", "mean_value", "samples",
    "steps", "skipped_minibatches", "ppo_secs", "pi_loss", "v_loss", "entropy",
    "approx_kl", "clip_fraction",
)


def write_policy_csv(directory, rows, *, append=False):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"policy_{int(rows[0]['policy']):02d}.csv"
    include_header = not append or not path.exists() or path.stat().st_size == 0
    with path.open("a" if append else "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=POLICY_FIELDS, extrasaction="ignore")
        if include_header:
            writer.writeheader()
        writer.writerows(rows)
    return path


def read_policy_metrics(run_dir):
    histories = {}
    jsonl = run_dir / "log.jsonl"
    if jsonl.is_file():
        elapsed = 0.0
        with jsonl.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # A running trainer may still be writing its final line.
                    if not line.endswith("\n"):
                        break
                    raise
                policies = record.get("policies")
                if not isinstance(policies, list):
                    continue
                elapsed = record.get("elapsed_secs", elapsed + record.get("secs", 0.0))
                for metrics in policies:
                    row = dict(metrics, round=record["round"], elapsed_secs=elapsed)
                    histories.setdefault(int(row["policy"]), []).append(row)
    else:
        directory = run_dir / "policies" if (run_dir / "policies").is_dir() else run_dir
        for path in sorted(directory.glob("policy_*.csv")):
            with path.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    if row.get("round") and row.get("policy"):
                        histories.setdefault(int(row["policy"]), []).append(row)
    for rows in histories.values():
        rows.sort(key=lambda row: int(row["round"]))
    return histories
