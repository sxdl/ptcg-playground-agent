"""Run two independently initialized, equal-budget Stage One capacity pilots."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch

from ptcg.decks import load_stage1_training_pool
from ptcg.scripts.stage1_ddp_check import _samples
from ptcg.scripts.stage1_v3_compare import compare
from ptcg.scripts.stage1_v3_data import split_pool
from ptcg.scripts.stage1_v3_pretrain import SIZES, first_logp
from ptcg.stage1_eval import EvaluationPolicy, fingerprint
from ptcg.stage1_growth import inherit
from ptcg.stage1_league import read_policy, save_checkpoint
from ptcg.stage1_league_config import LeagueConfig
from ptcg.stage1_league_train import live_main_payload
from ptcg.stage1_model import CHECKPOINT_FORMAT, StageOneNet


TEMPLATE = Path("configs/stage1-v3-8gpu.json")


def load_teacher(league_dir, override=None):
    if override is not None:
        return read_policy(override), dict(path=override.resolve(), kind="export")
    path = league_dir.resolve() / "league_latest.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Stage One league checkpoint missing at {path}. "
                                "Set LEAGUE_RUN_DIR to the original league run directory.")
    # Read a single file generation even if League atomically replaces it during startup.
    with path.open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
    return live_main_payload(state), dict(path=path, kind="league", window=state["tick"])


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


@torch.no_grad()
def initialize(teacher, size, path):
    torch.manual_seed(1)
    model = inherit(teacher.model, StageOneNet(SIZES[size])).eval()
    batch = model.collate(_samples(teacher.model, "cpu"))
    old, value = teacher.model(batch)
    new, predicted = model(batch)
    error = (first_logp(old, batch).exp() - first_logp(new, batch).exp()).abs().max().item()
    value_error = (predicted - value).abs().max().item()
    if not (error < 1e-3 and value_error < 1e-3):
        raise ValueError(f"{size} initialization failed, probability/value errors {error}, {value_error}")
    save_checkpoint(path, dict(format=CHECKPOINT_FORMAT, model_config=asdict(model.config),
                               history_events=teacher.history_events, model=model.state_dict(), iter=0))
    return dict(parameters=sum(p.numel() for p in model.parameters()), max_probability_error=error,
                max_value_error=value_error, sha256=fingerprint(path))


def command(log, *argv):
    cmd = [sys.executable, "-u", *map(str, argv)]
    print("Running", *cmd, flush=True)
    with log.open("x", encoding="utf-8") as out, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            out.write(line)
            out.flush()
        if child.wait():
            raise RuntimeError(f"command exited with {child.returncode}, see {log}")


def training_metrics(log, windows):
    rows = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("{"):
            event = json.loads(line)
            if "window" in event and "transitions_by_rank" in event:
                rows.append(event)
    if [r["window"] for r in rows] != list(range(1, windows + 1)) or any(not r["ppo"] for r in rows):
        raise ValueError(f"incomplete training log {log}")
    seconds = sum(r["seconds"] for r in rows)
    samples = sum(sum(r["transitions_by_rank"]) for r in rows)
    return dict(interactions=rows[-1]["interactions"], samples=samples, seconds=seconds,
                samples_per_second=samples / seconds, terminals=sum(r["terminal_games"] for r in rows),
                peak_allocated_mib=max(r["peak_allocated_mib"] for r in rows),
                mean_kl=sum(r["ppo"]["approximate_kl"] for r in rows) / windows,
                max_clip_fraction=max(r["ppo"]["clip_fraction"] for r in rows),
                max_ratio_error=max(r["ppo"]["first_minibatch_ratio_max_abs_error"] for r in rows))


def run(args):
    torch.set_num_threads(1)
    payload, source = load_teacher(args.league_dir, args.teacher)
    if args.device == "cuda" and torch.cuda.device_count() < args.gpus:
        raise ValueError(f"requested {args.gpus} GPUs, found {torch.cuda.device_count()}")
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    print("Experiment directory", root)
    version = f"u{payload['iter']}"
    teacher_path = root / f"main_{version}.pt"
    save_checkpoint(teacher_path, payload)
    sha = fingerprint(teacher_path)
    print(f"Frozen Main {version} from {source['path']} (league window {source.get('window', 'n/a')})")
    teacher = EvaluationPolicy.load(teacher_path, "cpu")
    if args.opponent:
        extra = EvaluationPolicy.load(args.opponent, "cpu")
        if extra.legacy or extra.history_events != teacher.history_events:
            raise ValueError("incompatible evaluation opponent")
    pool = load_stage1_training_pool("pool", include_metadata=True)
    _, held = split_pool(pool, 315, 24)
    reserved = sorted({d["archetype"] for d in held})
    manifest = root / "manifest.json"
    write(manifest, dict(teacher=teacher_path, teacher_sha256=sha, source=source, main_update=payload["iter"],
                         validation_families=reserved, arguments=vars(args), torch=torch.__version__))
    config = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    config["historical"] = [dict(id=version, checkpoint=str(teacher_path), sha256=sha)]
    config.update(test_decks=str((TEMPLATE.parent / config["test_decks"]).resolve()),
                  workers=args.workers_per_rank * args.gpus, seed=args.seed,
                  interactions_per_update=args.interactions_per_rank * args.gpus,
                  minibatch=args.batch_per_rank * args.gpus, excluded_families=reserved)
    result = dict(main_update=payload["iter"], teacher_sha256=sha, initialization={}, training={}, evaluation={})
    for size in ("large", "deep"):
        initial = root / f"{size}-init.pt"
        result["initialization"][size] = initialize(teacher, size, initial)
        config["lr"] = args.large_lr if size == "large" and args.large_lr is not None else args.lr
        config["learners"][0]["checkpoint"] = str(initial)
        write(root / f"{size}.json", config)
        LeagueConfig.read(root / f"{size}.json")
    print("Verified initial policies", result["initialization"])
    trainer = "ptcg.scripts.train_stage1_league"
    for size in ("large", "deep"):
        log = root / f"{size}.log"
        command(log, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                f"--nproc-per-node={args.gpus}", "--max-restarts=0", "-m", trainer, "train",
                "--device", args.device, "--windows", args.windows, "--profile-windows",
                "--config", root / f"{size}.json", "--run-dir", root / size)
        result["training"][size] = training_metrics(log, args.windows)
        write(root / "progress.json", result)
        command(root / f"{size}-export.log", "-m", trainer, "export", "--run-dir", root / size,
                "--output", root / f"{size}.pt", "--device", "cpu")

    deep, large = root / "deep.pt", root / "large.pt"

    def evaluate(name, opponent, candidates, seed, *panel):
        command(root / f"{name}.log", "-m", "ptcg.scripts.stage1_generalist_eval",
                "--opponent", opponent, "--candidates", *candidates, "--output", root / name,
                "--seed", seed, "--device", args.device, "--workers", args.eval_workers, *panel)
        rows = list(compare(root / name))
        for row, path in zip(rows, candidates, strict=True):
            row["model"] = path.stem
            if (row["valid"] + row["invalid"]) // 16 < 10:
                row.update(ci95=None, delta_ci95=None)
            if len(rows) == 1:
                for key in ("reference", "delta", "delta_ci95"):
                    del row[key]
        result["evaluation"][name] = rows
        write(root / "progress.json", result)

    held_panel = ("--manifest", manifest, "--pairs", args.pairs)
    evaluate(version, teacher_path, [deep, large], 5911, *held_panel)
    evaluate("head_to_head", deep, [large], 9265, *held_panel)
    if args.opponent:
        evaluate("other", args.opponent, [deep, large], 8393, "--pairs", args.pairs * 2)
    write(root / "summary.json", result)
    for size, row in result["training"].items():
        print(f"{size}  {row['samples_per_second']:.0f} samples/s  {row['peak_allocated_mib']:.0f} MiB"
              f"  mean KL {row['mean_kl']:.5f}")
    for name, rows in result["evaluation"].items():
        row = rows[-1]
        if len(rows) == 1:
            ci = row["ci95"]
            suffix = f"  95% CI [{ci[0]:.2%}, {ci[1]:.2%}]" if ci else "  smoke only"
            print(f"20M vs 3M  {row['rate']:.2%}" + suffix)
        else:
            ci = row["delta_ci95"]
            suffix = f"  95% CI [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] pp" if ci else "  smoke only"
            print(f"vs {name}  3M {rows[0]['rate']:.2%}  20M {row['rate']:.2%}"
                  f"  delta {100 * row['delta']:+.2f} pp" + suffix)
    print("Summary", root / "summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--league-dir", type=Path, default=Path(os.environ.get("LEAGUE_RUN_DIR") or "runs/stage1-league"),
                        help="read Main from this league's league_latest.pt")
    source.add_argument("--teacher", type=Path, help="explicitly override the live Main with an exported policy")
    p.add_argument("--opponent", type=Path, help="additional frozen opponent evaluated on the full pool")
    p.add_argument("--run-dir", type=Path, default=Path(datetime.now().strftime("runs/capacity-%Y%m%d-%H%M%S")))
    p.add_argument("--gpus", type=int, default=8, help="number of local ranks")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--windows", type=int, default=6)
    p.add_argument("--interactions-per-rank", type=int, default=4096)
    p.add_argument("--workers-per-rank", type=int, default=16)
    p.add_argument("--batch-per-rank", type=int, default=32)
    p.add_argument("--eval-workers", type=int, default=32)
    p.add_argument("--pairs", type=int, default=12, help="held-out deck pairs per panel (1 to 12)")
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--large-lr", type=float, help="optional 20M-only LR for a separate step-size experiment")
    p.add_argument("--seed", type=int, default=31415)
    args = p.parse_args()
    if (min(args.gpus, args.windows, args.workers_per_rank, args.interactions_per_rank,
            args.batch_per_rank, args.eval_workers, args.pairs) < 1 or args.pairs > 12
            or not math.isfinite(args.lr) or args.lr <= 0 or args.seed < 0
            or (args.large_lr is not None and (not math.isfinite(args.large_lr) or args.large_lr <= 0))):
        p.error("positive budgets and LR, 1 to 12 pairs and nonnegative seed required")
    run(args)


if __name__ == "__main__":
    main()
