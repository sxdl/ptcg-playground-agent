"""Full-pool PPO from the selected deep policy, then package a tested Kaggle agent."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory

import torch

from ptcg.decks import load_stage1_training_pool
from ptcg.envs.cg_env import play_game
from ptcg.scripts.stage1_capacity import TEMPLATE, command, write
from ptcg.scripts.stage1_v3_pretrain import SIZES
from ptcg.stage1_eval import fingerprint
from ptcg.stage1_league import policy_digest, read_policy, run_writer, save_checkpoint
from ptcg.stage1_league_config import LeagueConfig
from ptcg.stage1_league_train import live_main_payload
from ptcg.stage1_model import ModelConfig


PILOT = Path("runs/capacity-20261215-173321")
DEEP_DIGEST = "36bcbe2a5aa39c71910569c2c66539900466afb3db783cdac3e7263385ff120b"
MAIN_DIGEST = "5f4d79370e4f5f9ffd269fcd375de0d3b91da41860b0b08b1f834f3793b890ee"
DECK = "1c27722874ddb654b5b0"


def test_agent(folder, cards):
    # Load two independent seat histories from the actual competition entry point.
    agents = []
    for seat in range(2):
        spec = importlib.util.spec_from_file_location(f"seat_{seat}", folder / "main.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if module.agent({}) != cards:
            raise ValueError("agent deck mismatch")
        module.act = module.agent
        agents.append(module)
    for _ in range(3):
        for agent in agents:
            agent.act({})
        winner, decisions, _ = play_game(cards, cards, *agents)
        if winner in (0, 1, 2):
            return decisions
    raise RuntimeError("no completed game in three native engine checks")


def package(policy, root, deck_id=DECK):
    pool = load_stage1_training_pool("pool", include_metadata=True)
    deck, = [d for d in pool if d["id"] == deck_id]
    digest = policy_digest(policy)
    name = f"ptcg-stage1-v3-deep-{digest[:12]}-{deck_id}-greedy.tar.gz"
    target = root / name
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        runtime = folder / "_ptcg_submit"
        (runtime / "data").mkdir(parents=True)
        (runtime / "__init__.py").touch()
        for file in ("cards.py", "data/card_table.csv", "encode.py", "model.py",
                     "stage1_actions.py", "stage1_encode.py", "stage1_model.py"):
            shutil.copyfile(Path("ptcg") / file, runtime / file)
        shutil.copyfile(Path(__file__).with_name("stage1_kaggle_agent.py"), folder / "main.py")
        (folder / "deck.csv").write_text("".join(f"{card}\n" for card in deck["cards"]), encoding="ascii")
        save_checkpoint(folder / "policy.pt", policy)
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        decisions = test_agent(folder, deck["cards"])
        with tarfile.open(folder / name, "w:gz", compresslevel=3) as archive:
            for path in files:
                archive.add(path, arcname=path.relative_to(folder).as_posix())
        (folder / name).replace(target)
    return dict(file=target.name, sha256=fingerprint(target), policy_digest=digest,
                deck=deck_id, archetype=deck["archetype"], native_game_decisions=decisions)


def prepare(root, args):
    source = (args.source or PILOT / "deep.pt").resolve()
    reference = (args.reference or source.with_name("main_u600.pt")).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"missing 3M policy {source}")
    policy = read_policy(source)
    if ModelConfig(**policy["model_config"]) != SIZES["deep"]:
        raise ValueError("expected the 2,932,930 parameter deep model")
    if args.source is None and policy_digest(policy) != DEEP_DIGEST:
        raise ValueError("unexpected source weights for the selected 50-window run")
    if args.source is not None and not reference.exists() and args.reference is None:
        reference = source
    anchor = read_policy(reference)
    if args.source is None and args.reference is None and policy_digest(anchor) != MAIN_DIGEST:
        raise ValueError("unexpected Main anchor for the selected 50-window run")
    config = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    config["learners"][0]["checkpoint"] = str(source)
    config["historical"] = [dict(id="anchor", checkpoint=str(reference), policy_sha256=policy_digest(anchor))]
    config.update(test_decks=str((TEMPLATE.parent / config["test_decks"]).resolve()),
                  workers=args.workers_per_rank * args.gpus, seed=27182, lr=5e-6, epochs=1,
                  interactions_per_update=args.interactions_per_rank * args.gpus, minibatch=32 * args.gpus)
    write(root / "config.json", config)
    LeagueConfig.read(root / "config.json")
    return dict(source=str(source), initial_digest=policy_digest(policy), anchor_digest=policy_digest(anchor),
                windows=args.windows, gpus=args.gpus, workers_per_rank=args.workers_per_rank,
                interactions_per_rank=args.interactions_per_rank)


def run(args):
    root = args.run_dir.resolve()
    directory = root / "training"
    checkpoint = directory / "league_latest.pt"
    manifest = root / "manifest.json"
    if manifest.exists():
        plan = json.loads(manifest.read_text(encoding="utf-8"))
        for field in ("windows", "gpus", "workers_per_rank", "interactions_per_rank"):
            if plan[field] != getattr(args, field):
                raise ValueError(f"{field} changed, choose a new --run-dir")
        if args.source and Path(plan["source"]) != args.source.resolve():
            raise ValueError("source changed, choose a new --run-dir")
    else:
        if checkpoint.exists():
            raise ValueError("unrecognized existing run")
        plan = prepare(root, args)
        write(manifest, plan)
    tick = 0
    config = ["--config", root / "config.json"]
    if checkpoint.is_file():
        tick = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["tick"]
        config = ["--resume"]
    if tick < args.windows:
        if torch.cuda.device_count() < args.gpus:
            raise ValueError("not enough CUDA devices")
        if not checkpoint.exists() and policy_digest(read_policy(plan["source"])) != plan["initial_digest"]:
            raise ValueError("source policy changed")
        from time import time_ns
        command(root / f"train-{tick}-{time_ns()}.log", "-m", "torch.distributed.run", "--standalone",
                "--nnodes=1", f"--nproc-per-node={args.gpus}", "--max-restarts=0", "-m",
                "ptcg.scripts.train_stage1_league", "train", "--device", "cuda", "--profile-windows",
                "--run-dir", directory, "--windows", args.windows - tick, "--save-every", 5, *config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    policy = live_main_payload(state)
    if state["tick"] != args.windows or policy["iter"] != args.windows or state["config"]["excluded_families"]:
        raise ValueError("unexpected training checkpoint")
    report = root / "release.json"
    if report.is_file():
        output = json.loads(report.read_text(encoding="utf-8"))
        if output["policy_digest"] != policy_digest(policy) or fingerprint(root / output["file"]) != output["sha256"]:
            raise ValueError("release files changed, check the existing artifact")
    else:
        output = dict(package(policy, root), **plan, interactions=state["interactions"],
                      families=len({d["archetype"] for d in state["pool"]}), decks=len(state["pool"]))
        write(report, output)
    print(json.dumps(output, indent=2))
    print("Kaggle archive", root / output["file"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/stage1-v3-release01"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--workers-per-rank", type=int, default=16)
    parser.add_argument("--interactions-per-rank", type=int, default=4096)
    parser.add_argument("--windows", type=int, default=50)
    args = parser.parse_args()
    if min(args.gpus, args.windows, args.workers_per_rank, args.interactions_per_rank) < 1:
        parser.error("training budgets must be positive")
    torch.set_num_threads(1)
    with run_writer(args.run_dir):
        run(args)


if __name__ == "__main__":
    main()
