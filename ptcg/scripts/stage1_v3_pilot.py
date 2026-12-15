"""Equal-interaction PPO pilots with the V3 validation families excluded."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time


def run(args):
    from ptcg.stage1_eval import fingerprint
    from ptcg.stage1_league import save_checkpoint, run_writer
    from ptcg.stage1_league_config import LeagueConfig
    from ptcg.stage1_league_train import LeagueTrainer

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["teacher_sha256"] != fingerprint(args.teacher) or not manifest["validation_families"]:
        raise ValueError("pilot requires the dataset teacher and held-out families")
    template = LeagueConfig.read(args.config)
    if len(template.learners) != 1:
        raise ValueError("use a Main-only template")
    args.output.mkdir(parents=True, exist_ok=False)
    for index, path in enumerate(args.candidates):
        folder = args.output / f"{index:02d}"
        config = replace(template, learners=(replace(template.learners[0], checkpoint=str(path.resolve())),),
                         historical=({"id": "reference", "checkpoint": str(args.teacher.resolve())},),
                         excluded_families=tuple(manifest["validation_families"]),
                         interactions_per_update=args.interactions, workers=args.workers, seed=args.seed)
        config.validate()
        with run_writer(folder), LeagueTrainer(folder, args.device, config) as trainer:
            (folder / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
            with (folder / "train.jsonl").open("w", encoding="utf-8") as log:
                for _ in range(args.windows):
                    start = time.perf_counter()
                    row = trainer.update()
                    if not row["ppo"]:
                        raise RuntimeError("window generated no PPO samples")
                    line = json.dumps(dict(row, start_policy=str(path), seconds=time.perf_counter() - start),
                                      allow_nan=False)
                    print(line, file=log, flush=True)
                    print(line, flush=True)
            trainer.save()
            save_checkpoint(folder / "policy.pt", trainer.main.payload())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--candidates", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/stage1-generalist.json"))
    p.add_argument("--interactions", type=int, default=4096)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=31415)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if min(args.windows, args.workers, args.interactions) < 1:
        p.error("positive window count, worker count and budget required")
    run(args)


if __name__ == "__main__":
    main()
