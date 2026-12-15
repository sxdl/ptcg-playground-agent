"""Capacity and transition-supervision ablation on the same frozen policy rollouts."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ptcg.scripts.stage1_v3_data import EVENTS
from ptcg.stage1_data import RolloutRows
from ptcg.stage1_eval import EvaluationPolicy, fingerprint
from ptcg.stage1_league import save_checkpoint
from ptcg.stage1_model import CHECKPOINT_FORMAT, ModelConfig, StageOneNet


SIZES = dict(small=ModelConfig(), medium=ModelConfig(4, 256, 8, 1024, 64),
             large=ModelConfig(6, 512, 8, 2048, 128), deep=ModelConfig(5, 192, 8, 1024, 64))


class Dynamics(nn.Module):
    """Temporary training head. Only the pre-action state and recorded actions enter."""
    def __init__(self, width):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 128),
                                  nn.GELU(), nn.Linear(128, len(EVENTS)))

    def forward(self, state, options, batch):
        picks = batch["action_idx"]
        selected = options.gather(1, picks.clamp_min(0).unsqueeze(-1).expand(-1, -1, options.size(-1)))
        # Ordered pooling keeps the first pick distinct on multi-selection menus.
        weights = (picks >= 0) / torch.arange(1, picks.size(1) + 1, device=picks.device)
        pooled = (selected * weights.unsqueeze(-1)).sum(1)
        return self.head(torch.cat([state, pooled], dim=-1))


def first_logp(scores, batch):
    legal = torch.cat((batch["opt_valid"], (batch["min_count"] == 0)[:, None]), 1)
    return scores.float().masked_fill(~legal, -1e9).log_softmax(-1)


def batch_loss(net, aux, teacher, rows, args, device, train):
    batch = {k: v.to(device) for k, v in net.collate(rows).items()}
    events = torch.from_numpy(np.stack([r["events"] for r in rows])).to(device)
    with torch.no_grad():
        reference, target_value = teacher(batch)
        target = first_logp(reference, batch)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16 and train):
        scores, values, state, options = net(batch, return_features=True)
        if args.aux_weight == 0:
            state, options = state.detach(), options.detach()
        predicted = aux(state, options, batch)
    lp = first_logp(scores, batch)
    kl = (target.exp() * (target - lp)).sum(1)
    value = (values.float() - target_value).square()
    nll = -net.statistics(scores.float(), batch)[0].float()
    bce = F.binary_cross_entropy_with_logits(predicted.float(), events, reduction="none")
    # At zero weight the probe still learns, but cannot affect the policy or its clipping.
    loss = kl.mean() + .25 * nll.mean() + .5 * value.mean() + (args.aux_weight or 1.) * bce.mean()
    metrics = torch.cat([torch.stack([kl, nll, value, (lp.argmax(1) == target.argmax(1)).float()], 1), bce], 1)
    return loss, metrics.detach()


@torch.no_grad()
def evaluate(net, aux, teacher, rows, args, device):
    net.eval()
    aux.eval()
    stats = []
    for i in range(0, len(rows), args.batch):
        _, metrics = batch_loss(net, aux, teacher, rows[i:i + args.batch], args, device, False)
        stats.append(metrics)
    avg = torch.cat(stats).mean(0).tolist()
    return dict(kl=avg[0], nll=avg[1], value_mse=avg[2], first_match=avg[3],
                dynamics_bce=float(np.mean(avg[4:])), by_event=dict(zip(EVENTS, avg[4:], strict=True)))


def fit(size, teacher, train, valid, args, device):
    torch.manual_seed(args.seed)
    config = SIZES[size]
    net = StageOneNet(config).to(device)
    if args.inherit:
        from ptcg.stage1_growth import inherit
        inherit(teacher, net)
    aux = Dynamics(config.hidden_dim).to(device)
    optimizer = torch.optim.AdamW([{"params": net.parameters()},
                                   {"params": aux.parameters(), "lr": args.head_lr or args.lr}],
                                  lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    order = np.concatenate([rng.permutation(len(train)) for _ in range(
        (args.steps * args.batch + len(train) - 1) // len(train))])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for i in range(args.steps):
        rows = [train[j] for j in order[i * args.batch:(i + 1) * args.batch]]
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = batch_loss(net, aux, teacher, rows, args, device, True)
        loss.backward()
        for module in (net, aux):
            nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if (i + 1) % 100 == 0:
            print(size, i + 1, metrics[:, :4].mean(0).tolist(), flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    result = dict(size=size, params=sum(p.numel() for p in net.parameters()), seconds=elapsed,
                  peak_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
                  valid=evaluate(net, aux, teacher, valid, args, device))
    save_checkpoint(args.output / f"{size}.pt", dict(format=CHECKPOINT_FORMAT, model_config=asdict(config),
                    history_events=args.history, model=net.cpu().state_dict(), iter=0))
    (args.output / f"{size}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sizes", nargs="+", choices=SIZES, default=["small", "medium", "large"])
    p.add_argument("--inherit", action="store_true", help="initialize small or deep from the teacher")
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--aux-weight", type=float, default=1.)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, help="separate LR for the new dynamics head")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    if (min(args.steps, args.batch, args.lr) <= 0 or args.aux_weight < 0
            or (args.head_lr is not None and args.head_lr <= 0)):
        p.error("positive training budget and lr, nonnegative auxiliary weight required")
    if args.inherit and not set(args.sizes) <= {"small", "deep"}:
        p.error("--inherit requires --sizes small and/or deep")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    if manifest["teacher_sha256"] != fingerprint(args.teacher) or manifest["events"] != list(EVENTS):
        raise ValueError("teacher or event schema mismatch")
    args.history = manifest["history"]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "options.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    teacher = EvaluationPolicy.load(args.teacher, device).model
    train = RolloutRows(path=args.data / "train.bin")
    valid = RolloutRows(path=args.data / "valid.bin")
    try:
        if set(train.decks) & set(valid.decks):
            raise ValueError("overlapping validation decks")
        validation = [valid[i] for i in range(len(valid))]
        for size in args.sizes:
            fit(size, teacher, train, validation, args, device)
    finally:
        train.close()
        valid.close()


if __name__ == "__main__":
    main()
