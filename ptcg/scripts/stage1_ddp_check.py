"""Compare a fixed Stage One PPO update on one device and torchrun ranks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from ptcg.ppo import ppo_update
from ptcg.stage1_data import RolloutRows
from ptcg.stage1_encode import VisibleHistory, encode_decision
from ptcg.stage1_model import ModelConfig, StageOneNet


class RecordingAdamW(torch.optim.AdamW):
    def __init__(self, parameters, *, capture=False, synchronize=False, reference=None, device=None):
        super().__init__(parameters, lr=1e-4, weight_decay=1e-4)
        self.parameters = [p for group in self.param_groups for p in group["params"]]
        self.capture, self.synchronize, self.reference, self.device = capture, synchronize, reference, device
        self.gradients = []
        self.updates = []
        self.oracle = []

    def step(self, closure=None):
        step = len(self.gradients)
        self.gradients.append(torch.cat([p.grad.detach().flatten().cpu() for p in self.parameters]))
        result = super().step(closure)
        if self.capture or self.synchronize:
            self.updates.append(torch.cat([p.detach().flatten().cpu() for p in self.parameters]))
        if self.capture:
            state = self.state_dict()
            state["state"] = {idx: {key: value.detach().cpu().clone() for key, value in slot.items()}
                              for idx, slot in state["state"].items()}
            self.oracle.append((self.updates[-1], state))
        if self.synchronize:
            # Each distributed update starts from the identical model and AdamW
            # moments as its reference. Compare the actual step before resetting.
            expected = [self.reference.oracle[step] if self.reference is not None else None]
            torch.distributed.broadcast_object_list(expected, src=0, device=self.device)
            weights, state = expected[0]
            offset = 0
            with torch.no_grad():
                for param in self.parameters:
                    size = param.numel()
                    param.copy_(weights[offset:offset + size].reshape(param.shape))
                    offset += size
            self.load_state_dict(state)
        return result


def _samples(model, device):
    samples = []
    rng = np.random.default_rng(2280)
    for i in range(19):
        options = i * 3
        state = dict(yourIndex=i % 2, turn=i + 1, players=[dict(hand=[dict(id=j + 1) for j in range(i + 1)])] * 2)
        select = dict(type=8, context=38, minCount=min(i % 2, options), maxCount=min(4, options),
                      option=[dict(type=0, number=j) for j in range(options)])
        sample = encode_decision(dict(current=state, select=select), [12] * 60, VisibleHistory())
        action, value, old_logp, _, _ = model.infer([sample], device, rng)[0]
        samples.append(dict(sample, action=action, selection_length=len(action), value=value, old_logp=old_logp,
                            adv=(i - 9) / 10, ret=(8 - i) / 10, deck_id=str(i % 3)))
    return samples


def run(device, rank, world, expanded=False):
    torch.set_num_threads(1)
    config = (ModelConfig(layers=4, hidden_dim=256, ffn_dim=1024, card_embedding_dim=64)
              if expanded else ModelConfig())
    torch.manual_seed(2280)
    model = StageOneNet(config).to(device)
    initial = {key: weight.detach().cpu().clone() for key, weight in model.state_dict().items()}
    holder = [_samples(model.eval(), device) if rank == 0 else None]
    if world > 1:
        torch.distributed.broadcast_object_list(holder, src=0, device=device)
    rows = RolloutRows(holder[0])
    update = dict(epochs=2, minibatch=9, seed=330)
    reference_optimizer = None
    if rank == 0:
        reference = model.train()
        reference_optimizer = RecordingAdamW(reference.parameters(), capture=world > 1)
        ref, _ = ppo_update(reference, reference, reference_optimizer, rows, device, **update)
    if world == 1:
        if ref["first_minibatch_ratio_max_abs_error"] > 1e-4:
            raise AssertionError(f"single-device rollout replay ratio error: {ref['first_minibatch_ratio_max_abs_error']}")
        return dict(world=world, device=str(device), reference=ref)
    model.load_state_dict(initial)
    model.train()
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    optimizer = RecordingAdamW(model.parameters(), synchronize=True, reference=reference_optimizer, device=device)
    stats, _ = ppo_update(model, ddp, optimizer, rows, device, rank=rank, world=world, **update)
    if rank != 0:
        return None
    if max(ref["first_minibatch_ratio_max_abs_error"], stats["first_minibatch_ratio_max_abs_error"]) > 1e-4:
        raise AssertionError("unchanged-policy ratios exceeded the preflight tolerance")
    errors = []
    for a, b in zip(reference_optimizer.gradients, optimizer.gradients, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-5)
        errors.append((a - b).abs().max().item())
    parameter_errors = []
    for step, (expected, actual) in enumerate(zip(reference_optimizer.updates, optimizer.updates, strict=True)):
        torch.testing.assert_close(expected, actual, rtol=2e-3, atol=1e-4)
        error, index = (expected - actual).abs().max(dim=0)
        parameter_errors.append((error.item(), reference_optimizer.gradients[step][index].item(),
                                 optimizer.gradients[step][index].item()))
    max_parameter_error, ref_grad, ddp_grad = max(parameter_errors)
    if max_parameter_error > 1e-4:
        raise AssertionError(f"AdamW single-step parameter error exceeded 1e-4: {max_parameter_error}")
    for key in ("policy_loss", "value_loss", "ratio_mean", "approximate_kl", "clip_fraction", "gradient_norm"):
        np.testing.assert_allclose(stats[key], ref[key], rtol=2e-3, atol=2e-5, err_msg=key)
    return dict(world=world, device=str(device), max_gradient_abs_error=max(errors),
                max_parameter_abs_error=max_parameter_error,
                gradients_at_max_parameter_error=[ref_grad, ddp_grad], reference=ref, distributed=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--init-method", default="env://")
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    if world > 1:
        torch.distributed.init_process_group("nccl" if device.type == "cuda" else "gloo",
                                             rank=rank, world_size=world, init_method=args.init_method)
    try:
        result = run(device, rank, world, args.expanded)
        if result is not None:
            record = json.dumps(result, indent=2)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(record + "\n", encoding="utf-8")
            print(record, flush=True)
    finally:
        if world > 1:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
