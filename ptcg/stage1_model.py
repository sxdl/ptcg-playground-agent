"""Stage One PPO policy using ordered, variable-length engine selections."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .model import PolicyValueNet
from . import stage1_encode as E
from .stage1_actions import sample_selection, selection_statistics

CHECKPOINT_FORMAT = "stage1-ppo-v2"
_INFERENCE_ATTENTION_CELLS_PER_HEAD = 8 * 1024 ** 2


def _inference_batches(requests):
    # The encoder pads state tokens and options separately before concatenating them.
    start = max_state = max_options = 0
    for index, request in enumerate(requests):
        state, options = len(request["token_feat"]), len(request["opt_feat"])
        next_state, next_options = max(max_state, state), max(max_options, options)
        cells = (index - start + 1) * (next_state + next_options) ** 2
        if index > start and cells > _INFERENCE_ATTENTION_CELLS_PER_HEAD:
            yield requests[start:index]
            start, max_state, max_options = index, state, options
        else:
            max_state, max_options = next_state, next_options
    if start < len(requests):
        yield requests[start:]


@dataclass(frozen=True)
class ModelConfig:
    layers: int = 3
    hidden_dim: int = 192
    attention_heads: int = 8
    ffn_dim: int = 512
    card_embedding_dim: int = 32
    num_cards: int = 1600


class StageOneNet(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        width = config.hidden_dim
        cards = config.card_embedding_dim
        self.card_emb = nn.Embedding(config.num_cards, cards, padding_idx=0)
        self.tok_proj = nn.Linear(E.F_TOKEN + 3 * cards, width)
        self.opt_proj = nn.Linear(E.F_OPTION + 3 * cards, width)
        self.glob_proj = nn.Linear(E.F_GLOBAL, width)
        self.type_emb = nn.Embedding(7, width)
        self.region_emb = nn.Embedding(E.N_REGIONS, width, padding_idx=0)
        self.target_emb = nn.Embedding(E.N_REGIONS, width, padding_idx=0)
        self.player_emb = nn.Embedding(3, width, padding_idx=0)
        self.history_position = nn.Linear(8, width, bias=False)
        layer = nn.TransformerEncoderLayer(width, config.attention_heads, config.ffn_dim,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.value_head = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 1))
        self.stop_head = nn.Linear(width, 1)
        nn.init.zeros_(self.stop_head.weight)
        nn.init.zeros_(self.stop_head.bias)

    def _embed(self, batch, prefix, projection):
        cards = self.card_emb(batch[prefix + "_cards"]).flatten(start_dim=2)
        kind, region, target, side, position = batch[prefix + "_meta"].unbind(dim=-1)
        frequencies = 10 ** (position.new_tensor([-3., -2., -1., 0.], dtype=torch.float32))
        angle = position.unsqueeze(-1) * frequencies
        positional = self.history_position(torch.cat((angle.sin(), angle.cos()), dim=-1))
        return (projection(torch.cat((batch[prefix + "_feat"], cards), dim=-1)) + self.type_emb(kind)
                + self.region_emb(region) + self.target_emb(target) + self.player_emb(side)
                + positional * (position > 0).unsqueeze(-1))

    def forward(self, batch):
        state = self._embed(batch, "token", self.tok_proj)
        state = torch.cat((state[:, :1] + self.glob_proj(batch["global"]).unsqueeze(1), state[:, 1:]), dim=1)
        options = self._embed(batch, "opt", self.opt_proj)
        mask = torch.cat((batch["token_valid"], batch["opt_valid"]), dim=1)
        encoded = self.encoder(torch.cat((state, options), dim=1), src_key_padding_mask=~mask)
        global_state = encoded[:, 0]
        logits = (global_state.unsqueeze(1) * encoded[:, state.shape[1]:]).sum(-1) / self.config.hidden_dim ** 0.5
        value = self.value_head(global_state).tanh().squeeze(-1)
        return torch.cat((logits, self.stop_head(global_state)), dim=1), value

    @classmethod
    def collate(cls, samples):
        batch = {key: torch.from_numpy(PolicyValueNet._stack([sample[key] for sample in samples]))
                 for key in ("global", "token_feat", "token_cards", "token_meta", "opt_feat", "opt_cards", "opt_meta")}
        batch["token_valid"] = (torch.arange(batch["token_feat"].shape[1])[None, :]
                                < torch.tensor([len(s["token_feat"]) for s in samples])[:, None])
        for key in ("n_opt", "min_count", "max_count"):
            batch[key] = torch.tensor([int(s[key]) for s in samples])
        batch["opt_valid"] = torch.arange(batch["opt_feat"].shape[1])[None, :] < batch["n_opt"][:, None]
        if "action" in samples[0]:
            lengths = [s["selection_length"] for s in samples]
            picks = torch.full((len(samples), max(lengths)), -1, dtype=torch.long)
            for i, (sample, length) in enumerate(zip(samples, lengths)):
                action = sample["action"]
                if not (int(sample["min_count"]) <= length == len(action) <= int(sample["max_count"])
                        and len(set(action)) == length
                        and all(0 <= choice < int(sample["n_opt"]) for choice in action)):
                    raise ValueError(f"invalid recorded selection: {action}")
                picks[i, :length] = torch.tensor(action, dtype=torch.long)
            batch.update(action_idx=picks, lengths=torch.tensor(lengths))
        return batch

    @staticmethod
    def statistics(scores, batch):
        return selection_statistics(scores, batch["opt_valid"], batch["action_idx"], batch["lengths"],
                                    batch["min_count"], batch["max_count"])

    @torch.inference_mode()
    def infer(self, requests, device, rng: np.random.Generator, deterministic=False, values_only=False, *, profile=None):
        results = []
        for chunk in _inference_batches(requests):
            results.extend(self._infer_batch(chunk, device, rng, deterministic, values_only, profile))
        return results

    def _infer_batch(self, requests, device, rng, deterministic, values_only, profile):
        try:
            batch = {key: value.to(device) for key, value in self.collate(requests).items()}
            scores, values = self(batch)
        except torch.cuda.OutOfMemoryError:
            if len(requests) == 1:
                raise
            batch = None
        else:
            if profile is not None:
                profile.observe(requests)
            values = values.cpu().tolist()
            if values_only:
                return values
            decisions = []
            for request, row, value in zip(requests, scores.cpu().numpy(), values):
                n = int(request["n_opt"])
                legal = np.concatenate((row[:n], row[-1:]))
                action, logp, entropy, steps = sample_selection(
                    legal, int(request["min_count"]), int(request["max_count"]), rng, deterministic)
                decisions.append((action, value, logp, entropy, steps))
            return decisions

        # Release the failed forward's traceback before retrying either half.
        middle = len(requests) // 2
        return (self._infer_batch(requests[:middle], device, rng, deterministic, values_only, profile)
                + self._infer_batch(requests[middle:], device, rng, deterministic, values_only, profile))

    def initialize_from_legacy(self, legacy):
        """Explicit warm start of shape-compatible components with stable semantics."""
        if not isinstance(legacy, dict) or "glob_proj.weight" not in legacy or legacy["glob_proj.weight"].shape[1] != 48:
            raise ValueError("expected a legacy PolicyValueNet tensor state dict")
        state = self.state_dict()
        prefixes = ("card_emb.",)
        if self.config.hidden_dim == 192:
            prefixes += ("value_head.",)
        if self.config.hidden_dim == 192 and self.config.attention_heads == 8 and self.config.ffn_dim == 512:
            prefixes += ("encoder.",)
        migrated = sorted(name for name, tensor in state.items()
                          if name.startswith(prefixes) and name in legacy and tensor.shape == legacy[name].shape)
        if not migrated:
            raise ValueError("no shape-compatible legacy weights")
        self.load_state_dict(state | {name: legacy[name] for name in migrated}, strict=True)
        return dict(migrated=migrated, initialized=sorted(state.keys() - set(migrated)))
