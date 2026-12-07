"""Policy + value network: small Transformer over tokens (global/board/hand/opp/option)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import encode as E

D_MODEL = 192
N_LAYERS = 3
N_HEADS = 8
CARD_DIM = 32


class PolicyValueNet(nn.Module):
    def __init__(self, num_cards: int = 1600):
        super().__init__()
        self.card_emb = nn.Embedding(num_cards, CARD_DIM, padding_idx=0)
        self.tok_proj = nn.Linear(E.F_TOK + CARD_DIM, D_MODEL)
        self.role_emb = nn.Embedding(16, D_MODEL)
        self.opt_proj = nn.Linear(E.F_OPT + CARD_DIM, D_MODEL)
        self.glob_proj = nn.Linear(E.F_GLB, D_MODEL)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=512,
            dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.value_head = nn.Sequential(nn.Linear(D_MODEL, 64), nn.Tanh(), nn.Linear(64, 1))

    def _forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.glob_proj(batch["global"])
        tok = torch.cat(
            [batch["token_feat"],
             self.card_emb(batch["token_cid"])],
            dim=-1)
        pos = torch.arange(tok.shape[1], device=tok.device).unsqueeze(0).expand(tok.shape[0], -1)
        tok = self.tok_proj(tok) + self.role_emb((pos % 16))
        opt = torch.cat([batch["opt_feat"], self.card_emb(batch["opt_cid"])], dim=-1)
        opt = self.opt_proj(opt)
        # replace option slot embeddings with projected option features
        t0 = E.T_OPTIONS
        x = tok.clone()
        x[:, t0:, :] = opt
        x[:, E.T_GLOBAL] = g
        mask = batch["token_mask"]                      # [B, T] True=valid
        h = self.encoder(x, src_key_padding_mask=~mask)
        h_glob = h[:, E.T_GLOBAL]                        # [B, D]
        h_opt = h[:, t0:, :]                             # [B, O, D]
        logits = (h_opt * h_glob.unsqueeze(1)).sum(-1) / (D_MODEL ** 0.5)
        value = torch.tanh(self.value_head(h_glob)).squeeze(-1)
        return logits, value, mask

    def forward(self, batch: dict[str, torch.Tensor]):
        """DDP-compatible forward: returns (logits, value, opt_valid_mask)."""
        logits, value, mask = self._forward(batch)
        return logits, value, mask

    @staticmethod
    def losses_from_outputs(logits, value, mask, batch):
        logp_all = F.log_softmax(logits.masked_fill(~batch["opt_valid"], -1e9), dim=-1)
        probs = logp_all.exp()
        entropy = -(probs * logp_all.clamp(-1e9, 1e9)).sum(-1)
        ent_mask = batch["opt_valid"].any(-1).float()
        entropy = (entropy * ent_mask).sum() / ent_mask.sum().clamp(min=1)
        idx = batch["action_idx"]
        K = idx.shape[1]
        ar = torch.arange(K, device=idx.device).unsqueeze(0)
        logp_taken = logp_all.gather(1, idx.clamp(min=0)) * (idx >= 0)
        logp = logp_taken.sum(-1) / K
        return logp, entropy, value

    def act(self, batch: dict[str, torch.Tensor], deterministic: bool = False):
        """batch on device -> (actions list[list[int]], values np[B])"""
        logits, value, _ = self._forward(batch)
        B, O = logits.shape
        opt_valid = torch.zeros(B, O, dtype=torch.bool, device=logits.device)
        for i, n in enumerate(batch["n_opt"].tolist()):
            opt_valid[i, : int(n)] = True
        logp_all = F.log_softmax(logits.masked_fill(~opt_valid, -1e9), dim=-1)
        probs = logp_all.exp()
        actions: list[list[int]] = []
        b = logits.shape[0]
        for i in range(b):
            k = int(batch["max_count"][i])
            n = int(batch["n_opt"][i])
            k = max(1, min(k, n))
            if deterministic:
                idx = torch.topk(probs[i], k).indices.tolist()
            else:
                idx = torch.multinomial(probs[i], k).tolist()
            actions.append(idx)
        return actions, value.detach().cpu().numpy()

    def evaluate(self, batch: dict[str, torch.Tensor]):
        """recompute logits/value/logprob of taken actions + entropy, with grad."""
        logits, value, _ = self._forward(batch)
        logp_all = F.log_softmax(logits.masked_fill(~batch["opt_valid"], -1e9), dim=-1)
        probs = logp_all.exp()
        entropy = -(probs * logp_all.clamp(-1e9, 1e9)).sum(-1)
        ent_mask = batch["opt_valid"].any(-1).float()
        entropy = (entropy * ent_mask).sum() / ent_mask.sum().clamp(min=1)
        idx = batch["action_idx"]                        # [B, K] int64 (-1 pad)
        K = idx.shape[1]
        ar = torch.arange(K, device=idx.device).unsqueeze(0)
        logp_taken = logp_all.gather(1, idx.clamp(min=0)) * (idx >= 0)
        logp = logp_taken.sum(-1) / K                    # mean logprob of the pick set
        return logp, entropy, value

    @staticmethod
    def collate_inputs(samples: list[dict]) -> dict[str, torch.Tensor]:
        keys = ("global", "token_feat", "token_cid", "token_mask", "opt_feat", "opt_cid")
        return {key: torch.from_numpy(PolicyValueNet._stack([sample[key] for sample in samples]))
                for key in keys}

    @staticmethod
    def _stack(arrays: list[np.ndarray]) -> np.ndarray:
        length = max(array.shape[0] for array in arrays)
        if all(array.shape[0] == length for array in arrays):
            return np.stack(arrays)
        batch = np.zeros((len(arrays), length, *arrays[0].shape[1:]), dtype=arrays[0].dtype)
        for i, array in enumerate(arrays):
            batch[i, :array.shape[0]] = array
        return batch

    @staticmethod
    def collate(samples: list[dict]) -> dict[str, torch.Tensor]:
        B = len(samples)
        inputs = PolicyValueNet.collate_inputs(samples)
        n_opt = torch.from_numpy(np.stack([s["n_opt"] for s in samples]))
        K = int(max(s["max_count"] for s in samples))
        aidx = torch.full((B, K), -1, dtype=torch.long)
        for i, s in enumerate(samples):
            for j, a in enumerate(s["action"][:K]):
                aidx[i, j] = a
        opt_valid = torch.zeros(B, inputs["opt_feat"].shape[1], dtype=torch.bool)
        for i, s in enumerate(samples):
            opt_valid[i, : int(s["n_opt"])] = True
        mc = torch.from_numpy(np.stack([s["max_count"] for s in samples]))
        return {
            **inputs, "n_opt": n_opt,
            "action_idx": aidx, "opt_valid": opt_valid, "max_count": mc,
        }
