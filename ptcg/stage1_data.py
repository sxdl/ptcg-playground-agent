"""Indexed node-local exchange keeps one copy of each encoded rollout row."""
from __future__ import annotations

from bisect import bisect_right
import mmap
import pickle

import numpy as np


class RolloutRows:
    def __init__(self, samples=None, path=None):
        self.samples = samples
        self.file = self.mapping = None
        if samples is not None:
            self.columns = np.asarray([[s[key] for key in ("adv", "ret", "old_logp", "value")]
                                       for s in samples]).reshape(-1, 4)
            self.decks, self.deck_indices = np.unique(np.asarray([s["deck_id"] for s in samples], dtype=str),
                                                     return_inverse=True)
        else:
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as index:
                self.columns = index["columns"]
                self.decks = index["decks"]
                self.deck_indices = index["deck_indices"]
                self.offsets = index["offsets"]
            if len(self.columns):
                self.file = path.open("rb")
                self.mapping = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)

    def write(self, path):
        offsets = [0]
        with path.open("wb") as data:
            for sample in self.samples:
                pickle.dump(sample, data, protocol=pickle.HIGHEST_PROTOCOL)
                offsets.append(data.tell())
        np.savez(path.with_suffix(".npz"), columns=self.columns, decks=self.decks,
                 deck_indices=self.deck_indices, offsets=offsets)

    def close(self):
        if self.mapping is not None:
            self.mapping.close()
            self.file.close()

    def __len__(self):
        return len(self.columns)

    def __getitem__(self, index):
        if self.samples is not None:
            return self.samples[index]
        if not 0 <= index < len(self):
            raise IndexError(index)
        return pickle.loads(self.mapping[self.offsets[index]:self.offsets[index + 1]])


class ShardedRolloutRows:
    """A global PPO sample order backed by separately written rollout files."""

    def __init__(self, shards):
        self.shards = shards
        self.ends = np.cumsum([len(shard) for shard in shards]).tolist()
        self.columns = np.concatenate([shard.columns for shard in shards])
        self.decks, deck_map = np.unique(np.concatenate([shard.decks for shard in shards]), return_inverse=True)
        indices = []
        offset = 0
        for shard in shards:
            indices.append(deck_map[offset + shard.deck_indices])
            offset += len(shard.decks)
        self.deck_indices = np.concatenate(indices)

    def __len__(self):
        return len(self.columns)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        rank = bisect_right(self.ends, index)
        return self.shards[rank][index - (self.ends[rank - 1] if rank else 0)]
