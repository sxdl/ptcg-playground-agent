"""Indexed node-local exchange keeps one copy of each encoded rollout row."""
from __future__ import annotations

import mmap
import pickle

import numpy as np


class RolloutRows:
    def __init__(self, samples=None, path=None):
        self.samples = samples
        self.file = self.mapping = None
        if samples is not None:
            self.columns = np.asarray([[s[key] for key in ("adv", "ret", "old_logp", "value")] for s in samples])
            self.decks, self.deck_indices = np.unique([s["deck_id"] for s in samples], return_inverse=True)
        else:
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as index:
                self.columns = index["columns"]
                self.decks = index["decks"]
                self.deck_indices = index["deck_indices"]
                self.offsets = index["offsets"]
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
        return pickle.loads(self.mapping[self.offsets[index]:self.offsets[index + 1]])
