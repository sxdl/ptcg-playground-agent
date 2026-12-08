"""Frozen historical snapshots selected once per training game."""
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path


class HistoricalPool:
    def __init__(self, directory, capacity, weights, model_config, device, cache_size=4, through=0, interval=1):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.capacity, self.weights = capacity, weights
        self.model_config, self.device, self.cache_size = model_config, device, cache_size
        versions = ((int(path.stem.split("_")[1]), path) for path in self.directory.glob("iter_*.pt"))
        self.latest = [path for version, path in sorted(versions) if version <= through and version % interval == 0][-capacity:]
        self.cache = OrderedDict()

    def add(self, path):
        self.latest = (self.latest + [path])[-self.capacity:]

    def choose(self, rng):
        middle = (len(self.latest) + 1) // 2
        buckets = (None, self.latest[-middle:] if middle else [], self.latest[:-middle] if middle else [])
        # An unavailable bucket falls back to current-version self-play.
        selected = rng.choices(buckets, weights=self.weights, k=1)[0]
        return rng.choice(selected) if selected else None

    def get(self, key):
        import torch

        from .stage1_model import CHECKPOINT_FORMAT, StageOneNet

        if key not in self.cache:
            if len(self.cache) >= self.cache_size:
                self.cache.popitem(last=False)
            model = StageOneNet(self.model_config)
            ck = torch.load(key, map_location="cpu", weights_only=True)
            if ck.get("format") != CHECKPOINT_FORMAT or ck.get("model_config") != asdict(self.model_config):
                raise ValueError(f"incompatible Stage One historical snapshot: {key}")
            model.load_state_dict(ck["model"], strict=True)
            self.cache[key] = model.to(self.device).eval().requires_grad_(False)
        self.cache.move_to_end(key)
        return self.cache[key]
