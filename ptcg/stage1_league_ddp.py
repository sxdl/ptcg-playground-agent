"""Single-node DDP transport for Stage One league rollout windows."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .stage1_data import RolloutRows, ShardedRolloutRows


class LeagueDDP:
    def __init__(self, stack, device):
        self.device = torch.device(device)
        self.rank = torch.distributed.get_rank()
        self.world = torch.distributed.get_world_size()
        directory = self.on_root(lambda: stack.enter_context(TemporaryDirectory(prefix="ptcg-league-ddp-")))
        self.paths = [Path(directory) / f"rollout-{rank}.bin" for rank in range(self.world)]

    def on_root(self, callback):
        message = [None, None]
        error = None
        if self.rank == 0:
            try:
                message[0] = callback()
            except Exception as exc:
                error = exc
                message[1] = f"{type(exc).__name__}: {exc}"
        torch.distributed.broadcast_object_list(message, src=0)
        if error is not None:
            raise error
        if message[1] is not None:
            raise RuntimeError(f"league coordinator failed: {message[1]}")
        return message[0]

    def gather(self, value):
        values = [None] * self.world
        torch.distributed.all_gather_object(values, value)
        return values

    def share(self, total, participants):
        share, remainder = divmod(total, participants)
        return share + int(self.rank < remainder) if self.rank < participants else 0

    @contextmanager
    def rows(self, local):
        local.write(self.paths[self.rank])
        torch.distributed.barrier()
        with ExitStack() as readers:
            shards = []
            for path in self.paths:
                shard = RolloutRows(path=path)
                readers.callback(shard.close)
                shards.append(shard)
            yield ShardedRolloutRows(shards)
        torch.distributed.barrier()

    def wrap(self, net):
        return torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[self.device.index] if self.device.type == "cuda" else None)
