from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ptcg.scripts import stage1_release as release


class ReleaseTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(release.milestones(10000, 500), [50, 200, *range(500, 10001, 500)])
        self.assertEqual(release.milestones(50, 500), [50])
        self.assertEqual(release.milestones(1100, 500), [50, 200, 500, 1000, 1100])

    def test_packaging_failure_does_not_block_later_exports(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            for tick in (50, 200):
                path = release.retained(root, tick)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            done = Event()
            done.set()
            with patch.object(release.subprocess, "run",
                              side_effect=[subprocess.CalledProcessError(1, "test"), None]) as child:
                self.assertEqual(release.publish_ready(root, [50, 200], done), [50])
                self.assertEqual(child.call_count, 2)
                self.assertEqual(child.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")

    def test_extend_and_restart_use_absolute_target(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "training" / "league_latest.pt"
            ckpt.parent.mkdir()
            torch.save(dict(tick=50), ckpt)
            args = SimpleNamespace(retries=2, windows=10000, gpus=8, save_every=5, opponent_cache_size=416)
            seen = []

            def command(log, *argv):
                self.assertIn("--resume", argv)
                seen.append(argv[argv.index("--windows") + 1])
                if len(seen) == 1:
                    torch.save(dict(tick=85), ckpt)
                    raise RuntimeError("training process stopped")
                torch.save(dict(tick=10000), ckpt)

            with patch.object(release, "command", side_effect=command), patch.object(release.time, "sleep"), \
                    patch.object(torch.cuda, "device_count", return_value=8):
                release.train_to_target(root, args, [50, 10000])
                release.train_to_target(root, args, [50, 10000])
            self.assertEqual(seen, [9950, 9915])
            self.assertEqual(torch.load(release.retained(root, 50), weights_only=True)["tick"], 50)
            self.assertEqual(release.saved_tick(root), 10000)
