"""CPU tests for routing aligned safetensors reads. No GPU or direct-I/O disk required."""
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import pread_safetensors as reader
sys.path.pop(0)


class TestDirectRead(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "a.safetensors"
        header = json.dumps({"x": {"dtype": "U8", "shape": [12288], "data_offsets": [0, 12288]}}).encode()
        self.contents = len(header).to_bytes(8, "little") + header + bytes(range(256)) * 48
        self.path.write_bytes(self.contents)
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": self.path.name}}))

    def jobs(self, model):
        shard = model._get_shard("x")
        n = len(self.contents) - 53
        with patch.object(reader, "_DIRECT_CHUNK", 4096):
            return shard._prepare_direct_job(
                53, n, torch.uint8, 1, [n], reader.AlignedPinnedBuffer(pin_memory=False)
            )

    def test_routes_and_fallback(self):
        side = self.root / "copy"
        side.write_bytes(self.contents[4096:8192])
        calls = []
        reads = []

        def route(path, offset, dst):
            self.assertEqual(path, self.path)
            calls.append(offset)
            if offset == 4096:
                with side.open("rb") as f:
                    return f.readinto(dst)
            return None

        def primary(fd, views, offset):
            reads.append(offset)
            with self.path.open("rb") as f:
                f.seek(offset)
                return f.readinto(views[0])

        for path in (self.path, self.root):
            for callback in (None, route):
                calls.clear()
                reads.clear()
                with reader.PreadSafetensors(path, direct_io=False, direct_read=callback) as model:
                    finish, jobs = self.jobs(model)
                    with patch.object(os, "preadv", primary, create=True):
                        for job in reversed(jobs):
                            job()
                    self.assertEqual(finish().numpy().tobytes(), self.contents[53:])
                    self.assertEqual(calls, [8192, 4096, 0] if callback else [])
                    self.assertEqual(reads, [12288, 8192, 0] if callback else [12288, 8192, 4096, 0])

    def test_bad_counts(self):
        for count in (0, 4095, 4097, True):
            with reader.PreadSafetensors(self.path, direct_io=False, direct_read=lambda *_: count) as model:
                _, jobs = self.jobs(model)
                with self.assertRaisesRegex(RuntimeError, "Invalid direct read"):
                    jobs[0]()

    def test_failure_drains_other_writers(self):
        done = threading.Event()

        def fail():
            raise OSError("sidecar")

        with self.assertRaisesRegex(OSError, "sidecar"):
            reader._run_direct_jobs([fail, done.set])
        self.assertTrue(done.is_set())

    def test_routing_in_windows_branch(self):
        def read(path, offset, dst):
            dst[:] = self.contents[offset:offset + len(dst)]
            return len(dst)

        with reader.PreadSafetensors(self.path, direct_io=False, direct_read=read) as model:
            shard = model._get_shard("x")
            with patch.object(shard, "_win_direct", True), patch.object(reader, "_DIRECT_CHUNK", 4096):
                finish, jobs = shard._prepare_direct_job(
                    53, 8100, torch.uint8, 1, [8100], reader.AlignedPinnedBuffer(pin_memory=False)
                )
                reader._run_direct_jobs(jobs)
                self.assertEqual(finish().numpy().tobytes(), self.contents[53:8153])


if __name__ == "__main__":
    unittest.main()
