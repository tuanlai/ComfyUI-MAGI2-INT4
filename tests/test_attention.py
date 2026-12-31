import importlib.util
import math
import unittest
import unittest.mock

import torch

from backend.attention import _sol_attn_available, _spark_order, backend, dispatch, grouped, last_layer, layout, spark_keep


def sol_sparse_available(q):
    try:
        import comfy_kitchen as ck
    except ImportError:
        return False
    return _sol_attn_available(ck, q.device, q.shape[-1])


class AttentionTests(unittest.TestCase):
    def test_default_preserves_native(self):
        self.assertEqual(dispatch(lambda *args: 123)(None, None, None, None, 1), 123)
        self.assertEqual(backend.get(), "Default")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_without_flash(self):
        """PyTorch for Windows has no FlashAttention: the same result, and little memory."""
        from backend import attention, w4a8_ops

        class NoFlash:
            def __getattr__(self, _name):
                raise RuntimeError("Torch was not compiled with flash attention.")

        torch.manual_seed(3)
        rows, valid = 8200, 8190
        q, k, v = [torch.randn(rows, h, 128, device="cuda", dtype=torch.bfloat16) for h in (64, 8, 8)]
        sinks = torch.linspace(-1, 13, 64, device="cuda")
        want = w4a8_ops.attention_with_sinks_sdpa(q, k, v, sinks, valid).float()
        told = set(attention._TOLD)
        try:
            with unittest.mock.patch.object(torch.ops, "aten", NoFlash()):
                for by_hand in (False, True):
                    attention._TOLD.clear()
                    if by_hand:
                        attention._TOLD.add("by hand")
                    for run in (lambda: w4a8_ops.attention_with_sinks_sdpa(q, k, v, sinks, valid),
                                lambda: grouped(q, k, v, sinks, valid, "Flash H8")):
                        torch.cuda.reset_peak_memory_stats()
                        before = torch.cuda.memory_allocated()
                        got = run()
                        self.assertLess(torch.cuda.max_memory_allocated() - before, 1.5 * 2**30)
                        self.assertLess(((got.float() - want).norm() / want.norm()).item(), 0.01)
                        self.assertTrue(bool((got[valid:] == 0).all()))
                        self.assertEqual("by hand" in attention._TOLD, by_hand)
        finally:
            attention._TOLD.clear()
            attention._TOLD.update(told)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gqa_and_sinks(self):
        torch.manual_seed(42)
        for n in (1024, 1025):
            q, k, v = [torch.randn(n + 7, h, 128, device="cuda", dtype=torch.bfloat16)
                       for h in (16, 2, 2)]
            sinks = torch.linspace(-1, 13, 16, device="cuda")
            # Independent dense reference with an explicit extra softmax column.
            x, keys, values = (t[:n].float().transpose(0, 1) for t in (q, k, v))
            scores = x @ keys.repeat_interleave(8, 0).transpose(1, 2) / math.sqrt(128)
            prob = torch.cat((scores, sinks[:, None, None].expand(-1, n, 1)), -1).softmax(-1)
            ref = (prob[:, :, :-1] @ values.repeat_interleave(8, 0)).transpose(0, 1)
            for mode, tol in [("Flash H8", .008), ("SageAttention", .07), ("Sol Sparse", .04)]:
                with self.subTest(n=n, mode=mode):
                    if mode == "SageAttention" and importlib.util.find_spec("sageattention") is None:
                        self.skipTest("sageattention not installed")
                    if mode == "Sol Sparse" and not sol_sparse_available(q):
                        self.skipTest("this comfy_kitchen or GPU has no Sol Sparse kernel")
                    y = grouped(q, k, v, sinks, n, mode)
                    self.assertFalse(y[n:].any())
                    self.assertLess(float((y[:n].float() - ref).norm() / ref.norm()), tol)

    def test_spark_warmup(self):
        from backend.attention import step_backend

        self.assertEqual(spark_keep.get(), .30)
        for warmup in ("Flash H8", "Kitchen Attention", "SageAttention"):
            for steps, end in ((1, 1), (6, 2), (16, 4), (20, 4)):
                sigmas = torch.linspace(1, 0, steps + 1)
                actual = [step_backend("Spark", warmup, sigmas, step=i) for i in range(steps)]
                self.assertEqual(actual, [warmup] * end + ["Spark"] * (steps - end))
                mid = float((sigmas[end - 1] + sigmas[end]) / 2)
                self.assertEqual(step_backend("Spark", warmup, sigmas, sigma=mid), warmup)
                self.assertEqual(step_backend("Spark", warmup, sigmas, sigma=float(sigmas[end])), "Spark")
        for mode in ("Default", "Flash H8", "Sol Sparse", "SageAttention"):
            self.assertEqual(step_backend(mode, "Kitchen Attention", sigmas, step=0), mode)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_kitchen_warmup(self):
        if importlib.util.find_spec("comfy_kitchen") is None:
            self.skipTest("comfy_kitchen not installed")
        import comfy_kitchen as ck
        if not ck.int8_attention_is_available():
            self.skipTest("no Kitchen INT8 kernel")
        torch.manual_seed(42)
        n = 1025
        q, k, v = [torch.randn(n + 5, h, 128, device="cuda", dtype=torch.bfloat16) for h in (16, 2, 2)]
        sinks = torch.zeros(16, device="cuda")
        ref = grouped(q, k, v, sinks, n, "Flash H8").float()
        y = grouped(q, k, v, sinks, n, "Kitchen Attention")
        self.assertFalse(y[n:].any())
        self.assertLess(float((y.float() - ref).norm() / ref.norm()), .07)

    def test_spark_keeps_audio_and_text_exact(self):
        token = layout.set((200, 30))  # 200 video rows, 30 reference rows at the end
        try:
            rows, exact = _spark_order(300, "cpu")
        finally:
            layout.reset(token)
        self.assertEqual(rows[:70].tolist(), list(range(200, 270)))
        self.assertEqual(sorted(rows.tolist()), list(range(300)))
        self.assertEqual(exact, 128)

    def test_spark_leaves_the_last_layer_to_another_kernel(self):
        used = []
        mode, last = backend.set("Spark"), last_layer.set(False)
        try:
            with unittest.mock.patch("backend.attention.grouped", lambda *args: used.append(args[-1])):
                run = dispatch(None)
                run(None, None, None, None, 1)
                last_layer.set(True)
                run(None, None, None, None, 1)
        finally:
            last_layer.reset(last)
            backend.reset(mode)
        self.assertEqual(used[0], "Spark")
        self.assertIn(used[1], ("SageAttention", "Flash H8"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_spark_matches_dense_when_it_keeps_almost_everything(self):
        torch.manual_seed(42)
        n = 4099
        q, k, v = [torch.randn(n + 5, h, 128, device="cuda", dtype=torch.bfloat16) for h in (16, 2, 2)]
        if not sol_sparse_available(q):
            self.skipTest("this comfy_kitchen or GPU has no Spark kernel")
        sinks = torch.linspace(-0.5, 1.4, 16, device="cuda")
        ref = grouped(q, k, v, sinks, n, "Flash H8")
        keep, token = spark_keep.set(0.95), layout.set((3900, 0))
        try:
            y = grouped(q, k, v, sinks, n, "Spark")
        finally:
            spark_keep.reset(keep)
            layout.reset(token)
        self.assertFalse(y[n:].any())
        def error(rows):
            return float((y[rows].float() - ref[rows].float()).norm() / ref[rows].float().norm())
        self.assertLess(error(slice(3900, n)), .06)  # audio and text rows attend to everything
        self.assertLess(error(slice(0, 3900)), .25)  # random rows have nothing in common: the worst case for Spark


if __name__ == "__main__":
    unittest.main()
