# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""World attention equivalence tests for the export environment."""
import os
import unittest


@unittest.skipUnless(os.getenv("YOLO_WORLD_EXPORT") == "1", "Requires the export environment")
class WorldExportTest(unittest.TestCase):
    def test_attention(self):
        import torch
        from samples.vision.ultralytics_yolo.conversion.export_world import attention
        rng = torch.Generator().manual_seed(123)
        for equation, shape_a, shape_b in [
            ("bmchw,bnmc->bmhwn", (2, 3, 4, 5, 6), (2, 7, 3, 4)),
            ("bnmc,bkmc->bmnk", (2, 7, 3, 4), (2, 8, 3, 4)),
            ("bmnk,bkmc->bnmc", (2, 3, 7, 8), (2, 8, 3, 4)),
            ("bchw,bkc->bkhw", (2, 4, 5, 6), (2, 8, 4)),
        ]:
            with self.subTest(equation=equation):
                a = torch.randn(*shape_a, generator=rng)
                b = torch.randn(*shape_b, generator=rng)
                torch.testing.assert_close(attention(equation, a, b), torch.einsum(equation, a, b))
        with self.assertRaises(ValueError):
            attention("i,j->ij", a, b)

    def test_overlapping_bins(self):
        import torch
        from samples.vision.ultralytics_yolo.conversion.export_world import pool_windows
        pool = torch.nn.AdaptiveMaxPool2d(3)
        for side in (20, 40, 80):
            x = torch.randn(1, 3, side, side)
            torch.testing.assert_close(pool_windows(pool, x), pool(x), rtol=0, atol=0)
