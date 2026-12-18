# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import os
import unittest


@unittest.skipUnless(os.getenv("YOLO26_S3D_SOURCE"), "Requires pinned Ultralytics stereo checkout on PYTHONPATH")
class StereoDecodeTest(unittest.TestCase):
    def test_unpack(self):
        import numpy as np
        import torch
        from samples.vision.ultralytics_yolo.evaluator.eval_yolo_s3d import unpack

        raw = np.zeros((1, 84, 9828), dtype=np.float32)
        grid = torch.linspace(1., 4., 64)
        raw[:, 81:] = np.array([1., 2., 3.])[:, None]
        pred = unpack(raw, grid)
        torch.testing.assert_close(pred["depth"], torch.full((1, 1, 9828), 2.5))
        self.assertEqual(pred["lr_logvar"][0, 0, 0].item(), 1.)
        self.assertEqual(pred["proj_offset"][0, :, 0].tolist(), [2., 3.])
        with self.assertRaises(ValueError):
            unpack(raw[:, :81], grid)
        with self.assertRaises(ValueError):
            unpack(raw, grid.flip(0))
