# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare the compact stereo volume with upstream fractional cost updates."""

import os
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("YOLO26_S3D_SOURCE"), "Set YOLO26_S3D_SOURCE to the pinned S3D checkout")
class StereoTest(unittest.TestCase):
    def test_fractional_disparities(self):
        sys.path[:0] = [os.environ["YOLO26_S3D_SOURCE"], str(Path(__file__).resolve().parents[1])]
        import torch
        from export_yolo26_s3d_bpu import StereoCostVolume, cost_volume

        torch.manual_seed(42)
        volume = StereoCostVolume(16, num_levels=6, groups=4).eval()
        with torch.no_grad():
            for width in (16, 32):
                pair = (torch.randn(1, 16, 16, width), torch.randn(1, 16, 16, width))
                offsets = torch.tensor([0., 0.25, 1., 1.5, width - 0.5, width + 1.])
                volume.d_norm.copy_(offsets / width)
                torch.testing.assert_close(cost_volume(volume, pair), volume(pair))
