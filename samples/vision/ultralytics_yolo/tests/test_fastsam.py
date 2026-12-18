# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import numpy as np

from samples.vision.ultralytics_yolo.evaluator import eval_fastsam as fast


class ProposalTest(unittest.TestCase):
    def test_top_100_class_agnostic(self):
        frame = np.zeros((5, 7, 3), np.uint8)
        boxes = np.tile([1, 1, 5, 4], (101, 1))
        scores = np.linspace(0.3, 0.9, len(boxes))
        ids = np.zeros(len(boxes), np.int64)
        masks = np.ones((101, 3, 4), bool)
        with patch.object(fast, "encode_instance_mask", return_value={}) as encode:
            rows = list(fast.proposals(42, frame, (boxes, scores, ids, masks)))
            self.assertEqual(len(rows), 100)
            self.assertEqual(encode.call_count, 100)
            self.assertEqual(encode.call_args.args[2:], (7, 5))
            self.assertEqual(rows[0]["image_id"], 42)
            self.assertEqual([r["score"] for r in rows], scores[::-1][:100].tolist())
            ids[0] = 1
            with self.assertRaises(ValueError):
                list(fast.proposals(42, frame, (boxes, scores, ids, masks)))


class PromptOrderTest(unittest.TestCase):
    def test_permutation_rejected(self):
        from types import SimpleNamespace
        from samples.vision.ultralytics_yolo.evaluator.eval_yoloe_prompt import ordered_categories

        indices = list(range(1, 161, 2))
        truth = SimpleNamespace(getCatIds=lambda: indices[::-1], cats={i: {"name": str(i)} for i in indices})
        manifest = {"labels": list(map(str, indices))}
        self.assertEqual(ordered_categories(truth, manifest), indices)
        manifest["labels"].reverse()
        with self.assertRaises(ValueError):
            ordered_categories(truth, manifest)
