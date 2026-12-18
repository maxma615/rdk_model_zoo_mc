# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""KITTI Chen stereo FP32 evaluation using the pinned upstream S3D validator."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def unpack(raw, grid):
    import torch

    if raw.shape != (1, 84, 9828) or not np.isfinite(raw).all():
        raise ValueError("Expected finite full stereo predictions [1,84,9828]")
    if grid.shape != (64,) or not torch.isfinite(grid).all() or not torch.all(grid[1:] > grid[:-1]):
        raise ValueError("Invalid checkpoint depth grid")
    keys = ("det", "lr_distance", "dimensions", "orientation", "depth_bins", "lr_logvar", "proj_offset")
    pred = dict(zip(keys, torch.from_numpy(raw).split((7, 1, 3, 6, 64, 1, 2), dim=1)))
    pred["depth_bin_values"] = grid
    pred["depth"] = (pred["depth_bins"].softmax(1) * grid.view(1, 64, 1)).sum(1, keepdim=True)
    return pred


def evaluate(model, root, output, split):
    import onnxruntime as ort
    import torch
    import yaml
    from ultralytics.models.yolo.s3d.val import Stereo3DDetValidator
    from ultralytics.utils import ROOT

    config = ROOT / "cfg/datasets/kitti-stereo-chen.yaml"
    data = yaml.safe_load(config.read_text())
    data["val"] = dict(type="kitti_stereo", split=split, root=str(root.resolve()))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    grid = torch.tensor(json.loads(meta["s3d_log_depth_grid"]), dtype=torch.float32)
    names = ast.literal_eval(meta["names"])
    if names != data["names"]:
        raise ValueError("Inconsistent KITTI class order")
    args = dict(task="s3d", imgsz=[384, 1248], split=split, plots=False, workers=0,
                conf=0.001, iou=0.7, batch=1, device="cpu")
    val = Stereo3DDetValidator(args=args.copy(), save_dir=output.parent)
    val.data = data
    val.device = torch.device("cpu")
    val.init_metrics(SimpleNamespace(names=names))
    loader = val.get_dataloader(data["val"], 1)
    expected = {"test": 3769, "dev": 540}[split]
    if len(loader.dataset) != expected:
        raise ValueError(f"Unexpected {split} size {len(loader.dataset)}")
    digest = hashlib.sha256()
    seen = set()
    for i, batch in enumerate(loader):
        left = Path(batch["im_file"][0])
        if left.stem in seen:
            raise ValueError(f"Repeated frame {left}")
        seen.add(left.stem)
        for path in (left, root / "images" / split / "right" / left.name,
                     root / "calib" / split / (left.stem + ".txt"),
                     root / "labels" / split / (left.stem + ".txt")):
            digest.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
        batch = val.preprocess(batch)
        image = batch["img"].numpy()
        if image.shape != (1, 6, 384, 1248):
            raise ValueError(image.shape)
        raw, = session.run(None, {"left_img": image[:, :3], "right_img": image[:, 3:]})
        val.update_metrics(val.postprocess(unpack(raw, grid)), batch)
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{expected} pairs", flush=True)
    if val.seen != expected or len(seen) != expected:
        raise ValueError("Incomplete KITTI evaluation")
    result = dict(dataset="kitti-stereo-chen", split=split, pairs=expected, sha256=digest.hexdigest(),
                  model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(), backend="onnxruntime-cpu",
                  config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(), settings=args,
                  metrics={k: float(v) for k, v in val.get_stats().items()})
    payload = json.dumps(result, allow_nan=False, indent=2)
    with output.open("x") as stream:
        stream.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()
    evaluate(args.model, args.root, args.output, args.split)
