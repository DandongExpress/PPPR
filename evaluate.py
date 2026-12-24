"""Test checkpoints on people who were not used in training.

    python evaluate.py --ckpt runs/pppr_seed0/last.pt [more checkpoints] [--split test] [--save predictions.npz]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from datasets import Frames, simulated_spectrum, spectrum
from datasets.mmradpose import to_complex
from models import build, needs
from pppr.metrics import METRICS, evaluate
from pppr.radar import Radar


@torch.no_grad()
def test(model, frames: Frames, radar: Radar, name, batch_size=256):
    """-> metrics (see pppr/metrics.py), poses [N, 26, 3] in mm."""
    model.eval()
    poses, read = [], needs(name)[0]
    for cubes, x, pose in frames.batches(batch_size, read, workers=2):
        h = spectrum(to_complex(cubes), radar) if read else None
        if name == "pppr-heatmap":
            h = simulated_spectrum(x, radar)
        with torch.autocast(frames.device.type, torch.bfloat16):
            poses.append(model(h, x).float().cpu())
    poses = torch.cat(poses).numpy()
    return evaluate(poses, frames.pose.cpu().numpy(), frames.recording, frames.frame), poses


def load(path, device):
    """-> model, name of its input, configuration."""
    s = torch.load(path, map_location="cpu", weights_only=True)
    model = build(s["input"])
    model.load_state_dict(s["model"])
    return model.to(device).eval(), s["input"], s["cfg"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, nargs="+")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--root", help="prepared data, if not where the checkpoint was trained")
    ap.add_argument("--save", help="write the poses of all checkpoints to this .npz file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    saved = {}
    for path in a.ckpt:
        model, name, cfg = load(path, a.device)
        d = cfg["data"]
        root = a.root or d["root"]
        table = (f"{a.root}/pppr.npy" if a.root else d["pppr"]) if needs(name)[1] else None
        frames = Frames(root, a.split, d["val_people"], d["test_people"], table, a.device)
        m, saved[path] = test(model, frames, Radar(**cfg["radar"]), name)
        print(f"{path} ({name}, {a.split})\n  " + "  ".join(f"{k} {m[k]:.2f}" for k in METRICS), flush=True)
    if a.save:
        np.savez_compressed(a.save, **{k: v.astype(np.float32) for k, v in saved.items()})
