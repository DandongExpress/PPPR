"""MHP for all frames: radar cubes -> PPPR (Sec. 4). Runs once; the training reads the result.

    python prepare_pppr.py --config configs/mmradpose.yaml

Writes data.pppr of the configuration, float32 [frames, 26 joints, 30], and a .json file with the settings and the averages of the two
constraints before and after the optimisation. With --training also the perturbed versions of the training frames (pppr/perturbation.py),
[versions, training frames, 26, 30]. No labels are read.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from datasets.mmradpose import Frames, to_complex
from pppr import MHP, MHPConfig, Radar, SkeletonPrior

HERE = os.path.dirname(os.path.abspath(__file__))


def build_mhp(cfg, device, compile=False):
    path = cfg["prior"] if os.path.exists(cfg["prior"]) else os.path.join(HERE, cfg["prior"])
    return MHP(Radar(**cfg["radar"]), SkeletonPrior.load(path, device), MHPConfig(**cfg["mhp"]), compile)


def is_ready(path, settings):
    """True if the file exists and was made with the same settings."""
    try:
        with open(path + ".json", encoding="utf8") as f:
            made = json.load(f)
        return os.path.exists(path) and all(made[k] == v for k, v in settings.items())
    except (OSError, KeyError, ValueError):
        return False


def run(mhp, spec, rows, out, settings, batch=256, versions=0, amount=0.0):
    """PPPR of the given rows of ``spec`` -> .npy file [rows, 26, 14 + N_d], with ``versions`` perturbed versions [versions, rows, ...]."""
    if is_ready(out, settings):
        return out
    device, n, t0, summed = mhp.prior.pose.device, len(rows), time.time(), {}
    print(f"MHP: {n} frames{f' x {versions} perturbed versions' if versions else ''} -> {out}", flush=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    shape = (max(versions, 1), n, 26, 14 + len(mhp.radar.doppler_bands))
    table = np.lib.format.open_memmap(out + ".tmp", "w+", np.float32, shape if versions else shape[1:])
    generator = torch.Generator(device).manual_seed(0)
    starts = list(range(0, n, batch))
    with ThreadPoolExecutor(2) as pool:
        read = lambda i: np.stack([spec[r] for r in rows[i : i + batch]])
        ahead = deque(pool.submit(read, i) for i in starts[:3])
        for k, i in enumerate(starts):
            z = to_complex(torch.from_numpy(ahead.popleft().result()).to(device))
            if k + 3 < len(starts):
                ahead.append(pool.submit(read, starts[k + 3]))
            for v in range(max(versions, 1)):
                theta, info = mhp(z, report=True, perturbation=amount if versions else 0.0, generator=generator)
                x = theta.pack()
                if not torch.isfinite(x).all():
                    raise ValueError(f"frames {i} to {i + batch}: the result is not finite")
                table[(v, slice(i, i + batch)) if versions else slice(i, i + batch)] = x.cpu().numpy()
                for key, value in info.items():
                    summed[key] = summed.get(key, 0.0) + float(value.sum())
            if k % 100 == 99 or i + batch >= n:
                print(f"  {min(i + batch, n)}/{n} frames, {time.time() - t0:.0f} s", flush=True)
    table.flush()
    del table
    means = {k: round(v / n / max(versions, 1), 4) for k, v in summed.items()}
    with open(out + ".json", "w", encoding="utf8") as f:
        json.dump({**settings, "averages": means}, f, indent=1)
    os.replace(out + ".tmp", out)
    if means:
        print("  IoU {iou_before:.3f} -> {iou_after:.3f}, kinematic loss {kine_before:.2f} -> {kine_after:.2f}".format(**means), flush=True)
    return out


def prepare(cfg, device="cuda", training=False):
    """PPPR of all frames; with ``training`` also the perturbed versions for the training people."""
    d, a, mhp = cfg["data"], cfg["perturbation"], build_mhp(cfg, device, compile=device != "cpu")
    spec = np.load(os.path.join(d["root"], "spec.npy"), mmap_mode="r")
    settings = {"mhp": cfg["mhp"], "radar": cfg["radar"]}
    run(mhp, spec, np.arange(len(spec)), d["pppr"], settings)
    if training and a["versions"]:
        rows = Frames(d["root"], "train", d["val_people"], d["test_people"], device="cpu").rows
        settings |= {"perturbation": a, "held_out": [d["val_people"], d["test_people"]]}
        run(mhp, spec, rows, perturbed_file(cfg), settings, versions=a["versions"], amount=a["amount"])
    return d["pppr"]


def perturbed_file(cfg):
    return cfg["data"]["pppr"].replace(".npy", "_perturbed.npy")


if __name__ == "__main__":
    from train import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/mmradpose.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    ap.add_argument("--training", action="store_true", help="also make the perturbed versions of the training frames")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    prepare(load_config(a.config, a.set), a.device, a.training)
