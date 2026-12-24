"""PPPR on mmRadPose in one command.

    python run.py --data data/mmRadPose_rawdata            # prepare the data and the PPPR, load the released weights, test
    python run.py --data data/mmRadPose_rawdata --train    # the same, then train every input from scratch and test the new models

1. weights:   the released checkpoints are read from checkpoints/; a missing file is downloaded from the GitHub page
2. data:      the raw recordings are converted once into data/mmradpose_prepared (about 22 GB)
3. MHP:       the PPPR of all frames is computed once (0.6 GB), without labels
4. test:      the released networks, on participants 1, 2 and 12, who are never used in training
5. training:  with --train. An interrupted training continues when the command is repeated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

from evaluate import load, test
from models import INPUTS, needs
from pppr.metrics import METRICS
from pppr.radar import Radar
from prepare_pppr import prepare as prepare_pppr
from tools.preprocess_mmradpose import is_prepared, prepare
from train import load_config, open_frames, train

HERE = os.path.dirname(os.path.abspath(__file__))
TITLES = {"heatmap": "heatmap", "pppr": "PPPR", "pppr-heatmap": "PPPR-Heatmap", "heatmap+pppr": "heatmap + PPPR"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def released_weights(folder, name, seeds):
    """Paths of the released checkpoints. Missing files are downloaded, every file is checked."""
    with open(os.path.join(HERE, "weights.json")) as f:
        release = json.load(f)
    paths = []
    for w in release["files"]:
        if w["input"] != name or w["seed"] not in seeds:
            continue
        path = os.path.join(folder, w["name"])
        if not os.path.exists(path):
            os.makedirs(folder, exist_ok=True)
            print("downloading", w["name"], flush=True)
            try:
                torch.hub.download_url_to_file(f"{release['url']}/{w['name']}", path, progress=sys.stderr.isatty())
            except OSError as e:
                sys.exit(f"could not download {w['name']} ({e}); put the file into {folder}/ by hand")
        if sha256(path) != w["sha256"]:
            sys.exit(f"{path} is damaged; delete it and run the command again")
        paths.append(path)
    return paths


def test_all(paths, cfg, device):
    """Metrics of every checkpoint on the test people."""
    results = []
    for path in paths:
        model, name, trained = load(path, device)
        if needs(name)[1] and (trained["mhp"], trained["radar"]) != (cfg["mhp"], cfg["radar"]):
            sys.exit(f"{path} was trained on PPPR made with other settings than those in the configuration")
        m, _ = test(model, open_frames(cfg, "test", name, device), Radar(**cfg["radar"]), name)
        results.append(m)
        print(f"  {path}\n    " + "  ".join(f"{k} {m[k]:.2f}" for k in METRICS), flush=True)
    return results


def summary(rows):
    print("\nTest on participants 1, 2, 12 of mmRadPose. MAJPE and PA-MAJPE in mm, MPJVE and AKV in mm per frame.\n")
    print(f"{'input':<52}{'seeds':>5}" + "".join(f"{k:>16}" for k in METRICS))
    for name, results in rows:
        values = np.array([[m[k] for k in METRICS] for m in results])
        n = len(values)
        spread = values.std(0, ddof=1) if n > 1 else [None] * len(METRICS)
        cells = [f"{a:.2f}" + (f" ± {s:.2f}" if n > 1 else "") for a, s in zip(values.mean(0), spread)]
        print(f"{name:<52}{n:>5}" + "".join(f"{c:>16}" for c in cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="unpacked mmRadPose_rawdata folder (radar/ and skeletons/); only needed the first time")
    ap.add_argument("--prepared", default="data/mmradpose_prepared", help="folder for the converted data and the PPPR")
    ap.add_argument("--inputs", nargs="+", default=list(INPUTS), choices=INPUTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="released checkpoints to test")
    ap.add_argument("--train", action="store_true", help="also train from scratch")
    ap.add_argument("--train_seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--weights", default="checkpoints", help="folder of the released checkpoints")
    ap.add_argument("--runs", default="runs", help="folder for new trainings")
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "mmradpose.yaml"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.train and not a.device.startswith("cuda"):
        sys.exit("training needs an NVIDIA GPU")
    cfg = load_config(a.config, [f"data.root={a.prepared}", f"data.pppr={a.prepared}/pppr.npy"])

    print("== 1. released weights", flush=True)
    weights = {n: released_weights(a.weights, n, a.seeds) for n in a.inputs}
    print(f"{sum(map(len, weights.values()))} checkpoints in {a.weights}/")

    print("== 2. data", flush=True)
    if not is_prepared(a.prepared):
        if not a.data:
            sys.exit("give the folder of the raw recordings with --data (download: https://zenodo.org/records/14738837)")
        prepare(a.data, a.prepared, a.device)
    print(f"prepared data in {a.prepared}/")

    print("== 3. PPPR", flush=True)
    if any(needs(n)[1] for n in a.inputs):
        print("PPPR of all frames in", prepare_pppr(cfg, a.device, a.train))

    print("== 4. test of the released weights", flush=True)
    rows = [(f"{TITLES[n]}, released weights", test_all(weights[n], cfg, a.device)) for n in a.inputs if weights[n]]

    if a.train:
        print("== 5. training", flush=True)
        for n in a.inputs:
            folders = [os.path.join(a.runs, f"{n.replace('+', '_')}_seed{s}") for s in a.train_seeds]
            new = [train(cfg, n, s, out, a.device) for s, out in zip(a.train_seeds, folders)]
            rows.append((f"{TITLES[n]}, trained here", test_all(new, cfg, a.device)))
    if rows:
        summary(rows)


if __name__ == "__main__":
    main()
