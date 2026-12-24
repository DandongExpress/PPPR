"""Train a pose network on mmRadPose with one of the inputs in models/__init__.py.

    python train.py --input pppr --seed 0 --out runs/pppr_seed0

Every input is trained in the same way; only the input differs. Running the command again resumes from <out>/last.pt. The person in
``val_people`` is only used to report progress, the weights after the last epoch are kept. The test people are not read, see evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

from datasets import Frames, shift_range, simulated_spectrum, spectrum
from datasets.mmradpose import RANGE_CELLS, to_complex
from evaluate import test
from models import INPUTS, build, needs
from models.pulse import Drop
from pppr.metrics import METRICS
from pppr.perturbation import channel_errors, move_away
from pppr.radar import Radar
from prepare_pppr import perturbed_file


def load_config(path, overrides=()):
    """YAML file plus ``section.key=value`` overrides."""
    with open(path, encoding="utf8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        section, name = key.split(".")
        if name not in cfg[section]:
            sys.exit(f"unknown option {key}")
        cfg[section][name] = yaml.safe_load(value)
    return cfg


def learning_rate(step, maximum, total, warm_up=0.1):
    """One-cycle schedule: cosine from maximum/25 up during the first tenth, then cosine down to almost zero."""

    def cosine(a, b, t):
        return b + (a - b) * (1 + math.cos(math.pi * t)) / 2

    up = max(1.0, warm_up * total - 1)
    if step <= up:
        return cosine(maximum / 25, maximum, step / up)
    return cosine(maximum, maximum / 25e4, min(1.0, (step - up) / (total - 1 - up)))


def distance(a, b):
    """Mean over the joints of the Euclidean distance in mm."""
    return (a - b).norm(dim=-1).mean()


def save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def open_frames(cfg, split, name, device):
    d = cfg["data"]
    return Frames(d["root"], split, d["val_people"], d["test_people"], d["pppr"] if needs(name)[1] else None, device)


def train(cfg, name, seed, out, device="cuda", on_step=None, on_epoch=None):
    """``on_step(epoch, step, steps, loss)`` and ``on_epoch(row)``: optional hooks to follow the training."""
    T, radar, last = cfg["train"], Radar(**cfg["radar"]), os.path.join(out, "last.pt")
    os.makedirs(out, exist_ok=True)
    device, read = torch.device(device), needs(name)[0]
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    data, val = (open_frames(cfg, s, name, device) for s in ("train", "val"))
    versions = None
    if data.pppr is not None and cfg["perturbation"]["versions"]:
        versions = torch.from_numpy(np.load(perturbed_file(cfg))).to(device)
    model = build(name).to(device)
    model.set_pose_stats(data.pose.mean(0), data.pose.std(0) + 1e-3)
    if hasattr(model, "tokens") and data.pppr is not None:
        model.tokens.set_stats(data.pppr.mean(0), data.pppr.std(0) + 1e-3)
    for m in model.modules():
        if isinstance(m, Drop):
            m.pair = True  # frames t and t-1 share the dropout mask
    step_model = torch.compile(model) if T["compile"] else model  # the same weights
    adamw = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"], fused=device.type == "cuda")
    cell = radar.range_bins * radar.range_resolution / RANGE_CELLS  # m
    steps, first, history = len(data) // T["batch_size"], 1, []

    if os.path.exists(last):
        s = torch.load(last, map_location=device, weights_only=True)
        if (s["input"], s["seed"]) != (name, seed) or s["cfg"]["train"] != T or any(s["cfg"][k] != cfg[k] for k in ("mhp", "perturbation")):
            sys.exit(f"{last} was trained with other settings; use another --out")
        model.load_state_dict(s["model"])
        first, history = s["epoch"] + 1, s["history"]
        if first <= T["epochs"]:
            adamw.load_state_dict(s["optimizer"])
            torch.set_rng_state(s["rng"].cpu())
            if device.type == "cuda":
                torch.cuda.set_rng_state(s["cuda_rng"].cpu())

    parameters = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{out}: input {name}, {parameters:.1f} M parameters, {len(data)} training and {len(val)} validation frames", flush=True)
    for epoch in range(first, T["epochs"] + 1):
        model.train()
        t0, summed = time.time(), torch.zeros((), device=device)
        batches = data.batches(T["batch_size"], read, (seed, epoch), pairs=True, workers=T["workers"], versions=versions, clean=cfg["perturbation"]["clean"])
        for i, (cubes, x, pose) in enumerate(batches):
            for group in adamw.param_groups:
                group["lr"] = learning_rate((epoch - 1) * steps + i, T["lr"], steps * T["epochs"])
            h = None
            shift = torch.randint(-T["range_shift"], T["range_shift"] + 1, (len(pose) // 2,), device=device).repeat(2)
            if x is not None:
                x = move_away(x, shift * cell)
            if read:
                z = to_complex(cubes)
                if T["channel_noise"]:
                    z = channel_errors(z, T["channel_noise"], repeat=2)
                h = shift_range(spectrum(z, radar), shift)
            if name == "pppr-heatmap":
                h = simulated_spectrum(x, radar)
            with torch.autocast(device.type, torch.bfloat16):
                pred = step_model(h, x)
            position = distance(pred, pose)
            (now, before), (true_now, true_before) = pred.chunk(2), pose.chunk(2)
            loss = position + T["velocity"] * distance(now - before, true_now - true_before)
            adamw.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
            adamw.step()
            summed += position.detach()
            if on_step and (i + 1) % 100 == 0:
                on_step(epoch, i + 1, steps, position.item())
        m, _ = test(model, val, radar, name)
        row = {"epoch": epoch, "train_MAJPE": summed.item() / steps, **m, "seconds": time.time() - t0}
        if not math.isfinite(row["train_MAJPE"]):
            sys.exit("the loss is not finite")
        history.append(row)
        state = {"input": name, "seed": seed, "model": model.state_dict(), "cfg": cfg, "epoch": epoch, "history": history}
        state |= {"optimizer": adamw.state_dict(), "rng": torch.get_rng_state()}
        save({**state, "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}, last)
        with open(os.path.join(out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        scores = " ".join(f"{k} {m[k]:.2f}" for k in METRICS)
        print(f"epoch {epoch}/{T['epochs']}: training error {row['train_MAJPE']:.1f} mm | validation {scores} | {row['seconds']:.0f} s", flush=True)
        if on_epoch:
            on_epoch(row)
    return last


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, choices=INPUTS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/mmradpose.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    train(load_config(a.config, a.set), a.input, a.seed, a.out, a.device)
