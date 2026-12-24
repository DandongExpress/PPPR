"""Prepared mmRadPose data (tools/preprocess_mmradpose.py, prepare_pppr.py) -> batches on the GPU."""

from __future__ import annotations

import json
import math
import os
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np
import torch
import torch.nn.functional as F

from pppr.radar import Radar, remove_static
from pppr.radar_simulation import simulate
from pppr.representation import PPPR

RANGE_CELLS, LOG_FLOOR = 64, 1e-5


@torch.no_grad()
def spectrum(z, radar: Radar):
    """Heatmap input of PULSE. Complex cubes [B, 12, range, Doppler] -> [B, 1, 16 bands, 64 range cells, 8 azimuth, 8 elevation]:
    static removal, Hann window, 2D angle FFT, magnitude, Doppler bands, log, standardisation of every frame."""
    z, zero = remove_static(z), radar.doppler_bins // 2
    size = radar.beams
    array = z.new_zeros(len(z), 4, 4, radar.range_bins, radar.doppler_bins)
    for i, (row, col) in enumerate(radar.antennas):
        array[:, row, col] = z[:, i]
    beams = torch.fft.fftshift(torch.fft.fft2(array, s=(size, size), dim=(1, 2)), dim=(1, 2)).abs()
    m = torch.stack([beams[..., zero + low : zero + high + 1].mean(-1) for low, high in radar.doppler_bands], 1)
    return network_format(m.permute(0, 1, 3, 2, 4), radar)


def network_format(m, radar: Radar):
    """Mean amplitude of the bands [B, 16, 8 azimuth, 8 elevation, range bins] -> [B, 1, 16, 64 range cells, 8, 8], log and standardised."""
    eye = torch.eye(radar.range_bins, device=m.device)[None]
    m = m @ F.interpolate(eye, size=RANGE_CELLS, mode="linear", align_corners=False)[0]
    f = torch.log(m.permute(0, 1, 4, 2, 3) + LOG_FLOOR)
    f = (f - f.mean((1, 2, 3, 4), keepdim=True)) / (f.std((1, 2, 3, 4), keepdim=True) + 1e-6)
    return f[:, None]


@torch.no_grad()
def simulated_spectrum(pppr, radar: Radar):
    """PPPR-Heatmap: PPPR [B, 26, 14 + N_d] turned back into the heatmap input of PULSE by the simulated radar."""
    power = simulate(PPPR.unpack(pppr), radar)  # [B, bands, range, azimuth, elevation], for a beam former divided by the number of antennas
    bins = torch.tensor([high - low + 1 for low, high in radar.doppler_bands], device=pppr.device).view(-1, 1, 1, 1)
    return network_format(len(radar.antennas) * (power / bins).sqrt().permute(0, 1, 3, 4, 2), radar)


def shift_range(x, cells):
    """Move the scene of every sample away from the radar by ``cells`` [B] range cells. x [B, K, D, range, azimuth, elevation]."""
    size = x.shape[3]
    source = (torch.arange(size, device=x.device) - cells[:, None]).clamp(0, size - 1)
    return x[torch.arange(len(x), device=x.device)[:, None], :, :, source].permute(0, 2, 3, 1, 4, 5).contiguous()


def to_complex(z):
    return torch.view_as_complex(z.float().contiguous())


class Frames:
    """All frames of one split. The split is by person: ``val_people`` and ``test_people`` are participant numbers, everybody else is
    training data. Labels and PPPR stay on the GPU (0.7 GB), the radar cubes are read from disk by a few threads."""

    def __init__(self, root, split, val_people=(3,), test_people=(1, 2, 12), pppr=None, device="cuda"):
        self.root, self.device, self._radar = root, torch.device(device), None
        with open(os.path.join(root, "info.json")) as f:
            names = json.load(f)["recordings"]
        recording, frame = (np.load(os.path.join(root, f"{n}.npy")) for n in ("rec", "frame"))
        person = np.array([int(re.match(r"p(\d+)_", n).group(1)) for n in names])
        held_out = set(val_people) | set(test_people)
        if set(val_people) & set(test_people) or held_out - set(person.tolist()):
            raise ValueError("validation and test people overlap or are not in the data")
        chosen = {"val": np.isin(person, list(val_people)), "test": np.isin(person, list(test_people))}
        chosen["train"] = ~(chosen["val"] | chosen["test"])
        self.names, self.rows = names, np.flatnonzero(chosen[split][recording])
        self.recording, self.frame, self.person = recording[self.rows], frame[self.rows], person[recording[self.rows]]
        self.pose = torch.from_numpy(np.load(os.path.join(root, "pose.npy"), mmap_mode="r")[self.rows]).to(self.device)
        self.pppr = None if pppr is None else torch.from_numpy(np.load(pppr, mmap_mode="r")[self.rows]).to(self.device)
        # position of the frame before, for the velocity loss; the first frame of a recording is its own predecessor
        self.previous = np.arange(len(self.rows)) - (self.frame > 0)

    def __len__(self):
        return len(self.rows)

    def read(self, positions):
        """Radar cubes [B, 12, range, Doppler, 2] in pinned memory."""
        if self._radar is None:
            self._radar = np.load(os.path.join(self.root, "spec.npy"), mmap_mode="r")
        out = np.empty((len(positions), *self._radar.shape[1:]), self._radar.dtype)
        for i, row in enumerate(self.rows[positions]):
            out[i] = self._radar[row]
        out = torch.from_numpy(out)
        return out.pin_memory() if self.device.type == "cuda" else out

    def batches(self, size, radar=True, shuffle=None, pairs=False, workers=4, versions=None, clean=0.0):
        """Yields radar cubes (None if not ``radar``), PPPR (None if not loaded) and poses.

        shuffle: (seed, epoch) for a random order without the incomplete last batch; None for all frames in order
        pairs:   the batch holds frames t, then frames t-1
        versions: perturbed versions of the PPPR [versions, frames, 26, 30]; a share ``clean`` of the samples stays without
        """
        n = len(self)
        order = np.arange(n) if shuffle is None else np.random.default_rng(shuffle).permutation(n)
        count = math.ceil(n / size) if shuffle is None else n // size
        parts = (order[i * size : (i + 1) * size] for i in range(count))
        if pairs:
            parts = (np.concatenate([p, self.previous[p]]) for p in parts)

        def gpu(p, cubes):
            i = torch.from_numpy(p).to(self.device)
            cubes = None if cubes is None else cubes.to(self.device, non_blocking=True)
            x = None if self.pppr is None else self.pppr[i]
            if versions is not None:
                half = len(i) // 2 if pairs else len(i)  # frames t and t-1 use the same version
                pick = lambda r: r.repeat(2) if pairs else r
                version = pick(torch.randint(len(versions), (half,), device=self.device))
                keep = pick(torch.rand(half, device=self.device) < clean)
                x = torch.where(keep[:, None, None], x, versions[version, i])
            return cubes, x, self.pose[i]

        if not radar:
            for p in parts:
                yield gpu(p, None)
            return
        pool, ahead = ThreadPoolExecutor(workers), deque()
        try:
            ahead.extend((p, pool.submit(self.read, p)) for p in islice(parts, workers + 2))
            while ahead:
                p, cubes = ahead.popleft()
                cubes = cubes.result()
                ahead.extend((q, pool.submit(self.read, q)) for q in islice(parts, 1))
                yield gpu(p, cubes)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
