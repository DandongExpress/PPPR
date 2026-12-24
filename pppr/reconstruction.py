"""PPPR back to the usual radar formats, for networks that cannot read joint parameters (Fig. 1)."""

from __future__ import annotations

import math

import torch

from .radar import Radar
from .radar_simulation import simulate
from .representation import PPPR


@torch.no_grad()
def to_heatmap(theta: PPPR, radar: Radar):
    """PPPR-Heatmap: power as the given radar would measure it, [N, bands, range, azimuth beams, elevation beams]."""
    return simulate(theta, radar)


def _between_beams(before, peak, after):
    """Offset of the maximum of a parabola through three log powers, in beams."""
    curve = before - 2 * peak + after
    return (0.5 * (before - after) / torch.where(curve.abs() < 1e-6, -torch.ones_like(curve), curve)).clamp(-0.5, 0.5)


@torch.no_grad()
def point_cloud(power, radar: Radar, dynamic_range=15.0, max_points=64):
    """Heatmap power [N, bands, range, beams, beams], measured or simulated -> list of point clouds [n, 5]: x, y, z (m), radial velocity
    (m/s), power (dB below the strongest point).

    Every range-Doppler cell within ``dynamic_range`` dB of the strongest one gives one point, in the direction of its strongest beam.
    """
    n, bands, ranges, beams, _ = power.shape
    flat = power.clamp(min=1e-30).log().flatten(3)
    level, best = flat.max(-1)  # [N, bands, range]
    a, e = best // beams, best % beams
    at = lambda i, j: flat.gather(-1, ((i % beams) * beams + j % beams)[..., None])[..., 0]  # the beams are periodic
    side = (a + _between_beams(at(a - 1, e), level, at(a + 1, e)) - beams // 2) * 2 / beams
    up = (e + _between_beams(at(a, e - 1), level, at(a, e + 1)) - beams // 2) * 2 / beams
    r = torch.arange(ranges, device=power.device) * radar.range_resolution
    forward = (1 - side**2 - up**2).clamp(min=0).sqrt()
    velocity = radar.band_velocity(power.device)[0][None, :, None].expand_as(level)
    db = (level - level.flatten(1).amax(1)[:, None, None]) * 10 / math.log(10)
    points = torch.stack([r * forward, r * side, r * up, velocity, db], -1).flatten(1, 2)
    clouds = []
    for p in points:
        p = p[p[:, 4].argsort(descending=True)[:max_points]]
        clouds.append(p[p[:, 4] > -dynamic_range])
    return clouds


def to_point_cloud(theta: PPPR, radar: Radar, **options):
    """PPPR-PC: point cloud of the simulated heatmap."""
    return point_cloud(simulate(theta, radar), radar, **options)
