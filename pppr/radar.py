"""Radar geometry and the two views of a frame that MHP needs: single reflections and the range-Doppler-angle heatmap.

Input everywhere: complex range-Doppler cubes z [N, antennas, range bins, Doppler bins], zero Doppler in the middle.
Radar frame: x forward, y to the side (positive azimuth), z up, in metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Radar:
    """Everything the method has to know about a radar. Antennas are (row, column) positions of the virtual array, spaced by half a
    wavelength; Doppler bands are (first, last) bins relative to zero Doppler."""

    range_resolution: float  # m per range bin
    doppler_resolution: float  # m/s per Doppler bin
    range_bins: int
    doppler_bins: int
    antennas: tuple
    doppler_bands: tuple
    beams: int = 8  # size of the angle FFT per axis
    body_ranges: tuple = (12, 36)  # range bins where a person can stand
    typical_range: float = 3.715  # m, start of the search for the body

    def __post_init__(self):
        object.__setattr__(self, "antennas", tuple(map(tuple, self.antennas)))
        object.__setattr__(self, "doppler_bands", tuple(map(tuple, self.doppler_bands)))

    def rows(self, device):
        return torch.tensor([a[0] for a in self.antennas], dtype=torch.float32, device=device)

    def columns(self, device):
        return torch.tensor([a[1] for a in self.antennas], dtype=torch.float32, device=device)

    def band_of_bin(self, device):
        """[Doppler bins]: number of the band, -1 for bins without one (zero Doppler)."""
        band, zero = torch.full((self.doppler_bins,), -1), self.doppler_bins // 2
        for i, (low, high) in enumerate(self.doppler_bands):
            band[zero + low : zero + high + 1] = i
        return band.to(device)

    def band_velocity(self, device):
        """Centre and half width of the bands in m/s."""
        bands = torch.tensor(self.doppler_bands, dtype=torch.float32, device=device)
        centre, half = bands.mean(1), (bands[:, 1] - bands[:, 0] + 1) / 2
        return centre * self.doppler_resolution, half * self.doppler_resolution

    def pairs(self, d_row, d_col):
        """Indices of all antenna pairs that are one step apart."""
        at = {a: i for i, a in enumerate(self.antennas)}
        found = [(i, at[r + d_row, c + d_col]) for (r, c), i in at.items() if (r + d_row, c + d_col) in at]
        return [p[0] for p in found], [p[1] for p in found]


def range_doppler(cube, range_bins, doppler_bins):
    """Raw complex samples [B, antennas, samples, chirps] -> [B, antennas, range_bins, doppler_bins, 2 (re, im)], zero Doppler in the
    middle. Used once, in the preprocessing."""
    samples, chirps = cube.shape[2:]
    window = torch.hann_window(samples + 2, periodic=False, device=cube.device)[1:-1]
    z = torch.fft.fft(cube * window[:, None], dim=2)[:, :, :range_bins] / window.sum()
    z = torch.fft.fftshift(torch.fft.fft(z, dim=3), dim=3) / chirps
    middle = chirps // 2
    return torch.view_as_real(z[..., middle - doppler_bins // 2 : middle + doppler_bins // 2])


def remove_static(z):
    """Take out zero Doppler (walls, furniture) and apply a Hann window over the chirps, in the Doppler domain."""
    z = z.clone()
    z[..., z.shape[-1] // 2] = 0
    return 0.5 * z - 0.25 * (z.roll(1, -1) + z.roll(-1, -1))


def reflections(z, radar: Radar):
    """Every range-Doppler cell as one reflection. The direction comes from the phase between neighbouring antennas.

    -> power [N, M], position [N, M, 3], radial velocity [M], Doppler band [M]
    """
    low, high = radar.body_ranges
    z = z[:, :, low:high]
    power, sines = (z.abs() ** 2).mean(1), []
    for step in ((0, 1), (1, 0)):  # azimuth, elevation
        a, b = radar.pairs(*step)
        c = (z[:, a].conj() * z[:, b]).mean(1)
        c = c + 0.25 * (F.pad(c[:, 1:], (0, 0, 0, 1)) + F.pad(c[:, :-1], (0, 0, 1, 0)))  # neighbouring range bins steady the phase
        sines.append(c.angle() / math.pi)
    side, up = sines
    forward = (1 - side**2 - up**2).clamp(min=0.05).sqrt()
    r = (torch.arange(low, high, device=z.device) * radar.range_resolution)[None, :, None].expand_as(power)
    position = torch.stack([r * forward, r * side, r * up], -1)
    velocity = (torch.arange(radar.doppler_bins, device=z.device) - radar.doppler_bins // 2) * radar.doppler_resolution
    band = radar.band_of_bin(z.device)
    velocity, band = (t.expand(high - low, -1).flatten() for t in (velocity, band))
    keep = band >= 0
    return power.flatten(1)[:, keep], position.flatten(1, 2)[:, keep], velocity[keep], band[keep]


def heatmap(z, radar: Radar, ranges=None):
    """Power of the Doppler bands on range bins x azimuth beams x elevation beams -> [N, bands, range, beams, beams].

    ``ranges``: (first, last + 1) range bin, default all."""
    z = z[:, :, slice(*ranges)] if ranges else z
    k = torch.arange(radar.beams, device=z.device) - radar.beams // 2
    azimuth = torch.exp(-2j * math.pi * k[:, None] * radar.columns(z.device) / radar.beams)
    elevation = torch.exp(-2j * math.pi * k[:, None] * radar.rows(z.device) / radar.beams)
    beams = (azimuth[:, None] * elevation[None]).flatten(0, 1) / len(radar.antennas)
    power = torch.einsum("ba,nard->nbrd", beams, z).abs() ** 2
    band = radar.band_of_bin(z.device)
    keep = band >= 0
    out = torch.zeros(*power.shape[:3], len(radar.doppler_bands), device=z.device).index_add_(3, band[keep], power[..., keep])
    return out.permute(0, 3, 2, 1).unflatten(-1, (radar.beams, radar.beams))
