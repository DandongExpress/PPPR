"""Differentiable radar simulation: PPPR -> range-Doppler-angle heatmap (Sec. 4.2).

A primitive is an extended reflector. Its image in the heatmap is the product of the responses of the three FFTs of the radar:

    range    main lobe of the window, widened by the extent of the Gaussian along the line of sight
    angle    beam pattern of the real antenna array in the direction of the joint
    Doppler  Gaussian around the radial velocity, reweighted by the Doppler features omega

The powers of the joints add up (their phases are random). Any radar can be simulated by passing another ``Radar``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .radar import Radar
from .representation import PPPR, rotation_matrix

LOBE = 0.45  # standard deviation of the range response, in bins
VELOCITY_SPREAD = 0.3  # m/s, motion inside one body part


def doppler_response(v, p, radar: Radar):
    """Log power of every Doppler band for joints with velocity v at p, up to a constant [N, J, bands]."""
    radial = (v * F.normalize(p, dim=-1)).sum(-1, keepdim=True)
    centre, half = radar.band_velocity(p.device)
    return -0.5 * (centre - radial) ** 2 / (half**2 + VELOCITY_SPREAD**2)


def range_response(p, s, q, radar: Radar, ranges=None):
    r = p.norm(dim=-1).clamp(min=0.3)
    sight = p / r[..., None]
    along = ((sight[..., None, :] @ rotation_matrix(q))[..., 0, :] ** 2 * s**2).sum(-1)  # variance along the line of sight
    x = torch.arange(radar.range_bins, device=p.device) - r[..., None] / radar.range_resolution
    out = torch.exp(-0.5 * x**2 / (LOBE**2 + along[..., None] / radar.range_resolution**2))
    out = out / out.sum(-1, keepdim=True)
    return (out[..., slice(*ranges)] if ranges else out), sight


def angle_response(sight, radar: Radar):
    """Beam pattern [N, J, azimuth beams, elevation beams], 1 in the direction of the joint."""
    k = 2 * math.pi * (torch.arange(radar.beams, device=sight.device) - radar.beams // 2) / radar.beams
    a = torch.exp(1j * (math.pi * sight[..., 1, None] - k)[..., None] * radar.columns(sight.device))
    e = torch.exp(1j * (math.pi * sight[..., 2, None] - k)[..., None] * radar.rows(sight.device))
    return (torch.einsum("...av,...ev->...ae", a, e).abs() / len(radar.antennas)) ** 2


def simulate(theta: PPPR, radar: Radar, ranges=None):
    """PPPR -> heatmap power [N, bands, range, azimuth beams, elevation beams]. ``ranges``: only these range bins, default all."""
    power = theta.omega.exp()  # the Doppler bands of a joint add up to exp(beta)
    along, sight = range_response(theta.p, theta.s, theta.q, radar, ranges)
    beams = angle_response(sight, radar)
    space = (along[..., None, None] * beams[:, :, None]).flatten(2)  # [N, J, range x beams]
    return (power.transpose(1, 2) @ space).unflatten(-1, (along.shape[-1], *beams.shape[2:]))
