"""Perturbed versions of the PPPR for training.

MHP depends on settings that have no single right value, such as the width of a cluster or the size of the mean body. A network that sees only one
result per frame learns its accidents. For training, the frame therefore goes through MHP several times with small random changes of

    the antennas   gain by up to 10 % and phase by up to 0.25 rad per channel
    the anchors    size of the mean pose by up to 8 %, place of every joint by up to 4 cm
    the clusters   width in space and velocity, compression of the power, weight of the anchors, by up to a factor of about 1.4

At test time there is no perturbation.
"""

from __future__ import annotations

import torch

from .skeleton import SkeletonPrior

DEFAULTS = dict(sigma=0.2, sigma_v=0.25, compression=0.25, pull=0.3)


def channel_errors(z, amount=1.0, generator=None, repeat=1):
    """Random gain and phase error of every antenna and frame. ``repeat``: that many consecutive parts of the batch share the errors."""
    n, antennas = len(z) // repeat, z.shape[1]
    gain, phase = (2 * torch.rand(2, n, antennas, device=z.device, generator=generator) - 1).repeat(1, repeat, 1) * amount
    return z * ((1 + 0.1 * gain) * torch.exp(0.25j * phase))[:, :, None, None]


def move_away(pppr, metres):
    """PPPR [N, 26, 14 + N_d] of people who stand ``metres`` [N] further away from the radar, in the same direction."""
    centre = pppr[..., :3].mean(1, keepdim=True)
    step = metres[:, None, None] * centre / (centre.norm(dim=-1, keepdim=True) + 1e-9)
    return torch.cat([pppr[..., :3] + step, pppr[..., 3:]], -1)


def perturb(z, prior: SkeletonPrior, amount=1.0, generator=None, options=None):
    """-> changed cubes, prior and options of ``initialize``."""
    o, n = {**DEFAULTS, **(options or {})}, len(z)
    u = lambda *shape: (2 * torch.rand(n, *shape, device=z.device, generator=generator) - 1) * amount
    pose = prior.pose * (1 + 0.08 * u(1, 1)) + 0.04 * u(*prior.pose.shape)
    o["sigma"] = o["sigma"] * torch.exp(0.35 * u(1, 1))
    o["sigma_v"] = o["sigma_v"] * torch.exp(0.35 * u(1, 1))
    o["compression"] = o["compression"] * torch.exp(0.3 * u(1))
    o["pull"] = o["pull"] * torch.exp(0.5 * u(1))
    return channel_errors(z, amount, generator), SkeletonPrior(pose, prior.height, prior.bones), o
