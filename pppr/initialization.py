"""Initial PPPR of a frame (Sec. 4.1): reflections -> soft clusters anchored to the skeleton -> one Gaussian primitive per joint.

1. every range-Doppler cell gives one reflection with power, position and radial velocity (``radar.reflections``)
2. the centre of the reflections places the mean pose of the training people in the room
3. the reflections are clustered by position and velocity. Every joint starts at its place in the mean pose and receives the same share
   of the (compressed) power, by optimal transport. Without this balance most joints share the same strong cells of the torso.
4. position, covariance, velocity, power and Doppler spectrum of a cluster are the parameters of its joint

No labels are used. Only the averages in ``SkeletonPrior`` come from the training people.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .radar import Radar, reflections
from .representation import PPPR, quaternion
from .skeleton import NUM_JOINTS, SkeletonPrior

TINY = 1e-12


def body_centre(power, position, prior: SkeletonPrior, start, steps=8, width=0.5):
    """Horizontal centre of the reflections (mean shift), at the mean height of the pelvis -> [N, 3]."""
    centre = position.new_tensor([start, 0.0, prior.height]).repeat(len(power), 1)
    weight = power.sqrt()
    for _ in range(steps):
        d2 = ((position - centre[:, None])[..., :2] ** 2).sum(-1)
        w = weight * torch.exp(-0.5 * d2 / width**2)
        centre[:, :2] = (w[..., None] * position[..., :2]).sum(1) / (w.sum(1, keepdim=True) + 1e-9)
    return centre


def transport(cost, log_mass, steps):
    """Entropic optimal transport (Sinkhorn) from the reflections, mass exp(log_mass) [N, 1, M], to the joints, mass 1/J each."""
    g = torch.zeros(*cost.shape[:2], 1, device=cost.device)
    for _ in range(steps):
        f = log_mass - torch.logsumexp(g - cost, 1, keepdim=True)
        g = -math.log(cost.shape[1]) - torch.logsumexp(f - cost, 2, keepdim=True)
    f = log_mass - torch.logsumexp(g - cost, 1, keepdim=True)
    return (f + g - cost).exp()


@torch.no_grad()
def initialize(z, radar: Radar, prior: SkeletonPrior, sigma=0.2, sigma_v=0.25, compression=0.25, pull=0.3, reach=0.9, steps=6, inner=8):
    """z: cubes from ``radar.remove_static`` [N, antennas, range, Doppler] -> PPPR.

    sigma, sigma_v  width of a cluster in m and in m/s
    compression     exponent of the power when it is shared among the joints; 1 would leave the limbs almost nothing
    pull            weight of the place in the mean pose against the reflections
    reach           m, reflections further away from the body are faded out

    The first four can also be tensors with one value per frame, see ``perturbation.py``.
    """
    power, x, v, band = reflections(z, radar)
    noise = torch.quantile(power, 0.5, dim=1, keepdim=True)
    power = (power - 2 * noise).clamp(min=0) + TINY
    centre = body_centre(power, x, prior, radar.typical_range)
    mass = power**compression * torch.exp(-0.5 * ((x - centre[:, None])[..., :2].norm(dim=-1) / reach) ** 4)
    log_mass = (mass / mass.sum(1, keepdim=True)).clamp(min=1e-20).log()[:, None]

    anchor = centre[:, None] + prior.pose
    p, speed = anchor, torch.zeros(len(z), NUM_JOINTS, device=z.device)
    pull = torch.as_tensor(pull / NUM_JOINTS, device=z.device).view(-1, 1)
    for _ in range(steps):
        cost = 0.5 * torch.cdist(p, x) ** 2 / sigma**2 + 0.5 * (speed[..., None] - v) ** 2 / sigma_v**2
        plan = transport(cost, log_mass, inner)  # [N, J, M]
        total = plan.sum(-1)
        p = (torch.einsum("njm,nmk->njk", plan, x) + pull[..., None] * anchor) / (total + pull)[..., None]
        speed = (plan * v).sum(-1) / (total + 0.1 * pull)

    d = x[:, None] - p[:, :, None]
    cov = torch.einsum("njm,njma,njmb->njab", plan, d, d) / total[..., None, None] + 1e-4 * torch.eye(3, device=z.device)
    variance, axes = torch.linalg.eigh(cov.float())
    axes = axes * torch.sign(torch.linalg.det(axes))[..., None, None]  # proper rotations
    received = plan / (plan.sum(1, keepdim=True) + 1e-20) * power[:, None]  # power of every reflection, split among the joints
    spectrum = torch.zeros(len(z), NUM_JOINTS, len(radar.doppler_bands), device=z.device).index_add_(2, band, received)
    return PPPR(
        p=p,
        s=variance.clamp(min=1e-4).sqrt(),
        q=quaternion(axes),
        v=speed[..., None] * F.normalize(p, dim=-1),
        beta=torch.log(received.sum(-1) + 1e-10),
        omega=torch.log(spectrum + 1e-10),
    )
