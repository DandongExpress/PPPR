"""mmWave Human Parameterization (MHP): radar cube of a frame -> PPPR, by optimisation under two constraints (Sec. 4).

    initialisation -> simulated heatmap -> w_em * L_EM + w_kine * L_kine -> Adam, 100 steps

Every frame starts from its own radar data; nothing is passed on from the frame before. The two heatmaps are compared where a person can
stand (``Radar.body_ranges``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .initialization import initialize
from .losses import electromagnetic_loss, iou, kinematic_loss, strongest
from .perturbation import perturb
from .radar import Radar, heatmap, remove_static
from .radar_simulation import doppler_response, simulate
from .representation import PPPR
from .skeleton import SkeletonPrior


@dataclass
class MHPConfig:
    steps: int = 100
    lr: float = 1e-4  # p, s, q, v
    lr_em: float = 1e-2  # beta and omega, which are logarithms and need larger steps
    w_em: float = 0.5
    w_kine: float = 0.5
    tau: float = 0.1  # fraction of the cells in the mask
    amplitude: float = 0.5
    temperature: float = 0.5
    bone_tolerance: float = 0.05  # m
    max_angle: float = 170.0  # degrees
    initialization: dict = field(default_factory=dict)  # options of ``initialize``


class MHP:
    """``compile``: use torch.compile for the optimisation steps; it pays off for many frames."""

    def __init__(self, radar: Radar, prior: SkeletonPrior, config: MHPConfig | None = None, compile=False):
        self.radar, self.prior, self.config = radar, prior, config or MHPConfig()
        if compile:
            warnings.filterwarnings("ignore", message="Torchinductor does not support code generation for complex operators")
        self.objective = torch.compile(self.loss) if compile else self.loss

    def assemble(self, free, power):
        """Free variables of the optimisation -> PPPR. beta is the logit of the share of the reflected power, omega is relative to the
        spectrum that follows from the velocity."""
        beta = F.logsigmoid(free["beta"]) + power
        omega = torch.log_softmax(free["omega"] + doppler_response(free["v"], free["p"], self.radar), -1) + beta[..., None]
        return PPPR(free["p"], free["s"].abs(), F.normalize(free["q"], dim=-1), free["v"], beta, omega)

    def loss(self, free, measured, mask, bones):
        """w_em * L_EM + w_kine * L_kine, summed over the frames, which are independent of each other."""
        c = self.config
        simulated = simulate(self.assemble(free, 0.0), self.radar, self.radar.body_ranges) + 1e-9
        em = electromagnetic_loss(simulated, measured, mask, c.tau, c.temperature, c.amplitude)
        kine = kinematic_loss(free["p"], free["v"], bones, c.bone_tolerance, c.max_angle)
        return (c.w_em * em + c.w_kine * kine).sum()

    def __call__(self, z, report=False, perturbation=0.0, generator=None):
        """z: complex range-Doppler cubes [N, antennas, range, Doppler] -> PPPR of every frame.

        ``perturbation``: size of the random changes for training data, see perturbation.py; 0 for none.

        ``report``: also return IoU, kinematic loss before and after the optimisation, per frame.
        """
        c, radar, prior, options = self.config, self.radar, self.prior, self.config.initialization
        z = remove_static(z)
        if perturbation:
            z, prior, options = perturb(z, prior, perturbation, generator, options)
        theta = initialize(z, radar, prior, **options)
        if not c.steps:
            return (theta, {}) if report else theta
        with torch.no_grad():
            measured = heatmap(z, radar, radar.body_ranges)
            mask, _ = strongest(measured, c.tau)
            power = torch.logsumexp(theta.beta, 1, keepdim=True)  # total reflected power of the frame
            omega = torch.log_softmax(theta.omega, -1) - doppler_response(theta.v, theta.p, radar)
            start = dict(p=theta.p, s=theta.s, q=theta.q, v=theta.v)
            start["beta"] = torch.logit((theta.beta - power).exp().clamp(1e-5, 0.99))
            start["omega"] = omega - omega.mean(-1, keepdim=True)
        free = {k: t.clone().requires_grad_() for k, t in start.items()}
        slow, fast = [free[k] for k in "psqv"], [free["beta"], free["omega"]]
        adam = torch.optim.Adam([{"params": slow, "lr": c.lr}, {"params": fast, "lr": c.lr_em}], fused=z.is_cuda)
        info = {"iou_before": self.overlap(theta, mask), "kine_before": self.kinematic(theta)} if report else {}
        with torch.enable_grad():
            for _ in range(c.steps):
                adam.zero_grad()
                self.objective(free, measured, mask, self.prior.bones).backward()
                adam.step()
        theta = self.assemble({k: t.detach() for k, t in free.items()}, power)
        if not report:
            return theta
        return theta, {**info, "iou_after": self.overlap(theta, mask), "kine_after": self.kinematic(theta)}

    @torch.no_grad()
    def overlap(self, theta, mask):
        return iou(strongest(simulate(theta, self.radar, self.radar.body_ranges), self.config.tau)[0], mask)

    @torch.no_grad()
    def kinematic(self, theta):
        return kinematic_loss(theta.p, theta.v, self.prior.bones, self.config.bone_tolerance, self.config.max_angle)
