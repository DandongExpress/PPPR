"""The two constraints of MHP (Sec. 4.3)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .skeleton import BONES, HINGES


def strongest(x, tau):
    """Mask of the strongest fraction ``tau`` of the cells of every frame [N, cells], and the threshold."""
    x = x.flatten(1)
    threshold = x.kthvalue(round((1 - tau) * x.shape[1]), dim=1, keepdim=True).values
    return x > threshold, threshold


def iou(a, b):
    """Intersection over union of two masks, per frame."""
    return (a & b).sum(1).float() / (a | b).sum(1)


def electromagnetic_loss(simulated, measured, mask, tau=0.1, temperature=0.5, amplitude=0.5):
    """L_EM = 1 - IoU of the strongest cells. In the code the mask of the simulated heatmap is a sigmoid around its threshold, so that
    the loss is differentiable.

    The IoU only says WHERE the energy is. ``amplitude`` is the weight of a second term that compares HOW MUCH there is: one minus
    the cosine similarity of the amplitudes, with everything outside the measured mask set to zero.
    """
    level = simulated.log().flatten(1)
    soft = torch.sigmoid((level - strongest(level.detach(), tau)[1]) / temperature)
    shared = (soft * mask).sum(1)
    overlap = 1 - shared / (soft.sum(1) + mask.sum(1) - shared)
    shape = 1 - F.cosine_similarity(simulated.flatten(1).sqrt(), measured.flatten(1).sqrt() * mask, dim=1)
    return (1 - amplitude) * overlap + amplitude * shape


def kinematic_loss(p, v, bone_lengths, tolerance=0.05, max_angle=170.0, rigid=0.1):
    """L_kine = bones + rigid motion + joint angles, per frame.

    bones   deviation from the mean bone length beyond ``tolerance`` (m), as an absolute value
    rigid   relative velocity along the bone, which would change its length
    angles  knees and elbows stay below ``max_angle`` degrees
    """
    a, b = torch.tensor(BONES, device=p.device).T
    bone = p[:, a] - p[:, b]
    length = bone.norm(dim=-1)
    bones = F.relu((length - bone_lengths).abs() - tolerance).sum(1)
    stretch = (((v[:, a] - v[:, b]) * bone).sum(-1) / (length + 1e-6)).abs().sum(1)
    parent, hinge, child = torch.tensor(HINGES, device=p.device).T
    upper, lower = (F.normalize(p[:, i] - p[:, hinge], dim=-1) for i in (parent, child))
    angle = torch.acos((upper * lower).sum(-1).clamp(-0.9999, 0.9999))
    return bones + rigid * stretch + F.relu(angle - math.radians(max_angle)).pow(2).sum(1)
