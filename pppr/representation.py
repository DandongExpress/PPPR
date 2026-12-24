"""PPPR: one Gaussian primitive per joint (Sec. 4.1.2 of the paper).

    Theta_j = {p_j, s_j, q_j, v_j, beta_j, omega_j}

p, s, q   position [m], extent [m] along the three axes, orientation as a unit quaternion (w, x, y, z)
v         velocity [m/s]; a single radar only sees the part along the line of sight
beta      log of the power reflected by the joint
omega     log of the power of the joint in each of the N_d Doppler bands
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch
import torch.nn.functional as F


@dataclass
class PPPR:
    """Parameters of N frames with J joints. Shapes: p, s, v [N, J, 3], q [N, J, 4], beta [N, J], omega [N, J, N_d]."""

    p: torch.Tensor
    s: torch.Tensor
    q: torch.Tensor
    v: torch.Tensor
    beta: torch.Tensor
    omega: torch.Tensor

    def pack(self):
        """-> [N, J, 14 + N_d], the network input."""
        return torch.cat([self.p, self.s, self.q, self.v, self.beta[..., None], self.omega], -1)

    @classmethod
    def unpack(cls, x):
        p, s, q, v, beta, omega = x.split([3, 3, 4, 3, 1, x.shape[-1] - 14], -1)
        return cls(p, s, q, v, beta[..., 0], omega)

    def map(self, function):
        return replace(self, **{f.name: function(getattr(self, f.name)) for f in fields(self)})

    def to(self, device):
        return self.map(lambda t: t.to(device))

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.map(lambda t: t[i])


def rotation_matrix(q):
    """Quaternions (w, x, y, z) -> rotation matrices [..., 3, 3]."""
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]
    rows += [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]
    rows += [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    return torch.stack(rows, -1).view(*q.shape[:-1], 3, 3)


def quaternion(R):
    """Rotation matrices -> unit quaternions with w >= 0. Uses the best conditioned of the four formulas for every matrix."""
    a = lambda i, j: R[..., i, j]
    xx, yy, zz = a(0, 0), a(1, 1), a(2, 2)
    x, y, z = a(2, 1) - a(1, 2), a(0, 2) - a(2, 0), a(1, 0) - a(0, 1)
    xy, xz, yz = a(0, 1) + a(1, 0), a(0, 2) + a(2, 0), a(1, 2) + a(2, 1)
    candidates = torch.stack(
        [
            torch.stack([1 + xx + yy + zz, x, y, z], -1),
            torch.stack([x, 1 + xx - yy - zz, xy, xz], -1),
            torch.stack([y, xy, 1 - xx + yy - zz, yz], -1),
            torch.stack([z, xz, yz, 1 - xx - yy + zz], -1),
        ],
        -2,
    )
    best = candidates.diagonal(dim1=-2, dim2=-1).argmax(-1)
    q = candidates.gather(-2, best[..., None, None].expand(*best.shape, 1, 4))[..., 0, :]
    return F.normalize(q, dim=-1) * torch.where(q[..., :1] < 0, -1.0, 1.0)


def covariance(p: PPPR):
    """Sigma = R S S^T R^T of every primitive [N, J, 3, 3]."""
    R = rotation_matrix(p.q)
    return (R * p.s[..., None, :] ** 2) @ R.transpose(-1, -2)
