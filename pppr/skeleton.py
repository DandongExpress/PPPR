"""Skeleton of mmRadPose (26 joints) and the averages over the training people that MHP uses as prior knowledge."""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch

NUM_JOINTS = 26

# Joint 0 is the pelvis, 1-5 and 6-10 the legs, 11-13 and 18 the spine and shoulder girdle, 14-17 and 19-22 the arms, 23-25 the head.
BONES = [(1, 0), (2, 1), (3, 2), (4, 3), (6, 0), (7, 6), (8, 7), (9, 8), (11, 0), (12, 11), (13, 12), (14, 13), (15, 14), (16, 15)]
BONES += [(18, 12), (19, 18), (20, 19), (21, 20), (23, 12), (24, 23), (25, 24)]

HINGES = [(1, 2, 3), (6, 7, 8), (14, 15, 16), (19, 20, 21)]  # knees and elbows: (parent, hinge, child)


@dataclass
class SkeletonPrior:
    """Averages over the training people, in the radar frame and in metres. The labels of a frame itself are never used."""

    pose: torch.Tensor  # [J, 3] mean pose relative to the pelvis
    height: float  # height of the pelvis relative to the radar
    bones: torch.Tensor  # [len(BONES)] mean bone lengths

    @classmethod
    def load(cls, path, device="cpu"):
        with open(path, encoding="utf8") as f:
            d = json.load(f)
        pose, bones = (torch.tensor(d[k], dtype=torch.float32, device=device) for k in ("mean_pose", "bone_lengths"))
        return cls(pose, float(d["pelvis_height"]), bones)
