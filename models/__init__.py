"""Pose networks. The inputs share the training, the split and all other settings, so that only the input differs.

    heatmap         PULSE as published: range-Doppler-angle heatmap
    pppr            PULSE on the 26 x (14 + N_d) parameters of PPPR
    pppr-heatmap    PULSE as published, on the heatmap that the simulated radar makes from PPPR
    heatmap+pppr    an extra option of this code: the heatmap and PPPR together
"""

from .pppr_pulse import FusionPULSE, JointPULSE
from .pulse import PULSE

INPUTS = {
    "heatmap": (PULSE, {}),
    "pppr": (JointPULSE, {}),
    "pppr-heatmap": (PULSE, {}),
    "heatmap+pppr": (FusionPULSE, {}),
}


def build(name):
    network, options = INPUTS[name]
    return network(**options)


def needs(name):
    """-> is the measured heatmap needed, is the PPPR needed."""
    return name not in ("pppr", "pppr-heatmap"), name in ("pppr", "pppr-heatmap", "heatmap+pppr")
