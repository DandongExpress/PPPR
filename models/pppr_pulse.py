"""PULSE with PPPR as input. The parts are those of PULSE (gated Doppler prompting, 4 Transformer layers, MLP head); only the embedding is new.

    JointPULSE   PPPR instead of the heatmap: 26 joint tokens. p, s, q, beta take the place of the spatial tokens, v and omega that of the
                 Doppler tokens
    FusionPULSE  heatmap and PPPR: the heatmap branch is PULSE itself, the joint tokens read it by cross-attention, and both go into the head
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pulse import PULSE, Drop, Layer

JOINTS, SPATIAL = 26, 14  # p(3) s(3) q(4) v(3) beta(1): the first 14 parameters of a joint; omega follows
HEADS = 4


def split_heads(t):
    return t.view(len(t), -1, HEADS, t.shape[-1] // HEADS).transpose(1, 2)


class JointTokens(nn.Module):
    """PPPR [B, 26, 14 + N_d] -> joint tokens [B, 26, width] with Doppler prompting."""

    def __init__(self, width, doppler_bands=16):
        super().__init__()
        embed = lambda n: nn.Sequential(nn.Linear(n, width), nn.GELU(), nn.Linear(width, width))
        self.f_s, self.f_v = embed(SPATIAL), embed(4 + doppler_bands)  # (p, s, q, v, beta), (v, beta, omega)
        self.pos = nn.Parameter(torch.randn(1, JOINTS, width) * 0.02)
        self.norm_q, self.norm_v = nn.LayerNorm(width), nn.LayerNorm(width)
        self.f_g, self.f_lambda = nn.Linear(width, 1), nn.Linear(width, 1)
        self.w_q, self.w_k, self.w_v, self.proj = (nn.Linear(width, width) for _ in range(4))
        self.register_buffer("mean", torch.zeros(JOINTS, SPATIAL + doppler_bands))
        self.register_buffer("scale", torch.ones(JOINTS, SPATIAL + doppler_bands))

    def set_stats(self, mean, scale):
        """Statistics of the PPPR of the training people, per joint."""
        self.mean.copy_(torch.as_tensor(mean)), self.scale.copy_(torch.as_tensor(scale))

    def forward(self, x):
        x = (x - self.mean) / self.scale
        tokens = self.f_s(x[..., :SPATIAL]) + self.pos
        doppler, query = self.norm_v(self.f_v(x[..., SPATIAL - 4 :])), self.norm_q(tokens)
        gate = torch.sigmoid(self.f_g(doppler))  # confidence of the Doppler token, added to the attention logits
        bias = gate.view(len(x), 1, 1, JOINTS).expand(-1, 1, JOINTS, -1)
        q, k, v = split_heads(self.w_q(query)), split_heads(self.w_k(doppler)), split_heads(self.w_v(doppler))
        c = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype)).transpose(1, 2).flatten(2)
        return tokens + torch.sigmoid(self.f_lambda(query)) * self.proj(c)


def body(width, dropout, depth=4):
    return nn.Sequential(*(Layer(width, HEADS, dropout) for _ in range(depth)), nn.LayerNorm(width))


def head(inputs, hidden, dropout):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), Drop(dropout), nn.Linear(hidden, 3 * JOINTS))


class JointPULSE(nn.Module):
    def __init__(self, width=256, hidden=1408, dropout=0.2, doppler_bands=16):
        super().__init__()
        self.tokens = JointTokens(width, doppler_bands)
        self.body, self.head = body(width, dropout), head(JOINTS * width, hidden, dropout)
        self.register_buffer("pose_mean", torch.zeros(JOINTS, 3))
        self.register_buffer("pose_scale", torch.ones(JOINTS, 3))

    set_pose_stats = PULSE.set_pose_stats

    def forward(self, heatmap=None, pppr=None):
        return self.head(self.body(self.tokens(pppr)).flatten(1)).float().view(-1, JOINTS, 3) * self.pose_scale + self.pose_mean


class FusionPULSE(nn.Module):
    def __init__(self, width=128, out=64, hidden=1408, dropout=0.1, doppler_bands=16):
        super().__init__()
        self.pulse = PULSE()
        self.pulse.head = None
        d = self.pulse.cfg.embed_dim
        self.tokens, self.body = JointTokens(width, doppler_bands), body(width, dropout)
        self.norm_q, self.norm_k = nn.LayerNorm(width), nn.LayerNorm(d)
        self.w_q, self.w_k, self.w_v, self.proj = nn.Linear(width, width), nn.Linear(d, width), nn.Linear(d, width), nn.Linear(width, width)
        nn.init.zeros_(self.proj.weight), nn.init.zeros_(self.proj.bias)
        self.out = nn.Linear(width, out)
        self.head = head(self.pulse.patches * d + JOINTS * out, hidden, dropout)
        self.register_buffer("pose_mean", torch.zeros(JOINTS, 3))
        self.register_buffer("pose_scale", torch.ones(JOINTS, 3))

    set_pose_stats = PULSE.set_pose_stats

    def forward(self, heatmap, pppr):
        scene = self.pulse.features(heatmap)
        joints, keys = self.tokens(pppr), self.norm_k(scene)
        q, k, v = split_heads(self.w_q(self.norm_q(joints))), split_heads(self.w_k(keys)), split_heads(self.w_v(keys))
        joints = joints + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        joints = self.out(self.body(joints))
        pose = self.head(torch.cat([scene.flatten(1), joints.flatten(1)], 1)).float().view(-1, JOINTS, 3)
        return pose * self.pose_scale + self.pose_mean
