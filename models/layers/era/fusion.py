"""Fusion of the RGB and event features with one weight per location (reliability-supervised routing).

At a stage of stride s, F_E are the event features of the recurrent encoder and F_R the RGB features on the event grid:

    z(x)          = [W_R LN(F_R), W_E LN(F_E), pi](x)      pi: observation statistics (statistics.py)
    (g_R, g_E)(x) = softmax(l + Psi(z(x)))                 l: per-sample gate logits of the base detector
    F(x)          = g_R(x) F_R(x) + g_E(x) F_E(x)

The last layer of Psi is initialised to zero, so the model starts from the per-sample gate of the base detector. The
classifiers and projection heads of a level serve the training losses only (losses.py).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .statistics import ObservationStatistics


def ln2d(x):
    """Channel LayerNorm per location (no affine), NCHW."""
    return F.layer_norm(x.permute(0, 2, 3, 1), x.shape[1:2]).permute(0, 3, 1, 2)


class Level(nn.Module):
    """Router of one stage, with the single-modality classifiers and projection heads used in training."""

    def __init__(self, c, num_classes, router_dim=16, router_hidden=64, nce_dim=128):
        super().__init__()
        self.zr, self.ze = nn.Conv2d(c, router_dim, 1), nn.Conv2d(c, router_dim, 1)
        self.router = nn.Sequential(nn.Conv2d(2 * router_dim + 4, router_hidden, 1), nn.GELU(),
                                    nn.Conv2d(router_hidden, router_hidden, 1), nn.GELU(),
                                    nn.Conv2d(router_hidden, 2, 1))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        prior = -math.log((1 - 0.01) / 0.01)
        self.aux_r, self.aux_e = nn.Conv2d(c, num_classes, 1), nn.Conv2d(c, num_classes, 1)
        nn.init.constant_(self.aux_r.bias, prior)
        nn.init.constant_(self.aux_e.bias, prior)
        self.nce_r = nn.Sequential(nn.Linear(c, c), nn.ReLU(inplace=True), nn.Linear(c, nce_dim))
        self.nce_e = nn.Sequential(nn.Linear(c, c), nn.ReLU(inplace=True), nn.Linear(c, nce_dim))


class ERAFusion(nn.Module):
    """One Level per fused stage. Stage indices refer to the four stages of the event encoder (0-based)."""

    def __init__(self, cfg, stage_dims, strides, num_classes):
        super().__init__()
        self.stages = tuple(cfg.stages)
        self.strides = {i: strides[i] for i in self.stages}
        self.local_routing = bool(cfg.local_routing)
        self.statistics = None
        if cfg.statistics:
            self.statistics = ObservationStatistics(strides=tuple(self.strides[i] for i in self.stages),
                                                    num_hist_bins=int(cfg.hist_bins), calib_steps=int(cfg.calib_steps))
        self.levels = nn.ModuleDict({str(i): Level(stage_dims[i], num_classes) for i in self.stages})
        self.collect_stats = False
        self.reset_stats()

    def reset_stats(self):
        self.stats = {i: dict(n=0, g_rgb=0.0) for i in self.stages}

    def mean_rgb_weight(self):
        """{stride: mean g_R} over all locations since reset_stats() (evaluation with collect_stats)."""
        return {self.strides[i]: s["g_rgb"] / max(s["n"], 1) for i, s in self.stats.items()}

    def observation_statistics(self, ev_a, ev_b, image):
        """Statistics of the event windows A and B, (B, 2 T, H, W), with the frame, (B, 3, k h, k w) uint8."""
        if self.statistics is None:
            return None, None
        H, W = ev_a.shape[-2:]
        img = image.float()
        k = max(1, round(img.shape[-1] / W))
        if k > 1:  # frame at k times the event resolution: area average onto the event grid
            img = F.avg_pool2d(img, k)
        if img.shape[-2:] != (H, W):
            img = F.pad(img, (0, W - img.shape[-1], 0, H - img.shape[-2]), mode="replicate")
        frame_statistics = self.statistics.frame_statistics(img)
        return self.statistics(ev_a, frame_statistics), self.statistics(ev_b, frame_statistics)

    def forward(self, xs, Rs, gate_logits, statistics, collect_aux=False):
        """xs, Rs: event and RGB features of all stages, (B, C, h, w); gate_logits: per-sample gate logits (RGB, event)
        of all stages, (B, 2); statistics: {stride: (B, 4, h, w)} or None. Returns the fused maps {stage: map} and,
        with collect_aux, the tensors of the training losses {stage: dict} (else None)."""
        out, aux = {}, ({} if collect_aux else None)
        for i in self.stages:
            lvl = self.levels[str(i)]
            x, R = xs[i], Rs[i]
            B, _, h, w = x.shape
            logits = gate_logits[i].float().view(B, 2, 1, 1)
            if self.local_routing:
                pi = x.new_zeros(B, 4, h, w, dtype=torch.float32) if statistics is None \
                    else statistics[self.strides[i]]
                rl, xl = ln2d(R), ln2d(x)
                logits = logits + lvl.router(torch.cat([lvl.zr(rl), lvl.ze(xl), pi.to(rl.dtype)], 1)).float()
            g = torch.softmax(logits.expand(B, 2, h, w), dim=1)
            out[i] = g[:, 0:1].to(x.dtype) * R + g[:, 1:2].to(x.dtype) * x
            if self.collect_stats and not self.training:
                self.stats[i]["n"] += B
                self.stats[i]["g_rgb"] += float(g[:, 0].mean()) * B
            if collect_aux:
                aux[i] = dict(g=g, aux_r=lvl.aux_r(R.detach()), aux_e=lvl.aux_e(x.detach()), feat_r=R, feat_e=x)
        return out, aux
