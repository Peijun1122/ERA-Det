"""Observation statistics pi of the router: four values per location of a feature map of stride s, computed without
learned parameters from the s x s input patch of the location.

    event density       log1p(N / s^2) / log1p(n_ref), N = events in the patch
    event entropy       entropy of the patch counts over (polarity, time bin) / log(2 T), 0 when the patch holds fewer
                        than `min_events` events
    exposure entropy    entropy of the grey-level histogram of the frame patch / log(num_hist_bins)
    sharpness           log1p(var(Laplacian) / sharp_ref) / log1p(sharp_max / sharp_ref)

All four lie in [0, 1]. The constants n_ref, sharp_ref and sharp_max are percentiles of the training data: the first
`calib_steps` training calls collect samples, then the constants are fixed and saved with the weights.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ObservationStatistics(nn.Module):
    def __init__(self, strides=(8, 16, 32), num_hist_bins=16, min_events=4, eps=1e-3, calib_steps=20,
                 q_density=0.99, q_sharp=(0.05, 0.99)):
        super().__init__()
        self.strides = tuple(strides)
        self.num_hist_bins = num_hist_bins
        self.min_events = min_events
        self.eps = eps
        self.calib_steps = calib_steps
        self.q_density = q_density
        self.q_sharp = q_sharp
        self.register_buffer("n_ref", torch.tensor(2.0))
        self.register_buffer("sharp_ref", torch.tensor(1e-4))
        self.register_buffer("sharp_max", torch.tensor(1e-1))
        self.register_buffer("calibrated", torch.tensor(0))
        laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        self.register_buffer("laplacian", laplacian.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("bgr2gray", torch.tensor([0.114, 0.587, 0.299]).view(1, 3, 1, 1), persistent=False)
        self._samples = {"density": [], "sharp": []}
        self._calls = 0
        # Python copy of `calibrated`: reading the CUDA buffer at every call would synchronise the GPU
        self._is_calibrated = None

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._is_calibrated = None

    def recalibrate(self):
        """Measure the constants again in the next training steps (fine-tuning on another sensor)."""
        self.calibrated.zero_()
        self._is_calibrated = None

    def _calibrating(self):
        if not self.training:
            return False
        if self._is_calibrated is None:
            self._is_calibrated = bool(self.calibrated)
        return not self._is_calibrated

    def _collect(self, name, values, n=20000):
        v = values.flatten().float()
        if v.numel() > n:
            v = v[torch.randint(v.numel(), (n,), device=v.device)]
        self._samples[name].append(v.detach())

    def _maybe_calibrate(self):
        if not self._calibrating():
            return
        self._calls += 1
        if self._calls < self.calib_steps:
            return
        density = torch.cat(self._samples["density"])
        sharp = torch.cat(self._samples["sharp"])
        self.n_ref.fill_(float(torch.quantile(density, self.q_density).clamp(min=0.5)))
        lo = float(torch.quantile(sharp, self.q_sharp[0]).clamp(min=1e-6))
        hi = float(torch.quantile(sharp, self.q_sharp[1]))
        self.sharp_ref.fill_(lo)
        self.sharp_max.fill_(max(hi, 10 * lo))
        self.calibrated.fill_(1)
        self._is_calibrated = True
        self._samples = {"density": [], "sharp": []}
        print(f"[statistics] calibrated: n_ref={float(self.n_ref):.3f} events/px, "
              f"sharp_ref={float(self.sharp_ref):.3e}, sharp_max={float(self.sharp_max):.3e}", flush=True)

    @staticmethod
    def _pool_pyramid(x, strides, mode):
        """x pooled at strides[0], then by 2 for each further stride (exact for sums and means of equal patches)."""
        out = {}
        s0 = strides[0]
        cur = F.avg_pool2d(x, s0, s0) * (s0 * s0 if mode == "sum" else 1)
        out[s0] = cur
        prev = s0
        for s in strides[1:]:
            r = s // prev
            cur = F.avg_pool2d(cur, r, r) * (r * r if mode == "sum" else 1)
            out[s] = cur
            prev = s
        return out

    @torch.no_grad()
    def frame_statistics(self, image):
        """image: (B, 3, H, W) BGR in [0, 255] on the event grid -> {s: (B, 2, h, w)}: exposure entropy, sharpness."""
        with torch.autocast(device_type=image.device.type, enabled=False):
            gray = (image.float() / 255.0 * self.bgr2gray).sum(1, keepdim=True).clamp(0, 1)
            lap = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), self.laplacian)
            m1 = self._pool_pyramid(lap, self.strides, "mean")
            m2 = self._pool_pyramid(lap * lap, self.strides, "mean")
            bins = (gray * self.num_hist_bins).long().clamp_(0, self.num_hist_bins - 1)
            onehot = F.one_hot(bins[:, 0], self.num_hist_bins).permute(0, 3, 1, 2).float()
            hist = self._pool_pyramid(onehot, self.strides, "mean")
            if self._calibrating():
                s = self.strides[0]
                self._collect("sharp", (m2[s] - m1[s] * m1[s]).clamp_min(0))
            out = {}
            log_ratio = torch.log1p(self.sharp_max / self.sharp_ref)
            for s in self.strides:
                var = (m2[s] - m1[s] * m1[s]).clamp_min(0)
                sharpness = torch.log1p(var / self.sharp_ref) / log_ratio
                p = hist[s]
                entropy = -(p * torch.log(p.clamp_min(1e-12))).sum(1, keepdim=True) / math.log(self.num_hist_bins)
                out[s] = torch.cat([entropy, sharpness], 1).clamp_(0, 1)
            return out

    @torch.no_grad()
    def event_statistics(self, ev):
        """ev: (B, 2 T, H, W) event counts -> {s: (B, 2, h, w)}: event density, event entropy."""
        with torch.autocast(device_type=ev.device.type, enabled=False):
            ev = ev.float()
            C = ev.shape[1]
            n = self._pool_pyramid(ev, self.strides, "sum")
            if self._calibrating():
                s = self.strides[0]
                density = n[s].sum(1) / (s * s)
                self._collect("density", density[density > 0] if bool((density > 0).any()) else density)
            out = {}
            log_ref = torch.log1p(self.n_ref)
            for s in self.strides:
                N = n[s].sum(1, keepdim=True)
                q = (n[s] + self.eps) / (N + C * self.eps)
                entropy = -(q * q.log()).sum(1, keepdim=True) / math.log(C)
                entropy = entropy * (N >= self.min_events).float()
                density = torch.log1p(N / (s * s)) / log_ref
                out[s] = torch.cat([density, entropy], 1).clamp_(0, 1)
            return out

    def forward(self, ev, frame_statistics):
        """Statistics of one event window and its frame: {s: (B, 4, h, w)}."""
        event_statistics = self.event_statistics(ev)
        self._maybe_calibrate()
        return {s: torch.cat([event_statistics[s], frame_statistics[s]], 1) for s in self.strides}
