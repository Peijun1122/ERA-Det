"""Training losses of reliability-supervised routing, added to the detection loss and to the gate loss of the base
detector:

    aux    focal losses l_R, l_E of the two single-modality classifiers, which read detached features (central region
           of the boxes)
    route  binary cross-entropy between g_R and a* = sigmoid((l_E - l_R) / T_a) at the object locations: the weight
           follows the modality whose classifier has the lower loss
    nce    symmetric InfoNCE between the RGB and event features of the same box
"""
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align


def center_targets(gt, h, w, stride, num_classes):
    """gt (n, G, >=5) [cls, cx, cy, w, h] in input pixels -> (n, K, h, w) {0, 1}: location inside the central half of a
    box (at least the cell holding the centre)."""
    n = gt.shape[0]
    dev = gt.device
    cls = gt[..., 0].long()
    cx, cy, bw, bh = gt[..., 1], gt[..., 2], gt[..., 3], gt[..., 4]
    valid = (bw > 0) & (bh > 0)
    xc = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * stride
    yc = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * stride
    rx = torch.clamp(0.25 * bw, min=0.5 * stride)[..., None]
    ry = torch.clamp(0.25 * bh, min=0.5 * stride)[..., None]
    inx = (xc[None, None] - cx[..., None]).abs() < rx  # n, G, w
    iny = (yc[None, None] - cy[..., None]).abs() < ry  # n, G, h
    inside = iny[..., :, None] & inx[..., None, :] & valid[..., None, None]  # n, G, h, w
    T = torch.zeros(n, num_classes, h, w, device=dev)
    for k in range(num_classes):
        T[:, k] = (inside & (cls == k)[..., None, None]).any(1).float()
    return T


def focal_map(logits, T, alpha=0.25, gamma=2.0):
    """Per-location sigmoid focal loss summed over classes: (n, K, h, w) -> (n, h, w)."""
    logits = logits.float()
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, T, reduction="none")
    p_t = p * T + (1 - p) * (1 - T)
    return (ce * (1 - p_t) ** gamma * (alpha * T + (1 - alpha) * (1 - T))).sum(1)


class ERALoss:
    def __init__(self, cfg, num_classes, strides):
        self.weights = {k: float(cfg.loss[k]) for k in ("aux", "route", "nce")}
        self.route_temp = float(cfg.loss.route_temp)
        self.tau = float(cfg.loss.tau)
        self.size_thresholds = tuple(cfg.loss.size_thresholds)
        self.num_classes = num_classes
        self.strides = dict(strides)  # stage -> stride
        self.reset()

    def reset(self):
        self.sums = {}
        self.counts = {}

    def _add(self, name, value, count=1.0):
        self.sums[name] = self.sums.get(name, 0.0) + value
        self.counts[name] = self.counts.get(name, 0.0) + count

    def step(self, era, auxs, gt, valid_idx):
        """Adds one time step. auxs: aux of the event windows A and B ({stage: dict}); gt: (n, G, 6) YOLOX labels of
        the n labelled samples, which are the rows `valid_idx` of the batch, or None without labels."""
        if gt is None or len(valid_idx) == 0:
            return
        stages = sorted(auxs[0])
        n_terms = len(auxs) * len(stages)
        idx = torch.as_tensor(valid_idx, device=gt.device, dtype=torch.long)
        for a in auxs:
            for i in stages:
                d = a[i]
                h, w = d["g"].shape[-2:]
                T = center_targets(gt, h, w, self.strides[i], self.num_classes)
                fg = T.amax(1)
                lr = focal_map(d["aux_r"][idx], T)
                le = focal_map(d["aux_e"][idx], T)
                npos = fg.sum().clamp(min=1)
                self._add("aux", (lr.sum() + le.sum()) / npos / n_terms, 1.0 / n_terms)
                a_star = torch.sigmoid((le - lr).detach() / self.route_temp)
                p = d["g"][idx][:, 0].clamp(1e-6, 1 - 1e-6)
                bce = -(a_star * p.log() + (1 - a_star) * (1 - p).log())
                self._add("route", (bce * fg).sum() / npos / n_terms, 1.0 / n_terms)
                self._add("g_rgb", d["g"][idx][:, 0].mean().detach() / n_terms, 1.0 / n_terms)
        if self.weights["nce"] > 0:
            self._add("nce", self._nce(era, auxs[0], gt, idx, stages))

    def _nce(self, era, aux, gt, idx, stages):
        """Box-level InfoNCE over the valid boxes. Computed on every box slot of gt with the invalid ones masked out,
        which avoids the GPU synchronisation of a selection."""
        n, G = gt.shape[:2]
        valid = ((gt[..., 3] > 0) & (gt[..., 4] > 0)).flatten()  # n G
        box = gt[..., 1:5].float().reshape(-1, 4)
        b = torch.arange(n, device=gt.device, dtype=torch.float32).repeat_interleave(G)
        rois = torch.stack([b, box[:, 0] - box[:, 2] / 2, box[:, 1] - box[:, 3] / 2,
                            box[:, 0] + box[:, 2] / 2, box[:, 1] + box[:, 3] / 2], 1)
        size = (box[:, 2] * box[:, 3]).clamp(min=1).sqrt()
        lvl = torch.zeros(n * G, dtype=torch.long, device=gt.device)
        for t in self.size_thresholds:
            lvl += (size >= t).long()
        lvl = lvl.clamp(max=len(stages) - 1)
        zr = ze = None
        for k, i in enumerate(stages):  # each box takes the projection of its pyramid level
            d, heads = aux[i], era.levels[str(i)]
            s = 1.0 / self.strides[i]
            fr = roi_align(d["feat_r"][idx].float(), rois, 3, spatial_scale=s, sampling_ratio=2, aligned=True)
            fe = roi_align(d["feat_e"][idx].float(), rois, 3, spatial_scale=s, sampling_ratio=2, aligned=True)
            zr_k, ze_k = heads.nce_r(fr.mean((2, 3))).float(), heads.nce_e(fe.mean((2, 3))).float()
            here = (lvl == k)[:, None]
            zr = zr_k if zr is None else torch.where(here, zr_k, zr)
            ze = ze_k if ze is None else torch.where(here, ze_k, ze)
        zr, ze = F.normalize(zr, dim=-1), F.normalize(ze, dim=-1)
        pair = valid[:, None] & valid[None, :]
        logits = (zr @ ze.t() / self.tau).masked_fill(~pair, -1e4)  # exp(-1e4) = 0: invalid boxes drop out
        labels = torch.arange(n * G, device=gt.device)
        w = valid.float()
        cnt = w.sum()
        loss = 0.5 * ((F.cross_entropy(logits, labels, reduction="none") * w).sum()
                      + (F.cross_entropy(logits.t(), labels, reduction="none") * w).sum()) / cnt.clamp(min=1)
        return loss * (cnt >= 2).float()

    def finish(self):
        """-> (weighted sum of the losses of the batch, {name: value} for logging)"""
        logs = {k: self.sums[k] / max(self.counts[k], 1e-9) for k in self.sums}
        total = 0.0
        for k, weight in self.weights.items():
            if k in logs and weight > 0:
                total = total + weight * logs[k]
        self.reset()
        return total, {k: v.detach() for k, v in logs.items()}
