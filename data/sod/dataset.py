"""PKU-DAVIS-SOD (Li et al., SODFormer, TPAMI 2023) as converted by scripts/prepare_sod.py: DAVIS346 frames at 25 Hz
and events, boxes of cars, pedestrians and two-wheelers, recordings in normal, low-light and motion-blur conditions.

A recording is a stream of time steps, one per APS frame i: the decision is taken at the frame time t_i, event
window A holds the events of (t_i - window_us, t_i] (50 ms, as FAOD), window B a part of A of length
high_window_ratio x window_us (random in training, a fixed hash at test time, as FlexEvent does on DSEC-Det), and the
RGB input is the frame of index j(i):
    paired      j = i                                    (the protocol of SODFormer and FAOD)
    lag L       j = i - L                                (training: L = 0 with probability lag_p0, else 1..max_lag)
    stride N    j = N * floor(i / N)                     (frames at 25 / N Hz, events at 25 Hz: mismatch test of FAOD)
A recording is cut into chunks of sequence_length steps: 'stream' visits them in order (the recurrent state carries
over), 'random' starts a new state at any step. Steps without labels still feed the recurrent state. skip_us > 0 (the
test, as FAOD and RVT) leaves the labels of the first skip_us of a recording out of the evaluation.
"""
import hashlib
import os

import cv2
import numpy as np
import torch

from data.genx_utils.labels import ObjectLabels, SparselyBatchedObjectLabels
from data.utils.pipes import MapDataPipe
from data.utils.representations import StackedHistogram
from data.utils.types import DataType

CONDITIONS = ("normal", "low_light", "motion_blur")


def sequences(root, split):
    """[(sequence folder, condition)] of the converted recordings of a split."""
    out = []
    for c in CONDITIONS:
        d = os.path.join(str(root), split, c)
        if os.path.isdir(d):
            out += [(os.path.join(d, s), c) for s in sorted(os.listdir(d)) if os.path.exists(os.path.join(d, s, "DONE"))]
    return out


class SODSequence(MapDataPipe):
    H, W = 260, 346

    def __init__(self, seq_dir, condition="normal", sequence_length=11, mode="stream", image_scale=1,
                 window_us=50_000, high_window_ratio=0.5, high_window_seed=42, train=False, transform=None,
                 lag_p0=1.0, max_lag=0, frame_stride=1, skip_us=0):
        assert mode in ("stream", "random"), mode
        self.dir = str(seq_dir)
        self.name = os.path.basename(self.dir)
        self.condition = condition
        self.L = int(sequence_length)
        self.mode = mode
        self.k = int(image_scale)
        self.window_us = float(window_us)
        self.high_window_ratio = float(high_window_ratio)
        self.high_window_seed = int(high_window_seed)
        self.train = bool(train)
        self.transform = transform
        self.lag_p0, self.max_lag = float(lag_p0), int(max_lag)
        self.frame_stride = max(1, int(frame_stride))
        self.frame_t = np.load(os.path.join(self.dir, "frames_t.npy")).astype(np.int64)
        self.labeled = np.load(os.path.join(self.dir, "labeled.npy")).astype(bool)
        if skip_us > 0:  # the clock of a recording starts at 0
            self.labeled = self.labeled & (self.frame_t > skip_us)
        boxes = np.load(os.path.join(self.dir, "labels.npy")).reshape(-1, 6)
        n = len(self.frame_t)
        # training: boxes inside [0, W - 1] x [0, H - 1] as the augmentation expects; test: the annotated boxes
        xmax, ymax = (self.W - 1, self.H - 1) if self.train else (self.W, self.H)
        self.boxes = [np.zeros((0, 5), np.float32) for _ in range(n)]
        if len(boxes):
            boxes = boxes[np.argsort(boxes[:, 0], kind="stable")]
            b = boxes.copy()
            b[:, [2, 4]] = np.clip(b[:, [2, 4]], 0, xmax)
            b[:, [3, 5]] = np.clip(b[:, [3, 5]], 0, ymax)
            b = b[(b[:, 4] > b[:, 2]) & (b[:, 5] > b[:, 3])]
            idx = b[:, 0].astype(np.int64)
            for fi in np.unique(idx):
                if 0 <= fi < n:
                    self.boxes[fi] = b[idx == fi][:, 1:6].astype(np.float32)
        self.n = n
        if mode == "stream":
            self.starts = list(range(0, n, self.L))
        else:
            # random windows of L steps that hold at least one annotated step
            lab = np.concatenate([[0], np.cumsum(self.labeled)])
            self.starts = [s for s in range(0, max(n - self.L, 0) + 1) if lab[min(s + self.L, n)] - lab[s] > 0]
        self.repr = StackedHistogram(bins=10, height=self.H, width=self.W, count_cutoff=10)
        self.image_hw = (self.H * self.k, self.W * self.k)
        self.padding_representation = torch.zeros((20, self.H, self.W), dtype=torch.uint8)
        self.image_padding_representation = torch.zeros((3, *self.image_hw), dtype=torch.uint8)

    def __len__(self):
        return len(self.starts)

    # ------------------------------------------------------------------ io
    def _events(self, h5, lo, hi):
        """Events with lo < t <= hi (absolute us) as torch tensors."""
        if hi <= lo:
            z = torch.zeros(0, dtype=torch.int64)
            return z, z, z, z
        off = int(h5["t_offset"][()])
        ms = h5["ms_to_idx"]  # ms[m]: first event with t - t_offset >= m ms
        n_ms, n_ev = ms.shape[0], h5["events/t"].shape[0]
        m0, m1 = (lo - off) // 1000, (hi - off) // 1000 + 1
        a = n_ev if m0 >= n_ms else int(ms[max(m0, 0)])
        b = n_ev if m1 >= n_ms else (int(ms[m1]) if m1 > 0 else 0)
        t = h5["events/t"][a:b].astype(np.int64) + off
        m = (t > lo) & (t <= hi)
        x = h5["events/x"][a:b][m].astype(np.int64)
        y = h5["events/y"][a:b][m].astype(np.int64)
        p = h5["events/p"][a:b][m].astype(np.int64)
        return torch.from_numpy(t[m]), torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(p)

    def _histogram(self, ev):
        t, x, y, p = ev
        return self.repr.construct(x=x, y=y, pol=p, time=t)

    def _image(self, frames, j):
        img = cv2.imdecode(np.asarray(frames["jpg"][j], np.uint8), cv2.IMREAD_COLOR)
        if img.shape[:2] != (self.H, self.W):
            img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)
        if self.k > 1:
            img = cv2.resize(img, (self.W * self.k, self.H * self.k), interpolation=cv2.INTER_CUBIC)
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)

    def _labels(self, i):
        if not self.labeled[i]:
            return None
        b = self.boxes[i]
        lab = np.zeros((len(b), 7), np.float32)  # t, x, y, w, h, class_id, class_confidence
        lab[:, 0] = self.frame_t[i]
        lab[:, 1:3] = b[:, 1:3]
        lab[:, 3:5] = b[:, 3:5] - b[:, 1:3]
        lab[:, 5] = b[:, 0]
        lab[:, 6] = 1.0
        return ObjectLabels(torch.from_numpy(lab), input_size_hw=(self.H, self.W))

    def _offset(self, lo, hi, maximum):
        if maximum <= 0:
            return 0
        if self.train:
            return int(np.random.randint(maximum + 1))
        key = f"{self.high_window_seed}\0{self.name}\0{int(lo)}\0{int(hi)}".encode("utf-8")
        return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % (maximum + 1)

    def frame_index(self, i, lag):
        if self.frame_stride > 1:
            return self.frame_stride * (i // self.frame_stride)
        return max(0, i - lag)

    # ------------------------------------------------------------------ items
    def __getitem__(self, index):
        import h5py
        s = self.starts[index]
        steps = list(range(s, min(s + self.L, self.n)))
        lag = 0
        if self.train and self.max_lag > 0 and np.random.random() >= self.lag_p0:
            lag = int(np.random.randint(1, self.max_lag + 1))
        dur = int(round(self.window_us))
        dur_b = min(int(round(dur * self.high_window_ratio)), dur)
        ea, eb, wa, wb, imgs, labels, ts = [], [], [], [], [], [], []
        with h5py.File(os.path.join(self.dir, "events.h5"), "r") as h5, \
                h5py.File(os.path.join(self.dir, "frames.h5"), "r") as frames:
            for i in steps:
                hi = int(self.frame_t[i])
                lo = hi - dur
                ev = self._events(h5, lo, hi)
                b0 = lo + self._offset(lo, hi, dur - dur_b)
                tb = ev[0]
                mb = (tb > b0) & (tb <= b0 + dur_b)
                ea.append(self._histogram(ev))
                eb.append(self._histogram(tuple(v[mb] for v in ev)))
                wa.append((lo, hi))
                wb.append((b0, b0 + dur_b))
                imgs.append(self._image(frames, self.frame_index(i, lag)))
                labels.append(self._labels(i))
                ts.append(hi)
        pad = self.L - len(steps)
        sample = {
            DataType.OBJLABELS_SEQ: SparselyBatchedObjectLabels(labels + [None] * pad),
            DataType.IS_FIRST_SAMPLE: True if self.mode == "random" else index == 0,
            DataType.IS_PADDED_MASK: [False] * len(steps) + [True] * pad,
            DataType.IMAGE: imgs + [self.image_padding_representation] * pad,
            DataType.TIMESTAMP: ts + [-1] * pad,
            DataType.SEQUENCE_NAME: [self.name] * len(steps) + [""] * pad,
            DataType.NMS: [-1] * self.L,
            DataType.EV_REPR_A: ea + [self.padding_representation] * pad,
            DataType.EV_REPR_B: eb + [self.padding_representation] * pad,
            DataType.EV_WINDOW_A: wa + [(-1, -1)] * pad,
            DataType.EV_WINDOW_B: wb + [(-1, -1)] * pad,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample

    def get_fully_padded_sample(self):
        return {
            DataType.OBJLABELS_SEQ: SparselyBatchedObjectLabels([None] * self.L),
            DataType.IS_FIRST_SAMPLE: False,
            DataType.IS_PADDED_MASK: [True] * self.L,
            DataType.IMAGE: [self.image_padding_representation] * self.L,
            DataType.TIMESTAMP: [-1] * self.L,
            DataType.SEQUENCE_NAME: [""] * self.L,
            DataType.NMS: [-1] * self.L,
            DataType.EV_REPR_A: [self.padding_representation] * self.L,
            DataType.EV_REPR_B: [self.padding_representation] * self.L,
            DataType.EV_WINDOW_A: [(-1, -1)] * self.L,
            DataType.EV_WINDOW_B: [(-1, -1)] * self.L,
        }
