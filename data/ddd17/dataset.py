"""PKU-DDD17-Car (Li et al., ICME 2019): DAVIS346 frames and events of DDD17 with hand-labelled cars.

Layout as distributed:
    root/aps_images/<rec>/<rec>_<k>.png   346 x 260 grey APS frame
    root/dvs_events/<rec>/<rec>_<k>.pkl   (4, N) float64 [t_us, x, y, p], p = 1 ON / 0 OFF; the 20 ms of events that
                                          end at the frame
    root/labels/<rec>/<rec>_<k>.xml       Pascal-VOC boxes of class 'car' (difficult boxes are skipped, as in the
                                          official read_dataset.py)
    root/<rec>.txt                        sample ids of the recording

Split (split.yaml): the recording split of CAFR, 2241 training and 913 test samples, 704 by day and 209 at night.

Samples are 1 to 2 s apart, so every sample is a sequence of length one: the recurrent state starts at zero, the RGB
input is the sample's own frame and the event window A is the `window_us` before the frame (the last event), window
B a part of A of length high_window_ratio x window_us (random in training, a fixed hash of the sample at test time,
as FlexEvent does on DSEC-Det). Frames and events share one pixel array, so no registration is needed; the grey frame
is replicated into three channels and, with image_scale k > 1, resized to k times the event grid. The car class is
model class 0, the car of the DSEC-Det two-class protocol, so DSEC-Det weights apply unchanged.
"""
import hashlib
import os
import pickle
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from data.genx_utils.labels import ObjectLabels, SparselyBatchedObjectLabels
from data.utils.representations import StackedHistogram
from data.utils.types import DataType

SPLIT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "split.yaml")
T_LABEL0 = 1_000_000  # label time of sample i: T_LABEL0 + i (the evaluator pairs labels and predictions by time)


def split_recordings(split):
    """Recordings of a split (train, test, test_day or test_night) and the split file."""
    with open(SPLIT_FILE, encoding="utf-8") as f:
        sp = yaml.safe_load(f)
    if split == "test":
        return list(sp["test_day"]) + list(sp["test_night"]), sp
    return list(sp[split]), sp


def read_boxes(path, classes=("car",)):
    """Pascal-VOC boxes (n, 4) x1, y1, x2, y2 of the given classes, difficult boxes skipped."""
    root = ET.parse(path).getroot()
    out = []
    for obj in root.iter("object"):
        if obj.find("name").text not in classes:
            continue
        diff = obj.find("difficult")
        if diff is not None and int(diff.text) == 1:
            continue
        b = obj.find("bndbox")
        out.append([float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
    return np.asarray(out, np.float32).reshape(-1, 4)


class PKUDDD17(Dataset):
    H, W = 260, 346

    def __init__(self, root, split="test", image_scale=1, window_us=20_000, high_window_ratio=0.5, train=False,
                 transform=None, high_window_seed=42):
        self.root = str(root)
        self.split = split
        self.k = int(image_scale)
        self.window_us = float(window_us)
        self.high_window_ratio = float(high_window_ratio)
        self.train = bool(train)
        self.transform = transform
        self.high_window_seed = int(high_window_seed)
        recs, sp = split_recordings(split)
        cond_of = {r: "day" for r in sp["test_day"]}
        cond_of.update({r: "night" for r in sp["test_night"]})
        # training: boxes inside [0, W - 1] x [0, H - 1], as the augmentation expects; test: the boxes of the dataset
        xmax, ymax = (self.W - 1, self.H - 1) if self.train else (self.W, self.H)
        self.samples, self.boxes = [], []
        for rec in recs:
            with open(os.path.join(self.root, f"{rec}.txt"), encoding="utf-8") as f:
                ids = [x.strip() for x in f if x.strip()]
            for sid in ids:
                self.samples.append((rec, sid, cond_of.get(rec, "train")))
                b = read_boxes(os.path.join(self.root, "labels", rec, f"{sid}.xml"))
                b[:, [0, 2]] = np.clip(np.sort(b[:, [0, 2]], 1), 0, xmax)
                b[:, [1, 3]] = np.clip(np.sort(b[:, [1, 3]], 1), 0, ymax)
                self.boxes.append(b[(b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])])
        if not self.samples:
            raise FileNotFoundError(f"no PKU-DDD17-Car samples of {split} under {root}")
        self.event_representation = StackedHistogram(bins=10, height=self.H, width=self.W, count_cutoff=10)

    def __len__(self):
        return len(self.samples)

    def condition(self, i):
        return self.samples[i][2]

    # ------------------------------------------------------------------ io
    def events(self, i):
        rec, sid, _ = self.samples[i]
        with open(os.path.join(self.root, "dvs_events", rec, f"{sid}.pkl"), "rb") as f:
            d = np.asarray(pickle.load(f, encoding="latin1"), dtype=np.float64).reshape(4, -1)
        t, x, y, p = (np.rint(d[j]).astype(np.int64) for j in range(4))
        keep = (x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)
        t, x, y, p = t[keep], x[keep], y[keep], (p[keep] > 0).astype(np.int64)
        if t.size > 1 and np.any(np.diff(t) < 0):
            o = np.argsort(t, kind="stable")
            t, x, y, p = t[o], x[o], y[o], p[o]
        return t, x, y, p

    def image(self, i):
        rec, sid, _ = self.samples[i]
        path = os.path.join(self.root, "aps_images", rec, f"{sid}.png")
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError(path)
        if g.shape != (self.H, self.W):
            g = cv2.resize(g, (self.W, self.H), interpolation=cv2.INTER_AREA)
        if self.k > 1:
            g = cv2.resize(g, (self.W * self.k, self.H * self.k), interpolation=cv2.INTER_CUBIC)
        return torch.from_numpy(np.ascontiguousarray(np.broadcast_to(g, (3,) + g.shape)))

    def labels(self, i):
        b = self.boxes[i]
        n = b.shape[0]
        lab = np.zeros((n, 7), np.float32)  # t, x, y, w, h, class_id, class_confidence
        lab[:, 0] = T_LABEL0 + i
        lab[:, 1:3] = b[:, :2]
        lab[:, 3:5] = b[:, 2:] - b[:, :2]
        lab[:, 6] = 1.0
        return ObjectLabels(torch.from_numpy(lab), input_size_hw=(self.H, self.W))

    # ------------------------------------------------------------------ windows
    def _offset(self, i, maximum):
        if maximum <= 0:
            return 0
        if self.train:
            return int(np.random.randint(maximum + 1))
        rec, sid, _ = self.samples[i]
        key = f"{self.high_window_seed}\0{rec}\0{sid}".encode("utf-8")
        return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % (maximum + 1)

    def histogram(self, t, x, y, p, lo, hi):
        m = (t > lo) & (t <= hi)
        return self.event_representation.construct(
            x=torch.from_numpy(x[m]), y=torch.from_numpy(y[m]), pol=torch.from_numpy(p[m]), time=torch.from_numpy(t[m]))

    def __getitem__(self, i):
        t, x, y, p = self.events(i)
        end = int(t.max()) if t.size else 0
        dur = int(round(self.window_us))
        a0 = end - dur
        dur_b = min(int(round(dur * self.high_window_ratio)), dur)
        b0 = a0 + self._offset(i, dur - dur_b)
        sample = {
            DataType.OBJLABELS_SEQ: SparselyBatchedObjectLabels([self.labels(i)]),
            DataType.IS_FIRST_SAMPLE: True,
            DataType.IS_PADDED_MASK: [False],
            DataType.IMAGE: [self.image(i)],
            DataType.TIMESTAMP: [T_LABEL0 + i],
            DataType.SEQUENCE_NAME: [self.samples[i][0]],
            DataType.NMS: [-1],
            DataType.EV_REPR_A: [self.histogram(t, x, y, p, a0, end)],
            DataType.EV_REPR_B: [self.histogram(t, x, y, p, b0, b0 + dur_b)],
            DataType.EV_WINDOW_A: [(a0, end)],
            DataType.EV_WINDOW_B: [(b0, b0 + dur_b)],
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
