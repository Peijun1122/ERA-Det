"""Convert PKU-DAVIS-SOD from the PKU-H5 release of FAOD (https://github.com/Hatins/FAOD-master) to the layout that
data/sod reads.

    python scripts/prepare_sod.py --src /path/to/PKU-H5 --out datasets/PKU-DAVIS-SOD

Input, in any folder below --src:
    <split>/<condition>/NNN_<split>_<condition>.aedat4.h5     events/{t, x, y, p}, frames/{image, timestamp}, one clock
    <split>/<condition>/NNN_<split>_<condition>_bbox.npy      (t, x, y, w, h, class_id), t = timestamp of the frame
Output, one folder per recording, <out>/<split>/<condition>/NNN_<split>_<condition>/:
    events.h5      events/{t, x, y, p}, t_offset and ms_to_idx, as the event files of DSEC
    frames.h5      jpg: every frame as JPEG, quality 95; frames_t.npy: the timestamps of the frames in microseconds
    labels.npy     rows (frame, class, x1, y1, x2, y2); labeled.npy: the frames with labels
As in FAOD, boxes are clipped to the image and kept when they are at least 5 pixels wide and high. Converted recordings
are skipped, so the same command resumes. Ends with "PKU-DAVIS-SOD converted".
"""
import argparse
import concurrent.futures
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import h5py
import numpy as np

W, H = 346, 260
NAME = re.compile(r"(\d+)_(train|val|test)_(normal|low_light|motion_blur)", re.I)
CONDITIONS = ("normal", "low_light", "motion_blur")


def find_recordings(src, splits):
    """{recording: (split, condition, events and frames file, boxes file)}"""
    files = {}
    for kind, pattern in (("h5", "*.h5"), ("bbox", "*_bbox.npy")):
        for path in Path(src).rglob(pattern):
            m = NAME.search(path.name)
            if m:
                split, condition = m.group(2).lower(), m.group(3).lower()
                files.setdefault((f"{int(m.group(1)):03d}_{split}_{condition}", split, condition), {})[kind] = path
    return {name: (split, condition, f["h5"], f["bbox"]) for (name, split, condition), f in sorted(files.items())
            if split in splits and len(f) == 2}


def read_recording(path, chunk=64):
    """Events (t, x, y, p), the JPEG frames and their timestamps. The frames of PKU-H5 are BGR."""
    with h5py.File(path, "r") as f:
        e = f["events"]
        events = (e["t"][()].astype(np.int64, copy=False), e["x"][()].astype(np.uint16, copy=False),
                  e["y"][()].astype(np.uint16, copy=False), (e["p"][()] > 0).astype(np.uint8))
        images, timestamps = f["frames"]["image"], f["frames"]["timestamp"][()].astype(np.int64)
        frames = []
        for a in range(0, len(timestamps), chunk):
            for image in images[a:a + chunk]:
                jpg = cv2.imencode(".jpg", np.ascontiguousarray(image), [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
                frames.append(np.frombuffer(jpg.tobytes(), np.uint8))
        assert tuple(images.shape[1:3]) == (H, W), images.shape
    return events, frames, timestamps


def read_boxes(path, timestamps):
    """Rows (frame, class, x1, y1, x2, y2) and the labelled frames; every box belongs to the frame with its timestamp."""
    a = np.load(path, allow_pickle=False)
    n = len(timestamps)
    frame = np.searchsorted(timestamps, a["t"].astype(np.int64))
    ok = frame < n
    ok[ok] = timestamps[frame[ok]] == a["t"][ok].astype(np.int64)
    x1 = np.clip(a["x"].astype(np.float64), 0, W - 1)
    y1 = np.clip(a["y"].astype(np.float64), 0, H - 1)
    x2 = np.clip(a["x"].astype(np.float64) + a["w"], 0, W - 1)
    y2 = np.clip(a["y"].astype(np.float64) + a["h"], 0, H - 1)
    c = a["class_id"].astype(np.int64)
    keep = ok & (x2 - x1 >= 5) & (y2 - y1 >= 5) & (c >= 0) & (c <= 2)
    boxes = np.stack([frame, c, x1, y1, x2, y2], 1)[keep].astype(np.float32)
    labeled = np.zeros(n, bool)
    labeled[frame[keep]] = True
    return boxes, labeled


def write_events(path, events):
    t, x, y, p = events
    if t.size > 1 and np.any(np.diff(t) < 0):
        order = np.argsort(t, kind="stable")
        t, x, y, p = t[order], x[order], y[order], p[order]
    keep = (x < W) & (y < H)
    t, x, y, p = t[keep], x[keep], y[keep], p[keep]
    t0 = int(t[0]) if t.size else 0
    t = t - t0
    n_ms = int(t[-1] // 1000) + 2 if t.size else 1
    ms_to_idx = np.searchsorted(t, np.arange(n_ms, dtype=np.int64) * 1000, side="left").astype(np.uint64)
    options = dict(compression="gzip", compression_opts=1, shuffle=True, chunks=(min(t.size, 1 << 16),)) if t.size else {}
    with h5py.File(path, "w") as f:
        group = f.create_group("events")
        for name, values in (("t", t.astype(np.int64)), ("x", x), ("y", y), ("p", p)):
            group.create_dataset(name, data=values, **options)
        f.create_dataset("t_offset", data=np.int64(t0))
        f.create_dataset("ms_to_idx", data=ms_to_idx)


def convert(name, split, condition, recording, bbox, out):
    folder = Path(out, split, condition, name)
    if (folder / "DONE").exists():
        return f"{name}: present"
    events, frames, timestamps = read_recording(recording)
    boxes, labeled = read_boxes(bbox, timestamps)
    folder.mkdir(parents=True, exist_ok=True)
    write_events(folder / "events.h5", events)
    with h5py.File(folder / "frames.h5", "w") as f:
        jpg = f.create_dataset("jpg", (len(frames),), dtype=h5py.vlen_dtype(np.uint8))
        for i, frame in enumerate(frames):
            jpg[i] = frame
    np.save(folder / "frames_t.npy", timestamps)
    np.save(folder / "labels.npy", boxes)
    np.save(folder / "labeled.npy", labeled)
    (folder / "DONE").touch()
    return f"{name}: {len(frames)} frames, {int(labeled.sum())} labelled, {len(boxes)} boxes, {len(events[0]) / 1e6:.1f} M events"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder that holds the PKU-H5 files")
    ap.add_argument("--out", default="datasets/PKU-DAVIS-SOD")
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="recordings in parallel")
    a = ap.parse_args()
    recordings = find_recordings(a.src, a.splits.split(","))
    if not recordings:
        sys.exit(f"no PKU-H5 recordings of the splits {a.splits} below {a.src}")
    counts = Counter((split, condition) for split, condition, _, _ in recordings.values())
    print("recordings: " + ", ".join(f"{split} {condition} {counts[split, condition]}" for split in a.splits.split(",")
                                     for condition in CONDITIONS), flush=True)
    start = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.jobs) as pool:
        jobs = [pool.submit(convert, name, *r, a.out) for name, r in recordings.items()]
        for i, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            print(f"[{i}/{len(jobs)}] {job.result()}", flush=True)
    print(f"PKU-DAVIS-SOD converted in {(time.time() - start) / 60:.0f} min")


if __name__ == "__main__":
    main()
