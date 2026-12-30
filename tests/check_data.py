"""Check of the DSEC-Det loaders on a small synthetic sequence (seconds, no dataset needed):

  1. the frame caches of scripts/cache_frames.py give the same model input as the PNG files;
  2. training batches and the samples of the Global and interframe evaluations have the expected shapes and windows.

    python tests/check_data.py
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from data.dsec_utils.dsec_data import DSEC  # noqa: E402
from data.dsec_utils.dsec_det.dataset import DSECDet  # noqa: E402
from data.dsec_utils.training import DSECTraining  # noqa: E402
from data.genx_utils.collate import custom_collate_rnd  # noqa: E402
from data.utils.augmentor import RandomSpatialAugmentorGenX  # noqa: E402
from data.utils.types import DataType  # noqa: E402
from scripts.cache_frames import write_cache  # noqa: E402

NAME = "zurich_city_00_a"
TRACKS = [("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"), ("class_id", "u1"),
          ("class_confidence", "<f4"), ("track_id", "<u4")]


def make_sequence(folder, n=20, t0=1_000_000, events=200_000):
    rng = np.random.default_rng(0)
    timestamps = t0 + 50_000 * np.arange(n, dtype=np.int64)
    for sub in ("images/left/distorted", "events/left", "object_detections/left"):
        (folder / sub).mkdir(parents=True)
    np.savetxt(folder / "images/timestamps.txt", timestamps, fmt="%d")
    for i in range(n):
        image = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (0, 0), 3)
        (folder / f"images/left/distorted/{i:06d}.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
    t = np.sort(rng.integers(0, 50_000 * n, events)).astype(np.uint32)
    with h5py.File(folder / "events/left/events_2x.h5", "w") as f:
        f["events/x"], f["events/y"] = (rng.integers(0, m, events).astype(np.uint16) for m in (320, 240))
        f["events/p"], f["events/t"] = rng.integers(0, 2, events).astype(np.uint8), t
        f["t_offset"] = np.int64(t0)
        f["ms_to_idx"] = np.searchsorted(t, np.arange(t[-1] // 1000 + 2) * 1000).astype(np.uint64)
    rows = [(timestamps[i], 100 + 40 * k + 2 * i, 150 + 10 * k, 60 + 10 * k, 50 + 8 * k, c, 1.0, k)
            for i in range(n) for k, c in enumerate((2, 0, 4))]  # car, pedestrian, truck
    np.save(folder / "object_detections/left/tracks.npy", np.array(rows, dtype=TRACKS))


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    augmentation = OmegaConf.load(os.path.join(ROOT, "config", "train.yaml")).dataset.data_augmentation.random
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        folder = Path(root, "train", NAME)
        make_sequence(folder)
        for scale, hw in ((1, (215, 320)), (2, (430, 640))):
            def dataset():
                return DSECDet(root=root, split="train", split_config={"train": [NAME]}, image_scale=scale)
            decoded = DSEC(dataset(), NAME)[1][DataType.IMAGE]
            write_cache(folder, scale)
            base = dataset()
            assert base.directories[NAME].images.cache is not None
            cached = DSEC(base, NAME)[1][DataType.IMAGE]
            assert all(torch.equal(a, b) and a.shape == (3, *hw) for a, b in zip(decoded, cached))

            augmentor = RandomSpatialAugmentorGenX(dataset_hw=(215, 320), automatic_randomization=True,
                                                   augm_config=augmentation)
            train = DSECTraining(base, NAME, mode="random", transform=augmentor, min_bbox_diag=20, min_bbox_height=10)
            batch = custom_collate_rnd([train[0], train[3]])["data"]
            assert batch[DataType.IMAGE][0].shape == (2, 3, *hw)
            assert batch[DataType.EV_REPR_A][0].shape == (2, 20, 215, 320)
            windows = batch[DataType.EV_WINDOW_A]
            assert torch.all(windows[1][0] == windows[0][1]), "consecutive windows"
            for offset_us, length in ((-1, 50_000), (1e6 / 180, 5_555), (0, 0)):
                sample = DSEC(base, NAME, num_us=offset_us, min_bbox_diag=20, min_bbox_height=10)[0]
                start, end = sample[DataType.EV_WINDOW_A][1]
                assert end - start == length, (offset_us, start, end)
                assert length or int(sample[DataType.EV_REPR_A][1].sum()) == 0
            print(f"image_scale {scale}: frame cache == PNG files, training and evaluation samples ok")
    print("all checks passed")


if __name__ == "__main__":
    main()
