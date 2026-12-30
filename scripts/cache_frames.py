"""Frame caches of DSEC-Det (optional): the frames of a sequence, cropped to the top 430 rows, as one .npy file, which the
loader maps into memory instead of decoding a PNG file per frame. The model input is the same with and without a cache.

    python scripts/cache_frames.py --root datasets/DSEC              # 640 x 430, for asymmetric-resolution fusion
    python scripts/cache_frames.py --root datasets/DSEC --scale 1    # 320 x 215, for FlexEvent

Writes <sequence>/images/left/distorted_430x640.npy (65 GB for all sequences) or distorted_215x320.npy (16 GB). Sequences
that have their cache are skipped.
"""
import argparse
import concurrent.futures
import os
from pathlib import Path

import cv2
import numpy as np

CROP_H = 430
FRAME_HW = {1: (215, 320), 2: (430, 640)}


def crop_frame(image, scale):
    """Input of the RGB encoder from a 640 x 480 frame."""
    image = image[:CROP_H]
    if scale == 1:
        image = cv2.resize(image, FRAME_HW[1][::-1], interpolation=cv2.INTER_CUBIC)
    assert image.shape == (*FRAME_HW[scale], 3), image.shape
    return image


def write_cache(sequence, scale):
    images = Path(sequence) / "images"
    target = images / "left" / "distorted_{}x{}.npy".format(*FRAME_HW[scale])
    if target.exists():
        return f"{Path(sequence).name}: present"
    files = sorted((images / "left" / "distorted").glob("*.png"))
    n = len(np.loadtxt(images / "timestamps.txt", dtype=np.int64).reshape(-1))
    if len(files) != n:
        raise RuntimeError(f"{sequence}: {len(files)} PNG files, {n} timestamps")
    temporary = target.with_suffix(".tmp.npy")
    cache = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(n, *FRAME_HW[scale], 3))
    for i, file in enumerate(files):
        image = cv2.imread(str(file))
        if image is None:
            raise RuntimeError(f"cannot read {file}")
        cache[i] = crop_frame(image, scale)
    cache.flush()
    del cache
    os.replace(temporary, target)
    return f"{Path(sequence).name}: {n} frames"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets/DSEC", help="folder with train/ and test/")
    ap.add_argument("--scale", type=int, choices=(1, 2), default=2, help="dataset.image_scale of the models")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="sequences in parallel")
    a = ap.parse_args()
    sequences = sorted(p.parent for split in ("train", "test") for p in Path(a.root, split).glob("*/images"))
    assert sequences, f"no sequences under {a.root}/train and {a.root}/test"
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for message in pool.map(write_cache, sequences, [a.scale] * len(sequences)):
            print(message, flush=True)


if __name__ == "__main__":
    main()
