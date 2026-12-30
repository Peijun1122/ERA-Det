"""Check of the PKU-DDD17-Car dataset, which is used as distributed.

    python scripts/prepare_ddd17.py --root datasets/PKU-DDD17-CAR

The split of CAFR (data/ddd17/split.yaml) has 2,241 training and 913 test samples, 704 by day and 209 at night. Ends with
"PKU-DDD17-Car complete", or with exit code 1 when samples or files are missing.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.ddd17 import PKUDDD17  # noqa: E402

EXPECTED = {"train": 2241, "test": 913, "test_day": 704, "test_night": 209}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    root = ap.parse_args().root
    complete = True
    for split, expected in EXPECTED.items():
        dataset = PKUDDD17(root, split)
        missing = sum(not os.path.isfile(os.path.join(root, folder, recording, f"{sample}.{extension}"))
                      for recording, sample, _ in dataset.samples
                      for folder, extension in (("aps_images", "png"), ("dvs_events", "pkl")))
        print(f"{split:10s} {len(dataset):5d} samples (expected {expected}), {sum(map(len, dataset.boxes))} cars, "
              f"{missing} missing files")
        complete &= len(dataset) == expected and missing == 0
    print("PKU-DDD17-Car complete" if complete else "PKU-DDD17-Car incomplete")
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
