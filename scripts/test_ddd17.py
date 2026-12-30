"""Evaluation on the PKU-DDD17-Car test split: COCO AP of the car class over the 913 test samples, the 704 by day and the
209 at night, every box evaluated.

    python scripts/test_ddd17.py --data datasets/PKU-DDD17-CAR --recipe ddd17_era_det \
        --checkpoint outputs/ddd17_era_det_s0/checkpoints/last.ckpt --out results/ddd17_era_det_s0.json

Every sample is tested with the 20 ms of events before its frame and without events. The results file holds, per event
window, the metrics (AP in [0, 1]) and the mean RGB weight g_R at the object locations per stride.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data.ddd17 import PKUDDD17  # noqa: E402
from data.genx_utils.collate import custom_collate  # noqa: E402
from data.utils.types import DataType  # noqa: E402
from utils.evaluation.dsec import DSECEvaluator, to_prophesee  # noqa: E402
from utils.inference import Detector, ObjectWeights, load_config  # noqa: E402

CONDITIONS = ("all", "day", "night")
HW = (PKUDDD17.H, PKUDDD17.W)


@torch.inference_mode()
def evaluate(detector, config, data_root, window_ms, batch_size, workers):
    dual = config.dataset.flexfuse.dual_frequency
    dataset = PKUDDD17(data_root, "test", image_scale=int(config.dataset.image_scale), window_us=window_ms * 1000.0,
                       high_window_ratio=float(dual.high_window_ratio), high_window_seed=int(dual.inference_seed))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=custom_collate,
                        pin_memory=True)
    # class 0 of the two-class head is the car
    evaluators = {c: DSECEvaluator(downsample_by_2=False, classes=("car",), class_id_mapping=(0, -1), box_filter=False)
                  for c in CONDITIONS}
    object_weights = ObjectWeights(CONDITIONS, HW)
    index = 0
    for data in loader:
        detections, _, weights = detector(*detector.inputs(data, 0))
        labels, valid = data[DataType.OBJLABELS_SEQ][0].get_valid_labels_and_batch_indices()
        assert valid == list(range(len(detections))), "every sample has labels"
        boxes = [label.object_labels[:, 1:5].numpy().copy() for label in labels]
        labels, detections = to_prophesee(labels, detections)
        for b in range(len(labels)):
            groups = ("all", dataset.condition(index + b))
            for c in groups:
                evaluators[c].add_labels([labels[b]])
                evaluators[c].add_predictions([detections[b]])
            object_weights.add(groups, weights, b, boxes[b])
        index += len(labels)
    assert index == len(dataset), (index, len(dataset))
    return dict(metrics={c: evaluators[c].evaluate_buffer(*HW) for c in CONDITIONS}, rgb_weight=object_weights.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="PKU-DDD17-Car root (aps_images/, dvs_events/, labels/)")
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", default="20,0", help="event windows in ms")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    config = load_config("ddd17", a.data, a.recipe)
    detector = Detector(config, a.checkpoint, a.device)
    results = {}
    for window_ms in (float(w) for w in a.windows.split(",")):
        r = results[f"{window_ms:g}"] = evaluate(detector, config, a.data, window_ms, a.batch_size, a.workers)
        print(f"{window_ms:g} ms of events: " + "  ".join(
            f"{c} mAP {m['AP'] * 100:.2f} AP50 {m['AP_50'] * 100:.2f}" for c, m in r["metrics"].items()), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(recipe=a.recipe, checkpoint=a.checkpoint, event_ms=results), f, indent=1)
    print(f"results -> {a.out}")


if __name__ == "__main__":
    main()
