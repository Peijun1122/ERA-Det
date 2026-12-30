"""Mean RGB weight g_R per stride on the DSEC-Det test split under the interframe protocol, with 50 ms of events (20 Hz),
with 5.6 ms (180 Hz) and without events.

    python scripts/routing_weights.py --data datasets/DSEC --recipe era_det \
        --checkpoint outputs/era_det_s0/checkpoints/step=3000.ckpt --out results/era_det_s0_routing.json

The weight is averaged over every test frame of the protocol, both event windows and all map locations. FlexEvent
(--recipe 2class_global) has one weight per frame.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data.utils.types import DataType  # noqa: E402
from modules.data.dsec import DSECDataModule  # noqa: E402
from modules.utils.detection import RNNStates  # noqa: E402
from utils.inference import STRIDES, Detector, load_config  # noqa: E402

torch.multiprocessing.set_sharing_strategy("file_system")

SETTINGS = {"20 Hz": 50_000.0, "180 Hz": float(np.linspace(0, 50_000, 10)[1]), "Empty": 0.0}  # us after the frame


@torch.inference_mode()
def mean_weights(detector, config, offset_us, workers):
    config.dataset.num_us = offset_us
    data_module = DSECDataModule(config.dataset, 0, workers, 0, 0)
    data_module.setup("test")
    total, frames, states = {s: 0.0 for s in STRIDES.values()}, 0, RNNStates()
    for batch in data_module.test_dataloader():
        data, worker = batch["data"], batch["worker_id"]
        first = torch.as_tensor(data[DataType.IS_FIRST_SAMPLE], dtype=torch.bool).to(detector.device)
        states.reset(worker_id=worker, indices_or_bool_tensor=first)
        previous = states.get_states(worker)
        for t in range(len(data[DataType.EV_REPR_A])):
            _, previous, weights = detector(*detector.inputs(data, t), previous)
            _, valid = data[DataType.OBJLABELS_SEQ][t].get_valid_labels_and_batch_indices()
            frames += len(valid)
            for stage, stride in STRIDES.items():
                total[stride] += sum(float(weights[stage][b].mean()) for b in valid)
        states.save_states_and_detach(worker_id=worker, states=previous)
    return {str(s): v / frames for s, v in total.items()}, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/DSEC")
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    config = load_config("dsec", a.data, a.recipe)
    detector = Detector(config, a.checkpoint, a.device)
    results = {}
    for name, offset_us in SETTINGS.items():
        results[name], frames = mean_weights(detector, config, offset_us, a.workers)
        print(f"{name}: " + "  ".join(f"stride {s} {v:.2f}" for s, v in results[name].items()) + f"  ({frames} frames)",
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(recipe=a.recipe, checkpoint=a.checkpoint, rgb_weight=results), f, indent=1)
    print(f"results -> {a.out}")


if __name__ == "__main__":
    main()
