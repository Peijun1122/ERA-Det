"""Parameters, GFLOPs and latency per time step on DSEC-Det test samples, batch size 1 and half precision.

    python scripts/benchmark.py --data datasets/DSEC --recipe era_det \
        --checkpoint outputs/era_det_s0/checkpoints/step=3000.ckpt --out results/era_det_s0_benchmark.json

One time step runs both event windows, the RGB encoder, the neck, the head and the non-maximum suppression. Latency: mean
over --steps time steps after --warmup steps. The classifiers and projection heads of the training losses are not counted
as parameters.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from data.utils.types import DataType  # noqa: E402
from models.detection.yolox.postprocess import postprocess  # noqa: E402
from modules.data.dsec import DSECDataModule  # noqa: E402
from utils.inference import Detector, load_config  # noqa: E402

TRAINING_ONLY = (".aux_r.", ".aux_e.", ".nce_r.", ".nce_e.")


def time_steps(config, n):
    data_module = DSECDataModule(config.dataset, 0, 1, 0, 1)
    data_module.setup("test")
    steps = []
    for batch in data_module.test_dataloader():
        data = batch["data"]
        for t in range(len(data[DataType.EV_REPR_A])):
            steps.append((data, t, t == 0 and bool(data[DataType.IS_FIRST_SAMPLE])))
            if len(steps) == n:
                return steps
    return steps


@torch.inference_mode()
def measure(detector, steps, warmup):
    model, states, times, gflops = detector.model, None, [], None
    for k, (data, t, first) in enumerate(steps):
        event_a, event_b, image = detector.inputs(data, t)
        if first:
            states = None
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            features, states = model.forward_backbone(event_a, image, states, x_b=event_b)
            postprocess(model.forward_detect(features), num_classes=detector.num_classes,
                        confidence_threshold=detector.post.confidence_threshold,
                        nms_threshold=detector.post.nms_threshold)
        torch.cuda.synchronize()
        if k >= warmup:
            times.append(time.perf_counter() - start)
        if k == warmup:
            with FlopCounterMode(display=False) as counter, torch.autocast("cuda", dtype=torch.float16):
                model.forward_detect(model.forward_backbone(event_a, image, states, x_b=event_b)[0])
            gflops = counter.get_total_flops() / 1e9
    parameters = sum(p.numel() for name, p in model.named_parameters() if not any(m in name for m in TRAINING_ONLY))
    return dict(params_m=parameters / 1e6, gflops=gflops, latency_ms=1e3 * sum(times) / len(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/DSEC")
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    config = load_config("dsec", a.data, a.recipe)
    result = measure(Detector(config, a.checkpoint), time_steps(config, a.steps + a.warmup), a.warmup)
    print(f"{result['params_m']:.2f} M parameters  {result['gflops']:.1f} GFLOPs  {result['latency_ms']:.1f} ms")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(recipe=a.recipe, checkpoint=a.checkpoint, **result), f, indent=1)
    print(f"results -> {a.out}")


if __name__ == "__main__":
    main()
