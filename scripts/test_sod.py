"""Evaluation on the PKU-DAVIS-SOD test split, streamed recording by recording with the recurrent state carried over.

    python scripts/test_sod.py --data datasets/PKU-DAVIS-SOD --recipe sod_era_det \
        --checkpoint outputs/sod_era_det_s0/checkpoints/last.ckpt --out results/sod_era_det_s0.json

Protocols (--protocols, default all):
    paired           the frame of the decision and the 50 ms of events before it
    w20 w10 w5 w0    the same frame with the last 20, 10, 5 or 0 ms of events
    n2 n4 n6 n8 n10  frames at 25 / N Hz and events at 25 Hz: every decision uses the latest frame
The labels of the first 0.5 s of a recording are not evaluated. The results file holds, per protocol, the COCO metrics
(AP in [0, 1]) over all test frames and per condition, and the mean RGB weight g_R at the object locations per stride.
It is written after every protocol, and protocols that it already holds are skipped.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data.genx_utils.collate import custom_collate_streaming  # noqa: E402
from data.genx_utils.dataset_streaming import build_streaming_evaluation_dataset  # noqa: E402
from data.sod import SODSequence, sequences  # noqa: E402
from data.sod.dataset import CONDITIONS  # noqa: E402
from data.utils.types import DataType  # noqa: E402
from modules.utils.detection import RNNStates  # noqa: E402
from utils.evaluation.dsec import DSECEvaluator, frame_arrays  # noqa: E402
from utils.inference import Detector, ObjectWeights, load_config  # noqa: E402

torch.multiprocessing.set_sharing_strategy("file_system")

PROTOCOLS = {"paired": (50, 1), "w20": (20, 1), "w10": (10, 1), "w5": (5, 1), "w0": (0, 1),
             "n2": (50, 2), "n4": (50, 4), "n6": (50, 6), "n8": (50, 8), "n10": (50, 10)}  # (event ms, frame stride)
CLASSES = ("car", "pedestrian", "two-wheeler")
SKIP_US = 500_000
HW = (SODSequence.H, SODSequence.W)


@torch.inference_mode()
def evaluate(detector, config, recordings, protocol, workers):
    window_ms, frame_stride = PROTOCOLS[protocol]
    dual = config.dataset.flexfuse.dual_frequency
    streams = [SODSequence(folder, condition, sequence_length=int(config.dataset.sequence_length), mode="stream",
                           image_scale=int(config.dataset.image_scale), window_us=window_ms * 1000.0,
                           high_window_ratio=float(dual.high_window_ratio), high_window_seed=int(dual.inference_seed),
                           frame_stride=frame_stride, skip_us=SKIP_US) for folder, condition in recordings]
    condition_of = {s.name: s.condition for s in streams}
    workers = max(1, min(workers, len(streams), round(len(streams) ** 0.5)))
    loader = DataLoader(build_streaming_evaluation_dataset(streams, batch_size=max(1, len(streams) // workers)),
                        batch_size=None, shuffle=False, num_workers=workers, pin_memory=True,
                        collate_fn=custom_collate_streaming)
    frames = {c: ([], []) for c in CONDITIONS}  # labels and detections of every labelled frame
    object_weights = ObjectWeights(CONDITIONS + ("all",), HW)
    states = RNNStates()
    for batch in loader:
        data, worker = batch["data"], batch["worker_id"]
        states.reset(worker_id=worker,
                     indices_or_bool_tensor=torch.as_tensor(data[DataType.IS_FIRST_SAMPLE], dtype=torch.bool))
        previous = states.get_states(worker)
        for t in range(len(data[DataType.EV_REPR_A])):
            detections, previous, weights = detector(*detector.inputs(data, t), previous)
            labels, valid = data[DataType.OBJLABELS_SEQ][t].get_valid_labels_and_batch_indices()
            for label, b in zip(labels, valid):
                condition = condition_of[data[DataType.SEQUENCE_NAME][t][b]]
                object_weights.add((condition, "all"), weights, b, label.object_labels[:, 1:5].numpy().copy())
                for store, array in zip(frames[condition], frame_arrays(label, detections[b])):
                    store.append(array)
        states.save_states_and_detach(worker_id=worker, states=previous)
    evaluator = DSECEvaluator(downsample_by_2=False, classes=CLASSES, class_id_mapping=(0, 1, 2), box_filter=False)
    metrics = {c: evaluator._evaluate_coco(*frames[c], *HW) for c in CONDITIONS if frames[c][0]}
    metrics["all"] = evaluator._evaluate_coco(sum((frames[c][0] for c in CONDITIONS), []),
                                              sum((frames[c][1] for c in CONDITIONS), []), *HW)
    return dict(event_ms=window_ms, frame_stride=frame_stride, metrics=metrics, rgb_weight=object_weights.mean(),
                frames={c: len(frames[c][0]) for c in CONDITIONS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder written by scripts/prepare_sod.py")
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocols", default=",".join(PROTOCOLS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    config = load_config("sod", a.data, a.recipe)
    detector = Detector(config, a.checkpoint, a.device)
    recordings = sequences(a.data, "test")
    assert recordings, f"no converted test recordings under {a.data}"
    results = {}
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            stored = json.load(f)
        assert stored["checkpoint"] == a.checkpoint, f"{a.out} holds the results of {stored['checkpoint']}"
        results = stored["protocols"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for protocol in a.protocols.split(","):
        if protocol in results:
            continue
        r = results[protocol] = evaluate(detector, config, recordings, protocol, a.workers)
        print(f"{protocol}: " + "  ".join(f"{c} mAP {m['AP'] * 100:.2f} AP50 {m['AP_50'] * 100:.2f}"
                                          for c, m in r["metrics"].items()), flush=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(recipe=a.recipe, checkpoint=a.checkpoint, protocols=results), f, indent=1)
    print(f"results -> {a.out}")


if __name__ == "__main__":
    main()
