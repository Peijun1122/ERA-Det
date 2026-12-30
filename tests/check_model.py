"""Check of the installation and of the model on a CPU, with random inputs (under a minute):

  1. the batched SimOTA assignment gives the losses of the per-image loop of YOLOX;
  2. ERA-Det initialised from the released FlexEvent weights gives exactly the detections of FlexEvent;
  3. one training step gives a gradient to every routing module.

    python tests/check_model.py --checkpoint checkpoints/flexevent_2class_global.pth
"""
import argparse
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from data.genx_utils.labels import ObjectLabels, SparselyBatchedObjectLabels  # noqa: E402
from data.utils.types import DataType  # noqa: E402
from models.detection.yolox.models.yolo_head import YOLOXHead  # noqa: E402
from models.detection.yolox_extension.models.detector import YoloXDetector  # noqa: E402
from models.layers.era import ERALoss  # noqa: E402
from modules.training import TrainingMixin  # noqa: E402
from modules.utils.detection import Mode, RNNStates  # noqa: E402
from utils.inference import load_config  # noqa: E402
from utils.initialization import read_weights  # noqa: E402
from utils.padding import InputPadderFromShape  # noqa: E402


def check_assignment():
    head = YOLOXHead(num_classes=2, strides=(8, 16, 32), in_channels=(64, 128, 256)).train()
    features = [torch.randn(6, c, h, w) for c, h, w in ((64, 28, 40), (128, 14, 20), (256, 7, 10))]
    labels = torch.zeros(6, 9, 6)
    for b, n in enumerate([0, 1, 3, 5, 9, 2]):
        w, h = 8 + torch.rand(n) * 60, 8 + torch.rand(n) * 50
        labels[b, :n] = torch.stack([torch.randint(0, 2, (n,)).float(), w / 2 + torch.rand(n) * (320 - w),
                                     h / 2 + torch.rand(n) * (215 - h), w, h, torch.ones(n)], 1)
    losses = []
    for head.batched_assignment in (True, False):
        losses.append(head(features, labels)[1])
    for name in ("loss", "iou_loss", "conf_loss", "cls_loss", "num_fg"):
        a, b = float(losses[0][name]), float(losses[1][name])
        assert abs(a - b) <= 1e-4 * max(1.0, abs(b)), (name, a, b)
    print("1. batched assignment == per-image loop")


def check_initialisation(checkpoint):
    """Returns the ERA-Det model with the FlexEvent weights and its configuration."""
    released = {k[len("mdl."):]: v for k, v in read_weights(checkpoint).items()}
    base = YoloXDetector(load_config("dsec", "", "2class_global").model)
    base.load_state_dict(released)
    config = load_config("dsec", "", "era_det")
    config.model.rgb_scale = 1  # frame at the resolution of FlexEvent
    era = YoloXDetector(config.model)
    result = era.load_state_dict(released, strict=False)
    assert not result.unexpected_keys and all(k.startswith("era.") for k in result.missing_keys), result
    events_a, events_b = torch.randint(0, 4, (2, 20, 224, 320)).float(), torch.randint(0, 3, (2, 20, 224, 320)).float()
    image = torch.randint(0, 255, (2, 3, 215, 320), dtype=torch.uint8)
    outputs = []
    with torch.no_grad():
        for model in (base.eval(), era.eval()):
            outputs.append(model.forward_detect(model.forward_backbone(events_a, image, x_b=events_b)[0]))
    difference = float((outputs[0] - outputs[1]).abs().max())
    assert difference < 1e-4 * max(1.0, float(outputs[0].abs().max())), difference
    print(f"2. ERA-Det at initialisation == FlexEvent (largest difference {difference:.1e})")
    return era, config


class TrainingHost(TrainingMixin, torch.nn.Module):
    """The attributes of the Lightning module that the training step uses."""
    dtype, trainer, global_step = torch.float32, None, 0

    def __init__(self, model, config):
        super().__init__()
        self.mdl, self.ema_mdl = model, copy.deepcopy(model).requires_grad_(False)
        self.era_loss = ERALoss(config.model.era, 2, model.era.strides)
        self.input_padder = InputPadderFromShape((224, 320))
        self.mode_2_rnn_states = {mode: RNNStates() for mode in Mode}
        self.mode_2_batch_size, self.mode_2_hw = {Mode.TRAIN: None}, {Mode.TRAIN: None}
        self.train_config = OmegaConf.load(os.path.join(ROOT, "config", "train.yaml")).training
        self.logged = {}

    get_data_from_batch = staticmethod(lambda batch: batch["data"])
    get_worker_id_from_batch = staticmethod(lambda batch: batch["worker_id"])

    def log_dict(self, values, **options):
        self.logged.update(values)

    def log(self, name, value, **options):
        self.logged[name] = value


def random_labels(n):
    rows = torch.zeros(n, 7)  # t, x, y, w, h, class, confidence
    rows[:, 0] = 1e6
    rows[:, 3:5] = 10 + torch.rand(n, 2) * torch.tensor([50.0, 40.0])
    rows[0, 3:5] = torch.tensor([150.0, 110.0])
    rows[:, 1:3] = torch.rand(n, 2) * (torch.tensor([319.0, 214.0]) - rows[:, 3:5])
    rows[:, 5] = torch.randint(0, 2, (n,)).float()
    rows[:, 6] = 1.0
    return ObjectLabels(rows, (215, 320))


def check_training_step(model, config, steps=2):
    host = TrainingHost(model, config).train()
    data = {
        DataType.EV_REPR_A: [torch.randint(0, 4, (2, 20, 215, 320), dtype=torch.uint8) for _ in range(steps)],
        DataType.EV_REPR_B: [torch.randint(0, 3, (2, 20, 215, 320), dtype=torch.uint8) for _ in range(steps)],
        DataType.IMAGE: [torch.randint(0, 255, (2, 3, 215, 320), dtype=torch.uint8) for _ in range(steps)],
        DataType.OBJLABELS_SEQ: [SparselyBatchedObjectLabels([random_labels(3), random_labels(2)]) for _ in range(steps)],
        DataType.IS_FIRST_SAMPLE: torch.tensor([True, True]),
    }
    host.training_step({"data": data, "worker_id": 0}, 0).backward()
    # behind the zero-initialised last layer of the router, the other layers have no gradient in the first step
    trained = ("router.4.weight", "aux_r.weight", "aux_e.weight", "nce_r.2.weight", "nce_e.2.weight")
    for name, parameter in model.era.levels.named_parameters():
        if name.split(".", 1)[1] in trained:
            assert parameter.grad is not None and float(parameter.grad.abs().sum()) > 0, name
    host.ema_update()
    host.configure_optimizers()
    print("3. training step: " + ", ".join(f"{k.split('/')[1]} {float(v):.3f}" for k, v in sorted(host.logged.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "checkpoints", "flexevent_2class_global.pth"))
    a = ap.parse_args()
    torch.manual_seed(0)
    check_assignment()
    check_training_step(*check_initialisation(a.checkpoint))
    print("all checks passed")


if __name__ == "__main__":
    main()
