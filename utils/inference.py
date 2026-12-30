"""Detector, preprocessing and RGB weights shared by the evaluation scripts in scripts/."""
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from config.modifier import dynamically_modify_inference_config
from data.utils.types import DataType
from models.detection.yolox.postprocess import postprocess
from models.detection.yolox_extension.models.detector import YoloXDetector
from utils.initialization import read_weights
from utils.padding import InputPadderFromShape

CONFIG = Path(__file__).resolve().parents[1] / "config"
STRIDES = {1: 8, 2: 16, 3: 32}  # stage of the event encoder -> stride of the fused map


def load_config(dataset, data_root, recipe):
    """Dataset and model settings of a recipe on `dataset` (a file of config/dataset)."""
    config = OmegaConf.create({
        "dataset": OmegaConf.load(CONFIG / "dataset" / f"{dataset}.yaml"),
        "model": OmegaConf.load(CONFIG / "model" / "rnndet.yaml"),
    })
    recipe = OmegaConf.load(CONFIG / "recipe" / f"{recipe}.yaml")
    config = OmegaConf.merge(config, {k: recipe[k] for k in ("dataset", "model") if k in recipe})
    config.dataset.path = str(data_root)
    dynamically_modify_inference_config(config)
    return config


class Detector:
    """A trained detector in evaluation mode with half precision."""

    def __init__(self, config, checkpoint, device="cuda"):
        self.device = torch.device(device)
        self.model = YoloXDetector(config.model)
        self.model.load_state_dict({k[len("mdl."):]: v for k, v in read_weights(checkpoint).items()})
        self.model = self.model.to(self.device).eval()
        self.num_classes = int(config.model.yolox_head.num_classes)
        self.post = config.model.postprocess
        self.pad = InputPadderFromShape(tuple(int(v) for v in config.model.rvt_block.in_res_hw))
        # FlexEvent: one RGB weight per sample and stage, the softmax gate of each event window
        self._gates = {i: [] for i in STRIDES}
        if self.model.era is None:
            for i in STRIDES:
                self.model.rvt_block[i].moe_conv_layer.register_forward_hook(
                    lambda module, inputs, output, i=i: self._gates[i].append(output[0][:, 0].float()))

    def inputs(self, data, step):
        """Event windows A and B and the frame of one time step of a batch, on the device."""
        event_a, event_b = (
            self.pad.pad_tensor_ev_repr(data[key][step].to(self.device, non_blocking=True).float())
            for key in (DataType.EV_REPR_A, DataType.EV_REPR_B))
        return event_a, event_b, data[DataType.IMAGE][step].to(self.device, non_blocking=True)

    def __call__(self, event_a, event_b, image, states=None):
        """One time step. Returns the detections of every sample after non-maximum suppression, rows (x1, y1, x2, y2,
        objectness, class confidence, class) or None, the recurrent states and the RGB weights {stage: array}: maps
        (B, h, w) of ERA-Det or one weight per sample (B,) of FlexEvent, averaged over the two event windows."""
        for gates in self._gates.values():
            gates.clear()
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            features, _, states, aux = self.model.forward_backbone(
                event_a, image, states, x_b=event_b, return_losses=True, collect_aux=self.model.era is not None)
            output = self.model.forward_detect(features)
        if aux is None:
            weights = {i: sum(gates) / len(gates) for i, gates in self._gates.items()}
        else:
            weights = {i: (aux[0][i]["g"][:, 0].float() + aux[1][i]["g"][:, 0].float()) / 2 for i in STRIDES}
        detections = postprocess(
            prediction=output, num_classes=self.num_classes, confidence_threshold=float(self.post.confidence_threshold),
            nms_threshold=float(self.post.nms_threshold))
        return detections, states, {i: w.cpu().numpy() for i, w in weights.items()}


def object_mask(boxes_xywh, stride, h, w):
    """(h, w) bool: cells of the map of a stride whose centre lies inside a box."""
    mask = np.zeros((h, w), bool)
    centre = (np.arange(max(h, w)) + 0.5) * stride
    for x, y, bw, bh in boxes_xywh:
        mask |= ((centre[:h] >= y) & (centre[:h] < y + bh))[:, None] & ((centre[:w] >= x) & (centre[:w] < x + bw))[None]
    return mask


class ObjectWeights:
    """Mean RGB weight at the object locations of every group of samples and stride."""

    def __init__(self, groups, image_hw):
        self.image_hw = image_hw
        self.sums = {g: {s: [0.0, 0] for s in STRIDES.values()} for g in groups}

    def add(self, groups, weights, sample, boxes_xywh):
        for stage, stride in STRIDES.items():
            value = weights[stage][sample]
            if np.ndim(value) == 2:
                h, w = (math.ceil(v / stride) for v in self.image_hw)
                mask = object_mask(boxes_xywh, stride, h, w)
                if not mask.any():
                    continue
                value = value[:h, :w][mask].mean()
            for g in groups:
                self.sums[g][stride][0] += float(value)
                self.sums[g][stride][1] += 1

    def mean(self):
        return {g: {str(s): total / max(n, 1) for s, (total, n) in per.items()} for g, per in self.sums.items()}
