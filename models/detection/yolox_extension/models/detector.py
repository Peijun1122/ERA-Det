from typing import Optional

import torch as th
from omegaconf import DictConfig

from data.utils.types import BackboneFeatures, LstmStates
from models.layers.era import ERAFusion
from utils.timers import TimerDummy as CudaTimer
from ...recurrent_backbone import build_recurrent_backbone
from .build import build_yolox_fpn, build_yolox_head


class YoloXDetector(th.nn.Module):
    def __init__(self, model_cfg: DictConfig):
        super().__init__()
        rvt_cfg = model_cfg.rvt_block
        fpn_cfg = model_cfg.rvt_fpn
        rgb_cfg = model_cfg.rgb_backbone
        head_cfg = model_cfg.yolox_head

        backbone_impl = build_recurrent_backbone(rvt_cfg, rgb_cfg)
        in_channels = backbone_impl.get_stage_dims(fpn_cfg.in_stages)
        strides = backbone_impl.get_strides(fpn_cfg.in_stages)
        # Reliability-supervised routing: one fusion weight per location at the stages model.era.stages
        self.era = None
        if model_cfg.era.enable:
            self.era = ERAFusion(model_cfg.era, stage_dims=backbone_impl.stage_dims, strides=backbone_impl.strides,
                                 num_classes=head_cfg.num_classes)
        self.rvt_block, self.rgb_backbone = backbone_impl.take_model_components()
        # Asymmetric-resolution fusion: the frame is encoded at rgb_scale = k times the event resolution, and a
        # depthwise convolution with kernel size and stride k, initialised as the exact average, maps every FPN level
        # onto the grid of the event stage it is fused with. The weights of the base detector load unchanged.
        self.rgb_scale = int(model_cfg.rgb_scale)
        self.rgb_pool = None
        if self.rgb_scale > 1:
            k = self.rgb_scale
            pools = []
            for _ in backbone_impl.in_features:
                pool = th.nn.Conv2d(256, 256, k, stride=k, groups=256, bias=False)
                th.nn.init.constant_(pool.weight, 1.0 / (k * k))
                pools.append(pool)
            self.rgb_pool = th.nn.ModuleList(pools)
        # Recompute the RGB encoder in the backward pass instead of storing its larger activations
        self.rgb_checkpoint = self.rgb_scale > 1
        self.rvt_fpn = build_yolox_fpn(fpn_cfg, in_channels=in_channels)
        self.yolox_head = build_yolox_head(
            head_cfg, in_channels=in_channels, strides=strides)
        object.__setattr__(self, '_backbone_impl', backbone_impl)

    def forward_backbone(
            self,
            x: th.Tensor,
            image: th.Tensor,
            previous_states: Optional[LstmStates] = None,
            token_mask: Optional[th.Tensor] = None,
            x_b: Optional[th.Tensor] = None, return_losses: bool = False,
            collect_aux: bool = False):
        """x, x_b: event windows A and B. Returns (features, recurrent states), with return_losses
        (features, gate losses, recurrent states, tensors of the routing losses or None)."""
        with CudaTimer(device=x.device, timer_name="Backbone"):
            result = self._backbone_impl(
                x, image, previous_states, token_mask, x_b,
                rvt_block=self.rvt_block,
                rgb_backbone=self.rgb_backbone,
                era=self.era, collect_aux=collect_aux,
                rgb_pool=self.rgb_pool, rgb_checkpoint=self.rgb_checkpoint and self.training)
            return result if return_losses else (result[0], result[2])

    def forward_detect(
            self,
            backbone_features: BackboneFeatures, targets=None):
        device = next(iter(backbone_features.values())).device
        with CudaTimer(device=device, timer_name="FPN"):
            features = self.rvt_fpn(backbone_features)
        with CudaTimer(device=device, timer_name="HEAD"):
            outputs, losses = self.yolox_head(features, targets)
        return (outputs, losses) if targets is not None else outputs
