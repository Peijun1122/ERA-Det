from typing import Dict, Optional, Tuple

import torch as th
import torch.nn as nn
import torch.utils.checkpoint
from omegaconf import DictConfig, OmegaConf
from detectron2.modeling import build_backbone
from detectron2.structures import ImageList

try:
    from torch import compile as th_compile
except ImportError:
    th_compile = None

from data.utils.types import FeatureMap, LstmState, LstmStates
from models.layers.rnn import DWSConvLSTM2d
from models.layers.maxvit.maxvit import (
    PartitionAttentionCl,
    nhwC_2_nChw,
    get_downsample_layer_Cf2Cl,
    PartitionType)

from models.layers.maxvit.moe import MoEConv
from .base import BaseDetector


class RNNDetector(BaseDetector):
    def __init__(self, mdl_config: DictConfig, rgb_config: DictConfig):
        super().__init__()

        ###### Config ######
        in_channels = mdl_config.input_channels#20
        embed_dim = mdl_config.embed_dim#64
        dim_multiplier_per_stage = tuple(mdl_config.dim_multiplier)
        num_blocks_per_stage = tuple(mdl_config.num_blocks)#[1, 1, 1, 1]
        T_max_chrono_init_per_stage = tuple(mdl_config.T_max_chrono_init)#[4, 8, 16, 32]
        enable_masking = mdl_config.enable_masking

        num_stages = len(num_blocks_per_stage)
        assert num_stages == 4

        assert isinstance(embed_dim, int)
        assert num_stages == len(dim_multiplier_per_stage)
        assert num_stages == len(num_blocks_per_stage)
        assert num_stages == len(T_max_chrono_init_per_stage)

        ###### Compile if requested ######
        compile_cfg = mdl_config.get('compile', None)
        if compile_cfg is not None:
            compile_mdl = compile_cfg.enable
            if compile_mdl and th_compile is not None:
                compile_args = OmegaConf.to_container(compile_cfg.args, resolve=True, throw_on_missing=True)
                self.forward = th_compile(self.forward, **compile_args)
            elif compile_mdl:
                print('Could not compile backbone because torch.compile is not available')
        ##################################

        self.image_backbone = build_backbone(rgb_config)
        self.in_features = rgb_config.MODEL.ROI_HEADS.IN_FEATURES
        self.size_divisibility = self.image_backbone.size_divisibility
        pixel_mean = th.Tensor(rgb_config.MODEL.PIXEL_MEAN).view(3, 1, 1)
        pixel_std = th.Tensor(rgb_config.MODEL.PIXEL_STD).view(3, 1, 1)
        self.normalizer = lambda x: (x - pixel_mean.to(x.device)) / pixel_std.to(x.device)

        input_dim = in_channels
        patch_size = mdl_config.stem.patch_size#4
        stride = 1
        self.stage_dims = [embed_dim * x for x in dim_multiplier_per_stage]#64,128,256,512

        self.stages = nn.ModuleList()
        self.strides = []
        for stage_idx, (num_blocks, T_max_chrono_init_stage) in \
                enumerate(zip(num_blocks_per_stage, T_max_chrono_init_per_stage)):
            spatial_downsample_factor = patch_size if stage_idx == 0 else 2
            stage_dim = self.stage_dims[stage_idx]
            enable_masking_in_stage = enable_masking and stage_idx == 0
            stage = RNNDetectorStage(dim_in=input_dim,
                                     stage_dim=stage_dim,
                                     spatial_downsample_factor=spatial_downsample_factor,
                                     num_blocks=num_blocks,
                                     enable_token_masking=enable_masking_in_stage,
                                     T_max_chrono_init=T_max_chrono_init_stage,
                                     stage_cfg=mdl_config.stage)
            stride = stride * spatial_downsample_factor
            self.strides.append(stride)

            input_dim = stage_dim
            self.stages.append(stage)

        self.num_stages = num_stages

    def get_stage_dims(self, stages: Tuple[int, ...]) -> Tuple[int, ...]:
        stage_indices = [x - 1 for x in stages]
        assert min(stage_indices) >= 0, stage_indices
        assert max(stage_indices) < self.num_stages, stage_indices
        return tuple(self.stage_dims[stage_idx] for stage_idx in stage_indices)

    def get_strides(self, stages: Tuple[int, ...]) -> Tuple[int, ...]:
        stage_indices = [x - 1 for x in stages]
        assert min(stage_indices) >= 0, stage_indices
        assert max(stage_indices) < self.num_stages, stage_indices
        return tuple(self.strides[stage_idx] for stage_idx in stage_indices)

    def take_model_components(self) -> Tuple[nn.ModuleList, Optional[nn.Module]]:
        rvt_block = self._modules.pop('stages')
        rgb_backbone = self._modules.pop('image_backbone', None)
        return rvt_block, rgb_backbone

    def preprocess_image(self, batched_inputs):
        """
        Normalize, pad and batch the input images.
        """
        # Images are loaded in BGR order.
        batched_inputs = [x[[2, 1, 0], ...] for x in batched_inputs]
        images = [self.normalizer(x) for x in batched_inputs]
        images = ImageList.from_tensors(images, self.size_divisibility)# image tensor 2,3,224,320

        return images
    
    def forward(self, x: th.Tensor, image: th.Tensor, prev_states=None,
                token_mask: Optional[th.Tensor] = None, x_b: Optional[th.Tensor] = None,
                rvt_block: Optional[nn.ModuleList] = None,
                rgb_backbone: Optional[nn.Module] = None,
                era: Optional[nn.Module] = None, collect_aux: bool = False,
                rgb_pool: Optional[nn.ModuleList] = None, rgb_checkpoint: bool = False):
        """Returns (fused features {stage: map}, gate losses {stage: loss}, recurrent states, aux).
        era: models.layers.era.ERAFusion, or None to fuse every stage with the per-sample gate of FlexEvent.
        collect_aux: aux holds the tensors of the routing losses of the event windows A and B (else None).
        rgb_pool: pooling of every FPN level onto the event grid when the frame is encoded at a multiple of the event
        resolution (asymmetric-resolution fusion), else None.
        rgb_checkpoint: recompute the RGB branch in the backward pass instead of storing its activations."""
        assert rvt_block is not None and rgb_backbone is not None
        assert x_b is not None and x.shape == x_b.shape, (x.shape, getattr(x_b, 'shape', None))
        prev_states_a, prev_states_b = prev_states if prev_states is not None else (None, None)
        prev_states_a = prev_states_a or [None] * self.num_stages
        prev_states_b = prev_states_b or [None] * self.num_stages
        states_a: LstmStates = list()
        states_b: LstmStates = list()

        images = self.preprocess_image(image).tensor
        # The frame, k times the event grid, is padded to k times the padded event input, so that every RGB level
        # matches its event stage after the pooling by k.
        k = max(1, round(images.shape[-1] / x.shape[-1]))
        pad_h, pad_w = k * x.shape[-2] - images.shape[-2], k * x.shape[-1] - images.shape[-1]
        if pad_h > 0 or pad_w > 0:
            images = th.nn.functional.pad(images, (0, max(pad_w, 0), 0, max(pad_h, 0)))

        def rgb_branch(t):
            src = rgb_backbone(t)
            feats = [src[f] for f in self.in_features]
            return feats if rgb_pool is None else [pool(f) for pool, f in zip(rgb_pool, feats)]
        if rgb_checkpoint and th.is_grad_enabled():
            features = th.utils.checkpoint.checkpoint(rgb_branch, images, use_reentrant=False)
        else:
            features = rgb_branch(images)

        output: Dict[int, FeatureMap] = {}
        loss_output = {}
        if era is None:
            for stage_idx, stage in enumerate(rvt_block):
                stage_token_mask = token_mask if stage_idx == 0 else None
                (x, moe_x_a, moe_loss_a), state_a = stage(
                    x, prev_states_a[stage_idx], stage_token_mask, features[stage_idx])
                (x_b, moe_x_b, moe_loss_b), state_b = stage(
                    x_b, prev_states_b[stage_idx], stage_token_mask, features[stage_idx])
                states_a.append(state_a)
                states_b.append(state_b)
                output[stage_idx + 1] = (moe_x_a + moe_x_b) / 2
                loss_output[stage_idx + 1] = (moe_loss_a + moe_loss_b) / 2
            return output, loss_output, (states_a, states_b), None

        # The fused maps never feed the next event stage: encode both event windows first, then fuse every stage.
        ev_a, ev_b = x, x_b
        xs_a, xs_b = [], []
        for stage_idx, stage in enumerate(rvt_block):
            stage_token_mask = token_mask if stage_idx == 0 else None
            x, state_a = stage.forward_events(x, prev_states_a[stage_idx], stage_token_mask)
            x_b, state_b = stage.forward_events(x_b, prev_states_b[stage_idx], stage_token_mask)
            states_a.append(state_a)
            states_b.append(state_b)
            xs_a.append(x)
            xs_b.append(x_b)
        Rs, logits_a, logits_b = [], [], []
        for stage_idx, stage in enumerate(rvt_block):
            R = stage.embedder(features[stage_idx])
            g_a, l_a, z_a = stage.moe_conv_layer(th.cat([R, xs_a[stage_idx]], dim=1), return_logits=True)
            g_b, l_b, z_b = stage.moe_conv_layer(th.cat([R, xs_b[stage_idx]], dim=1), return_logits=True)
            loss_output[stage_idx + 1] = (l_a + l_b) / 2
            if stage_idx not in era.stages:  # per-sample gate
                g_a, g_b = g_a.view(-1, 2, 1, 1, 1), g_b.view(-1, 2, 1, 1, 1)
                output[stage_idx + 1] = (g_a[:, 0] * R + g_a[:, 1] * xs_a[stage_idx]
                                         + g_b[:, 0] * R + g_b[:, 1] * xs_b[stage_idx]) / 2
            Rs.append(R)
            logits_a.append(z_a)
            logits_b.append(z_b)
        statistics_a, statistics_b = era.observation_statistics(ev_a, ev_b, image)
        fused_a, aux_a = era(xs_a, Rs, logits_a, statistics_a, collect_aux)
        fused_b, aux_b = era(xs_b, Rs, logits_b, statistics_b, collect_aux)
        for stage_idx in era.stages:
            output[stage_idx + 1] = (fused_a[stage_idx] + fused_b[stage_idx]) / 2
        output = dict(sorted(output.items()))
        return output, loss_output, (states_a, states_b), ([aux_a, aux_b] if collect_aux else None)


class MaxVitAttentionPairCl(nn.Module):
    def __init__(self,
                 dim: int,
                 skip_first_norm: bool,
                 attention_cfg: DictConfig):
        super().__init__()

        self.att_window = PartitionAttentionCl(dim=dim,
                                               partition_type=PartitionType.WINDOW,
                                               attention_cfg=attention_cfg,
                                               skip_first_norm=skip_first_norm)
        self.att_grid = PartitionAttentionCl(dim=dim,
                                             partition_type=PartitionType.GRID,
                                             attention_cfg=attention_cfg,
                                             skip_first_norm=False)

    def forward(self, x):
        x = self.att_window(x)
        x = self.att_grid(x)
        return x


class RNNDetectorStage(nn.Module):
    """Operates with NCHW [channel-first] format as input and output.
    """

    def __init__(self,
                 dim_in: int,
                 stage_dim: int,
                 spatial_downsample_factor: int,
                 num_blocks: int,
                 enable_token_masking: bool,
                 T_max_chrono_init: Optional[int],
                 stage_cfg: DictConfig):
        super().__init__()
        assert isinstance(num_blocks, int) and num_blocks > 0
        downsample_cfg = stage_cfg.downsample
        lstm_cfg = stage_cfg.lstm
        attention_cfg = stage_cfg.attention
        self.downsample_cf2cl = get_downsample_layer_Cf2Cl(dim_in=dim_in,
                                                           dim_out=stage_dim,
                                                           downsample_factor=spatial_downsample_factor,
                                                           downsample_cfg=downsample_cfg)
        blocks = [MaxVitAttentionPairCl(dim=stage_dim,
                                        skip_first_norm=i == 0 and self.downsample_cf2cl.output_is_normed(),
                                        attention_cfg=attention_cfg) for i in range(num_blocks)]
        self.att_blocks = nn.ModuleList(blocks)
        self.lstm = DWSConvLSTM2d(dim=stage_dim,
                                  dws_conv=lstm_cfg.dws_conv,
                                  dws_conv_only_hidden=lstm_cfg.dws_conv_only_hidden,
                                  dws_conv_kernel_size=lstm_cfg.dws_conv_kernel_size,
                                  cell_update_dropout=lstm_cfg.get('drop_cell_update', 0))

        ###### Mask Token ################
        self.mask_token = nn.Parameter(th.zeros(1, 1, 1, stage_dim),
                                       requires_grad=True) if enable_token_masking else None
        if self.mask_token is not None:
            th.nn.init.normal_(self.mask_token, std=.02)
        ##################################
        self.moe_conv_layer = MoEConv(M=2, d=2*stage_dim, K=2)
        self.embedder = nn.Conv2d(in_channels=256, out_channels=stage_dim, kernel_size=1, stride=1, padding=0)

    def fuse_features(self, x: th.Tensor, roi_features: th.Tensor):
        roi_features = self.embedder(roi_features)
        assert roi_features.shape == x.shape, (roi_features.shape, x.shape)
        shared_feature = th.cat([roi_features, x], dim=1)
        gates, moe_loss = self.moe_conv_layer(shared_feature)
        gates = gates.view(-1, 2, 1, 1, 1)
        moe_x = gates[:, 0] * roi_features + gates[:, 1] * x
        return moe_x, moe_loss

    def forward_events(self, x: th.Tensor,
                       h_and_c_previous: Optional[LstmState] = None,
                       token_mask: Optional[th.Tensor] = None) -> Tuple[FeatureMap, LstmState]:
        """Event path of the stage: downsampling, MaxViT blocks, ConvLSTM. Returns (h_t, (h_t, c_t))."""
        x = self.downsample_cf2cl(x)
        if token_mask is not None:
            assert self.mask_token is not None, 'No mask token present in this stage'
            x[token_mask] = self.mask_token

        for blk in self.att_blocks:
            x = blk(x)
        x = nhwC_2_nChw(x)

        h_c_tuple = self.lstm(x, h_and_c_previous)
        return h_c_tuple[0], h_c_tuple

    def forward(self, x: th.Tensor,
                h_and_c_previous: Optional[LstmState] = None,
                token_mask: Optional[th.Tensor] = None,
                roi_features=None) \
            -> Tuple[FeatureMap, LstmState]:
        x, h_c_tuple = self.forward_events(x, h_and_c_previous, token_mask)
        moe_x, moe_loss = self.fuse_features(x, roi_features)
        return (x, moe_x, moe_loss), h_c_tuple
