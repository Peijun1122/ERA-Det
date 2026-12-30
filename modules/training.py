import math
from typing import Any

import torch
from pytorch_lightning.utilities.types import STEP_OUTPUT

from data.genx_utils.labels import ObjectLabels
from data.utils.types import DataType
from modules.utils.detection import BackboneFeatureSelector, Mode, merge_mixed_batches


class TrainingMixin:
    """Training step, optimizer and moving average of the weights of the detection module."""

    def training_step(self, batch: Any, batch_idx: int) -> STEP_OUTPUT:
        batch = merge_mixed_batches(batch)
        data = self.get_data_from_batch(batch)
        worker_id = self.get_worker_id_from_batch(batch)
        mode = Mode.TRAIN

        ev_tensor_sequence = data[DataType.EV_REPR_A]
        ev_tensor_b_sequence = data[DataType.EV_REPR_B]
        sparse_obj_labels = data[DataType.OBJLABELS_SEQ]
        image_tensor_sequence = data[DataType.IMAGE]

        self.mode_2_rnn_states[mode].reset(
            worker_id=worker_id, indices_or_bool_tensor=data[DataType.IS_FIRST_SAMPLE])

        sequence_len = len(ev_tensor_sequence)
        assert sequence_len > 0
        batch_size = len(sparse_obj_labels[0])
        if self.mode_2_batch_size[mode] is None:
            self.mode_2_batch_size[mode] = batch_size
        else:
            assert self.mode_2_batch_size[mode] == batch_size

        era = self.mdl.era
        prev_states = self.mode_2_rnn_states[mode].get_states(worker_id=worker_id)
        backbone_feature_selector = BackboneFeatureSelector()
        obj_labels = []
        fusion_losses = []
        for tidx in range(sequence_len):
            ev_tensors = self.input_padder.pad_tensor_ev_repr(
                ev_tensor_sequence[tidx].to(dtype=self.dtype))
            ev_tensors_b = self.input_padder.pad_tensor_ev_repr(
                ev_tensor_b_sequence[tidx].to(dtype=self.dtype))
            if self.mode_2_hw[mode] is None:
                self.mode_2_hw[mode] = tuple(ev_tensors.shape[-2:])
            else:
                assert self.mode_2_hw[mode] == ev_tensors.shape[-2:]

            backbone_features, fusion_loss, prev_states, aux = self.mdl.forward_backbone(
                x=ev_tensors,
                image=image_tensor_sequence[tidx],
                previous_states=prev_states,
                x_b=ev_tensors_b,
                return_losses=True,
                collect_aux=era is not None,
            )
            current_labels, valid_batch_indices = \
                sparse_obj_labels[tidx].get_valid_labels_and_batch_indices()
            if len(current_labels) == 0:
                continue
            for labels in current_labels:
                labels.to(device=ev_tensors.device)
            if era is not None:
                gt = ObjectLabels.get_labels_as_batched_tensor(current_labels, format_='yolox')
                self.era_loss.step(era, aux, gt, valid_batch_indices)
            backbone_feature_selector.add_backbone_features(
                backbone_features=backbone_features, selected_indices=valid_batch_indices)
            fusion_losses.append(sum(fusion_loss.values()) / len(fusion_loss))
            obj_labels.extend(current_labels)

        self.mode_2_rnn_states[mode].save_states_and_detach(worker_id=worker_id, states=prev_states)
        assert len(obj_labels) > 0
        labels_yolox = ObjectLabels.get_labels_as_batched_tensor(
            obj_label_list=obj_labels, format_='yolox').to(dtype=self.dtype)

        _, losses = self.mdl.forward_detect(
            backbone_features=backbone_feature_selector.get_batched_backbone_features(),
            targets=labels_yolox,
        )
        fusion_loss = torch.stack(fusion_losses).mean()
        total = losses['loss'] + self.train_config.fusion_loss_weight * fusion_loss
        log_every = self.trainer.log_every_n_steps if self.trainer is not None else 10
        log_now = (self.global_step % max(log_every, 1)) == 0
        if era is not None:
            era_total, era_logs = self.era_loss.finish()
            total = total + era_total
            if log_now:
                self.log_dict({f'train/era_{k}': v for k, v in era_logs.items()},
                              on_step=True, on_epoch=False, batch_size=batch_size)
        if log_now:
            self.log_dict({f'train/{key}': value for key, value in losses.items()},
                          on_step=True, on_epoch=False, batch_size=batch_size)
            self.log('train/fusion_loss', fusion_loss, on_step=True, on_epoch=False, batch_size=batch_size)
        return total

    # ------------------------------------------------------------------ moving average of the weights
    def reset_ema(self) -> None:
        self.ema_mdl.load_state_dict(self.mdl.state_dict())

    @torch.no_grad()
    def ema_update(self) -> None:
        cfg = self.train_config.ema
        n = self.global_step + 1
        decay = float(cfg.decay) * (1 - math.exp(-n / float(cfg.tau)))
        if not hasattr(self, '_ema_params'):
            self._ema_params = [(e, m) for e, m in zip(self.ema_mdl.parameters(), self.mdl.parameters())]
            self._ema_buffers = [(e, m) for e, m in zip(self.ema_mdl.buffers(), self.mdl.buffers())]
        ema_p = [e for e, _ in self._ema_params]
        src_p = [m.detach() for _, m in self._ema_params]
        torch._foreach_mul_(ema_p, decay)
        torch._foreach_add_(ema_p, src_p, alpha=1 - decay)
        for e, m in self._ema_buffers:  # copied: batch normalisation, constants of the observation statistics
            e.copy_(m)

    def on_train_batch_end(self, outputs, batch, batch_idx, *args) -> None:
        self.ema_update()

    # ------------------------------------------------------------------ optimizer
    def configure_optimizers(self) -> Any:
        """AdamW with a linear warm-up and a cosine decay to min_ratio of the peak. The routing modules (era.*) use
        new_lr_mult times the learning rate of the other weights."""
        tc = self.train_config
        lr = float(tc.learning_rate)
        named = list(self.mdl.named_parameters())
        new = [p for n, p in named if n.startswith('era.')]
        old = [p for n, p in named if not n.startswith('era.')]
        groups = [{'params': old, 'lr': lr}]
        if new:
            groups.append({'params': new, 'lr': lr * float(tc.new_lr_mult)})
        optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=tc.weight_decay)
        total = int(tc.max_steps)
        warmup = max(1, int(total * tc.lr_scheduler.pct_start))
        floor = float(tc.lr_scheduler.min_ratio)

        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            t = min(1.0, (step - warmup) / max(1, total - warmup))
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'}}
