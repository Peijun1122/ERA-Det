"""Fine-tune a detector from the weights of training.init_checkpoint.

    python train.py recipe=era_det seed=0                                       # DSEC-Det
    python train.py dataset=ddd17 recipe=ddd17_era_det seed=0 training.init_checkpoint=...
    python train.py dataset=sod recipe=sod_era_det seed=0 training.init_checkpoint=...

Writes <output_dir>/checkpoints/step=<N>.ckpt (DSEC-Det: the best validation checkpoint; PKU-DDD17-Car and
PKU-DAVIS-SOD, which are trained without validation: the last one) and last.ckpt, from which resume=... continues.
"""
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# Lightning checkpoints hold more than tensors; torch >= 2.6 loads only tensors by default
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy

from config.modifier import dynamically_modify_inference_config
from modules.detection import Module
from utils.initialization import init_from_checkpoint
from utils.precision import lightning_precision


class Progress(Callback):
    """One line every `every` steps: speed, remaining time, loss and GPU memory."""

    def __init__(self, every=50):
        self.every = every
        self.t0 = None
        self.s0 = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *args):
        step = trainer.global_step
        if self.t0 is None:
            self.t0, self.s0 = time.time(), step
            return
        if step % self.every:
            return
        sps = (step - self.s0) / max(time.time() - self.t0, 1e-6)
        left = (trainer.max_steps - step) / max(sps, 1e-6)
        loss = outputs["loss"].item() if isinstance(outputs, dict) and "loss" in outputs else float("nan")
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
        print(f"[train] step {step}/{trainer.max_steps}  {1 / max(sps, 1e-6):.3f} s/step  "
              f"ETA {left / 3600:.2f} h  loss {loss:.3f}  max mem {mem:.1f} GB", flush=True)

    def on_validation_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        if "val/AP" in m:
            print(f"[val] step {trainer.global_step}  AP {float(m['val/AP']):.4f}  "
                  f"AP50 {float(m['val/AP_50']):.4f}", flush=True)


def build_data(config: DictConfig):
    """Data module of config.dataset and whether it has a validation split."""
    name = str(config.dataset.name)
    if name == "dsec":
        from modules.data.training import TrainingDataModule as DataModule
    elif name == "ddd17":
        from modules.data.ddd17 import DDD17DataModule as DataModule
    elif name == "sod":
        from modules.data.sod import SODTrainingDataModule as DataModule
    else:
        raise ValueError(f"unknown dataset {name!r}")
    data = DataModule(config.dataset, config.hardware.num_workers.train, config.hardware.num_workers.eval,
                      config.batch_size.train, config.batch_size.eval)
    return data, name == "dsec"


def build(config: DictConfig, accelerator: str = "gpu"):
    """Module with its initial weights, data module, trainer and checkpoint callback for `config`."""
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output / "config.yaml", resolve=True)

    module = Module(config)
    if not config.resume:
        class_map = config.training.get("class_map", None)
        init_from_checkpoint(module, config.training.init_checkpoint,
                             class_map=None if class_map is None else OmegaConf.to_container(class_map))
        era = module.mdl.era
        if era is not None and era.statistics is not None and config.model.era.recalibrate:
            era.statistics.recalibrate()
        module.reset_ema()

    data, has_validation = build_data(config)
    every_n_steps = int(config.validation.every_n_steps)
    checkpoint = ModelCheckpoint(
        dirpath=output / "checkpoints", monitor="val/AP" if has_validation else None, mode="max",
        save_top_k=1, save_last=True, every_n_train_steps=None if has_validation else every_n_steps,
        filename="step={step}", auto_insert_metric_name=False)
    devices = config.hardware.gpus
    devices = [int(devices)] if isinstance(devices, int) else list(devices)
    if accelerator == "cpu":
        devices = 1
    multi_gpu = isinstance(devices, list) and len(devices) > 1
    trainer = pl.Trainer(
        accelerator=accelerator, devices=devices,
        strategy=DDPStrategy(find_unused_parameters=True) if multi_gpu else "auto",
        precision=lightning_precision(config.precision),
        max_steps=config.training.max_steps, max_epochs=-1,
        gradient_clip_val=config.training.gradient_clip_val,
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="step"), Progress()],
        logger=CSVLogger(str(output), name="metrics"), default_root_dir=str(output),
        val_check_interval=every_n_steps, check_val_every_n_epoch=None, num_sanity_val_steps=0,
        limit_val_batches=1.0 if has_validation else 0,
        log_every_n_steps=10, enable_progress_bar=False, use_distributed_sampler=False,
    )
    return module, data, trainer, checkpoint


@hydra.main(config_path="config", config_name="train", version_base="1.2")
def main(config: DictConfig):
    pl.seed_everything(int(config.seed), workers=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.multiprocessing.set_sharing_strategy("file_system")
    dynamically_modify_inference_config(config)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)

    module, data, trainer, checkpoint = build(config)
    trainer.fit(module, datamodule=data, ckpt_path=config.resume)
    print(f"[done] {checkpoint.best_model_path}", flush=True)


if __name__ == "__main__":
    main()
