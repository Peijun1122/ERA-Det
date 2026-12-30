"""Global evaluation on the DSEC-Det test split: detection at the annotated timestamps with 50 ms of events.

    python test_global.py recipe=era_det "checkpoint='outputs/era_det_s0/checkpoints/step=3000.ckpt'" \
        results_file=results/era_det_s0_global.json

The results file holds the COCO metrics (AP in [0, 1]) and, for ERA-Det, the mean RGB weight g_R per stride.
"""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from torch.backends import cuda, cudnn

from config.modifier import dynamically_modify_inference_config
from modules.utils.fetch import fetch_data_module, fetch_model_module
from utils.initialization import load_eval_weights
from utils.precision import lightning_precision

cuda.matmul.allow_tf32 = True
cudnn.allow_tf32 = True
torch.multiprocessing.set_sharing_strategy("file_system")


def build_tester(config: DictConfig):
    """Module with the weights of config.checkpoint, and the trainer that tests it."""
    dynamically_modify_inference_config(config)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    gpu = config.hardware.gpus
    assert isinstance(gpu, int), "hardware.gpus must be one GPU index"
    module = fetch_model_module(config=config)
    load_eval_weights(module, config.checkpoint)
    trainer = pl.Trainer(
        accelerator="gpu", devices=[gpu], precision=lightning_precision(config.precision), logger=False,
        enable_checkpointing=False, enable_model_summary=False)
    return module, trainer


def write_results(path, record):
    if not path:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    print(f"results -> {path}")


def disable_hydra_outputs() -> None:
    """Run without the output folder and the log files of Hydra."""
    defaults = (
        "hydra.run.dir=.",
        "hydra.output_subdir=null",
        "hydra/job_logging=disabled",
        "hydra/hydra_logging=disabled",
    )
    given = {arg.split("=", 1)[0] for arg in sys.argv[1:]}
    missing = [value for value in defaults if value.split("=", 1)[0] not in given]
    first_option = next(
        (index for index, arg in enumerate(sys.argv[1:], start=1) if arg.startswith("--")),
        len(sys.argv),
    )
    sys.argv[first_option:first_option] = missing


@hydra.main(config_path="config", config_name="val", version_base="1.2")
def main(config: DictConfig) -> None:
    module, trainer = build_tester(config)
    era = module.mdl.era
    if era is not None:
        era.collect_stats = True
    with torch.inference_mode():
        metrics = trainer.test(model=module, datamodule=fetch_data_module(config=config))[0]
    record = dict(recipe=str(config.recipe.name), checkpoint=str(config.checkpoint),
                  metrics={k: float(v) for k, v in metrics.items()})
    if era is not None:
        record["rgb_weight"] = era.mean_rgb_weight()
    write_results(config.results_file, record)


if __name__ == "__main__":
    disable_hydra_outputs()
    main()
