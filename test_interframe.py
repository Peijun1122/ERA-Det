"""Interframe evaluation on the DSEC-Det test split: detection between the frames, which stay at 20 Hz.

    python test_interframe.py recipe=era_det "checkpoint='outputs/era_det_s0/checkpoints/step=3000.ckpt'" \
        results_file=results/era_det_s0_interframe.json

The detector decides at ten times from the frame, without events, to the next frame 50 ms later. The time after the
frame is the length of the event window, whose inverse is the operating frequency: 5.6 ms is 180 Hz and 50 ms is 20 Hz.
The boxes between two annotations of a track are interpolated. The results file holds one row of COCO metrics per time.
"""
from test_global import build_tester, disable_hydra_outputs, write_results  # first: sets the thread environment

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from modules.utils.fetch import fetch_data_module


@hydra.main(config_path="config", config_name="val", version_base="1.2")
def main(config: DictConfig) -> None:
    module, trainer = build_tester(config)
    rows = []
    with torch.inference_mode():
        for offset_us in np.linspace(0, 50_000, 10):
            hz = None if offset_us == 0 else 1e6 / float(offset_us)
            print(f"{offset_us / 1000:.1f} ms after the frame, {'no events' if hz is None else f'{hz:.0f} Hz'}")
            config.dataset.num_us = float(offset_us)
            metrics = trainer.test(model=module, datamodule=fetch_data_module(config=config))[0]
            rows.append(dict(offset_us=float(offset_us), hz=hz, metrics={k: float(v) for k, v in metrics.items()}))
    write_results(config.results_file,
                  dict(recipe=str(config.recipe.name), checkpoint=str(config.checkpoint), rows=rows))


if __name__ == "__main__":
    disable_hydra_outputs()
    main()
