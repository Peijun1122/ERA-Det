from pathlib import Path

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from data.ddd17 import PKUDDD17
from data.genx_utils.collate import custom_collate_rnd
from data.utils.augmentor import RandomSpatialAugmentorGenX


class DDD17DataModule(pl.LightningDataModule):
    """PKU-DDD17-Car training data: random batches of single samples (sequence length 1) with the spatial
    augmentation of the random sampling. The dataset has no validation split; the final weights are evaluated once on
    the test split (scripts/test_ddd17.py)."""

    def __init__(self, config, num_workers_train, num_workers_eval, batch_size_train, batch_size_eval):
        super().__init__()
        del num_workers_eval, batch_size_eval
        self.dataset_config = config
        self.root = Path(config.path).expanduser()
        self.batch_size_train = int(batch_size_train)
        self.num_workers_train = int(num_workers_train)
        self.image_scale = int(config.get("image_scale", 1))
        self.window_us = float(config.get("window_us", 20_000))
        self.high_window_ratio = float(config.flexfuse.dual_frequency.high_window_ratio)
        self.spatial_augmentor = RandomSpatialAugmentorGenX(
            dataset_hw=tuple(config.resolution_hw),
            automatic_randomization=True,
            augm_config=config.data_augmentation.random,
        )
        self.train_dataset = None

    def setup(self, stage=None):
        if stage in (None, "fit"):
            self.train_dataset = PKUDDD17(
                self.root, "train", image_scale=self.image_scale, window_us=self.window_us,
                high_window_ratio=self.high_window_ratio, train=True, transform=self.spatial_augmentor)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size_train, shuffle=True,
            num_workers=self.num_workers_train, pin_memory=True,
            persistent_workers=self.num_workers_train > 0,
            prefetch_factor=4 if self.num_workers_train > 0 else None,
            drop_last=True, collate_fn=custom_collate_rnd)
