import math
from pathlib import Path

import pytorch_lightning as pl
from torch.utils.data import ConcatDataset, DataLoader

from data.genx_utils.collate import custom_collate_rnd, custom_collate_streaming
from data.genx_utils.dataset_streaming import build_streaming_train_dataset
from data.sod import SODSequence, sequences
from data.utils.augmentor import RandomSpatialAugmentorGenX


class SODTrainingDataModule(pl.LightningDataModule):
    """PKU-DAVIS-SOD training data with mixed sampling: half of every batch streams recordings with the recurrent
    state carried over, half are random windows of sequence_length steps with a new state. The RGB frame of a window
    is the current one with probability frame_lag_p0, else one up to max_frame_lag frames older. No validation; the
    final weights are evaluated once on the test split (scripts/test_sod.py)."""

    def __init__(self, config, num_workers_train, num_workers_eval, batch_size_train, batch_size_eval):
        super().__init__()
        del num_workers_eval, batch_size_eval
        self.dataset_config = config
        self.root = Path(config.path).expanduser()
        self.batch_size_train = int(batch_size_train)
        self.num_workers_train = int(num_workers_train)
        self.spatial_augmentor = RandomSpatialAugmentorGenX(
            dataset_hw=tuple(config.resolution_hw), automatic_randomization=True,
            augm_config=config.data_augmentation.random)
        self.options = dict(
            sequence_length=int(config.sequence_length), image_scale=int(config.get("image_scale", 1)),
            window_us=float(config.get("window_us", 50_000)),
            high_window_ratio=float(config.flexfuse.dual_frequency.high_window_ratio), train=True,
            lag_p0=float(config.get("frame_lag_p0", 1.0)), max_lag=int(config.get("max_frame_lag", 0)))

    def setup(self, stage=None):
        if stage not in (None, "fit"):
            return
        seqs = sequences(self.root, "train")
        assert seqs, f"no converted PKU-DAVIS-SOD training recordings under {self.root}"
        w_r, w_s = self.dataset_config.train.mixed.w_random, self.dataset_config.train.mixed.w_stream
        b_r = min(round(self.batch_size_train * w_r / (w_r + w_s)), self.batch_size_train - 1)
        n_r = min(math.ceil(self.num_workers_train * b_r / self.batch_size_train), self.num_workers_train - 1)
        self.batch = {"random": b_r, "stream": self.batch_size_train - b_r}
        self.workers = {"random": n_r, "stream": self.num_workers_train - n_r}
        stream = [SODSequence(d, c, mode="stream", **self.options) for d, c in seqs]
        self.train_stream_dataset = build_streaming_train_dataset(
            datapipes=stream, dataset_config=self.dataset_config, batch_size=self.batch["stream"],
            num_workers=self.workers["stream"])
        self.train_random_dataset = ConcatDataset(
            [SODSequence(d, c, mode="random", transform=self.spatial_augmentor, **self.options) for d, c in seqs])

    def train_dataloader(self):
        return {
            "stream": DataLoader(
                self.train_stream_dataset, batch_size=None, shuffle=False, num_workers=self.workers["stream"],
                pin_memory=True, persistent_workers=True, prefetch_factor=2, drop_last=False,
                collate_fn=custom_collate_streaming),
            "random": DataLoader(
                self.train_random_dataset, batch_size=self.batch["random"], shuffle=True,
                num_workers=self.workers["random"], pin_memory=True, persistent_workers=True, prefetch_factor=2,
                drop_last=True, collate_fn=custom_collate_rnd),
        }
