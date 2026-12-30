"""DSEC-Det streams for training."""
import numpy as np

from data.dsec_utils.dsec_data import DSEC
from data.dsec_utils.dsec_det.io import extract_from_h5_by_timewindow
from data.genx_utils.labels import SparselyBatchedObjectLabels
from data.utils.types import DataType


class DSECTraining(DSEC):
    """DSEC-Det stream with the two sampling modes of training, supervised at the annotated timestamps.

    mode:
        stream     consecutive chunks of the sequence, visited in order (the recurrent state carries over)
        random     a chunk starting at any interval, with a new recurrent state
    """

    def __init__(self, dataset, sequence_name, mode="stream", sequence_length=5, transform=None, min_bbox_diag=0,
                 min_bbox_height=0, high_window_ratio=0.5, high_window_crop="random", high_window_seed=42,
                 class_mode="2class"):
        super().__init__(
            dataset,
            sequence_name,
            sequence_length=sequence_length,
            min_bbox_diag=min_bbox_diag,
            min_bbox_height=min_bbox_height,
            high_window_ratio=high_window_ratio,
            high_window_crop=high_window_crop,
            high_window_seed=high_window_seed,
            class_mode=class_mode,
        )
        self.transform = transform
        num_samples = len(self.image_index_pairs)
        if mode == "stream":
            self.start_indices = list(range(0, num_samples, self.sequence_length))
            self.stop_indices = self.start_indices[1:] + [num_samples]
        elif mode == "random":
            self.start_indices = list(range(num_samples - self.sequence_length))
            self.stop_indices = [x + self.sequence_length for x in self.start_indices]
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    def __getitem__(self, index):
        sample = self._collect(self._frames(index), is_first_sample=index == 0)
        if self.transform is not None:
            sample = self.transform(sample)
        return sample

    def _frames(self, index):
        start, stop = self.start_indices[index], self.stop_indices[index]
        directory = self.dataset.directories[self.sequence_name]
        timestamp_pairs = self.image_timestamps[self.image_index_pairs]
        starts = timestamp_pairs[:, 0][start:stop]
        ends = timestamp_pairs[:, 1][start:stop]
        event_batches = extract_from_h5_by_timewindow(
            directory.events.event_file, starts, ends)

        frames = []
        for start_ts, end_ts, events in zip(starts, ends, event_batches):
            image_index = np.searchsorted(
                self.image_timestamps, end_ts - 8000, side="left") - 1
            image = self._preprocess_image(
                self.dataset.get_image(image_index, directory_name=directory.root.name))
            detections = self._preprocess_detections(self.dataset.get_tracks(
                image_index + 1, mask=self.gt_mask, directory_name=directory.root.name))
            window_end = self.image_timestamps[image_index + 1]
            frames.append(dict(
                events=events,
                window=(start_ts, window_end),
                image=image,
                label=self._to_sparse_label(detections),
                timestamp=window_end,
            ))
        return frames

    def _collect(self, frames, is_first_sample):
        padding = self.sequence_length - len(frames)
        events = [self._dual_frequency_events(frame["events"], *frame["window"]) for frame in frames]
        event_padding = [self.padding_representation] * padding
        window_padding = [self.padding_window] * padding
        return {
            DataType.OBJLABELS_SEQ: SparselyBatchedObjectLabels(
                [frame["label"] for frame in frames] + [None] * padding),
            DataType.IS_FIRST_SAMPLE: is_first_sample,
            DataType.IS_PADDED_MASK: [False] * len(frames) + [True] * padding,
            DataType.IMAGE: [frame["image"] for frame in frames]
                            + [self.image_padding_representation] * padding,
            DataType.TIMESTAMP: [frame["timestamp"] for frame in frames] + [-1] * padding,
            DataType.SEQUENCE_NAME: [self.sequence_name] * len(frames) + [""] * padding,
            DataType.NMS: [-1] * self.sequence_length,
            DataType.EV_REPR_A: [e[0] for e in events] + event_padding,
            DataType.EV_REPR_B: [e[1] for e in events] + event_padding,
            DataType.EV_WINDOW_A: [e[2] for e in events] + window_padding,
            DataType.EV_WINDOW_B: [e[3] for e in events] + window_padding,
        }
