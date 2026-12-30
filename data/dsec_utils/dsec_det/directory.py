from functools import lru_cache

import numpy as np


class BaseDirectory:
    def __init__(self, root):
        self.root = root


class DSECDirectory:
    def __init__(self, root, image_scale=1):
        self.root = root
        self.images = ImageDirectory(root / "images", image_scale)
        self.events = EventDirectory(root / "events")
        self.tracks = TracksDirectory(root / "object_detections")


class ImageDirectory(BaseDirectory):
    # Frame caches of scripts/cache_frames.py, by image_scale: the output of DSEC._preprocess_image for every frame
    CACHES = {1: "left/distorted_215x320.npy", 2: "left/distorted_430x640.npy"}

    def __init__(self, root, image_scale=1):
        super().__init__(root)
        self.cache_file = self.root / self.CACHES[int(image_scale)]

    @property
    @lru_cache(maxsize=1)
    def timestamps(self):
        return np.genfromtxt(self.root / "timestamps.txt", dtype="int64")

    @property
    @lru_cache(maxsize=1)
    def image_files_distorted(self):
        return sorted((self.root / "left/distorted").glob("*.png"))

    @property
    def cache(self):
        """Memory map of the frame cache, opened in every DataLoader worker, or None without a cache."""
        if getattr(self, "_cache", None) is None and self.cache_file.is_file():
            self._cache = np.load(self.cache_file, mmap_mode="r")
        return getattr(self, "_cache", None)

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_cache", None)
        return state


class EventDirectory(BaseDirectory):
    @property
    @lru_cache(maxsize=1)
    def event_file(self):
        downsampled = self.root / "left/events_2x.h5"
        if not downsampled.is_file():
            raise FileNotFoundError(downsampled)
        return downsampled


class TracksDirectory(BaseDirectory):
    @property
    @lru_cache(maxsize=1)
    def tracks(self):
        return np.load(self.root / "left/tracks.npy", allow_pickle=False)
