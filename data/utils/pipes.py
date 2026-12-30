"""The torchdata DataPipes used by the streaming datasets of RVT and FlexEvent, as plain PyTorch datasets with the same
iteration order and the same zip, concat and cycle semantics."""
import itertools

from torch.utils.data import Dataset, IterableDataset


class MapDataPipe(Dataset):
    """Indexable dataset (__getitem__, __len__)."""

    def to_iter_datapipe(self):
        return _MapIter(self)


class IterDataPipe(IterableDataset):
    def zip(self, *others):
        return Zipper(self, *others)

    def cycle(self, count=None):
        return _Cycler(self, count)


class _MapIter(IterDataPipe):
    def __init__(self, source):
        self.source = source

    def __iter__(self):
        return (self.source[i] for i in range(len(self.source)))

    def __len__(self):
        return len(self.source)


class IterableWrapper(IterDataPipe):
    def __init__(self, iterable):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)


class Concater(IterDataPipe):
    def __init__(self, *datapipes):
        self.datapipes = datapipes

    def __iter__(self):
        for dp in self.datapipes:
            yield from dp


class Zipper(IterDataPipe):
    """Tuples of one item of every source, until the shortest one ends."""

    def __init__(self, *datapipes):
        self.datapipes = datapipes

    def __iter__(self):
        return zip(*self.datapipes)


class ZipperLongest(IterDataPipe):
    """Tuples until the longest source ends; ended sources give fill_value."""

    def __init__(self, *datapipes, fill_value=None):
        self.datapipes = datapipes
        self.fill_value = fill_value

    def __iter__(self):
        return itertools.zip_longest(*self.datapipes, fillvalue=self.fill_value)


class _Cycler(IterDataPipe):
    def __init__(self, source, count=None):
        self.source, self.count = source, count

    def __iter__(self):
        n = 0
        while self.count is None or n < self.count:
            yield from self.source
            n += 1
