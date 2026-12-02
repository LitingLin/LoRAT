from typing import NamedTuple
import torch


class _TrainDataFields(NamedTuple):
    batch_size: int
    input: dict | list | torch.Tensor
    target: dict | list | torch.Tensor
    miscellanies: dict


class TrainData(_TrainDataFields):
    __slots__ = ()

    def __new__(cls, batch_size: int, input: dict | list | torch.Tensor | None = None,
                target: dict | list | torch.Tensor | None = None, miscellanies: dict | None = None):
        # new dicts per instance: with shared defaults, a DataLoader worker would collate its next batch into the dicts
        # of the batch still being pickled for the main process
        return super().__new__(cls, batch_size, {} if input is None else input, {} if target is None else target,
                               {} if miscellanies is None else miscellanies)
