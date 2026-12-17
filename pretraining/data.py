"""Read contiguous next-token batches from a flat uint16 stream."""

from pathlib import Path

import numpy as np
import torch


class TokenStream:
    def __init__(self, path: Path, batch_size: int, seq_len: int):
        self.tokens = np.memmap(path, dtype="<u2", mode="r")
        self.batch_size = batch_size
        self.batch_tokens = batch_size * seq_len

    def __len__(self) -> int:
        return (len(self.tokens) - 1) // self.batch_tokens

    def batch(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = index * self.batch_tokens
        stop = start + self.batch_tokens

        # The extra token supplies the final target of the last sequence.
        window = self.tokens[start : stop + 1].astype(np.int64)
        ids = torch.from_numpy(window).cuda()
        x = ids[:-1].view(self.batch_size, -1)
        y = ids[1:].view(self.batch_size, -1)
        return x, y
