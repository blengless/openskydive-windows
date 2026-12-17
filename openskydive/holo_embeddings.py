"""Optional BF16 input embedding cache for single-request Holo CUDA Graphs."""

from __future__ import annotations

import torch
from torch import nn


class PromptEmbeddings(nn.Module):
    """Keep tied weights on the host and use fixed device addresses during replay."""

    def __init__(self, source: torch.Tensor, syntax_ids: list[int], capacity: int):
        super().__init__()
        if source.device.type != "cpu" or source.dtype != torch.bfloat16 or source.ndim != 2:
            raise ValueError("expected a CPU BF16 embedding matrix")
        # These ordinary tensors must stay on the host when the model moves to CUDA.
        self._source = source.detach()
        self._syntax = torch.tensor(sorted(set(syntax_ids)), dtype=torch.long)
        # Row 0 is reserved for unknown tokens. Non-finite logits fail the point
        # decoder instead of silently using an unrelated row from an older prompt.
        weight = torch.empty((capacity + 1, source.shape[1]), dtype=source.dtype)
        weight[0].fill_(float("nan"))
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("_index", torch.zeros(source.shape[0], dtype=torch.long), persistent=False)
        self.register_buffer("_slots", torch.arange(1, capacity + 1), persistent=False)

    def prepare(self, ids: torch.Tensor) -> None:
        """Refresh every prompt and every token the constrained decoder may feed back."""
        if ids.device.type != "cpu" or ids.dtype != torch.long:
            raise ValueError("expected CPU token IDs")
        selected = torch.unique(torch.cat([ids.reshape(-1), self._syntax]))
        n = selected.numel()
        if n > self._slots.numel():
            raise ValueError("prompt is too long for the embedding cache")
        self.weight[1 : n + 1].copy_(self._source.index_select(0, selected))
        self._index.zero_()
        self._index.index_copy_(0, selected.to(self._index.device), self._slots[:n])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(self._index[input_ids], self.weight)
