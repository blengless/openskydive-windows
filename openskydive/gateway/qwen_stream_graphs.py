"""Fixed-geometry Qwen3.5 graph. Exact, single-frame SDPA only."""

from typing import Any

import torch
from transformers.vision_utils import (
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)


from ..holo_prefill import _Window


class ImageGraph:
    def __init__(self, visual: Any, pixels: torch.Tensor, grid: torch.Tensor) -> None:
        self.visual = visual
        self.grid = grid.cuda()
        self.pixels = pixels.clone()
        self.key = tuple(grid.reshape(-1).tolist())
        if len(self.key) != 3 or self.key[0] != 1:
            raise ValueError("Expected one still frame")
        index, weight = get_vision_interpolation_indices_and_weights(
            self.grid, num_grid_per_side=visual.num_grid_per_side,
            mode=visual.interpolation_mode, align_corners=visual.interpolation_align_corners,
            spatial_merge_size=visual.config.spatial_merge_size,
        )
        lengths, maximum = get_vision_attention_seqlens(grid, visual.config)
        self.geometry = dict(
            interp_indices=index, interp_weights=weight,
            position_ids=get_vision_position_ids(self.grid, visual.spatial_merge_size),
            cu_seqlens=lengths.cpu(), max_seqlen=maximum,
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._forward()

    def _forward(self) -> torch.Tensor:
        return self.visual(self.pixels, grid_thw=self.grid, return_dict=True, **self.geometry).pooler_output

    def run(self, pixels: torch.Tensor) -> torch.Tensor:
        self.pixels.copy_(pixels)
        self.graph.replay()
        # The next replay overwrites the static output. Each session keeps
        # its own copy of the exact features for this observation.
        return self.output.clone()


class TokenGraphs:
    """Keep the first image geometry and two language shapes, never one per page."""

    def __init__(self, core: Any) -> None:
        self.core = core
        self.vision: ImageGraph | None = None
        self.windows: dict[int, _Window] = {}

    def encode(self, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor | None:
        if self.vision is None:
            graph = ImageGraph(self.core.visual, pixels, grid)
            eager = self.core.get_image_features(pixels, grid.cuda(), return_dict=True).pooler_output[0]
            if not torch.equal(graph.run(pixels), eager):
                raise ValueError("Unexpected graph output for this vision encoder")
            self.vision = graph
            return eager
        if self.vision.key == tuple(grid.reshape(-1).tolist()):
            return self.vision.run(pixels)
        return None

    def prefill(self, hidden: torch.Tensor, pos: torch.Tensor) -> Any:
        width = next((n for n in (256, 384, 512, 768, 1024, 1280) if hidden.shape[1] <= n), None)
        if width is None:
            return None
        if width not in self.windows:
            if len(self.windows) >= 2:
                return None
            self.windows[width] = _Window(self.core.language_model, width, hidden.shape[-1])
        return self.windows[width].run(hidden, pos)
