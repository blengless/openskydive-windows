"""Shape-bounded, single-image Qwen3.5 language prefill for Holo-3.1-0.8B.

Only the language portion of the prefill is captured. Each request computes its
own positions and vision features. The caller holds the locator lock through
the final decode step because replay overwrites the previous output buffers.
"""

from __future__ import annotations

from typing import Any

import torch


def window_for(length: int) -> int | None:
    return next((w for w in (768, 1024, 1280) if 0 < length <= w), None)


class _Window:
    def __init__(self, llm: Any, width: int, hidden_size: int) -> None:
        self.llm = llm
        self.embeddings = torch.zeros((1, width, hidden_size), device="cuda", dtype=torch.bfloat16)
        self.positions = torch.zeros((3, 1, width), device="cuda", dtype=torch.long)
        self.valid = torch.zeros((1, width), device="cuda", dtype=torch.bool)
        self.causal = torch.ones((1, 1, width, width), device="cuda", dtype=torch.bool).tril_()
        self.graph: Any = None

    def _forward(self) -> Any:
        masks = {
            "full_attention": self.causal & self.valid[:, None, None, :],
            "linear_attention": self.valid,
        }
        return self.llm(
            inputs_embeds=self.embeddings, position_ids=self.positions, attention_mask=masks,
            use_cache=True, return_dict=True,
        )

    def run(self, embeddings: torch.Tensor, positions: torch.Tensor) -> Any:
        length = embeddings.shape[1]
        # Clear the entire unused prefix, including state from longer prior prompts.
        self.positions.zero_()
        self.embeddings.zero_()
        self.valid.zero_()
        self.positions[:, :, -length:].copy_(positions)
        self.embeddings[:, -length:].copy_(embeddings)
        self.valid[:, -length:].fill_(True)
        if self.graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.output = self._forward()
            self.graph = graph
        self.graph.replay()
        return self.output


class PromptGraphs:
    """Keep at most three graphs per locator, keyed only by the padded length."""

    def __init__(self, model: Any, prefix: list[int]):
        self.core = model.model
        self.image_id = model.config.image_token_id
        self.hidden_size = model.config.text_config.hidden_size
        self.prefix = torch.tensor([prefix], dtype=torch.long)
        self.windows: dict[int, _Window] = {}

    def prefill(self, inputs: Any, enc: dict[str, Any]) -> tuple[Any, int, Any] | None:
        ids = inputs["input_ids"]
        length = ids.shape[1] + self.prefix.numel()
        width = window_for(length)
        if width is None:
            return None
        types = inputs.get("mm_token_type_ids")
        mask = ids.eq(self.image_id)
        if ids.shape[0] != 1 or types is None or types.shape != ids.shape or not (types == mask).all():
            return None
        slots = torch.where(mask[0])[0]
        if slots.numel() == 0 or int(slots[-1] - slots[0]) + 1 != slots.numel():
            return None
        start = int(slots[0])
        ids = torch.cat([ids, self.prefix], dim=1)
        types = torch.cat([types, torch.zeros_like(self.prefix, dtype=types.dtype)], dim=1)
        positions, delta = self.core.get_rope_index(ids, types, image_grid_thw=inputs["image_grid_thw"])
        hidden = self.core.get_input_embeddings()(ids.to(enc["input_ids"].device))
        vision = self.core.get_image_features(
            enc["pixel_values"], enc["image_grid_thw"], return_dict=True
        ).pooler_output[0]
        if vision.shape != (slots.numel(), self.hidden_size) or positions.shape != (3, 1, length):
            raise ValueError("unexpected Holo image features or position layout")
        hidden[0, start : start + len(vision)].copy_(vision)
        if width not in self.windows:
            self.windows[width] = _Window(self.core.language_model, width, self.hidden_size)
        return self.windows[width].run(hidden, positions), length, delta.to(hidden.device)
