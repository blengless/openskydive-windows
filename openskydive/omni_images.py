"""Qwen modality helpers shared by the local runtime and training tools."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import is_dataclass, replace
from typing import Any


def omit_audio_tower(thinker: Any) -> int:
    """Omit audio weights on a freshly loaded, text-instruction-only model copy."""
    # Depending on the Transformers release the tower lives on the generation
    # wrapper or its multimodal core. Never edit the saved checkpoint/config.
    for owner in (thinker, getattr(thinker, "model", None)):
        tower = getattr(owner, "audio_tower", None)
        if tower is not None:
            size = sum(p.numel() * p.element_size() for p in tower.parameters())
            owner.audio_tower = None
            return size
    raise ValueError("expected a Qwen2.5-Omni audio tower")


def omni_image_token_id(processor: Any, config: Any) -> int:
    """Find the actual Omni image placeholder on legacy and current layouts."""
    for source, name in (
        (processor, "image_token_id"), (config, "image_token_id"), (config, "image_token_index"),
    ):
        value = getattr(source, name, None)
        if isinstance(value, int) and value >= 0:
            return value
    tokenizer = getattr(processor, "tokenizer", None)
    token = getattr(processor, "image_token", None)
    if tokenizer is not None and token:
        value = tokenizer.convert_tokens_to_ids(token)
        if isinstance(value, int) and value >= 0 and value != getattr(tokenizer, "unk_token_id", None):
            return value
    raise ValueError("Omni processor and model config do not define an image token")


def configure_image_pixels(processor: Any, max_pixels: int) -> None:
    """Apply the Qwen pixel budget to both current and legacy processor layouts."""
    if max_pixels == 0:
        return
    image = getattr(processor, "image_processor", None)
    if max_pixels < 0 or image is None:
        raise ValueError("an image processor and a positive max_pixels are required")
    size = getattr(image, "size", None)
    minimum = size.get("shortest_edge") if isinstance(size, Mapping) else getattr(size, "shortest_edge", None)
    if max_pixels < (minimum or getattr(image, "min_pixels", None) or 1):
        raise ValueError("max_pixels is below the image processor's minimum pixel budget")

    # Recent Transformers reads size.longest_edge during resize. Setting a
    # new max_pixels attribute alone may only take effect after save/reload.
    configured = False
    if isinstance(size, Mapping) and "longest_edge" in size:
        image.size = {**size, "longest_edge": max_pixels}
        configured = True
    elif getattr(size, "longest_edge", None) is not None:
        if is_dataclass(size):
            image.size = replace(size, longest_edge=max_pixels)
        else:
            updated = copy(size)
            updated.longest_edge = max_pixels
            image.size = updated
        configured = True
    if hasattr(image, "max_pixels"):
        image.max_pixels = max_pixels
        configured = True
    if not configured:
        raise ValueError(f"unsupported Qwen image processor layout: {type(image).__name__}")


def image_grid_info(processor: Any, inputs: Any) -> dict[str, Any]:
    """Read actual image sizes from the encoded grid, preserving previous/current order."""
    grid = inputs.get("image_grid_thw")
    if grid is None:
        return {}
    image = processor.image_processor
    patch = int(image.patch_size)
    merge = int(image.merge_size)
    rows = grid.tolist() if hasattr(grid, "tolist") else grid
    return {
        "grid_thw": rows,
        "sizes_wh": [[w * patch, h * patch] for _, h, w in rows],
        "visual_tokens": [t * h * w // (merge * merge) for t, h, w in rows],
    }
