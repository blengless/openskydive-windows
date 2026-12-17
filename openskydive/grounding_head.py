"""Region-classification + intra-cell continuous offset grounding head.

Adapted from the audit prototype (``audit/grounding_head.py``) to run on real
Qwen2.5-Omni Thinker hidden states.  The head receives the final prompt token
hidden state as a query and the current-frame visual token hidden states as
keys, outputs a probability over visual grid cells plus a continuous 2-D offset
inside the winning cell.  This preserves sub-cell precision (the audit notes
that grid-center-only selection is geometrically capped at 37/120 on the
stratified GroundCUA set at 262K pixels while continuous coordinates can hit
120/120).

Coordinates are normalized xyxy/xy in [0, 1] relative to the full image frame.
Use ``decode`` + ``rec`` frame size to convert to pixels exactly once.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def current_frame(hidden: torch.Tensor, input_ids: torch.Tensor, grid_thw: Any, image_id: int, merge_size: int):
    """Extract query vector and current-frame visual patch hidden states.

    Supports a single unpadded example with still images (previous frames may
    precede the current frame; the latest image grid is scored).  Hidden states
    must correspond to the prompt only (no answer tokens).
    """
    if hidden.ndim != 3 or hidden.size(0) != 1 or hidden.shape[:2] != input_ids.shape:
        raise ValueError("expected one unpadded prompt with matching token and hidden state counts")
    sizes = grid_thw.tolist() if torch.is_tensor(grid_thw) else list(grid_thw)
    if not sizes or any(t != 1 or min(h, w) <= 0 or h % merge_size or w % merge_size for t, h, w in sizes):
        raise ValueError("expected still-image grids divisible by the merge factor")
    _, h, w = sizes[-1]
    rows, cols = h // merge_size, w // merge_size
    indexes = torch.where(input_ids[0] == image_id)[0]
    if indexes.numel() != sum(h * w // merge_size**2 for _, h, w in sizes):
        raise ValueError("image placeholder count disagrees with processor grid")
    if indexes[-1] >= input_ids.size(1) - 1:
        raise ValueError("expected prompt token after the image")
    return (
        hidden[:, -1],
        hidden.index_select(1, indexes[-rows * cols :]),
        (rows, cols),
    )


def post_image_tokens(
    hidden: torch.Tensor,
    input_ids: torch.Tensor,
    image_id: int,
    *,
    max_tokens: int = 96,
) -> torch.Tensor:
    """Return hidden states of up to ``max_tokens`` non-image prompt tokens after the latest image.

    The instruction and generation-prompt suffix follow the latest screenshot
    placeholders in the compact prompt, so these states carry token-level
    instruction information for a grounding head without moving the whole
    system prompt into the feature cache.
    """
    if hidden.ndim != 3 or hidden.size(0) != 1 or hidden.shape[:2] != input_ids.shape:
        raise ValueError("expected one unpadded prompt with matching token and hidden state counts")
    indexes = torch.where(input_ids[0] == image_id)[0]
    if indexes.numel() == 0:
        raise ValueError("prompt has no image placeholder")
    last = int(indexes[-1])
    positions = torch.arange(input_ids.size(1), device=input_ids.device)
    keep = ((positions > last) & (input_ids[0] != image_id))
    keep_idx = torch.where(keep)[0]
    if keep_idx.numel() == 0:
        raise ValueError("prompt has no tokens after the latest image")
    if max_tokens and keep_idx.numel() > int(max_tokens):
        keep_idx = keep_idx[-int(max_tokens):]
    return hidden.index_select(1, keep_idx)


def _vision_core(thinker: Any) -> Any:
    # On some releases .model is the text decoder and accepts unused pixel
    # arguments via **kwargs. Only descend into an actual multimodal model.
    nested = getattr(thinker, "model", None)
    return nested if callable(getattr(nested, "get_image_features", None)) else thinker


def prepare_grounding_backbone(thinker: Any, *, include_audio: bool = True) -> Any:
    """Consume a private, freshly loaded Thinker for feature extraction only.

    The returned module cannot generate text. Never use a shared planner here.
    Newer releases provide a multimodal backbone without a vocabulary head.
    Older Thinkers fuse the image in the generation wrapper, so keep that
    wrapper and replace its output projection before moving it to GPU.
    A caller with exclusively text instructions can also omit the audio tower.
    """
    core = _vision_core(thinker)
    if not include_audio and getattr(core, "audio_tower", None) is not None:
        from .omni_images import omit_audio_tower

        omit_audio_tower(core)
    if core is thinker and isinstance(getattr(core, "lm_head", None), nn.Linear):
        core.lm_head = nn.Identity()
    return core.eval()


def _prompt_forward(base: Any, *, return_hidden_states: bool = False, **kwargs: Any) -> tuple[Any, torch.Tensor]:
    direct = isinstance(getattr(base, "lm_head", None), nn.Identity)
    want_hidden = bool(return_hidden_states or not direct)
    out = base(**kwargs, return_dict=True, output_hidden_states=want_hidden)
    hidden_states = getattr(out, "hidden_states", None)
    if hidden_states:
        hidden = hidden_states[-1]
    else:
        hidden = out.logits
    return out, hidden


def extract_prompt_features(
    thinker: Any,
    enc: dict[str, Any],
    *,
    image_id: int,
    merge_size: int,
    text_max_tokens: int = 96,
    use_prefix_cache: bool = True,
    image_key: str | None = None,
    prefix_state: dict[str, Any] | None = None,
    patch_layers: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int], torch.Tensor]:
    """Extract the query, current-frame patches, grid shape and instruction tokens.

    Only split the prompt when a caller supplies a reusable state and frame
    identity. The key must identify the processed image. Check the actual
    prefix tokens too, since the same frame can have a different system prompt.

    ``patch_layers`` selects which hidden-state layers to concatenate into the
    visual patch features (e.g. ``[-1, -13]`` for last + 2/3-depth features).
    The default is the last layer only, preserving existing checkpoints.
    """
    base = _vision_core(thinker)
    layers = [int(v) for v in patch_layers] if patch_layers else [-1]
    if not layers:
        raise ValueError("patch_layers must not be empty")
    ids = enc["input_ids"]
    grid = enc.get("image_grid_thw")
    mask = enc.get("attention_mask")
    if ids.ndim != 2 or ids.size(0) != 1 or (mask is not None and not mask.all()):
        raise ValueError("expected one unpadded prompt")
    if grid is None or enc.get("pixel_values") is None:
        raise ValueError("grounding features require a screenshot and its grid")

    def _select_patches(hidden_states: Any, hidden: torch.Tensor, indexes: torch.Tensor,
                        rows: int, cols: int) -> torch.Tensor | None:
        if layers == [-1]:
            return hidden.index_select(1, indexes[-rows * cols:])
        if hidden_states is None:
            return None
        parts = []
        for layer in layers:
            try:
                layer_hidden = hidden_states[layer]
            except (IndexError, TypeError):
                return None
            parts.append(layer_hidden.index_select(1, indexes[-rows * cols:]))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def full():
        out, hidden = _prompt_forward(
            base, return_hidden_states=(layers != [-1]), **enc, use_cache=False
        )
        query, patches, shape = current_frame(hidden, ids, grid, image_id, merge_size)
        if layers != [-1]:
            hidden_states = getattr(out, "hidden_states", None)
            if hidden_states is None:
                raise ValueError("backbone did not return hidden states for multilayer patches")
            parts = []
            for layer in layers:
                try:
                    layer_hidden = hidden_states[layer]
                except (IndexError, TypeError) as exc:
                    raise ValueError(f"hidden layer {layer} out of range") from exc
                _, layer_patches, layer_shape = current_frame(layer_hidden, ids, grid, image_id, merge_size)
                if layer_shape != shape:
                    raise ValueError("patch layers returned different grid shapes")
                parts.append(layer_patches)
            patches = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        text = post_image_tokens(hidden, ids, image_id, max_tokens=int(text_max_tokens))
        return query, patches, shape, text

    if (
        not use_prefix_cache or prefix_state is None or image_key is None
        or not callable(getattr(base, "get_rope_index", None)) or len(grid) != 1
        or enc.get("input_features") is not None or enc.get("pixel_values_videos") is not None
    ):
        return full()

    sizes = grid.tolist()
    frames, height, width = sizes[0]
    if frames != 1 or min(height, width) <= 0 or height % merge_size or width % merge_size:
        return full()
    shape = height // merge_size, width // merge_size
    rows, cols = shape
    indexes = torch.where(ids[0] == image_id)[0]
    if indexes.numel() != rows * cols:
        raise ValueError("image placeholder count disagrees with processor grid")
    prefix_len = int(indexes[-1]) + 1
    if prefix_len >= ids.size(1):
        raise ValueError("expected prompt token after the image")

    mask = torch.ones_like(ids) if mask is None else mask
    positions, _ = base.get_rope_index(ids, grid, None, mask, False, None, None)
    prefix_ids = ids[:, :prefix_len]
    key = (id(base), str(image_key), shape, ids.device, tuple(layers))
    entry = prefix_state.get("entry")
    if entry is None or entry.get("key") != key or not torch.equal(entry["ids"], prefix_ids):
        prefix_state.clear()
        prefix, hidden = _prompt_forward(
            base, return_hidden_states=(layers != [-1]), input_ids=prefix_ids,
            attention_mask=mask[:, :prefix_len], position_ids=positions[:, :, :prefix_len],
            pixel_values=enc["pixel_values"], image_grid_thw=grid, use_cache=True,
        )
        # Both cache APIs occur within Transformers 5.x. Follow the actual
        # return field so the older decoder never silently drops the prefix.
        arg = "cache" if getattr(prefix, "cache", None) is not None else "past_key_values"
        cache = getattr(prefix, arg, None)
        if cache is None:
            return full()
        patches = _select_patches(getattr(prefix, "hidden_states", None), hidden, indexes, rows, cols)
        if patches is None:
            return full()
        entry = {
            "key": key, "ids": prefix_ids.clone(), "patches": patches,
            "cache": cache, "arg": arg,
        }
        prefix_state["entry"] = entry
        del prefix, hidden

    # The decoder may append suffix states to its input cache. Isolate each
    # instruction, and give it the attention mask for the whole sequence.
    _, hidden = _prompt_forward(
        base, input_ids=ids[:, prefix_len:], attention_mask=mask,
        position_ids=positions[:, :, prefix_len:], use_cache=False,
        **{entry["arg"]: deepcopy(entry["cache"])},
    )
    text = hidden[:, -int(text_max_tokens):] if text_max_tokens else hidden
    return hidden[:, -1], entry["patches"], shape, text

def cells(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij"
    )
    return torch.stack((x, y), -1).reshape(-1, 2).float()


def box_targets(boxes: torch.Tensor, shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft target mass per overlapping cell and the center of each intersection."""
    rows, cols = shape
    if (
        boxes.ndim != 2
        or boxes.size(1) != 4
        or not torch.isfinite(boxes).all()
        or boxes.min() < 0
        or boxes.max() > 1
        or (boxes[:, 2:] <= boxes[:, :2]).any()
    ):
        raise ValueError("boxes must have positive area and normalized xyxy coordinates")
    origin = cells(rows, cols, boxes.device)
    scale = origin.new_tensor([cols, rows])
    lo = (boxes[:, None, :2].float() * scale - origin).clamp(0, 1)
    hi = (boxes[:, None, 2:].float() * scale - origin).clamp(0, 1)
    area = (hi - lo).prod(-1)
    if (area.sum(-1) <= 0).any():
        raise ValueError("box too small for the grid precision")
    return area / area.sum(-1, keepdim=True), 0.5 * (lo + hi)


class GroundingHead(nn.Module):
    """Query/key region classifier with per-cell continuous intra-cell offset."""

    def __init__(self, hidden_size: int, latent: int = 128, dropout: float = 0.0,
                 patch_hidden_size: int | None = None):
        super().__init__()
        patch_dim = int(patch_hidden_size or hidden_size)
        self.query = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, latent, bias=False),
        )
        self.key = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, latent, bias=False),
        )
        self.local = nn.Sequential(
            nn.Linear(2 * latent, latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent, 2),
        )

    def forward(
        self,
        query: torch.Tensor,
        patches: torch.Tensor,
        shape: tuple[int, int] | None = None,
        *,
        text: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.query(query).unsqueeze(1)
        k = self.key(patches)
        logits = (q * k).sum(-1) / math.sqrt(k.size(-1))
        offsets = self.local(torch.cat((k, q.expand_as(k)), -1)).sigmoid()
        return logits, offsets


def cell_position_features(shape: tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized cell-center xy features in [-1, 1] for every visual cell."""
    rows, cols = shape
    origin = cells(rows, cols, device)
    centers = (origin + 0.5) / torch.tensor([cols, rows], device=device, dtype=torch.float32)
    return (centers * 2.0 - 1.0).to(dtype)


class GroundingHeadV2(nn.Module):
    """Position-aware multi-head query/key region classifier + offset head.

    Differences from the audit prototype: multiple query/key heads, explicit
    normalized cell-center position embeddings, and an offset MLP conditioned on
    key, query, and cell position.
    """

    def __init__(self, hidden_size: int, latent: int = 128, heads: int = 4, dropout: float = 0.0,
                 patch_hidden_size: int | None = None):
        super().__init__()
        self.heads = max(1, int(heads))
        self.latent = int(latent)
        patch_dim = int(patch_hidden_size or hidden_size)
        self.query = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, self.heads * self.latent, bias=False),
        )
        self.key = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, self.heads * self.latent, bias=False),
        )
        self.pos = nn.Sequential(
            nn.Linear(2, self.latent),
            nn.GELU(),
            nn.Linear(self.latent, self.latent),
        )
        self.local = nn.Sequential(
            nn.Linear(3 * self.latent, self.latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.latent, 2),
        )

    def forward(
        self,
        query: torch.Tensor,
        patches: torch.Tensor,
        shape: tuple[int, int] | None = None,
        *,
        text: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if shape is None:
            raise ValueError("GroundingHeadV2 requires the visual grid shape")
        rows, cols = shape
        bsz, n, _ = patches.shape
        if n != rows * cols:
            raise ValueError("patch count does not match grid shape")
        qh = self.query(query).view(bsz, self.heads, self.latent)
        kh = self.key(patches).view(bsz, n, self.heads, self.latent).permute(0, 2, 1, 3)
        pos = self.pos(cell_position_features(shape, patches.device, kh.dtype))
        kh = kh + pos.unsqueeze(0).unsqueeze(0)
        logits = (qh.unsqueeze(2) * kh).sum(-1) / math.sqrt(float(self.latent))
        logits = logits.mean(1)
        kmean = kh.mean(1)
        qmean = qh.mean(1).unsqueeze(1).expand_as(kmean)
        pos_b = pos.unsqueeze(0).expand(bsz, -1, -1)
        offsets = self.local(torch.cat((kmean, qmean, pos_b), -1)).sigmoid()
        return logits, offsets


class GroundingHeadV3(nn.Module):
    """V2 with nonlinear query/key encoders and spatial context mixing.

    The key encoder is a two-layer MLP per head and a depthwise 3x3 convolution
    over the visual grid mixes neighbouring cells before query/key scoring.  The
    spatial conv lets the head use local layout context (edge alignment, control
    groupings) instead of scoring each merged patch independently.
    """

    def __init__(self, hidden_size: int, latent: int = 128, heads: int = 8, dropout: float = 0.0,
                 patch_hidden_size: int | None = None):
        super().__init__()
        self.heads = max(1, int(heads))
        self.latent = int(latent)
        width = self.heads * self.latent
        patch_dim = int(patch_hidden_size or hidden_size)
        self.query = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width, bias=False),
        )
        self.key = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width, bias=False),
        )
        self.pos = nn.Sequential(
            nn.Linear(2, self.latent),
            nn.GELU(),
            nn.Linear(self.latent, self.latent),
        )
        self.context = nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width)
        self.local = nn.Sequential(
            nn.Linear(3 * self.latent, self.latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.latent, self.latent),
            nn.GELU(),
            nn.Linear(self.latent, 2),
        )

    def forward(
        self,
        query: torch.Tensor,
        patches: torch.Tensor,
        shape: tuple[int, int] | None = None,
        *,
        text: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if shape is None:
            raise ValueError("GroundingHeadV3 requires the visual grid shape")
        rows, cols = shape
        bsz, n, _ = patches.shape
        if n != rows * cols:
            raise ValueError("patch count does not match grid shape")
        width = self.heads * self.latent
        q_flat = self.query(query)
        k_flat = self.key(patches)
        grid = k_flat.view(bsz, rows, cols, width).permute(0, 3, 1, 2)
        k_flat = k_flat + self.context(grid).permute(0, 2, 3, 1).reshape(bsz, n, width)
        qh = q_flat.view(bsz, self.heads, self.latent)
        kh = k_flat.view(bsz, n, self.heads, self.latent).permute(0, 2, 1, 3)
        pos = self.pos(cell_position_features(shape, patches.device, kh.dtype))
        kh = kh + pos.unsqueeze(0).unsqueeze(0)
        logits = (qh.unsqueeze(2) * kh).sum(-1) / math.sqrt(float(self.latent))
        logits = logits.mean(1)
        kmean = kh.mean(1)
        qmean = qh.mean(1).unsqueeze(1).expand_as(kmean)
        pos_b = pos.unsqueeze(0).expand(bsz, -1, -1)
        offsets = self.local(torch.cat((kmean, qmean, pos_b), -1)).sigmoid()
        return logits, offsets


class GroundingHeadV4(nn.Module):
    """Spatial-context head with instruction-token attention pooling.

    Beyond V3's visual-grid context mixing, the head encodes the post-image
    prompt token states (instruction + suffix) and pools them with the base
    query as attention query.  The pooled instruction vector is added to the
    query before scoring visual cells and inside the offset MLP.  When no text
    tokens are provided it falls back to V3 behaviour.
    """

    def __init__(self, hidden_size: int, latent: int = 128, heads: int = 8, dropout: float = 0.0,
                 patch_hidden_size: int | None = None):
        super().__init__()
        self.heads = max(1, int(heads))
        self.latent = int(latent)
        width = self.heads * self.latent
        patch_dim = int(patch_hidden_size or hidden_size)
        self.query = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width, bias=False),
        )
        self.text = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width, bias=False),
        )
        self.text_mix = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, width, bias=False),
        )
        self.key = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width, bias=False),
        )
        self.pos = nn.Sequential(
            nn.Linear(2, self.latent),
            nn.GELU(),
            nn.Linear(self.latent, self.latent),
        )
        self.context = nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width)
        self.local = nn.Sequential(
            nn.Linear(3 * self.latent, self.latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.latent, self.latent),
            nn.GELU(),
            nn.Linear(self.latent, 2),
        )

    def forward(
        self,
        query: torch.Tensor,
        patches: torch.Tensor,
        shape: tuple[int, int] | None = None,
        *,
        text: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if shape is None:
            raise ValueError("GroundingHeadV4 requires the visual grid shape")
        rows, cols = shape
        bsz, n, _ = patches.shape
        if n != rows * cols:
            raise ValueError("patch count does not match grid shape")
        width = self.heads * self.latent
        q_flat = self.query(query)
        if text is not None:
            if text.ndim != 3 or text.size(0) != bsz or text.size(-1) != query.size(-1):
                raise ValueError("text must have shape (batch, tokens, hidden_size)")
            t_feat = self.text(text)
            att_logits = (t_feat * q_flat.unsqueeze(1)).sum(-1) / math.sqrt(float(width))
            if text_mask is not None:
                if text_mask.shape != t_feat.shape[:2]:
                    raise ValueError("text_mask must match text token dimensions")
                att_logits = att_logits.masked_fill(~text_mask.bool(), float("-inf"))
            weights = att_logits.softmax(-1)
            weights = torch.nan_to_num(weights, nan=0.0)
            pooled = (weights.unsqueeze(-1) * t_feat).sum(1)
            q_flat = q_flat + self.text_mix(pooled)
        k_flat = self.key(patches)
        grid = k_flat.view(bsz, rows, cols, width).permute(0, 3, 1, 2)
        k_flat = k_flat + self.context(grid).permute(0, 2, 3, 1).reshape(bsz, n, width)
        qh = q_flat.view(bsz, self.heads, self.latent)
        kh = k_flat.view(bsz, n, self.heads, self.latent).permute(0, 2, 1, 3)
        pos = self.pos(cell_position_features(shape, patches.device, kh.dtype))
        kh = kh + pos.unsqueeze(0).unsqueeze(0)
        logits = (qh.unsqueeze(2) * kh).sum(-1) / math.sqrt(float(self.latent))
        logits = logits.mean(1)
        kmean = kh.mean(1)
        qmean = qh.mean(1).unsqueeze(1).expand_as(kmean)
        pos_b = pos.unsqueeze(0).expand(bsz, -1, -1)
        offsets = self.local(torch.cat((kmean, qmean, pos_b), -1)).sigmoid()
        return logits, offsets


class GroundingHeadV5(GroundingHeadV4):
    """V4 plus token-level query/cell matching.

    Instruction tokens are both attention-pooled into the base query (V4) and
    matched individually against every visual cell via a max over token
    similarities.  This preserves specific label wording instead of forcing all
    instruction semantics through one pooled vector.
    """

    def forward(
        self,
        query: torch.Tensor,
        patches: torch.Tensor,
        shape: tuple[int, int] | None = None,
        *,
        text: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if shape is None:
            raise ValueError("GroundingHeadV5 requires the visual grid shape")
        rows, cols = shape
        bsz, n, _ = patches.shape
        if n != rows * cols:
            raise ValueError("patch count does not match grid shape")
        width = self.heads * self.latent
        q_flat = self.query(query)
        t_feat = None
        mask = None
        if text is not None:
            if text.ndim != 3 or text.size(0) != bsz or text.size(-1) != query.size(-1):
                raise ValueError("text must have shape (batch, tokens, hidden_size)")
            t_feat = self.text(text)
            if text_mask is None:
                mask = torch.ones(t_feat.shape[:2], dtype=torch.bool, device=t_feat.device)
            else:
                if text_mask.shape != t_feat.shape[:2]:
                    raise ValueError("text_mask must match text token dimensions")
                mask = text_mask.bool()
            att_logits = (t_feat * q_flat.unsqueeze(1)).sum(-1) / math.sqrt(float(width))
            att_logits = att_logits.masked_fill(~mask, float("-inf"))
            weights = torch.nan_to_num(att_logits.softmax(-1), nan=0.0)
            pooled = (weights.unsqueeze(-1) * t_feat).sum(1)
            q_flat = q_flat + self.text_mix(pooled)
        k_flat = self.key(patches)
        grid = k_flat.view(bsz, rows, cols, width).permute(0, 3, 1, 2)
        k_flat = k_flat + self.context(grid).permute(0, 2, 3, 1).reshape(bsz, n, width)
        qh = q_flat.view(bsz, self.heads, self.latent)
        kh = k_flat.view(bsz, n, self.heads, self.latent).permute(0, 2, 1, 3)
        pos = self.pos(cell_position_features(shape, patches.device, kh.dtype))
        kh = kh + pos.unsqueeze(0).unsqueeze(0)
        logits_pool = (qh.unsqueeze(2) * kh).sum(-1) / math.sqrt(float(self.latent))
        logits_pool = logits_pool.mean(1)
        logits = logits_pool
        if t_feat is not None:
            th = t_feat.view(bsz, t_feat.size(1), self.heads, self.latent).permute(0, 2, 1, 3)
            sim = torch.einsum("bhtd,bhnd->bhtn", th, kh) / math.sqrt(float(self.latent))
            sim = sim.masked_fill(~mask[:, None, :, None], -1e4)
            logits_tok = sim.max(dim=2).values.mean(1)
            logits = 0.5 * (logits_pool + logits_tok)
            del th, sim
        kmean = kh.mean(1)
        qmean = qh.mean(1).unsqueeze(1).expand_as(kmean)
        pos_b = pos.unsqueeze(0).expand(bsz, -1, -1)
        offsets = self.local(torch.cat((kmean, qmean, pos_b), -1)).sigmoid()
        return logits, offsets


class GroundingHeadEnsemble(nn.Module):
    """Equal-weight probability ensemble over heads sharing one backbone forward.

    Args:
        heads_with_layers: list of ``(head, patch_layers)`` where each head's
            input patches are the concatenation of the hidden layers named in
            its layer list (in that order).
        union_layers: ordered list of hidden layers provided in the incoming
            concatenated patch tensor (one ``hidden_size`` block per layer).
        hidden_size: query / text hidden size (also each layer block width).
    """

    def __init__(self, heads_with_layers: list[tuple[nn.Module, list[int]]],
                 union_layers: list[int], hidden_size: int):
        super().__init__()
        if not heads_with_layers:
            raise ValueError("ensemble requires at least one head")
        self.heads = nn.ModuleList([head for head, _ in heads_with_layers])
        self.head_layers = [[int(v) for v in layers] for _, layers in heads_with_layers]
        self.union_layers = [int(v) for v in union_layers]
        if len(set(self.union_layers)) != len(self.union_layers):
            raise ValueError("union_layers contains duplicates")
        for layers in self.head_layers:
            if not layers or any(layer not in self.union_layers for layer in layers):
                raise ValueError(f"head layers {layers} are not a subset of union layers {self.union_layers}")
        self.block = int(hidden_size)

    def forward(
        self,
        query: torch.Tensor,
        patches: torch.Tensor,
        shape: tuple[int, int] | None = None,
        *,
        text: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if shape is None:
            raise ValueError("GroundingHeadEnsemble requires the visual grid shape")
        expected = self.block * len(self.union_layers)
        if patches.size(-1) != expected:
            raise ValueError(f"expected concatenated patch width {expected}, got {patches.size(-1)}")
        blocks = {
            layer: patches[..., idx * self.block:(idx + 1) * self.block]
            for idx, layer in enumerate(self.union_layers)
        }
        total_probs = None
        weighted_offsets = None
        for head, layers in zip(self.heads, self.head_layers):
            parts = [blocks[layer] for layer in layers]
            head_patches = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
            logits, offsets = head(query, head_patches, shape, text=text, text_mask=text_mask)
            probs = logits.float().softmax(-1)
            term = probs.unsqueeze(-1) * offsets.float()
            total_probs = probs if total_probs is None else total_probs + probs
            weighted_offsets = term if weighted_offsets is None else weighted_offsets + term
        count = max(1, len(self.heads))
        mean_probs = total_probs / count
        offsets = weighted_offsets / total_probs.clamp_min(1e-9).unsqueeze(-1)
        return mean_probs.clamp_min(1e-9).log(), offsets


def build_ensemble_from_checkpoints(checkpoints: list[dict[str, Any]], device: Any = None):
    """Construct ``GroundingHeadEnsemble`` from loaded checkpoint dictionaries.

    Returns ``(ensemble, union_layers, first_checkpoint)``.  All checkpoints
    must share the same hidden size and image pixel budget.
    """
    if not checkpoints:
        raise ValueError("no checkpoints")
    heads_with_layers = []
    union_layers: list[int] = []
    hidden_size = None
    max_pixels = None
    for ckpt in checkpoints:
        hidden = int(ckpt["hidden_size"])
        if hidden_size is None:
            hidden_size = hidden
        elif hidden != hidden_size:
            raise ValueError("ensemble checkpoints must share hidden_size")
        layers = [int(v) for v in (ckpt.get("patch_layers") or [-1])]
        patch_dim = int(ckpt.get("patch_hidden_size") or hidden * len(layers))
        if patch_dim != hidden * len(layers):
            raise ValueError("checkpoint patch_hidden_size does not match patch_layers")
        pixels = int(ckpt.get("image_max_pixels", 262144))
        if max_pixels is None:
            max_pixels = pixels
        elif pixels != max_pixels:
            raise ValueError("ensemble checkpoints must share image_max_pixels")
        head = make_head(
            str(ckpt.get("arch", "v1")), hidden, latent=int(ckpt.get("latent", 128)),
            heads=int(ckpt.get("heads", 4)), dropout=float(ckpt.get("dropout", 0.0)),
            patch_hidden_size=patch_dim,
        )
        head.load_state_dict(ckpt["state_dict"])
        head.eval()
        if device is not None:
            head.to(device)
        for layer in layers:
            if layer not in union_layers:
                union_layers.append(layer)
        heads_with_layers.append((head, layers))
    ensemble = GroundingHeadEnsemble(heads_with_layers, union_layers, int(hidden_size or 0))
    if device is not None:
        ensemble.to(device)
    ensemble.eval()
    return ensemble, union_layers, checkpoints[0]


def make_head(arch: str, hidden_size: int, latent: int = 128, heads: int = 4, dropout: float = 0.0,
              patch_hidden_size: int | None = None) -> nn.Module:
    if arch == "v5":
        return GroundingHeadV5(hidden_size, latent=latent, heads=heads, dropout=dropout,
                               patch_hidden_size=patch_hidden_size)
    if arch == "v4":
        return GroundingHeadV4(hidden_size, latent=latent, heads=heads, dropout=dropout,
                               patch_hidden_size=patch_hidden_size)
    if arch == "v3":
        return GroundingHeadV3(hidden_size, latent=latent, heads=heads, dropout=dropout,
                               patch_hidden_size=patch_hidden_size)
    if arch == "v2":
        return GroundingHeadV2(hidden_size, latent=latent, heads=heads, dropout=dropout,
                               patch_hidden_size=patch_hidden_size)
    if arch != "v1":
        raise ValueError(f"unsupported grounding head architecture: {arch!r}")
    return GroundingHead(hidden_size, latent=latent, dropout=dropout, patch_hidden_size=patch_hidden_size)


def spatial_loss(
    logits: torch.Tensor,
    offsets: torch.Tensor,
    boxes: torch.Tensor,
    shape: tuple[int, int],
) -> torch.Tensor:
    """Area-weighted region classification loss + offset Smooth-L1 loss."""
    mass, target = box_targets(boxes, shape)
    location = -(mass * logits.float().log_softmax(-1)).sum(-1)
    error = F.smooth_l1_loss(offsets.float(), target, reduction="none").sum(-1)
    return (location + (mass * error).sum(-1)).mean()


def decode(logits: torch.Tensor, offsets: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Decode continuous normalized xy points in [0, 1] from logits/offsets."""
    rows, cols = shape
    index = logits.argmax(-1)
    origin = cells(rows, cols, logits.device)[index]
    point = origin + offsets[torch.arange(index.numel(), device=logits.device), index]
    return point / point.new_tensor([cols, rows])


def bbox_to_normalized(bbox: Any, width: int, height: int) -> list[float]:
    """Convert pixel xyxy bbox into normalized [0, 1] xyxy."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"invalid bbox {bbox!r}")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("bbox coordinates must be finite")
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    out = [max(0.0, min(1.0, x1 / width)), max(0.0, min(1.0, y1 / height)),
           max(0.0, min(1.0, x2 / width)), max(0.0, min(1.0, y2 / height))]
    if out[2] <= out[0] or out[3] <= out[1]:
        raise ValueError(f"degenerate bbox after normalization: {bbox!r}")
    return out


def point_hit(point_norm: torch.Tensor, bbox_px: list[float], screen_size: tuple[int, int], *,
              margin_px: float = 4.0, center_tol_px: float = 24.0) -> dict[str, Any]:
    """Evaluate a normalized predicted point against a pixel bbox."""
    x = float(point_norm[0]) * float(screen_size[0])
    y = float(point_norm[1]) * float(screen_size[1])
    x1, y1, x2, y2 = (float(v) for v in bbox_px)
    bbox_hit = (x1 - margin_px) <= x <= (x2 + margin_px) and (y1 - margin_px) <= y <= (y2 + margin_px)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    center_err = math.hypot(x - cx, y - cy)
    return {
        "x": round(x, 2),
        "y": round(y, 2),
        "bbox_hit": bool(bbox_hit),
        "center_err_px": round(center_err, 2),
        "center_hit": bool(center_err <= center_tol_px),
    }
