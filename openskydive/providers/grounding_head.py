"""Optional local visual-grounding provider backed by an intra-cell offset head.

The provider freezes a Qwen2.5-Omni Thinker backbone, extracts the final prompt
hidden state and current-frame visual patch states, and decodes a continuous
normalized click point with a trained ``GroundingHead``.  It is intended as an
independent single-click locator (not a full action planner); sensitive actions
still pass through the normal OpenSkydive safety layer.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

from ..actions import ParsedPlan
from ..compact import SYSTEM_PROMPT_COMPACT
from ..omni_images import configure_image_pixels, omni_image_token_id
from .base import PlanContext, Provider, ProviderError, Usage, model_frame_size_for_context


class GroundingHeadProvider(Provider):
    name = "grounding-head"
    streaming = False

    def __init__(
        self,
        *,
        model_path: str = "training/cache/Qwen2.5-Omni-3B",
        head_path: str,
        image_max_pixels: int | None = None,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.model_path = str(model_path)
        self.head_path = str(head_path)
        self.image_max_pixels = int(image_max_pixels) if image_max_pixels is not None else None
        self.device_name = device
        self._loaded = False
        self._torch: Any = None
        self._processor: Any = None
        self._model: Any = None
        self._head: Any = None
        self._device: Any = None
        self._merge_size: int = 2
        self._image_id: int = 151655
        self._patch_layers: list[int] | None = None

    def _load(self) -> None:
        if self._loaded:
            return
        try:
            import torch
            from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
            from ..grounding_head import make_head, prepare_grounding_backbone
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                f"grounding-head provider requires torch/transformers: {exc}",
                hint="Run inside the training environment or install torch + transformers + peft.",
            ) from exc
        head_paths = [Path(part.strip()) for part in str(self.head_path).split(",") if part.strip()]
        if not head_paths:
            raise ProviderError("grounding head checkpoint path is empty")
        for head_path in head_paths:
            if not head_path.exists():
                raise ProviderError(f"grounding head checkpoint not found: {head_path}")
        ckpts = [torch.load(path, map_location="cpu", weights_only=True) for path in head_paths]
        ckpt = ckpts[0]
        self._torch = torch
        self._device = torch.device(self.device_name if torch.cuda.is_available() else "cpu")
        max_pixels = int(self.image_max_pixels if self.image_max_pixels is not None
                         else ckpt.get("image_max_pixels", 262144))
        self.image_max_pixels = max_pixels
        self._processor = Qwen2_5OmniProcessor.from_pretrained(self.model_path)
        configure_image_pixels(self._processor, max_pixels)
        thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        # locate() always builds a text and screenshot prompt.
        self._model = prepare_grounding_backbone(thinker, include_audio=False).to(self._device)
        del thinker
        if len(ckpts) == 1:
            self._head = make_head(
                str(ckpt.get("arch", "v1")),
                int(ckpt["hidden_size"]),
                latent=int(ckpt.get("latent", 128)),
                heads=int(ckpt.get("heads", 4)),
                dropout=float(ckpt.get("dropout", 0.0)),
                patch_hidden_size=ckpt.get("patch_hidden_size"),
            ).to(self._device)
            self._head.load_state_dict(ckpt["state_dict"])
            self._head.eval()
            self._patch_layers = ckpt.get("patch_layers")
        else:
            from ..grounding_head import build_ensemble_from_checkpoints
            self._head, self._patch_layers, _ = build_ensemble_from_checkpoints(ckpts, device=self._device)
        self._merge_size = int(self._model.config.vision_config.spatial_merge_size)
        self._image_id = omni_image_token_id(self._processor, self._model.config)
        self._loaded = True

    def locate(self, ctx: PlanContext) -> tuple[float, float, tuple[int, int]]:
        """Return normalized (x, y) in model frame and the model frame size."""
        self._load()
        from ..grounding_head import decode, extract_prompt_features

        torch = self._torch
        mw, mh = model_frame_size_for_context(ctx)
        image = ctx.screen.convert("RGB")
        if image.size != (mw, mh):
            image = image.resize((mw, mh))
        task_text = (ctx.task or "").strip()
        user = (
            f"Task: {task_text}\nScreen size: {mw}x{mh} pixels.\n"
            "What is the next action? Reply with one compact command line only."
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_COMPACT}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": user}]},
        ]
        enc = self._processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        enc.pop("token_type_ids", None)
        enc = {k: (v.to(self._device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        for k, v in list(enc.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                enc[k] = v.to(torch.bfloat16)
        with torch.inference_mode():
            query, patches, shape, text = extract_prompt_features(
                self._model, enc, image_id=self._image_id, merge_size=self._merge_size,
                patch_layers=getattr(self, "_patch_layers", None),
            )
            head_kwargs = {"text": text.to(torch.float32)} if (
                hasattr(self._head, "text_mix") or hasattr(self._head, "head_layers")
            ) else {}
            logits, offsets = self._head(query.to(torch.float32), patches.to(torch.float32), shape, **head_kwargs)
            point = decode(logits, offsets, shape)[0]
        tokens = int(enc["input_ids"].size(1))
        self.last_usage = Usage(input_tokens=tokens, output_tokens=0, total_tokens=tokens)
        nx, ny = point.tolist()
        return nx, ny, (mw, mh)

    def _plan_json(self, ctx: PlanContext) -> str:
        nx, ny, (mw, mh) = self.locate(ctx)
        x = max(0, min(mw - 1, int(round(nx * mw))))
        y = max(0, min(mh - 1, int(round(ny * mh))))
        label = (ctx.task or "ui element").strip()[:120] or "ui element"
        plan = {
            "thought": "Locate the target with the grounded region + intra-cell offset head.",
            "message": "",
            "action": {"type": "click", "x": x, "y": y, "label": label},
        }
        return json.dumps(plan, ensure_ascii=False, separators=(",", ":"))

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        yield await asyncio.to_thread(self._plan_json, ctx)

    async def plan(self, ctx: PlanContext) -> ParsedPlan:
        nx, ny, (mw, mh) = await asyncio.to_thread(self.locate, ctx)
        x = max(0, min(int(ctx.screen_size[0]) - 1, int(round(nx * int(ctx.screen_size[0])))))
        y = max(0, min(int(ctx.screen_size[1]) - 1, int(round(ny * int(ctx.screen_size[1])))))
        label = (ctx.task or "ui element").strip()[:120] or "ui element"
        from ..actions import Action

        return ParsedPlan(
            action=Action(type="click", x=x, y=y, label=label),
            thought="grounding head region + intra-cell offset",
            message="",
        )
