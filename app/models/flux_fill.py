import base64
from secrets import randbits
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from . import BaseModel
from app.core.registry import register_model


@register_model("flux_fill")
class FluxFillModel(BaseModel):
    def __init__(self, config):
        super().__init__(config)
        self._inference_lock = Lock()

    def load(self):
        import torch
        from diffusers import FluxFillPipeline, FluxTransformer2DModel
        from transformers import T5EncoderModel

        quantized = self.params["quantized_path"]
        encoder = T5EncoderModel.from_pretrained(
            quantized, subfolder="text_encoder_2", torch_dtype=torch.bfloat16
        ).cpu()
        transformer = FluxTransformer2DModel.from_pretrained(
            quantized, subfolder="transformer", torch_dtype=torch.bfloat16
        )
        self.pipe = FluxFillPipeline.from_pretrained(
            self.params["model_path"],
            transformer=transformer,
            text_encoder_2=encoder,
            torch_dtype=torch.bfloat16,
        )
        self.pipe.enable_model_cpu_offload()

    def unload(self):
        import torch

        self.pipe.remove_all_hooks()
        del self.pipe
        torch.cuda.empty_cache()

    @staticmethod
    def _mask(marks, width, height):
        mask = np.zeros((height, width), dtype=np.uint8)
        for mark in marks:
            if mark.get("type") != "rectangle" or mark.get("label") != 1:
                continue
            coords = np.asarray(mark.get("data"), dtype=float)
            if coords.shape != (4,) or not np.isfinite(coords).all():
                raise ValueError("Expected four finite rectangle coordinates")
            x1, x2 = sorted(np.clip(coords[::2], 0, width))
            y1, y2 = sorted(np.clip(coords[1::2], 0, height))
            if x2 <= x1 or y2 <= y1:
                raise ValueError("Rectangle must have positive area")
            mask[int(y1) : int(np.ceil(y2)), int(x1) : int(np.ceil(x2))] = 255
        if not mask.any():
            raise ValueError("Draw at least one positive rectangle")
        return mask

    def predict(self, image, params):
        prompt = (params.get("text_prompt") or "").strip()
        if not prompt:
            raise ValueError("Enter a prompt")
        height, width = image.shape[:2]
        mask = self._mask(params.get("marks", []), width, height)
        x, y, w, h = cv2.boundingRect(mask)
        pad = max(32, max(w, h) // 2)
        region = np.s_[
            max(0, y - pad) : min(height, y + h + pad),
            max(0, x - pad) : min(width, x + w + pad),
        ]
        crop = image[region]
        selection = mask[region]
        scale = self.params["resolution"] / max(crop.shape[:2])
        size = tuple(
            max(16, round(side * scale / 16) * 16)
            for side in crop.shape[1::-1]
        )
        resized_mask = cv2.resize(
            selection, size, interpolation=cv2.INTER_AREA
        )
        import torch

        seed = params.get("seed")
        if seed is None:
            seed = randbits(32)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with self._inference_lock:
            started = perf_counter()
            generated = self.pipe(
                generator=generator,
                prompt=prompt,
                image=Image.fromarray(
                    cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                ).resize(size),
                mask_image=Image.fromarray(
                    np.where(resized_mask > 0, 255, 0).astype(np.uint8)
                ),
                width=size[0],
                height=size[1],
                guidance_scale=self.params["guidance_scale"],
                num_inference_steps=self.params["num_inference_steps"],
                max_sequence_length=256,
            ).images[0]
            inference_time_ms = round((perf_counter() - started) * 1000, 2)
        output = image.copy()
        pixels = np.asarray(generated.resize(crop.shape[1::-1]))
        cv2.copyTo(
            cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR), selection, output[region]
        )
        ok, png = cv2.imencode(".png", output)
        if not ok:
            raise ValueError("Failed to encode generated image")
        return {
            "shapes": [],
            "replace": False,
            "artifacts": [
                {
                    "kind": "generated",
                    "parameters": {
                        "seed": seed,
                        "resolution": self.params["resolution"],
                        "width": size[0],
                        "height": size[1],
                        "num_inference_steps": self.params[
                            "num_inference_steps"
                        ],
                        "guidance_scale": self.params["guidance_scale"],
                        "max_sequence_length": 256,
                    },
                    "metrics": {"inference_time_ms": inference_time_ms},
                    "png_base64": base64.b64encode(png).decode("ascii"),
                }
            ],
        }
