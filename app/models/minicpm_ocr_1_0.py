import base64
from html import escape, unescape
import json
import math
import os
import re
from threading import Lock
from weakref import WeakValueDictionary

import cv2
from PIL import Image

from app.core.registry import register_model
from . import BaseModel, parse_prompts


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in MiniCPM-OCR response")
    return result


def _extract_fields(text, fields):
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    try:
        data = json.loads(
            match[1] if match else text, object_pairs_hook=_unique_object
        )
    except json.JSONDecodeError as exc:
        raise ValueError("MiniCPM-OCR returned invalid JSON") from exc
    if not isinstance(data, dict) or data.keys() != set(fields):
        raise ValueError(
            "MiniCPM-OCR did not return exactly the requested fields"
        )
    for value in data.values():
        if isinstance(value, str) and value.strip():
            continue
        if type(value) is int or (
            type(value) is float and math.isfinite(value)
        ):
            continue
        raise ValueError(
            "Expected nonempty strings or numbers in MiniCPM-OCR response"
        )
    return json.dumps(
        {key: data[key] for key in fields}, ensure_ascii=False, indent=2
    )


def table_html(text):
    """Convert OTSL to HTML without rendering arbitrary model markup."""
    rows = []
    for line in text.split("<nl>"):
        if not line.strip():
            continue
        prefix, *parts = re.split(r"<([feulx]cel)>", line)
        if prefix.strip() or not parts:
            raise ValueError("Expected a MiniCPM-OCR OTSL table")
        row = []
        for token, payload in zip(parts[::2], parts[1::2]):
            col = len(row)
            if token in ("fcel", "ecel"):
                cell = [escape(unescape(payload.strip())), 1, 1]
            elif token == "lcel" and row:
                cell = row[-1]
                cell[2] += 1
            elif token in ("ucel", "xcel") and rows and col < len(rows[-1]):
                cell = rows[-1][col]
                if token == "ucel":
                    cell[1] += 1
                elif not row or row[-1] is not cell:
                    raise ValueError("Invalid OTSL cell span")
            else:
                raise ValueError("Invalid OTSL continuation")
            row.append(cell)
        rows.append(row)
    if not rows:
        raise ValueError("Empty MiniCPM-OCR table")
    result = ["<table>"]
    for i, row in enumerate(rows):
        result.append("<tr>")
        for j, cell in enumerate(row):
            if (
                j
                and row[j - 1] is cell
                or i
                and j < len(rows[i - 1])
                and rows[i - 1][j] is cell
            ):
                continue
            value, height, width = cell
            attrs = f' rowspan="{height}"' if height > 1 else ""
            if width > 1:
                attrs += f' colspan="{width}"'
            result.append(f"<td{attrs}>{value}</td>")
        result.append("</tr>")
    return "".join(result) + "</table>"


class _LocalRecognizer:
    def __init__(self, path, device):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.lock = Lock()
        self.device = device
        self.dtype = torch.float32
        if device.type == "cuda":
            with torch.cuda.device(device):
                self.dtype = (
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                )
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(path, dtype=self.dtype)
            .to(device)
            .eval()
        )

    def __call__(self, image, prompt, limit):
        import torch

        content = [
            {
                "type": "image",
                "image": Image.fromarray(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                ),
            },
            {"type": "text", "text": prompt},
        ]
        with self.lock, torch.inference_mode():
            inputs = self.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device, self.dtype)
            output = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=limit
            )
            tokens = output[0, inputs.input_ids.shape[1] :]
            eos = self.model.generation_config.eos_token_id
            if not len(tokens) or tokens[-1].item() not in (
                eos if isinstance(eos, list) else [eos]
            ):
                raise ValueError(
                    "MiniCPM-OCR output truncated. Increase max_new_tokens."
                )
            return self.processor.decode(tokens, skip_special_tokens=True)


@register_model("minicpm_ocr_1_0")
class MiniCPMOCR(BaseModel):
    """Recognize a single region with MiniCPM-OCR 1.0."""

    _models = WeakValueDictionary()
    _load_lock = Lock()
    tasks = {
        "ocr": ("Text Recognition", "Recognize printed or handwritten text"),
        "table": ("Table Recognition", "Extract an HTML table"),
        "formula": ("Formula Recognition", "Transcribe a formula as LaTeX"),
        "chart": ("Chart to Table", "Convert chart data to an HTML table"),
        "seal": ("Seal Recognition", "Read stamp and seal text"),
        "kie": ("Key Information Extraction", "Extract named fields as JSON"),
    }

    def get_metadata(self):
        metadata = super().get_metadata()
        metadata["params"] = {
            "current_task": self.params.get("current_task", "ocr")
        }
        metadata["available_tasks"] = [
            dict(
                id=key,
                name=name,
                description=description,
                batch_processing_mode=(
                    "text_prompt" if key == "kie" else "default"
                ),
                active_widgets=(
                    {
                        "edit_text": {
                            "placeholder": "store_name, date, total"
                        },
                        "button_send": {},
                    }
                    if key == "kie"
                    else {"button_run": {}}
                ),
            )
            for key, (name, description) in self.tasks.items()
        ]
        return metadata

    def load(self):
        self.backend = self.params.get("backend", "transformers")
        self.limit = int(self.params.get("max_new_tokens", 8192))
        if self.limit < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.backend == "openai":
            from openai import OpenAI

            self.client = OpenAI(
                base_url=self.params["api_url"],
                api_key=os.getenv("MINICPM_OCR_API_KEY") or "EMPTY",
                timeout=float(self.params.get("request_timeout", 300)),
                max_retries=0,
            )
            return
        if self.backend != "transformers":
            raise ValueError(
                f"Unsupported MiniCPM-OCR backend: {self.backend}"
            )
        import torch

        path = self.params.get("model_path", "openbmb/MiniCPM-OCR-1.0")
        device = torch.device(self.params.get("device", "cuda"))
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = (path, device)
        with self._load_lock:
            self.local = self._models.get(key)
            if self.local is None:
                self.local = self._models[key] = _LocalRecognizer(*key)

    def _remote(self, image, prompt, limit):
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Unable to encode crop")
        data = base64.b64encode(encoded).decode("ascii")
        content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{data}"},
            },
            {"type": "text", "text": prompt},
        ]
        stream = self.params.get("stream", False)
        result = self.client.chat.completions.create(
            model=self.params["served_model"],
            messages=[{"role": "user", "content": content}],
            max_tokens=limit,
            temperature=0,
            stream=stream,
        )
        if stream:
            parts = []
            reason = None
            with result:
                for event in result:
                    if event.choices:
                        choice = event.choices[0]
                        parts.append(choice.delta.content or "")
                        reason = choice.finish_reason or reason
            text = "".join(parts)
        else:
            choice = result.choices[0]
            text = choice.message.content
            reason = choice.finish_reason
        if reason != "stop":
            raise ValueError(f"Incomplete MiniCPM-OCR response: {reason}")
        return text

    def recognize(self, image, params):
        task = params.get(
            "current_task", self.params.get("current_task", "ocr")
        )
        if task not in self.tasks:
            raise ValueError(f"Unsupported MiniCPM-OCR task: {task}")
        limit = int(params.get("max_new_tokens", self.limit))
        if limit < 1:
            raise ValueError("max_new_tokens must be positive")
        if task == "kie":
            value = params.get(
                "text_prompt", self.params.get("text_prompt", "")
            )
            fields = (
                parse_prompts(value, separators=[",", "\uff0c", "\n"])
                if isinstance(value, str)
                else []
            )
            if not fields:
                raise ValueError("Enter comma-separated fields for KIE")
            keys = ", ".join(
                json.dumps(field, ensure_ascii=False) for field in fields
            )
            prompt = f'Extract the {keys}. Format the output as a JSON object with keys: {keys}. If an item is not in the image, use "###".'
        else:
            prompt = self.tasks[task][0] + ":"
        infer = self.local if self.backend == "transformers" else self._remote
        text = (infer(image, prompt, limit) or "").strip()
        if not text:
            raise ValueError("MiniCPM-OCR returned an empty response")
        if task == "kie":
            return _extract_fields(text, fields)
        if task in {"table", "chart"}:
            if text.startswith("<otsl>"):
                if not text.endswith("</otsl>"):
                    raise ValueError("Incomplete MiniCPM-OCR table")
                text = text[6:-7].strip()
            if not text.endswith("<nl>"):
                raise ValueError("Incomplete MiniCPM-OCR table row")
        if task == "formula" and (
            text.count(r"\[") != text.count(r"\]")
            or text.count(r"\(") != text.count(r"\)")
        ):
            raise ValueError("Incomplete MiniCPM-OCR formula")
        return text

    def predict(self, image, params):
        task = params.get(
            "current_task", self.params.get("current_task", "ocr")
        )
        if task == "table":
            margin = round(min(image.shape[:2]) * 0.075)
            image = cv2.copyMakeBorder(
                image,
                margin,
                margin,
                margin,
                margin,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
        text = self.recognize(image, params)
        if task in ("table", "chart"):
            text = table_html(text)
        return {"description": text, "shapes": []}

    def unload(self):
        if hasattr(self, "client"):
            self.client.close()
            del self.client
        if hasattr(self, "local"):
            import torch

            device = self.local.device
            del self.local
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
