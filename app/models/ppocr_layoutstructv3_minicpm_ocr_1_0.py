import cv2
import numpy as np

from app.core.registry import register_model
from app.schemas.shape import Shape
from ._document_layout import DocumentLayoutPipeline
from .minicpm_ocr_1_0 import MiniCPMOCR, table_html


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def _has_legend_keys(image):
    """Look for vertically aligned color swatches beside the chart."""
    mask = cv2.inRange(
        cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (0, 65, 60), (179, 255, 255)
    )
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    h, w = mask.shape
    keys = [
        x
        for x, y, width, height, area in stats
        if x < w * 0.35
        and w * 0.025 < width < w * 0.35
        and 0.015 * h < height < 0.25 * h
        and area > 0.65 * width * height
    ]
    return len(keys) >= 3 and max(keys) - min(keys) < w * 0.05


def _merge_legends(image, regions):
    charts = [(shape, box) for shape, box in regions if shape.label == "chart"]
    for shape, box in charts:
        if (shape, box) not in regions:
            continue
        x, y, r, b = box
        for legend, small in charts:
            left, top, right, bottom = small
            if not (
                0 <= left - r < 0.3 * (r - x)
                and y <= top
                and bottom <= b + 0.1 * (b - y)
                and _area(small) < 0.4 * _area(box)
            ):
                continue
            if (legend, small) in regions and _has_legend_keys(
                image[top:bottom, left:right]
            ):
                bottom = max(b, bottom)
                shape.points = [
                    [x, y],
                    [right, y],
                    [right, bottom],
                    [x, bottom],
                ]
                regions.remove((legend, small))
                break


def _looks_like_text(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if max(gray.shape) > 800:
        scale = 800 / max(gray.shape)
        gray = cv2.resize(
            gray,
            (
                max(1, round(gray.shape[1] * scale)),
                max(1, round(gray.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
    if np.ptp(gray) < 32:
        return False
    edges = cv2.Canny(gray, 60, 140)
    return 0.001 < np.count_nonzero(edges) / gray.size < 0.12


@register_model("ppocr_layoutstructv3_minicpm_ocr_1_0")
class MiniCPMDocumentPipeline(DocumentLayoutPipeline):
    """PP-DocLayoutV3 with local or self-hosted MiniCPM-OCR."""

    recognizer_id = "minicpm_ocr_1_0"
    recognizer_name = "MiniCPM-OCR 1.0"
    recognizer_class = MiniCPMOCR
    fail_on_recognition_error = True

    def get_metadata(self):
        metadata = super().get_metadata()
        metadata["params"] = {}
        return metadata

    def _recognize(self, image, task):
        return self.content_model.recognize(image, {"current_task": task})

    def _markdown_content(self, block):
        text = block["block_content"]
        if block["block_label"] in {"table", "chart"}:
            return table_html(text)
        if (
            block["block_label"] == "formula"
            and text.startswith((r"\[", r"\("))
            and text.endswith((r"\]", r"\)"))
        ):
            return "$$\n" + text[2:-2].strip() + "\n$$"
        return text

    @staticmethod
    def _shape_sort_key(shape):
        if shape.group_id:
            return (0, shape.group_id)
        return DocumentLayoutPipeline._shape_sort_key(shape)

    @staticmethod
    def _crop_image(image, bbox, task):
        crop = DocumentLayoutPipeline._crop_image(image, bbox, task)
        if task == "table" and crop.size and max(crop.shape[:2]) < 1280:
            from PIL import Image

            h, w = crop.shape[:2]
            scale = min(1.5, 1280 / max(h, w))
            return np.asarray(
                Image.fromarray(crop).resize(
                    (round(scale * w), round(scale * h))
                )
            )
        return crop

    def _detect_shapes(self, image, layout_params):
        h, w = image.shape[:2]
        shapes = super()._detect_shapes(image, layout_params)
        if not shapes and not layout_params and _looks_like_text(image):
            # Isolated crops can lack enough context for the layout detector.
            text = self._recognize(image, "ocr")
            label = "text"
            if (text.startswith(r"\(") and text.endswith(r"\)")) or (
                text.startswith(r"\[") and text.endswith(r"\]")
            ):
                label = "formula"
            return [
                Shape(
                    label=label,
                    shape_type="polygon",
                    description=text,
                    points=[[0, 0], [w, 0], [w, h], [0, h]],
                )
            ]

        regions = []
        for shape in sorted(shapes, key=lambda s: s.score or 0, reverse=True):
            if not shape.points:
                continue
            box = self._points_to_bbox(shape.points, w, h)
            for other, prev in regions:
                overlap = _intersection(box, prev)
                limit = 0.6 if other.label == shape.label else 0.98
                if overlap >= limit * (_area(box) + _area(prev) - overlap):
                    break
            else:
                regions.append((shape, box))
        _merge_legends(image, regions)
        tables = [b for s, b in regions if s.label == "table"]
        headers = [b for s, b in regions if s.label == "header"]
        # Equations inside table cells are already present in the table output.
        result = []
        for shape, box in regions:
            if self._task_for_label(shape.label) == "formula" and any(
                _intersection(box, table) >= 0.85 * _area(box)
                for table in tables
            ):
                continue
            if shape.label == "header" and any(
                _area(parent) > 2 * _area(box)
                and _intersection(box, parent) >= 0.9 * _area(box)
                and parent[3] - parent[1] <= 1.5 * (box[3] - box[1])
                for parent in headers
            ):
                continue
            result.append(shape)
        return sorted(result, key=self._shape_sort_key)
