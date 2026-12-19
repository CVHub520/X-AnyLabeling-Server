import numpy as np
import re
from loguru import logger
from typing import Any, Dict, List

from . import BaseModel
from .pp_doclayout_v3 import PPDocLayoutV3
from app.schemas.shape import Shape

TASK_BY_LABEL = {
    "table": "table",
    "chart": "chart",
    "seal": "seal",
    "formula": "formula",
    "algorithm": "formula",
    "inline_formula": "formula",
    "display_formula": "formula",
    "formula_number": "formula",
}

IMAGE_ONLY_LABELS = {
    "image",
    "header_image",
    "footer_image",
}


class DocumentLayoutPipeline(BaseModel):
    """Server-side PPOCR document pipeline model."""

    recognizer_id: str
    recognizer_name: str
    recognizer_class: type[BaseModel]
    fail_on_recognition_error = False

    def _detect_shapes(self, image, layout_params):
        result = self.layout_model.predict(image, layout_params)
        return result.get("shapes") or []

    @staticmethod
    def _normalize_label(label: Any) -> str:
        return (
            re.sub(r"[\s\-]+", "_", str(label or "").strip()).casefold()
            or "text"
        )

    @staticmethod
    def _task_for_label(label: str) -> str | None:
        normalized = DocumentLayoutPipeline._normalize_label(label)
        if normalized in IMAGE_ONLY_LABELS:
            return None
        return TASK_BY_LABEL.get(normalized, "ocr")

    @staticmethod
    def _normalize_points(points: Any) -> List[List[float]]:
        normalized: List[List[float]] = []
        if not isinstance(points, list):
            return normalized
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                normalized.append([float(point[0]), float(point[1])])
            except (TypeError, ValueError):
                continue
        return normalized

    @staticmethod
    def _shape_sort_key(shape: Shape) -> tuple[float, float]:
        points = DocumentLayoutPipeline._normalize_points(shape.points)
        if not points:
            return (0.0, 0.0)
        min_x = min(point[0] for point in points)
        min_y = min(point[1] for point in points)
        return (min_y, min_x)

    @staticmethod
    def _points_to_bbox(
        points: List[List[float]],
        image_width: int,
        image_height: int,
    ) -> List[int]:
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        x1 = max(0, int(round(min(xs))))
        y1 = max(0, int(round(min(ys))))
        x2 = min(image_width, int(round(max(xs))))
        y2 = min(image_height, int(round(max(ys))))
        if x2 <= x1:
            x2 = min(image_width, x1 + 1)
        if y2 <= y1:
            y2 = min(image_height, y1 + 1)
        return [x1, y1, x2, y2]

    @staticmethod
    def _crop_image(
        image: np.ndarray, bbox: List[int], task: str
    ) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        return image[y1:y2, x1:x2]

    def _build_submodel_config(
        self,
        model_id: str,
        display_name: str,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "model_id": model_id,
            "display_name": display_name,
            "params": params,
            "widgets": [],
        }

    def load(self):
        """Load pipeline dependencies."""
        layout_params = self.params.get("layout", {}) or {}
        content_params = self.params.get("content", {}) or {}

        layout_config = self._build_submodel_config(
            "pp_doclayout_v3",
            "PP-DocLayoutV3",
            layout_params,
        )
        content_config = self._build_submodel_config(
            self.recognizer_id,
            self.recognizer_name,
            content_params,
        )

        self.layout_model = PPDocLayoutV3(layout_config)
        self.content_model = self.recognizer_class(content_config)
        try:
            self.layout_model.load()
            self.content_model.load()
        except Exception:
            self.unload()
            raise

        logger.info("PPOCR pipeline model loaded")

    def _recognize(self, image, task):
        return self.content_model.predict(image, {"current_task": task})[
            "description"
        ]

    def _markdown_content(self, block):
        return block["block_content"]

    def predict(
        self,
        image: np.ndarray,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute server-side PPOCR pipeline for one page image."""
        image_height, image_width = image.shape[:2]
        layout_params = params.get("layout_params", {}) or {}
        layout_shapes = self._detect_shapes(image, layout_params)

        sorted_shapes = sorted(
            (shape for shape in layout_shapes if isinstance(shape, Shape)),
            key=self._shape_sort_key,
        )

        parsing_res_list: List[Dict[str, Any]] = []
        for index, shape in enumerate(sorted_shapes, start=1):
            points = self._normalize_points(shape.points)
            if not points:
                continue

            bbox = self._points_to_bbox(points, image_width, image_height)
            label = self._normalize_label(shape.label)
            task = self._task_for_label(label)
            content = shape.description or ""

            if task is not None and not content:
                crop_image = self._crop_image(image, bbox, task)
                if crop_image.size > 0:
                    try:
                        content = self._recognize(crop_image, task) or ""
                    except Exception as exc:
                        if self.fail_on_recognition_error:
                            raise ValueError(
                                f"Recognition failed for block {index} ({label}): {exc}"
                            ) from exc
                        logger.warning(
                            "PPOCR pipeline block recognition failed "
                            f"(block={index}, label={label}, task={task}): {exc}"
                        )

            block_data = {
                "block_label": label,
                "block_content": content,
                "block_bbox": bbox,
                "block_id": index,
                "block_order": index,
                "group_id": int(shape.group_id or index),
                "global_block_id": index,
                "global_group_id": int(shape.group_id or index),
                "block_polygon_points": points,
            }
            parsing_res_list.append(block_data)

        return {
            "shapes": layout_shapes,
            "description": "",
            "prunedResult": {
                "page_count": 1,
                "width": image_width,
                "height": image_height,
                "model_settings": {
                    "layout_analyzer": "PP-DocLayoutV3",
                    "content_recognizer": self.recognizer_name,
                    "pipeline_model": self.model_id,
                },
                "parsing_res_list": parsing_res_list,
            },
            "markdown": {
                "text": "\n\n".join(
                    self._markdown_content(block)
                    for block in parsing_res_list
                    if block.get("block_content")
                ),
                "images": {},
            },
            "outputImages": {},
        }

    def unload(self):
        """Unload dependencies."""
        if hasattr(self, "layout_model"):
            self.layout_model.unload()
            del self.layout_model
        if hasattr(self, "content_model"):
            self.content_model.unload()
            del self.content_model
