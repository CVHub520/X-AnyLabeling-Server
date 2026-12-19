from app.core.registry import register_model
from ._document_layout import DocumentLayoutPipeline
from .paddleocr_vl_1_5 import PaddleOCRVL15


@register_model("ppocr_layoutstructv3_vl_1_5")
class PPOCRLayoutStructV3VL15(DocumentLayoutPipeline):
    """PP-DocLayoutV3 with PaddleOCR-VL-1.5."""

    recognizer_id = "paddleocr_vl_1_5"
    recognizer_name = "PaddleOCR-VL-1.5"
    recognizer_class = PaddleOCRVL15
