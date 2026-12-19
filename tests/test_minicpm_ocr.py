import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import yaml

from app.models.ppocr_layoutstructv3_minicpm_ocr_1_0 import (
    MiniCPMDocumentPipeline,
)
from app.models.minicpm_ocr_1_0 import MiniCPMOCR, table_html
from app.schemas.shape import Shape


def region(label, x, y, size):
    return Shape(
        label=label,
        shape_type="polygon",
        points=[[x, y], [x + size, y], [x + size, y + size], [x, y + size]],
    )


class TestMiniCPM(unittest.TestCase):
    def setUp(self):
        self.config_dir = (
            Path(__file__).resolve().parents[1] / "configs/auto_labeling"
        )
        path = self.config_dir / "ppocr_layoutstructv3_minicpm_ocr_1_0.yaml"
        self.config = yaml.safe_load(path.read_text())
        self.model = MiniCPMDocumentPipeline(self.config)
        self.model.layout_model = Mock()
        self.model.layout_model.predict.return_value = {"shapes": []}
        self.model.content_model = Mock()
        self.image = (np.eye(100, dtype=np.uint8) * 255)[:, :, None].repeat(
            3, axis=2
        )

    def test_preset(self):
        self.assertTrue(self.config["capabilities"]["ppocr_pipeline"])
        self.assertIn(
            "PP-DocLayoutV3", self.model.params["layout"]["model_path"]
        )
        self.assertEqual(
            self.model.params["content"]["backend"], "transformers"
        )

    def test_regions(self):
        self.model.layout_model.predict.return_value = {
            "shapes": [
                region("table", 10, 40, 50),
                region("formula", 15, 45, 10),
                region("display_formula", 10, 25, 10),
                region("text", 5, 1, 20),
                region("image", 0, 92, 8),
            ]
        }
        self.model.content_model.recognize.side_effect = [
            "hello",
            "x",
            "<fcel>A<nl>",
        ]
        output = self.model.predict(self.image, {})
        self.assertEqual(len(output["shapes"]), 4)
        blocks = output["prunedResult"]["parsing_res_list"]
        self.assertEqual(
            [b["block_content"] for b in blocks],
            ["hello", "x", "<fcel>A<nl>", ""],
        )
        self.assertEqual(blocks[2]["block_bbox"], [10, 40, 60, 90])
        self.assertEqual(
            [
                c.args[1]["current_task"]
                for c in self.model.content_model.recognize.call_args_list
            ],
            ["ocr", "formula", "table"],
        )

    def test_isolated_formula(self):
        self.model.content_model.recognize.return_value = r"\(E=mc^2\)"
        result = self.model.predict(self.image, {})
        self.assertEqual(result["shapes"][0].label, "formula")
        self.model.content_model.recognize.assert_called_once()

    def test_blank(self):
        self.assertFalse(
            self.model.predict(np.zeros_like(self.image), {})["shapes"]
        )
        self.model.content_model.recognize.assert_not_called()

    def test_remote_table_and_truncation(self):
        m = MiniCPMOCR(self.config)
        m.backend = "openai"
        m.params = {"served_model": "test"}
        m.limit = 256
        m.client = Mock()
        choice = Mock(finish_reason="stop")
        choice.message.content = "<otsl><fcel>A<nl></otsl>"
        m.client.chat.completions.create.return_value.choices = [choice]
        result = m.predict(self.image, {"current_task": "table"})
        self.assertEqual(
            result["description"], "<table><tr><td>A</td></tr></table>"
        )
        choice.finish_reason = "length"
        with self.assertRaisesRegex(ValueError, "length"):
            m.predict(self.image, {"current_task": "table"})

    def test_metadata(self):
        config = yaml.safe_load(
            (self.config_dir / "minicpm_ocr_1_0.yaml").read_text()
        )
        self.assertNotEqual(
            config["display_name"], self.config["display_name"]
        )
        config["params"]["api_key"] = "secret"
        self.model.params["content"]["api_key"] = "secret"
        info = MiniCPMOCR(config).get_metadata()
        self.assertNotIn(
            "secret", json.dumps([self.model.get_metadata(), info])
        )
        self.assertEqual(
            info["widgets"][0]["name"], "remote_task_select_combobox"
        )
        tasks = {item["id"]: item for item in info["available_tasks"]}
        self.assertEqual(
            set(tasks), {"ocr", "table", "chart", "formula", "seal", "kie"}
        )
        self.assertEqual(
            set(tasks["kie"]["active_widgets"]), {"edit_text", "button_send"}
        )
        self.assertEqual(tasks["kie"]["batch_processing_mode"], "text_prompt")
        for task in set(tasks) - {"kie"}:
            self.assertEqual(
                set(tasks[task]["active_widgets"]), {"button_run"}
            )
            self.assertEqual(tasks[task]["batch_processing_mode"], "default")

    def test_kie_fields_and_priority(self):
        m = MiniCPMOCR(self.config)
        m.backend = "transformers"
        m.limit = 300
        m.params = {"current_task": "ocr", "text_prompt": "default"}
        m.local = Mock(return_value='{"amount":12.3,"date":"###"}')
        params = {
            "current_task": "kie",
            "text_prompt": "date, amount\ndate",
            "max_new_tokens": 128,
        }
        result = m.predict(self.image, params)
        self.assertEqual(
            json.loads(result["description"]), {"date": "###", "amount": 12.3}
        )
        self.assertEqual(m.local.call_args.args[2], 128)
        self.assertEqual(
            m.local.call_args.args[1],
            'Extract the "date", "amount". Format the output as a JSON object with keys: "date", "amount". If an item is not in the image, use "###".',
        )
        for data in [
            '',
            'oops',
            '[]',
            '{}',
            '{"amount":0}',
            '{"amount":0,"date":null}',
            '{"amount":0,"date":"a","x":1}',
            '{"amount":1,"date":"a","date":"b"}',
            '{"amount":NaN,"date":"a"}',
        ]:
            m.local.return_value = data
            with self.subTest(data=data), self.assertRaises(ValueError):
                m.predict(self.image, params)
        with self.assertRaises(ValueError):
            m.predict(self.image, dict(params, text_prompt=" ,\n "))
        with self.assertRaises(ValueError):
            m.predict(self.image, {"current_task": "unknown"})

    def test_otsl_spans_and_exact_exponent(self):
        self.assertEqual(
            table_html(r"<fcel>\(x^0\)<lcel><nl><ucel><xcel><nl>"),
            r'<table><tr><td rowspan="2" colspan="2">\(x^0\)</td></tr><tr></tr></table>',
        )
        with self.assertRaises(ValueError):
            table_html("<lcel><nl>")

    def test_detection_order_overlap_and_nested_formula(self):
        left = region("text", 0, 55, 10)
        left.group_id = 1
        right = region("text", 55, 0, 10)
        right.group_id = 2
        duplicate = right.model_copy(update={"score": 0.35})
        right.score = 0.8
        self.model.layout_model.predict.return_value = {
            "shapes": [
                right,
                duplicate,
                left,
                region("table", 30, 40, 50),
                region("formula", 29, 50, 10),
                region("formula", 23, 70, 10),
            ]
        }
        regions = self.model._detect_shapes(self.image, {})
        self.assertEqual(regions[:2], [left, right])
        self.assertEqual(len(regions), 4)
        self.assertEqual(regions[-1].points[0], [23, 70])

    def test_no_fallback_for_faint_or_filtered_page(self):
        for image, params in [
            (self.image // 20, {}),
            (self.image, {"layout_params": {"conf_threshold": 0.9}}),
        ]:
            self.assertEqual(self.model.predict(image, params)["shapes"], [])
        self.model.content_model.recognize.assert_not_called()

    def test_failure_propagates(self):
        self.model.layout_model.predict.return_value = {
            "shapes": [region("text", 0, 0, 10)]
        }
        self.model.content_model.recognize.side_effect = ValueError(
            "truncated"
        )
        with self.assertRaisesRegex(ValueError, "block 1 .*truncated"):
            self.model.predict(self.image, {})
