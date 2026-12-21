import base64
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
import yaml
from PIL import Image

from app.models.flux_fill import FluxFillModel


class TestFluxFill(unittest.TestCase):
    def setUp(self):
        with open("configs/auto_labeling/flux_fill.yaml") as config:
            self.model = FluxFillModel(yaml.safe_load(config))
        self.model.pipe = Mock()
        self.model.pipe.return_value.images = [
            Image.new("RGB", (64, 64), "red")
        ]
        self.image = np.zeros((167, 301, 3), np.uint8)

    def test_union_preserves_every_other_pixel(self):
        marks = [
            dict(type="rectangle", label=1, data=box)
            for box in ([45, 80, -1, 50], [66, 58, 81, 70], [40, 75, 50, 90])
        ]
        result = self.model.predict(
            self.image, dict(marks=marks, text_prompt="a red cup.")
        )
        self.assertFalse(result["replace"])
        (artifact,) = result["artifacts"]
        self.assertEqual(artifact["kind"], "generated")
        generator = self.model.pipe.call_args.kwargs["generator"]
        self.assertEqual(
            artifact["parameters"]["seed"], generator.initial_seed()
        )
        self.assertGreaterEqual(artifact["metrics"]["inference_time_ms"], 0)
        self.assertEqual(artifact["parameters"]["num_inference_steps"], 24)
        raw = base64.b64decode(artifact["png_base64"])
        actual = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        expected = self.image.copy()
        expected[50:80, :45, 2] = 255
        expected[58:70, 66:81, 2] = 255
        expected[75:90, 40:50, 2] = 255
        np.testing.assert_array_equal(actual, expected)
        self.assertFalse(self.image.any())
        self.assertEqual(
            self.model.pipe.call_args.kwargs["prompt"], "a red cup."
        )

    def test_metadata_and_seed(self):
        metadata = self.model.get_metadata()
        self.assertTrue(metadata["capabilities"]["image_generation"])
        self.assertEqual(
            metadata["generation"]["output_dir"],
            "${Workspace}/generations/${model_id}",
        )
        params = dict(
            text_prompt="cup",
            marks=[dict(type="rectangle", label=1, data=[1, 1, 8, 8])],
            seed=0,
        )
        self.model.predict(self.image, params)
        self.assertEqual(
            self.model.pipe.call_args.kwargs["generator"].initial_seed(), 0
        )
        for seed in (-1, True, 2**32, 1.3):
            with self.assertRaises(ValueError):
                self.model.predict(self.image, dict(params, seed=seed))

    def test_invalid_inputs_skip_inference(self):
        for box in ([1, 1, 1, 3], [2, 3], [0, 1, np.nan, 5], [-2, 1, -1, 20]):
            with self.assertRaises(ValueError):
                self.model.predict(
                    self.image,
                    dict(
                        text_prompt="cup",
                        marks=[dict(type="rectangle", label=1, data=box)],
                    ),
                )
        for params in ({}, {"text_prompt": "cup"}, {"text_prompt": " "}):
            with self.assertRaises(ValueError):
                self.model.predict(self.image, params)
        self.model.pipe.assert_not_called()
