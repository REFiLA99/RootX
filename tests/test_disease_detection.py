import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from modules.disease_detection import analyze_leaf_image


class DiseaseDetectionTests(unittest.TestCase):
    @patch(
        "modules.disease_detection.check_disease_model_status",
        return_value={"ready_for_inference": False, "weights_exist": False, "model_error": None},
    )
    def test_missing_model_only_returns_color_description(self, _status):
        result = analyze_leaf_image(Image.new("RGB", (16, 16), "green"))
        self.assertFalse(result["classification_available"])
        self.assertIsNone(result["predicted_condition"])
        self.assertIsNone(result["confidence_pct"])
        self.assertIn("green-dominant", result["appearance_description"])
        self.assertIn("does not identify a plant or diagnose disease", result["notice"])

    @patch(
        "modules.disease_detection.check_disease_model_status",
        return_value={
            "ready_for_inference": False,
            "weights_exist": True,
            "model_error": "runtime blocked",
        },
    )
    def test_missing_runtime_only_returns_color_description(self, _status):
        result = analyze_leaf_image(Image.new("RGB", (16, 16), "green"))
        self.assertFalse(result["classification_available"])
        self.assertIsNone(result["predicted_condition"])
        self.assertIsNone(result["confidence_pct"])
        self.assertIn("ONNX Runtime could not load", result["notice"])

    @patch(
        "modules.disease_detection.check_disease_model_status",
        return_value={
            "ready_for_inference": True,
            "runtime_version": "test",
            "session": type(
                "FakeSession",
                (),
                {
                    "run": lambda self, _outputs, _inputs: [
                        np.array([[0.1, 0.9]], dtype=np.float32)
                    ]
                },
            )(),
            "input_name": "images",
            "class_names": ["Tomato___Early_blight", "Tomato___healthy"],
            "img_size": (224, 224),
        },
    )
    def test_available_model_returns_classification(self, _status):
        result = analyze_leaf_image(Image.new("RGB", (16, 16), "green"))
        self.assertTrue(result["classification_available"])
        self.assertEqual(result["predicted_condition"], "Tomato — healthy")
        self.assertEqual(result["analysis_mode"], "ONNX Runtime MobileNetV2 (vtest)")


if __name__ == "__main__":
    unittest.main()
