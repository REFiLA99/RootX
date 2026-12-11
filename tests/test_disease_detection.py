import unittest
from unittest.mock import patch

from PIL import Image

from modules.disease_detection import analyze_leaf_image


class DiseaseDetectionUnavailableTests(unittest.TestCase):
    @patch(
        "modules.disease_detection.check_keras_model_status",
        return_value={"ready_for_inference": False, "weights_exist": False, "tf_error": None},
    )
    def test_missing_model_only_returns_color_description(self, _status):
        result = analyze_leaf_image(Image.new("RGB", (16, 16), "green"))
        self.assertFalse(result["classification_available"])
        self.assertIsNone(result["predicted_condition"])
        self.assertIsNone(result["confidence_pct"])
        self.assertIn("green-dominant", result["appearance_description"])
        self.assertIn("does not identify a plant or diagnose disease", result["notice"])

    @patch(
        "modules.disease_detection.check_keras_model_status",
        return_value={
            "ready_for_inference": False,
            "weights_exist": True,
            "tf_error": "runtime blocked",
        },
    )
    def test_missing_runtime_only_returns_color_description(self, _status):
        result = analyze_leaf_image(Image.new("RGB", (16, 16), "green"))
        self.assertFalse(result["classification_available"])
        self.assertIsNone(result["predicted_condition"])
        self.assertIsNone(result["confidence_pct"])
        self.assertIn("TensorFlow could not be loaded", result["notice"])


if __name__ == "__main__":
    unittest.main()
