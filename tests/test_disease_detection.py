import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from modules.disease_detection import _image_evidence, _match_guidance, analyze_leaf_image


class DiseaseDetectionTests(unittest.TestCase):
    def test_image_evidence_highlights_approximate_discolored_regions(self):
        image = Image.new("RGB", (224, 224), (35, 145, 45))
        ImageDraw.Draw(image).rectangle((90, 90, 110, 110), fill=(110, 65, 35))

        evidence = _image_evidence(image)

        self.assertGreater(evidence["visual_metrics"]["brown_or_dark_toned_pct"], 0)
        self.assertTrue(evidence["highlighted_image_data_uri"].startswith("data:image/png;base64,"))
        self.assertIn("not lesion segmentation", evidence["highlight_note"])

    def test_bacterial_spot_guidance_explains_possible_cause_and_precautions(self):
        guidance = _match_guidance("Pepper,_bell___Bacterial_spot")

        self.assertIn("Xanthomonas", guidance["cause"])
        self.assertIn("leaf wetness", guidance["why_it_occurs"])
        self.assertTrue(any("overhead watering" in item for item in guidance["precautions"]))
        self.assertTrue(any("fungicide" in item for item in guidance["next_steps"]))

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
        self.assertIsNone(result["predicted_disease"])
        self.assertEqual(result["predicted_plant_group"], "Tomato")
        self.assertEqual(result["analysis_mode"], "ONNX Runtime MobileNetV2 (vtest)")
        self.assertFalse(result["is_diagnosis"])
        self.assertEqual(result["supported_plants"], ["Tomato"])
        self.assertIn("does not identify the plant species", result["scope_notice"])
        self.assertIn("may receive an unrelated match", result["scope_notice"])
        self.assertIn("visual_metrics", result["visual_evidence"])
        self.assertIn("precautions", result["guidance"])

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
                        np.array([[0.9, 0.1]], dtype=np.float32)
                    ]
                },
            )(),
            "input_name": "images",
            "class_names": ["Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy"],
            "img_size": (224, 224),
        },
    )
    def test_available_model_names_predicted_disease_separately_from_host(self, _status):
        result = analyze_leaf_image(Image.new("RGB", (16, 16), "green"))

        self.assertEqual(result["predicted_disease"], "Bacterial spot")
        self.assertEqual(result["predicted_plant_group"], "Pepper, bell")
        self.assertIn("Predicted disease class: bacterial spot", result["guidance"]["cause"])


if __name__ == "__main__":
    unittest.main()
