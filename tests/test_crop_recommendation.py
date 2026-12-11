import unittest
from unittest.mock import patch

from fastapi import HTTPException

from app import CropRequest, crop_recommendation
from modules.regional_data import INDIAN_DISTRICTS, INDIAN_REGIONS


class CropRecommendationTests(unittest.TestCase):
    def test_crop_model_loads_for_screenshot_request(self):
        response = crop_recommendation(
            CropRequest(
                n=90,
                p=42,
                k=43,
                ph=6.5,
                temperature=25,
                humidity=70,
                rainfall=100,
                state="Andhra Pradesh",
                district="East Godavari",
                season="Rabi",
            )
        )

        self.assertEqual(response["recommendation"]["state"], "Andhra Pradesh")
        self.assertEqual(len(response["recommendation"]["top_three"]), 3)
        self.assertTrue(response["report"])

    def test_all_states_and_union_territories_have_complete_district_options(self):
        self.assertEqual(len(INDIAN_DISTRICTS), 36)
        self.assertEqual(sum(map(len, INDIAN_DISTRICTS.values())), 784)
        self.assertEqual(
            set(INDIAN_DISTRICTS),
            set(INDIAN_REGIONS) - {"Custom / Manual Input"},
        )
        self.assertIn("Markapuram", INDIAN_DISTRICTS["Andhra Pradesh"])
        self.assertIn("East Godavari", INDIAN_DISTRICTS["Andhra Pradesh"])

    def test_invalid_location_returns_422_before_model_inference(self):
        invalid_locations = [
            ("Andhra Pradesh", ""),
            ("Maharashtra", "East Godavari"),
            ("Unknown State", "Some District"),
        ]
        with patch("app.recommend_crops") as recommend:
            for state, district in invalid_locations:
                with self.subTest(state=state, district=district):
                    with self.assertRaises(HTTPException) as raised:
                        crop_recommendation(
                            CropRequest(
                                n=90,
                                p=42,
                                k=43,
                                ph=6.5,
                                temperature=25,
                                humidity=70,
                                rainfall=100,
                                state=state,
                                district=district,
                            )
                        )
                    self.assertEqual(raised.exception.status_code, 422)

        recommend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
