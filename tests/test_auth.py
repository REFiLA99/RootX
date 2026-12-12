import os
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.routing import APIRoute
from starlette.requests import Request

from app import app, auth_config, require_farmer_session


def _request(authorization: str = "") -> Request:
    headers = []
    if authorization:
        headers.append((b"authorization", authorization.encode("ascii")))
    return Request({"type": "http", "headers": headers})


class FarmerAuthenticationTests(unittest.TestCase):
    @patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_ANON_KEY": ""})
    def test_auth_config_reports_missing_supabase_settings(self):
        self.assertEqual(
            auth_config(),
            {
                "configured": False,
                "missing": ["SUPABASE_URL", "SUPABASE_ANON_KEY"],
            },
        )

    @patch.dict(
        os.environ,
        {
            "SUPABASE_URL": "https://rootx-test.supabase.co",
            "SUPABASE_ANON_KEY": "",
        },
    )
    def test_auth_config_identifies_only_the_missing_setting(self):
        self.assertEqual(
            auth_config(),
            {"configured": False, "missing": ["SUPABASE_ANON_KEY"]},
        )

    @patch.dict(
        os.environ,
        {
            "SUPABASE_URL": "https://rootx-test.supabase.co/",
            "SUPABASE_ANON_KEY": "public-anon-key",
        },
    )
    def test_auth_config_returns_public_project_settings(self):
        self.assertEqual(
            auth_config(),
            {
                "configured": True,
                "url": "https://rootx-test.supabase.co",
                "anon_key": "public-anon-key",
            },
        )

    @patch.dict(
        os.environ,
        {
            "SUPABASE_URL": "https://rootx-test.supabase.co",
            "SUPABASE_ANON_KEY": "public-anon-key",
        },
    )
    @patch("app.requests.get")
    def test_private_api_rejects_missing_bearer_token(self, supabase_get):
        with self.assertRaises(HTTPException) as raised:
            require_farmer_session(_request())

        self.assertEqual(raised.exception.status_code, 401)
        supabase_get.assert_not_called()

    @patch.dict(
        os.environ,
        {
            "SUPABASE_URL": "https://rootx-test.supabase.co",
            "SUPABASE_ANON_KEY": "public-anon-key",
        },
    )
    @patch("app.requests.get")
    def test_private_api_requires_confirmed_email_and_mobile(self, supabase_get):
        cases = (
            (
                {"id": "farmer-id", "email_confirmed_at": None, "phone_confirmed_at": None},
                "Confirm your email",
            ),
            (
                {
                    "id": "farmer-id",
                    "email_confirmed_at": "2026-01-01T00:00:00Z",
                    "phone_confirmed_at": None,
                },
                "Verify your mobile",
            ),
        )
        for farmer, expected_detail in cases:
            with self.subTest(expected_detail=expected_detail):
                response = Mock(status_code=200)
                response.json.return_value = farmer
                supabase_get.return_value = response

                with self.assertRaises(HTTPException) as raised:
                    require_farmer_session(_request("Bearer valid-token"))

                self.assertEqual(raised.exception.status_code, 403)
                self.assertIn(expected_detail, raised.exception.detail)

    @patch.dict(
        os.environ,
        {
            "SUPABASE_URL": "https://rootx-test.supabase.co",
            "SUPABASE_ANON_KEY": "public-anon-key",
        },
    )
    @patch("app.requests.get")
    def test_verified_farmer_session_is_returned(self, supabase_get):
        farmer = {
            "id": "farmer-id",
            "email_confirmed_at": "2026-01-01T00:00:00Z",
            "phone_confirmed_at": "2026-01-01T00:00:00Z",
        }
        response = Mock(status_code=200)
        response.json.return_value = farmer
        supabase_get.return_value = response

        self.assertEqual(
            require_farmer_session(_request("Bearer valid-token")),
            farmer,
        )
        supabase_get.assert_called_once_with(
            "https://rootx-test.supabase.co/auth/v1/user",
            headers={
                "apikey": "public-anon-key",
                "Authorization": "Bearer valid-token",
            },
            timeout=8,
        )

    def test_every_data_api_route_requires_farmer_auth(self):
        protected_paths = {
            route.path
            for route in app.routes
            if isinstance(route, APIRoute)
            and route.path.startswith("/api/")
            and route.path not in {"/api/auth/config", "/api/health"}
        }
        self.assertTrue(protected_paths)
        for route in app.routes:
            if isinstance(route, APIRoute) and route.path in protected_paths:
                self.assertTrue(
                    any(
                        dependency.call is require_farmer_session
                        for dependency in route.dependant.dependencies
                    ),
                    f"{route.path} must require a verified farmer session",
                )


if __name__ == "__main__":
    unittest.main()
