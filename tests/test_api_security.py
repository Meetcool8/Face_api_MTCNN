import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from workroomface.config import Settings
from workroomface.face_service import RegisterResult, VerifyResult
from workroomface.schemas import UserSummary

try:
    from workroomface.app import create_app
except TypeError as exc:
    if "on_startup" not in str(exc):
        raise
    create_app = None


class FakeFaceService:
    def startup(self):
        return None

    def readiness(self):
        return {
            "ready": True,
            "issues": [],
            "model_loaded": True,
            "cache_loaded": True,
            "database_connected": True,
        }

    def register(self, filename, content_type, content, user_id=None):
        return RegisterResult(True, user_id or "FR1", "registered", "User registered.")

    def verify(self, filename, content_type, content):
        return VerifyResult(True, "FR1", 0.99, "Verified", "verified")

    def verify_by_id(self, user_id, filename, content_type, content):
        return VerifyResult(True, user_id, 0.99, "successfully verified", "verified")

    def list_users(self):
        return [UserSummary(user_id="FR1", filename="face.jpg")]

    def stats(self):
        return {
            "total_users": 1,
            "recent_verifications_7days": 1,
            "average_confidence": 0.99,
            "latest_users": [{"user_id": "FR1", "created_at": "2026-05-01T00:00:00"}],
        }


@unittest.skipIf(
    create_app is None,
    "Installed FastAPI/Starlette versions are incompatible; run `pip install -r requirements.txt`.",
)
class ApiSecurityTests(unittest.TestCase):
    def build_client(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        settings = Settings(
            db_server="localhost",
            db_name="Meet_Face",
            db_username="user",
            db_password="password",
            api_key="client-key",
            admin_api_key="admin-key",
            storage_root=Path(temp_dir.name),
            model_auto_load=False,
        )
        app = create_app(settings=settings, face_service=FakeFaceService())
        return TestClient(app)

    def test_register_requires_api_key(self):
        with self.build_client() as client:
            response = client.post(
                "/register",
                files={"file": ("face.jpg", b"not-a-real-image", "image/jpeg")},
            )

        self.assertEqual(response.status_code, 401)

    def test_register_accepts_client_api_key(self):
        with self.build_client() as client:
            response = client.post(
                "/register",
                headers={"X-API-Key": "client-key"},
                files={"file": ("face.jpg", b"not-a-real-image", "image/jpeg")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "true")
        self.assertTrue(response.json()["success"])

    def test_admin_routes_require_admin_key(self):
        with self.build_client() as client:
            client_response = client.get("/users", headers={"X-API-Key": "client-key"})
            admin_response = client.get("/users", headers={"X-Admin-API-Key": "admin-key"})

        self.assertEqual(client_response.status_code, 401)
        self.assertEqual(admin_response.status_code, 200)
        self.assertEqual(admin_response.json()["total_users"], 1)


if __name__ == "__main__":
    unittest.main()
