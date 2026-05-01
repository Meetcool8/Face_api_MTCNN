import unittest
from pathlib import Path

from workroomface.config import Settings


class SettingsTests(unittest.TestCase):
    def test_validation_reports_missing_production_config(self):
        settings = Settings()

        errors = settings.validation_errors()

        self.assertIn("DB_SERVER is required", errors)
        self.assertIn("DB_NAME is required", errors)
        self.assertTrue(any("API_KEY" in error for error in errors))

    def test_valid_minimal_settings_have_no_config_errors(self):
        settings = Settings(
            db_server="localhost",
            db_name="Meet_Face",
            db_username="workroomface_app",
            db_password="secret",
            api_key="client-key",
            admin_api_key="admin-key",
            storage_root=Path("demo_data/images"),
        )

        self.assertEqual(settings.validation_errors(), [])


if __name__ == "__main__":
    unittest.main()
