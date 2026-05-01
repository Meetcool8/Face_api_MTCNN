import tempfile
import unittest
from pathlib import Path

from PIL import Image

from workroomface.config import Settings
from workroomface.storage import FaceImageStorage, StorageError


class StorageTests(unittest.TestCase):
    def test_save_images_stores_relative_paths_inside_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                db_server="localhost",
                db_name="Meet_Face",
                db_username="user",
                db_password="password",
                api_key="client-key",
                admin_api_key="admin-key",
                storage_root=Path(temp_dir),
            )
            storage = FaceImageStorage(settings)
            image = Image.new("RGB", (160, 160), "white")

            saved = storage.save_images("FR1", "face.jpg", b"raw-image-bytes", image)

            self.assertEqual(saved.user_dir, "FR1")
            self.assertTrue(storage.resolve_record_path(saved.original_path).exists())
            self.assertTrue(storage.resolve_record_path(saved.cropped_path).exists())

    def test_resolve_record_path_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(storage_root=Path(temp_dir), security_enabled=False)
            storage = FaceImageStorage(settings)

            with self.assertRaises(StorageError):
                storage.resolve_record_path("../outside.jpg")


if __name__ == "__main__":
    unittest.main()
