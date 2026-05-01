from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .config import Settings


class StorageError(Exception):
    pass


@dataclass(frozen=True)
class StoredImages:
    user_dir: str
    original_path: str
    cropped_path: str


class FaceImageStorage:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.storage_root_resolved

    def ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def sanitize_user_id(user_id: str) -> str:
        cleaned = user_id.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cleaned):
            raise StorageError("Invalid user ID.")
        return cleaned

    @staticmethod
    def extension_from_filename(filename: str | None) -> str:
        if not filename:
            return ".jpg"
        suffix = Path(filename).suffix.lower()
        return suffix or ".jpg"

    def save_images(
        self,
        user_id: str,
        original_filename: str | None,
        original_bytes: bytes,
        cropped: Image.Image,
    ) -> StoredImages:
        self.ensure_root()
        safe_user_id = self.sanitize_user_id(user_id)
        user_dir = self._ensure_inside_root(self.root / safe_user_id)
        user_dir.mkdir(parents=True, exist_ok=True)

        extension = self.extension_from_filename(original_filename)
        original_path = self._ensure_inside_root(user_dir / f"{safe_user_id}_original{extension}")
        cropped_path = self._ensure_inside_root(user_dir / f"{safe_user_id}_cropped.jpg")

        original_path.write_bytes(original_bytes)
        cropped.save(cropped_path, "JPEG", quality=92)

        return StoredImages(
            user_dir=self._relative(user_dir),
            original_path=self._relative(original_path),
            cropped_path=self._relative(cropped_path),
        )

    def resolve_record_path(self, record_path: str) -> Path:
        if not record_path:
            raise StorageError("Image path is missing.")

        candidate = Path(record_path)
        if candidate.is_absolute():
            resolved = candidate.resolve()
        elif candidate.exists():
            resolved = candidate.resolve()
        else:
            resolved = (self.root / candidate).resolve()
        return self._ensure_inside_root(resolved)

    def delete_user_dir(self, user_dir: str) -> None:
        if not user_dir:
            return
        path = self.resolve_record_path(user_dir)
        if path.exists() and path.is_dir():
            shutil.rmtree(path)

    def clear_all(self) -> None:
        self.ensure_root()
        for child in self.root.iterdir():
            target = self._ensure_inside_root(child)
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()

    def _relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def _ensure_inside_root(self, path: Path) -> Path:
        resolved = path.resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise StorageError("Resolved image path escaped the storage root.") from exc
        return resolved
