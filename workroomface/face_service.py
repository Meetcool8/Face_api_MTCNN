from __future__ import annotations

import hashlib
import io
import logging
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings
from .repository import FaceRecord, RepositoryError, SqlServerFaceRepository
from .schemas import UserSummary
from .storage import FaceImageStorage, StorageError

logger = logging.getLogger(__name__)


class FaceServiceError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class RegisterResult:
    success: bool
    user_id: str
    registration_status: str
    message: str


@dataclass(frozen=True)
class VerifyResult:
    success: bool
    user_id: str | None
    confidence: float | None
    message: str
    face_status: str


class FaceRecognitionService:
    def __init__(
        self,
        settings: Settings,
        repository: SqlServerFaceRepository,
        storage: FaceImageStorage,
    ):
        self.settings = settings
        self.repository = repository
        self.storage = storage
        self._cache: dict[str, FaceRecord] = {}
        self._cache_lock = threading.RLock()
        self._inference_gate = threading.BoundedSemaphore(settings.inference_concurrency)
        self._mtcnn = None
        self._model = None
        self._torch = None
        self._device = None
        self._model_error: str | None = None

    @property
    def model_loaded(self) -> bool:
        return self._mtcnn is not None and self._model is not None

    @property
    def cache_loaded(self) -> bool:
        return bool(self._cache)

    def startup(self) -> None:
        self.storage.ensure_root()
        try:
            self.reload_cache()
        except RepositoryError:
            logger.exception("Failed to load face cache from SQL Server")
        if self.settings.model_auto_load:
            self.load_models()

    def load_models(self) -> None:
        if self.model_loaded:
            return
        try:
            import torch
            from facenet_pytorch import InceptionResnetV1, MTCNN

            self._torch = torch
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.benchmark = True
            self._mtcnn = MTCNN(
                image_size=160,
                margin=40,
                keep_all=False,
                thresholds=[0.6, 0.7, 0.8],
                factor=0.709,
                post_process=True,
                device=self._device,
            )
            self._model = InceptionResnetV1(pretrained=self.settings.model_name).eval().to(
                self._device
            )
            self._model_error = None
            logger.info("Face models loaded on %s", self._device)
        except Exception as exc:
            self._model_error = str(exc)
            logger.exception("Failed to load face recognition models")

    def reload_cache(self) -> None:
        records = self.repository.load_all()
        with self._cache_lock:
            self._cache = records
        logger.info("Loaded %s face embeddings from SQL Server", len(records))

    def readiness(self) -> dict[str, object]:
        issues = self.settings.validation_errors()
        issues.extend(self.repository.schema_issues())
        database_connected = self.repository.ping()
        if not database_connected:
            issues.append("Database connection failed")
        if not self.model_loaded:
            issues.append(self._model_error or "Face recognition model is not loaded")
        return {
            "ready": not issues,
            "issues": issues,
            "model_loaded": self.model_loaded,
            "cache_loaded": self.cache_loaded,
            "database_connected": database_connected,
        }

    def register(
        self,
        filename: str | None,
        content_type: str | None,
        content: bytes,
        user_id: str | None = None,
    ) -> RegisterResult:
        cropped, embedding, image_hash = self._process_upload(filename, content_type, content)
        safe_filename = Path(filename or "upload.jpg").name

        if user_id and user_id.strip():
            requested_user_id = self.storage.sanitize_user_id(user_id)
            with self._cache_lock:
                existing = self._cache.get(requested_user_id)
            if existing is None:
                return RegisterResult(
                    success=False,
                    user_id="",
                    registration_status="not_registered",
                    message=f"User ID '{requested_user_id}' not found for update.",
                )
            stored = self.storage.save_images(requested_user_id, filename, content, cropped)
            record = FaceRecord(
                user_id=requested_user_id,
                filename=safe_filename,
                original_path=stored.original_path,
                cropped_path=stored.cropped_path,
                user_dir=stored.user_dir,
                embedding=embedding,
                image_hash=image_hash,
                model_version=self.settings.model_version,
                embedding_dim=embedding.shape[0],
            )
            self.repository.save_user(record)
            self._set_cache(record)
            return RegisterResult(
                success=True,
                user_id=requested_user_id,
                registration_status="updated",
                message=f"User {requested_user_id} updated successfully.",
            )

        duplicate_id, confidence = self._best_match(embedding)
        if duplicate_id and confidence is not None and confidence >= self.settings.threshold:
            return RegisterResult(
                success=False,
                user_id=duplicate_id,
                registration_status="registered",
                message=f"You are already registered as {duplicate_id}.",
            )

        new_user_id = self.repository.allocate_user_id()
        stored = self.storage.save_images(new_user_id, filename, content, cropped)
        record = FaceRecord(
            user_id=new_user_id,
            filename=safe_filename,
            original_path=stored.original_path,
            cropped_path=stored.cropped_path,
            user_dir=stored.user_dir,
            embedding=embedding,
            image_hash=image_hash,
            model_version=self.settings.model_version,
            embedding_dim=embedding.shape[0],
        )
        self.repository.save_user(record)
        self._set_cache(record)
        return RegisterResult(
            success=True,
            user_id=new_user_id,
            registration_status="registered",
            message=f"User {new_user_id} registered successfully.",
        )

    def verify(self, filename: str | None, content_type: str | None, content: bytes) -> VerifyResult:
        with self._cache_lock:
            has_users = bool(self._cache)
        if not has_users:
            raise FaceServiceError("No registered users found. Please register users first.")

        _, embedding, _ = self._process_upload(filename, content_type, content)
        best_user_id, confidence = self._best_match(embedding)
        confidence = confidence or 0.0
        if best_user_id and confidence >= self.settings.threshold:
            self.repository.update_verification(best_user_id, confidence)
            with self._cache_lock:
                if best_user_id in self._cache:
                    self._cache[best_user_id].last_confidence = confidence
            return VerifyResult(
                success=True,
                user_id=best_user_id,
                confidence=round(confidence, 4),
                message="Verified",
                face_status="verified",
            )
        return VerifyResult(
            success=False,
            user_id=None,
            confidence=round(confidence, 4),
            message="Unverified",
            face_status="unverified",
        )

    def verify_by_id(
        self,
        user_id: str,
        filename: str | None,
        content_type: str | None,
        content: bytes,
    ) -> VerifyResult:
        requested_user_id = self.storage.sanitize_user_id(user_id)
        with self._cache_lock:
            record = self._cache.get(requested_user_id)
        if record is None:
            return VerifyResult(
                success=False,
                user_id=None,
                confidence=None,
                message=f"User ID '{requested_user_id}' not found.",
                face_status="unverified",
            )

        _, embedding, _ = self._process_upload(filename, content_type, content)
        confidence = self.compute_similarity(embedding, record.embedding)
        if confidence >= self.settings.threshold:
            self.repository.update_verification(requested_user_id, confidence)
            with self._cache_lock:
                self._cache[requested_user_id].last_confidence = confidence
            return VerifyResult(
                success=True,
                user_id=requested_user_id,
                confidence=round(confidence, 4),
                message="successfully verified",
                face_status="verified",
            )
        return VerifyResult(
            success=False,
            user_id=None,
            confidence=round(confidence, 4),
            message="Not verified",
            face_status="unverified",
        )

    def list_users(self) -> list[UserSummary]:
        with self._cache_lock:
            records = list(self._cache.values())
        return [
            UserSummary(
                user_id=record.user_id,
                filename=record.filename,
                image_hash=record.image_hash,
                model_version=record.model_version,
                last_confidence=record.last_confidence,
            )
            for record in records
        ]

    def image_path(self, user_id: str, image_type: str):
        safe_user_id = self.storage.sanitize_user_id(user_id)
        with self._cache_lock:
            record = self._cache.get(safe_user_id)
        if record is None:
            raise FaceServiceError(f"User ID '{safe_user_id}' not found.", status_code=404)
        if image_type == "original":
            return self.storage.resolve_record_path(record.original_path)
        if image_type == "cropped":
            return self.storage.resolve_record_path(record.cropped_path)
        raise FaceServiceError("image_type must be 'original' or 'cropped'.")

    def delete_user(self, user_id: str) -> None:
        safe_user_id = self.storage.sanitize_user_id(user_id)
        with self._cache_lock:
            record = self._cache.get(safe_user_id)
        if record is None:
            raise FaceServiceError(f"User ID '{safe_user_id}' not found.", status_code=404)
        deleted = self.repository.delete_user(safe_user_id)
        if not deleted:
            raise FaceServiceError(f"User ID '{safe_user_id}' not found.", status_code=404)
        with self._cache_lock:
            self._cache.pop(safe_user_id, None)
        try:
            self.storage.delete_user_dir(record.user_dir)
        except StorageError:
            logger.warning("Unable to delete image folder for %s", safe_user_id, exc_info=True)

    def clear_all(self) -> None:
        self.repository.clear_all()
        with self._cache_lock:
            self._cache = {}
        self.storage.clear_all()

    def stats(self) -> dict[str, object]:
        return self.repository.stats()

    def _process_upload(
        self,
        filename: str | None,
        content_type: str | None,
        content: bytes,
    ) -> tuple[Image.Image, np.ndarray, str]:
        self._validate_upload_metadata(filename, content_type, content)
        image_hash = hashlib.sha256(content).hexdigest()
        image = self._open_upload_image(content)

        self._ensure_model_loaded()
        self._inference_gate.acquire()
        try:
            cropped, face_tensor = self._detect_and_crop(image)
            embedding = self._extract_embedding(face_tensor)
        finally:
            self._inference_gate.release()
        return cropped, embedding, image_hash

    def _validate_upload_metadata(
        self,
        filename: str | None,
        content_type: str | None,
        content: bytes,
    ) -> None:
        if not content:
            raise FaceServiceError("Empty file uploaded.")
        if len(content) > self.settings.max_upload_bytes:
            raise FaceServiceError("Uploaded image is too large.", status_code=413)

        extension = FaceImageStorage.extension_from_filename(filename)
        if extension not in self.settings.allowed_extensions:
            raise FaceServiceError("Unsupported image extension.")

        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        if normalized_content_type not in self.settings.allowed_content_types:
            raise FaceServiceError("Unsupported or missing image content type.")

    def _open_upload_image(self, content: bytes) -> Image.Image:
        Image.MAX_IMAGE_PIXELS = self.settings.max_image_pixels
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                probe = Image.open(io.BytesIO(content))
                probe.verify()
            image = Image.open(io.BytesIO(content)).convert("RGB")
            return ImageOps.exif_transpose(image)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombWarning) as exc:
            raise FaceServiceError("Uploaded file is not a valid image.") from exc

    def _ensure_model_loaded(self) -> None:
        if self.model_loaded:
            return
        if self.settings.model_auto_load:
            self.load_models()
        if not self.model_loaded:
            raise FaceServiceError("Face recognition model is not ready.", status_code=503)

    def _detect_and_crop(self, img: Image.Image) -> tuple[Image.Image, object]:
        if max(img.size) > self.settings.max_image_dim:
            img = img.copy()
            img.thumbnail(
                (self.settings.max_image_dim, self.settings.max_image_dim),
                Image.Resampling.LANCZOS,
            )

        boxes, probabilities = self._mtcnn.detect(img)
        if boxes is None or probabilities is None or len(boxes) == 0:
            raise FaceServiceError(
                "Face registration was unsuccessful. Please upload a clear, well-lit face image."
            )

        valid = [
            (box, float(probability))
            for box, probability in zip(boxes, probabilities)
            if probability is not None
            and float(probability) >= self.settings.min_detection_probability
        ]
        if not valid:
            raise FaceServiceError(
                "Face registration was unsuccessful. Please upload a clear, well-lit face image."
            )
        if len(valid) > 1:
            raise FaceServiceError("Multiple faces detected. Please upload an image with one face.")

        best_box, _ = valid[0]
        x1, y1, x2, y2 = best_box.astype(int)
        width, height = img.size
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width))
        y2 = max(y1 + 1, min(y2, height))

        if x2 - x1 < self.settings.min_face_size or y2 - y1 < self.settings.min_face_size:
            raise FaceServiceError("Detected face is too small. Please upload a closer face image.")

        x1, y1, x2, y2 = self._expand_box((x1, y1, x2, y2), width, height)
        cropped = img.crop((x1, y1, x2, y2))
        face_tensor = self._mtcnn(img)
        if face_tensor is None:
            raise FaceServiceError("Face alignment failed.")
        return cropped, face_tensor

    def _extract_embedding(self, face_tensor: object) -> np.ndarray:
        torch = self._torch
        with torch.no_grad():
            embedding = self._model(face_tensor.unsqueeze(0).to(self._device))
            embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
        return embedding.cpu().numpy().flatten()

    def _best_match(self, embedding: np.ndarray) -> tuple[str | None, float | None]:
        best_user_id = None
        best_confidence = None
        with self._cache_lock:
            records: Iterable[FaceRecord] = list(self._cache.values())
        for record in records:
            confidence = self.compute_similarity(embedding, record.embedding)
            if best_confidence is None or confidence > best_confidence:
                best_user_id = record.user_id
                best_confidence = confidence
        return best_user_id, best_confidence

    def _set_cache(self, record: FaceRecord) -> None:
        with self._cache_lock:
            self._cache[record.user_id] = record

    def _expand_box(
        self,
        box: tuple[int, int, int, int],
        width: int,
        height: int,
        pad_ratio: float = 0.15,
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        box_width, box_height = x2 - x1, y2 - y1
        pad_x, pad_y = int(box_width * pad_ratio), int(box_height * pad_ratio)
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(width, x2 + pad_x),
            min(height, y2 + pad_y),
        )

    @staticmethod
    def compute_similarity(embedding_one: np.ndarray, embedding_two: np.ndarray) -> float:
        denominator = np.linalg.norm(embedding_one) * np.linalg.norm(embedding_two)
        if denominator == 0:
            return 0.0
        return float(np.dot(embedding_one, embedding_two) / denominator)
