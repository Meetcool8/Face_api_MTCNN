from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable


def load_env_file(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE pairs without adding a runtime dependency."""
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _int_env(name: str, default: int) -> int:
    value = _env(name)
    if not value:
        return default
    return int(value)


def _float_env(name: str, default: float) -> float:
    value = _env(name)
    if not value:
        return default
    return float(value)


def _csv_env(name: str, default: Iterable[str]) -> tuple[str, ...]:
    value = _env(name)
    if not value:
        return tuple(default)
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    app_name: str = "WorkRoom Face Recognition API"
    app_version: str = "2.0.0"
    environment: str = "production"

    db_driver: str = "{ODBC Driver 17 for SQL Server}"
    db_server: str = ""
    db_name: str = ""
    db_username: str = ""
    db_password: str = ""
    db_trusted_connection: bool = False
    db_encrypt: str = ""
    db_trust_server_certificate: str = ""
    db_timeout_seconds: int = 10

    host: str = "0.0.0.0"
    port: int = 8888
    reload: bool = False
    enable_docs: bool = False
    cors_origins: tuple[str, ...] = ()

    storage_root: Path = Path("demo_data/images")
    id_prefix: str = "FR"
    threshold: float = 0.75
    max_image_dim: int = 480
    min_face_size: int = 80
    min_detection_probability: float = 0.90
    max_upload_bytes: int = 5 * 1024 * 1024
    max_image_pixels: int = 12_000_000
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    allowed_content_types: tuple[str, ...] = (
        "image/jpeg",
        "image/png",
        "image/webp",
    )

    model_name: str = "vggface2"
    model_version: str = "facenet-pytorch:vggface2"
    model_auto_load: bool = True
    inference_concurrency: int = 1

    security_enabled: bool = True
    api_key: str = ""
    admin_api_key: str = ""
    api_key_header: str = "X-API-Key"
    admin_key_header: str = "X-Admin-API-Key"

    @classmethod
    def from_env(cls) -> "Settings":
        load_env_file()
        return cls(
            app_name=_env("WORKROOMFACE_APP_NAME", cls.app_name),
            app_version=_env("WORKROOMFACE_APP_VERSION", cls.app_version),
            environment=_env("WORKROOMFACE_ENV", cls.environment),
            db_driver=_env("DB_DRIVER", cls.db_driver),
            db_server=_env("DB_SERVER"),
            db_name=_env("DB_NAME"),
            db_username=_env("DB_USERNAME"),
            db_password=_env("DB_PASSWORD"),
            db_trusted_connection=_bool_env("DB_TRUSTED_CONNECTION", False),
            db_encrypt=_env("DB_ENCRYPT"),
            db_trust_server_certificate=_env("DB_TRUST_SERVER_CERTIFICATE"),
            db_timeout_seconds=_int_env("DB_TIMEOUT_SECONDS", cls.db_timeout_seconds),
            host=_env("APP_HOST", cls.host),
            port=_int_env("APP_PORT", cls.port),
            reload=_bool_env("APP_RELOAD", cls.reload),
            enable_docs=_bool_env("APP_ENABLE_DOCS", cls.enable_docs),
            cors_origins=_csv_env("APP_CORS_ORIGINS", cls.cors_origins),
            storage_root=Path(_env("WORKROOMFACE_STORAGE_ROOT", str(cls.storage_root))),
            id_prefix=_env("WORKROOMFACE_ID_PREFIX", cls.id_prefix),
            threshold=_float_env("WORKROOMFACE_THRESHOLD", cls.threshold),
            max_image_dim=_int_env("WORKROOMFACE_MAX_IMAGE_DIM", cls.max_image_dim),
            min_face_size=_int_env("WORKROOMFACE_MIN_FACE_SIZE", cls.min_face_size),
            min_detection_probability=_float_env(
                "WORKROOMFACE_MIN_DETECTION_PROBABILITY",
                cls.min_detection_probability,
            ),
            max_upload_bytes=_int_env("WORKROOMFACE_MAX_UPLOAD_BYTES", cls.max_upload_bytes),
            max_image_pixels=_int_env("WORKROOMFACE_MAX_IMAGE_PIXELS", cls.max_image_pixels),
            allowed_extensions=_csv_env(
                "WORKROOMFACE_ALLOWED_EXTENSIONS",
                cls.allowed_extensions,
            ),
            allowed_content_types=_csv_env(
                "WORKROOMFACE_ALLOWED_CONTENT_TYPES",
                cls.allowed_content_types,
            ),
            model_name=_env("WORKROOMFACE_MODEL_NAME", cls.model_name),
            model_version=_env("WORKROOMFACE_MODEL_VERSION", cls.model_version),
            model_auto_load=_bool_env("WORKROOMFACE_MODEL_AUTO_LOAD", cls.model_auto_load),
            inference_concurrency=max(
                1,
                _int_env("WORKROOMFACE_INFERENCE_CONCURRENCY", cls.inference_concurrency),
            ),
            security_enabled=_bool_env("WORKROOMFACE_SECURITY_ENABLED", cls.security_enabled),
            api_key=_env("WORKROOMFACE_API_KEY", _env("APP_API_KEY")),
            admin_api_key=_env("WORKROOMFACE_ADMIN_API_KEY", _env("APP_ADMIN_API_KEY")),
            api_key_header=_env("WORKROOMFACE_API_KEY_HEADER", cls.api_key_header),
            admin_key_header=_env("WORKROOMFACE_ADMIN_KEY_HEADER", cls.admin_key_header),
        )

    @property
    def storage_root_resolved(self) -> Path:
        return self.storage_root.expanduser().resolve()

    def validation_errors(self) -> list[str]:
        errors: list[str] = []
        if not self.db_server:
            errors.append("DB_SERVER is required")
        if not self.db_name:
            errors.append("DB_NAME is required")
        if not self.db_trusted_connection:
            if not self.db_username:
                errors.append("DB_USERNAME is required unless DB_TRUSTED_CONNECTION=true")
            if not self.db_password:
                errors.append("DB_PASSWORD is required unless DB_TRUSTED_CONNECTION=true")
        if self.security_enabled:
            if not self.api_key:
                errors.append("WORKROOMFACE_API_KEY or APP_API_KEY is required")
            if not self.admin_api_key:
                errors.append("WORKROOMFACE_ADMIN_API_KEY or APP_ADMIN_API_KEY is required")
        if self.threshold <= 0 or self.threshold > 1:
            errors.append("WORKROOMFACE_THRESHOLD must be between 0 and 1")
        if self.max_upload_bytes <= 0:
            errors.append("WORKROOMFACE_MAX_UPLOAD_BYTES must be greater than zero")
        return errors


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
