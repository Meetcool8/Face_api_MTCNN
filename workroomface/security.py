from __future__ import annotations

import secrets

from fastapi import HTTPException, status

from .config import Settings


def _matches(provided: str | None, expected: str) -> bool:
    if not provided or not expected:
        return False
    return secrets.compare_digest(provided, expected)


def validate_api_key(settings: Settings, api_key: str | None, admin_key: str | None) -> None:
    if not settings.security_enabled:
        return
    if not settings.api_key or not settings.admin_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API key security is enabled but keys are not configured.",
        )
    if _matches(api_key, settings.api_key) or _matches(admin_key, settings.admin_api_key):
        return
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key.")


def validate_admin_key(settings: Settings, admin_key: str | None) -> None:
    if not settings.security_enabled:
        return
    if not settings.admin_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin API key security is enabled but no admin key is configured.",
        )
    if _matches(admin_key, settings.admin_api_key):
        return
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid admin API key.")
