from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class RegisterResponse(BaseModel):
    status: str
    success: bool
    user_id: str
    registration_status: str
    message: str


class VerifyResponse(BaseModel):
    status: str
    success: bool
    user_id: Optional[str] = None
    confidence: Optional[float] = None
    message: str
    face_status: Optional[str] = None


class UserSummary(BaseModel):
    user_id: str
    filename: str = ""
    image_hash: Optional[str] = None
    model_version: Optional[str] = None
    last_confidence: Optional[float] = None


class UsersResponse(BaseModel):
    total_users: int
    users: list[UserSummary]


class StatsResponse(BaseModel):
    total_users: int
    recent_verifications_7days: int
    average_confidence: Optional[float] = None
    latest_users: list[dict[str, str]]


class HealthResponse(BaseModel):
    status: str
    ready: bool
    issues: list[str]
    model_loaded: bool
    cache_loaded: bool
    database_connected: bool
