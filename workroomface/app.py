from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .config import Settings, get_settings
from .face_service import FaceRecognitionService, FaceServiceError, RegisterResult, VerifyResult
from .repository import RepositoryError, SqlServerFaceRepository
from .schemas import HealthResponse, RegisterResponse, StatsResponse, UsersResponse, VerifyResponse
from .security import validate_admin_key, validate_api_key
from .storage import FaceImageStorage, StorageError

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    face_service: FaceRecognitionService | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    service = face_service or FaceRecognitionService(
        settings=settings,
        repository=SqlServerFaceRepository(settings),
        storage=FaceImageStorage(settings),
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.settings = settings
        application.state.face_service = service
        try:
            await asyncio.to_thread(service.startup)
        except Exception:
            logger.exception("Application startup completed with service initialization errors")
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url="/redoc" if settings.enable_docs else None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
        lifespan=lifespan,
    )

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=[settings.api_key_header, settings.admin_key_header, "Content-Type"],
        )

    @app.middleware("http")
    async def add_request_id(request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    async def require_api_key(
        x_api_key: str | None = Header(default=None, alias=settings.api_key_header),
        x_admin_api_key: str | None = Header(default=None, alias=settings.admin_key_header),
    ) -> None:
        validate_api_key(settings, x_api_key, x_admin_api_key)

    async def require_admin_key(
        x_admin_api_key: str | None = Header(default=None, alias=settings.admin_key_header),
    ) -> None:
        validate_admin_key(settings, x_admin_api_key)

    async def read_upload(file: UploadFile) -> bytes:
        content = await file.read(settings.max_upload_bytes + 1)
        if len(content) > settings.max_upload_bytes:
            raise FaceServiceError("Uploaded image is too large.", status_code=413)
        return content

    def service_error_to_http(exc: FaceServiceError) -> HTTPException:
        return HTTPException(status_code=exc.status_code, detail=exc.message)

    @app.post(
        "/register",
        response_model=RegisterResponse,
        dependencies=[Depends(require_api_key)],
    )
    async def register_user(
        file: UploadFile = File(...),
        user_id: str | None = Form(None),
    ) -> RegisterResponse:
        try:
            content = await read_upload(file)
            result: RegisterResult = await asyncio.to_thread(
                service.register,
                file.filename,
                file.content_type,
                content,
                user_id,
            )
            return register_response(result)
        except FaceServiceError as exc:
            if exc.status_code >= 500:
                raise service_error_to_http(exc) from exc
            return register_response(
                RegisterResult(
                    success=False,
                    user_id="",
                    registration_status="not_registered",
                    message=exc.message,
                )
            )
        except (RepositoryError, StorageError) as exc:
            logger.exception("Registration failed")
            raise HTTPException(status_code=500, detail="Registration failed.") from exc

    @app.post("/verify", response_model=VerifyResponse, dependencies=[Depends(require_api_key)])
    async def verify_user(file: UploadFile = File(...)) -> VerifyResponse:
        try:
            content = await read_upload(file)
            result: VerifyResult = await asyncio.to_thread(
                service.verify,
                file.filename,
                file.content_type,
                content,
            )
            return verify_response(result)
        except FaceServiceError as exc:
            if exc.status_code >= 500:
                raise service_error_to_http(exc) from exc
            return verify_response(
                VerifyResult(
                    success=False,
                    user_id=None,
                    confidence=None,
                    message=exc.message,
                    face_status="unverified",
                )
            )
        except RepositoryError as exc:
            logger.exception("Verification failed")
            raise HTTPException(status_code=500, detail="Verification failed.") from exc

    @app.post("/verifyById", response_model=VerifyResponse, dependencies=[Depends(require_api_key)])
    async def verify_user_by_id(
        user_id: str = Form(...),
        file: UploadFile = File(...),
    ) -> VerifyResponse:
        try:
            content = await read_upload(file)
            result: VerifyResult = await asyncio.to_thread(
                service.verify_by_id,
                user_id,
                file.filename,
                file.content_type,
                content,
            )
            return verify_response(result)
        except FaceServiceError as exc:
            if exc.status_code >= 500:
                raise service_error_to_http(exc) from exc
            return verify_response(
                VerifyResult(
                    success=False,
                    user_id=None,
                    confidence=None,
                    message=exc.message,
                    face_status="unverified",
                )
            )
        except RepositoryError as exc:
            logger.exception("Verification by ID failed")
            raise HTTPException(status_code=500, detail="Verification failed.") from exc

    @app.get("/users", response_model=UsersResponse, dependencies=[Depends(require_admin_key)])
    async def get_registered_users() -> UsersResponse:
        users = service.list_users()
        return UsersResponse(total_users=len(users), users=users)

    @app.delete("/users/{user_id}", dependencies=[Depends(require_admin_key)])
    async def delete_user(user_id: str) -> dict[str, str]:
        try:
            await asyncio.to_thread(service.delete_user, user_id)
            return {"status": "success", "message": f"User {user_id} deleted successfully."}
        except FaceServiceError as exc:
            raise service_error_to_http(exc) from exc

    @app.delete("/users", dependencies=[Depends(require_admin_key)])
    async def clear_all_users() -> dict[str, str]:
        await asyncio.to_thread(service.clear_all)
        return {"status": "success", "message": "All users and images cleared successfully."}

    @app.get("/users/{user_id}/images/{image_type}", dependencies=[Depends(require_admin_key)])
    async def get_user_image(user_id: str, image_type: str) -> FileResponse:
        try:
            image_path = await asyncio.to_thread(service.image_path, user_id, image_type)
        except FaceServiceError as exc:
            raise service_error_to_http(exc) from exc
        if not image_path.exists():
            raise HTTPException(status_code=404, detail="Image file not found.")
        return FileResponse(image_path)

    @app.delete("/database", dependencies=[Depends(require_admin_key)])
    async def clear_database() -> dict[str, str]:
        await asyncio.to_thread(service.clear_all)
        return {"status": "success", "message": "Database and images cleared successfully."}

    @app.get("/stats", response_model=StatsResponse, dependencies=[Depends(require_admin_key)])
    async def get_database_stats() -> StatsResponse:
        try:
            return StatsResponse(**await asyncio.to_thread(service.stats))
        except RepositoryError as exc:
            raise HTTPException(status_code=500, detail="Failed to retrieve database statistics.") from exc

    @app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready", response_model=HealthResponse)
    async def health_ready() -> JSONResponse:
        state = await asyncio.to_thread(service.readiness)
        payload = HealthResponse(
            status="ready" if state["ready"] else "not_ready",
            ready=bool(state["ready"]),
            issues=list(state["issues"]),
            model_loaded=bool(state["model_loaded"]),
            cache_loaded=bool(state["cache_loaded"]),
            database_connected=bool(state["database_connected"]),
        )
        return JSONResponse(
            status_code=200 if payload.ready else 503,
            content=payload.model_dump(),
        )

    @app.get("/status")
    async def legacy_status() -> dict[str, str]:
        state = await asyncio.to_thread(service.readiness)
        return {
            "status": "True" if state["ready"] else "False",
            "message": "WorkRoom Face Recognition API is running",
        }

    @app.get("/")
    async def root() -> dict[str, object]:
        return {
            "message": settings.app_name,
            "version": settings.app_version,
            "endpoints": {
                "POST /register": "Register or update a user with a face image",
                "POST /verify": "Verify a user by face image",
                "POST /verifyById": "Verify a specific user ID by face image",
                "GET /health/live": "Liveness check",
                "GET /health/ready": "Readiness check",
            },
        }

    return app


def register_response(result: RegisterResult) -> RegisterResponse:
    return RegisterResponse(
        status="true" if result.success else "false",
        success=result.success,
        user_id=result.user_id,
        registration_status=result.registration_status,
        message=result.message,
    )


def verify_response(result: VerifyResult) -> VerifyResponse:
    return VerifyResponse(
        status="true" if result.success else "false",
        success=result.success,
        user_id=result.user_id,
        confidence=result.confidence,
        message=result.message,
        face_status=result.face_status,
    )


app = create_app()
