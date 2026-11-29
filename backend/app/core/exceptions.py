from typing import Any

from app.core.logging import get_logger
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = get_logger("healthwise.exceptions")


class AppError(Exception):
    """Base application error translated into a consistent JSON response."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        code: str = "bad_request",
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details


class NotFoundError(AppError):
    def __init__(self, message: str = "Resource not found", details: Any = None) -> None:
        super().__init__(message, status_code=status.HTTP_404_NOT_FOUND, code="not_found", details=details)


class ConflictError(AppError):
    def __init__(self, message: str = "Resource already exists", details: Any = None) -> None:
        super().__init__(message, status_code=status.HTTP_409_CONFLICT, code="conflict", details=details)


class AuthenticationError(AppError):
    def __init__(self, message: str = "Authentication required", details: Any = None) -> None:
        super().__init__(message, status_code=status.HTTP_401_UNAUTHORIZED, code="unauthorized", details=details)


class AuthorizationError(AppError):
    def __init__(self, message: str = "Insufficient permissions", details: Any = None) -> None:
        super().__init__(message, status_code=status.HTTP_403_FORBIDDEN, code="forbidden", details=details)


class ValidationAppError(AppError):
    def __init__(self, message: str = "Invalid request parameters", details: Any = None) -> None:
        super().__init__(
            message,
            status_code=422,
            code="validation_error",
            details=details,
        )


class RateLimitExceededError(AppError):
    def __init__(self, message: str = "Too many requests. Please try again later.", retry_after: int = 60) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code="rate_limit_exceeded",
            details={"retry_after_seconds": retry_after},
        )
        self.retry_after = retry_after


def _error_payload(
    request: Request,
    code: str,
    message: str,
    detail: Any = None,
    details: Any = None,
) -> dict[str, Any]:
    request_id = getattr(request.state, "request_id", None)
    return {
        "detail": detail if detail is not None else message,
        "error": {
            "code": code,
            "message": message,
            "details": details,
            "request_id": request_id,
        },
    }


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        headers = {}
        if isinstance(exc, RateLimitExceededError):
            headers["Retry-After"] = str(exc.retry_after)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                request,
                code=exc.code,
                message=exc.message,
                detail=exc.message,
                details=exc.details,
            ),
            headers=headers,
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(request: Request, exc: HTTPException) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "Request failed"
        code = f"http_{exc.status_code}"
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                request,
                code=code,
                message=message,
                detail=exc.detail,
            ),
            headers=exc.headers or {},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {
                "loc": list(err.get("loc", [])),
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=_error_payload(
                request,
                code="validation_error",
                message="Request validation failed",
                detail=errors,
                details=errors,
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error processing %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                request,
                code="internal_server_error",
                message="An unexpected internal error occurred.",
            ),
        )
