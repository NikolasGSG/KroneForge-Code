import re
import traceback
from typing import Dict, Any
from fastapi import Request, FastAPI, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from utils.logger import log

def _sanitize_error_message(message: str) -> str:
    """
    Sanitizes error details by stripping absolute filesystem paths,
    bearer tokens, and internal memory addresses to prevent information disclosure.
    """
    if not message:
        return "An internal error occurred."
    
    # Strip Windows & Unix absolute paths
    sanitized = re.sub(r'[A-Za-z]:\\[^:\s\n]+', '[REDACTED_PATH]', message)
    sanitized = re.sub(r'/(?:home|Users|usr|etc|var|tmp)/[^\s\n]+', '[REDACTED_PATH]', sanitized)
    # Strip hex memory addresses
    sanitized = re.sub(r'0x[0-9a-fA-F]+', '[REDACTED_PTR]', sanitized)
    # Strip bearer tokens or keys
    sanitized = re.sub(r'(?:Bearer\s+|key=)[A-Za-z0-9_\-\.]{16,}', '[REDACTED_SECRET]', sanitized)
    return sanitized

async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """
    Handles standard HTTP exceptions (400, 401, 403, 404, 409, 429)
    preserving the intended HTTP status code and returning an RFC 7807 Problem Detail.
    """
    status_code = exc.status_code
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    sanitized_detail = _sanitize_error_message(detail)
    
    problem = {
        "type": f"urn:kroneforge:error:http-{status_code}",
        "title": exc.detail if status_code < 500 and len(detail) < 60 else "HTTP Request Error",
        "status": status_code,
        "detail": sanitized_detail,
        "instance": request.url.path
    }
    
    headers = getattr(exc, "headers", None) or {}
    headers["Content-Type"] = "application/problem+json"
    
    return JSONResponse(status_code=status_code, content=problem, headers=headers)

async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """
    Handles request validation errors (422) with RFC 7807 problem structure.
    """
    errors = exc.errors()
    simplified_errors = []
    for err in errors:
        loc = " -> ".join([str(p) for p in err.get("loc", [])])
        simplified_errors.append(f"{loc}: {err.get('msg', 'invalid')}")
    
    problem = {
        "type": "urn:kroneforge:error:validation",
        "title": "Request Validation Failed",
        "status": status.HTTP_422_UNPROCESSABLE_ENTITY,
        "detail": "; ".join(simplified_errors),
        "instance": request.url.path,
        "errors": exc.errors()
    }
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=problem,
        headers={"Content-Type": "application/problem+json"}
    )

async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Traps all unhandled server exceptions globally.
    Logs them securely via JSON logger and returns a sanitized RFC 7807 Problem Detail.
    Prevents stack trace leaks to API consumers.
    """
    log.error(f"Unhandled server error at {request.url.path}: {str(exc)}", exc_info=True)
    
    problem = {
        "type": "urn:kroneforge:error:internal",
        "title": "Internal Server Error",
        "status": status.HTTP_500_INTERNAL_SERVER_ERROR,
        "detail": "An unexpected error occurred in the Krone Engine. Internal telemetry captured.",
        "instance": request.url.path
    }
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=problem,
        headers={"Content-Type": "application/problem+json"}
    )

def setup_exception_handlers(app: FastAPI) -> None:
    """Registers comprehensive RFC 7807 exception boundaries with FastAPI."""
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, global_exception_handler)
