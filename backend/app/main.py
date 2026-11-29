import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (BACKEND_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.api.v1.routes import router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.database.session import Base, SessionLocal, engine, get_db
from app.services.provider_service import seed_providers_catalog

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger("healthwise.main")


def seed_demo_providers() -> None:
    db = SessionLocal()
    try:
        added = seed_providers_catalog(db, include_v2_synthetic=settings.seed_synthetic_catalog)
        if added:
            logger.info("Seeded %d synthetic provider records", added)
    finally:
        db.close()


def init_database() -> None:
    Base.metadata.create_all(bind=engine)
    seed_demo_providers()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_database()
    yield


init_database()

app = FastAPI(
    title="HealthWise AI API",
    version="2.0.0",
    description="Healthcare navigation API. Educational use only; not a diagnostic or prescribing system.",
    lifespan=lifespan,
)

register_exception_handlers(app)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "http_request method=%s path=%s status=%s duration_ms=%s request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_cors_origins,
    # Authentication is a bearer token sent explicitly in Authorization;
    # browser cookies are not used by this API client.
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Accept", "Authorization", "Content-Type", "X-Request-ID"],
)
app.include_router(router)


@app.get("/health", tags=["health"])
def root_health(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "healthy", "database": "connected", "mode": "local-sqlite-or-configured-database"}
