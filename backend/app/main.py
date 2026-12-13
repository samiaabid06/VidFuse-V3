from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api import analysis, auth, health, jobs, videos
from app.core.config import get_settings
from app.services.worker_supervisor import WorkerSupervisor

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Fail fast: tokens cannot be signed safely without a secret (ENV-CONTRACT.md, section B).
    if settings.jwt_secret_key is None:
        raise RuntimeError(
            "JWT_SECRET_KEY is not set. Generate one with: "
            'python -c "import secrets; print(secrets.token_urlsafe(64))" '
            "and put it in your .env file."
        )
    # Uploads are processed by a separate process (app/worker.py), started here.
    supervisor = WorkerSupervisor() if settings.worker_autostart else None
    if supervisor:
        supervisor.start()
    try:
        yield
    finally:
        if supervisor:
            supervisor.stop()

app = FastAPI(
    title="VidFuse-V3 API",
    version=__version__,
    description="Backend API of VidFuse-V3, a multimodal video summarization platform.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, exc: RequestValidationError):
    # FastAPI's default 422 body echoes the submitted values, which would include passwords.
    errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,  # needed later for the refresh-token cookie
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(auth.router, prefix="/api/v1")
app.include_router(videos.router, prefix="/api/v1")
app.include_router(jobs.router, prefix="/api/v1")
app.include_router(analysis.router, prefix="/api/v1")
app.include_router(analysis.capabilities_router, prefix="/api/v1")


@app.get("/", tags=["root"])
def root() -> dict:
    return {
        "name": app.title,
        "version": __version__,
        "docs": "/docs",
        "health": "/api/v1/health",
    }
