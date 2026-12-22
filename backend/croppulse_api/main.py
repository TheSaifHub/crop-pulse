"""FastAPI application factory.

One local process serves the JSON API under ``/api`` and the built React app
for every other path, so a browser refresh works on any screen.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from .config import Settings, load_settings

API_PREFIX = "/api"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from .state import AppState

        state = AppState(settings)
        app.state.cp = state
        await state.start()
        try:
            yield
        finally:
            await state.stop()

    app = FastAPI(title="CropPulse API", version="0.1.0", lifespan=lifespan)

    from .routers import register_routers

    register_routers(app)

    dist = settings.frontend_dist

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str, request: Request):
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="Unknown API route")
        if not dist.exists():
            return JSONResponse(
                {
                    "detail": "Frontend build not found. Run .\\setup.ps1 (or `npm run build` in frontend/).",
                },
                status_code=503,
            )
        candidate = (dist / full_path).resolve()
        if full_path and candidate.is_file() and _is_within(candidate, dist):
            return FileResponse(candidate, headers=_cache_headers(full_path))
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _cache_headers(path: str) -> dict[str, str]:
    if path.startswith("assets/"):
        return {"Cache-Control": "public, max-age=31536000, immutable"}
    return {"Cache-Control": "no-cache"}


app = None  # created lazily by ``croppulse_api.server``
