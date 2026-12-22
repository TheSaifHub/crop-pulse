from fastapi import FastAPI


def register_routers(app: FastAPI) -> None:
    from .. import startup  # noqa: F401  (registers start-up hooks)
    from . import model, samples, scans, system

    for mod in (system, model, samples, scans):
        app.include_router(mod.router, prefix="/api")
