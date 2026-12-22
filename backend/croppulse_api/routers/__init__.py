from fastapi import FastAPI


def register_routers(app: FastAPI) -> None:
    from .. import startup  # noqa: F401  (registers start-up hooks)
    from . import compare, evaluation, model, samples, scans, system, telemetry

    for mod in (system, model, samples, scans, evaluation, telemetry, compare):
        app.include_router(mod.router, prefix="/api")
