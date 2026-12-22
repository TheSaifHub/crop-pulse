from fastapi import FastAPI


def register_routers(app: FastAPI) -> None:
    from . import system

    app.include_router(system.router, prefix="/api")
