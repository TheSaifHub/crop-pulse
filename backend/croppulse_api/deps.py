from __future__ import annotations

from typing import Iterator

from fastapi import Request
from sqlalchemy.orm import Session

from .state import AppState


def get_state(request: Request) -> AppState:
    return request.app.state.cp


def get_session(request: Request) -> Iterator[Session]:
    session = request.app.state.cp.Session()
    try:
        yield session
    finally:
        session.close()
