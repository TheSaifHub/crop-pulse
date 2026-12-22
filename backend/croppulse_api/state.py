"""Process-wide application state: database, event hub, model and simulator."""
from __future__ import annotations

import asyncio
import logging

from .config import Settings
from .db import make_engine, make_session_factory
from .hub import EventHub

log = logging.getLogger("croppulse")


class AppState:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.engine = make_engine(settings.db_path)
        self.Session = make_session_factory(self.engine)
        self.hub = EventHub()
        self._tasks: list[asyncio.Task] = []
        self.shutting_down = asyncio.Event()
        self.extensions: dict[str, object] = {}

    async def start(self) -> None:
        for hook in _START_HOOKS:
            await hook(self)

    async def stop(self) -> None:
        self.shutting_down.set()
        self.hub.close()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self.engine.dispose()

    def spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.append(task)
        return task


_START_HOOKS: list = []


def on_start(fn):
    """Register an async start hook ``fn(state)``."""
    _START_HOOKS.append(fn)
    return fn
