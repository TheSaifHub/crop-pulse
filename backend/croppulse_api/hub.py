"""In-process publish/subscribe hub for Server-Sent Events.

``publish`` is safe to call from worker threads (simulator, sync routes): delivery
is always scheduled onto the event loop that owns the subscriber queues.
"""
from __future__ import annotations

import asyncio
import json
import threading
from typing import Any


class EventHub:
    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue] = set()
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: int | None = None

    def bind_loop(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()

    def subscribe(self) -> asyncio.Queue:
        if self._loop is None:
            self.bind_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def _deliver(self, message: tuple[str, str]) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()  # slow client: drop the oldest message
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(message)

    def publish(self, event: str, data: Any) -> None:
        if self._closed or not self._subscribers:
            return
        message = (event, json.dumps(data, default=str))
        if self._loop is None or threading.get_ident() == self._loop_thread:
            self._deliver(message)
        elif not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._deliver, message)

    def close(self) -> None:
        self._closed = True
        for q in list(self._subscribers):
            try:
                q.put_nowait(("__close__", "{}"))
            except asyncio.QueueFull:
                pass

    @property
    def closed(self) -> bool:
        return self._closed
