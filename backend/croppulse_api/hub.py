"""In-process publish/subscribe hub for Server-Sent Events."""
from __future__ import annotations

import asyncio
import json
from typing import Any


class EventHub:
    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue] = set()
        self._closed = False

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def publish(self, event: str, data: Any) -> None:
        if self._closed:
            return
        message = (event, json.dumps(data, default=str))
        for q in list(self._subscribers):
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:  # slow client: drop oldest
                try:
                    q.get_nowait()
                    q.put_nowait(message)
                except Exception:  # noqa: BLE001
                    pass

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
