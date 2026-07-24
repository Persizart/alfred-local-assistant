from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class APIEvent:
    event_id: str
    sequence: int
    event_type: str
    created_at: str
    request_id: str | None
    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "sequence": self.sequence,
            "event_type": self.event_type,
            "created_at": self.created_at,
            "request_id": self.request_id,
            "data": dict(self.data),
        }


class EventBus:
    def __init__(
        self,
        *,
        queue_size: int = 256,
        heartbeat_seconds: int = 20,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size deve ser maior que zero.")
        if heartbeat_seconds < 1:
            raise ValueError("heartbeat_seconds deve ser maior que zero.")

        self.queue_size = queue_size
        self.heartbeat_seconds = heartbeat_seconds
        self._subscribers: set[asyncio.Queue[APIEvent]] = set()
        self._lock = asyncio.Lock()
        self._sequence = 0
        self._closed = False
        self._heartbeat_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._heartbeat_task is None:
            self._heartbeat_task = asyncio.create_task(
                self._heartbeat_loop(),
                name="alfred-api-heartbeat",
            )

    async def subscribe(self) -> asyncio.Queue[APIEvent]:
        if self._closed:
            raise RuntimeError("O barramento de eventos está fechado.")

        queue: asyncio.Queue[APIEvent] = asyncio.Queue(maxsize=self.queue_size)
        async with self._lock:
            self._subscribers.add(queue)
        return queue

    async def unsubscribe(self, queue: asyncio.Queue[APIEvent]) -> None:
        async with self._lock:
            self._subscribers.discard(queue)

    async def publish(
        self,
        event_type: str,
        *,
        data: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> APIEvent:
        event_type = str(event_type).strip()
        if not event_type:
            raise ValueError("event_type não pode ficar vazio.")

        async with self._lock:
            self._sequence += 1
            event = APIEvent(
                event_id=uuid.uuid4().hex,
                sequence=self._sequence,
                event_type=event_type,
                created_at=_utc_now(),
                request_id=request_id,
                data=dict(data or {}),
            )
            subscribers = tuple(self._subscribers)

        for queue in subscribers:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass

        return event

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        task = self._heartbeat_task
        self._heartbeat_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        async with self._lock:
            self._subscribers.clear()

    async def _heartbeat_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.heartbeat_seconds)
                await self.publish("api.heartbeat", data={"alive": True})
        except asyncio.CancelledError:
            raise
