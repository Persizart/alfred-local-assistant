from __future__ import annotations

import asyncio
from contextlib import suppress

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from api.security import validate_websocket_key


router = APIRouter(tags=["eventos"])


async def _send_events(websocket: WebSocket, queue) -> None:
    while True:
        event = await queue.get()
        await websocket.send_json(event.to_dict())


@router.websocket("/events")
async def events_socket(websocket: WebSocket) -> None:
    if not validate_websocket_key(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    bus = websocket.app.state.event_bus
    queue = await bus.subscribe()
    sender = asyncio.create_task(
        _send_events(websocket, queue),
        name="alfred-api-websocket-sender",
    )

    await websocket.send_json(
        {
            "event_type": "api.connected",
            "data": {
                "message": "Conexão de eventos do Alfred estabelecida.",
                "commands": ["ping"],
            },
        }
    )

    try:
        while True:
            message = await websocket.receive_json()
            message_type = str(message.get("type", "")).strip().casefold()

            if message_type == "ping":
                await websocket.send_json(
                    {
                        "event_type": "api.pong",
                        "data": {"alive": True},
                    }
                )
            else:
                await websocket.send_json(
                    {
                        "event_type": "api.client_error",
                        "data": {"message": "Comando WebSocket desconhecido."},
                    }
                )
    except WebSocketDisconnect:
        pass
    finally:
        sender.cancel()
        with suppress(asyncio.CancelledError):
            await sender
        await bus.unsubscribe(queue)
