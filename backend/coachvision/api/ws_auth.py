"""Authenticate once after upgrade so bearer credentials stay out of access logs."""

import asyncio

from fastapi import WebSocket


async def receive_access_token(websocket: WebSocket) -> str:
    # Keep this outside the pose processing loop. Only a small auth message
    # is allowed before the caller validates the signed access token.
    message = await asyncio.wait_for(websocket.receive_json(), timeout=10)
    token = message.get("token") if isinstance(message, dict) else None
    if not isinstance(token, str) or not 0 < len(token) <= 4096 or message.get("type") != "auth":
        raise ValueError("Expected authentication message")
    return token
