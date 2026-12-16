"""Run an app on a real uvicorn server, for checks TestClient can't make: what
goes on the wire during a WebSocket handshake, or a caller hanging up mid-handshake."""

import asyncio
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


@asynccontextmanager
async def running(app: FastAPI) -> AsyncIterator[int]:
    """Serve `app` on 127.0.0.1 for the duration of the block; yields the port."""
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off")
    )
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                task.result()
            await asyncio.sleep(0.01)
        yield port
    finally:
        server.should_exit = True
        await task


def upgrade_request(port: int, target: str, headers: dict[str, str] | None = None) -> bytes:
    headers = headers or {}
    lines = [
        f"GET {target} HTTP/1.1",
        *([] if "Host" in headers else [f"Host: 127.0.0.1:{port}"]),
        "Upgrade: websocket",
        "Connection: Upgrade",
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==",
        "Sec-WebSocket-Version: 13",
        *(f"{name}: {value}" for name, value in headers.items()),
    ]
    return ("\r\n".join(lines) + "\r\n\r\n").encode()


async def handshake(
    port: int, target: str, headers: dict[str, str] | None = None
) -> tuple[int, bytes]:
    """Send a raw upgrade request; return the response status and body."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(upgrade_request(port, target, headers))
        await writer.drain()
        head = await reader.readuntil(b"\r\n\r\n")
        status = int(head.split(b" ", 2)[1])
        length = next(
            (
                int(line.split(b":", 1)[1])
                for line in head.split(b"\r\n")
                if line.lower().startswith(b"content-length:")
            ),
            0,
        )
        body = await reader.readexactly(length) if status != 101 else b""
        return status, body
    finally:
        writer.close()
