"""Hands out the page, and introduces a tab to the computer that has its code.

After that, the two talk directly if their networks allow it (see direct.py). If not, the data goes through here. Both
sides only call out, so neither needs an open port. What they send is encrypted (see secure.py): the relay passes it
on, cannot read it, and keeps nothing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import secrets
import time
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

WEB = Path(__file__).parent / "web"
FILES = {"": ("index.html", "text/html; charset=utf-8"), "assets/page.js": ("page.js", "text/javascript"), "assets/worker.js": ("worker.js", "text/javascript")}
LETTERS = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # without those that look alike
ROOM_SECONDS = 600
ATTEMPTS = 60  # per minute, from everybody
log = logging.getLogger("borrowgpu.relay")


@dataclass(eq=False)
class TabSide:
    socket: ServerConnection
    room: str | None = None
    room_ends: float = 0
    key: str | None = None  # to come back without a code
    client: ServerConnection | None = None
    asking: ServerConnection | None = None
    passed: int = 0  # bytes that went through here


class Relay:
    def __init__(self, path: str = "", most_tabs: int = 100, pages: tuple[str, ...] = (), most_megabytes: int | None = None):
        """`pages`: other web sites whose page may use this relay, as https://example.org. `most_megabytes`: what one
        connection may send through here, for a relay that is there for everybody."""
        self.pages, self.most_bytes = {p.rstrip("/") for p in pages}, most_megabytes and most_megabytes * 2**20
        self.base = f"/{path.strip('/')}/" if path.strip("/") else "/"
        self.most_tabs, self.tabs = most_tabs, set()
        self.attempts: list[float] = []
        self.files = {name: ((WEB / file).read_bytes(), kind) for name, (file, kind) in FILES.items()}
        # Changes with every build, so that open pages know when there is a newer one
        self.version = hashlib.sha256(b"".join(data for data, _ in self.files.values())).hexdigest()[:12]

    # The page

    def page(self, connection: ServerConnection, request: Request) -> Response | None:
        path, host = request.path.split("?")[0], request.headers.get("Host", "")
        name = path.removeprefix(self.base) if path.startswith(self.base) else None
        if name in ("tab", "client"):
            origin = request.headers.get("Origin")
            if origin and origin.split("://")[-1] != host and origin not in self.pages:
                return connection.respond(HTTPStatus.FORBIDDEN, "only for the page of this relay\n")
            return None
        if name not in self.files:
            return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")
        data, kind = self.files[name]
        safe = "".join(c for c in host if c.isalnum() or c in ".-:[]")
        policy = (
            f"default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'unsafe-inline'; "
            f"connect-src ws://{safe} wss://{safe}; frame-ancestors 'none'; base-uri 'none'"
        )
        headers = {"Content-Type": kind, "Content-Length": str(len(data)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        headers |= {"Referrer-Policy": "no-referrer", "Content-Security-Policy": policy, "Connection": "close"}
        return Response(200, "OK", Headers(headers), data)

    async def handle(self, socket: ServerConnection) -> None:
        role = socket.request.path.split("?")[0].removeprefix(self.base)
        try:
            await (self.tab if role == "tab" else self.client)(socket)
        except ConnectionClosed:
            pass
        finally:
            log.info("%s closed %s %s", role, socket.close_code, socket.close_reason)

    # A tab

    async def new_room(self, me: TabSide) -> None:
        taken = {t.room for t in self.tabs}
        while me.room is None or me.room in taken:
            me.room = "".join(secrets.choice(LETTERS) for _ in range(4))
        me.room_ends = time.monotonic() + ROOM_SECONDS + 20
        await say(me.socket, type="room", room=me.room, minutes=ROOM_SECONDS // 60, version=self.version)

    async def tab(self, socket: ServerConnection) -> None:
        if len(self.tabs) >= self.most_tabs:
            return await socket.close(4013, "this relay is full")
        me = TabSide(socket)
        self.tabs.add(me)
        try:
            await self.new_room(me)
            async for message in socket:
                if isinstance(message, bytes):
                    if me.client:
                        await self.pass_on(me, me.client, message)
                    continue
                if message == "ping":
                    await socket.send("pong")
                    continue
                order = json.loads(message)
                if order["type"] == "renew" and me.room:
                    me.room = None
                    await self.new_room(me)
                elif order["type"] == "allow" and me.asking:
                    old, me.client, me.asking = me.client, me.asking, None
                    me.key, me.passed = str(order["key"]), 0
                    if old:
                        await old.close(4009, "connected from somewhere else")
                    await say(me.client, type="welcome", public=order["public"], key=me.key)
                elif order["type"] == "refuse" and me.asking:
                    asking, me.asking = me.asking, None
                    await asking.close(4003, str(order.get("reason", "refused on the page"))[:100])
                    if not me.client and not me.key:
                        await self.new_room(me)
                elif order["type"] == "end":
                    others, me.asking, me.client, me.key = (me.asking, me.client), None, None, None
                    for other in others:
                        if other:
                            await other.close(4003, "ended on the page")
                    await self.new_room(me)
        finally:
            self.tabs.discard(me)
            why = socket.close_reason or "the tab was closed"
            for other in (me.asking, me.client):
                if other:
                    await other.close(4004, why)

    async def pass_on(self, tab: TabSide, to: ServerConnection, frame: bytes) -> None:
        """Waits while the receiver is slow, and so does the sender."""
        tab.passed += len(frame)
        if self.most_bytes and tab.passed > self.most_bytes:
            if tab.client:
                await tab.client.close(4020, "no direct connection, and this relay does not pass on that much; run your own")
            return
        try:
            await to.send(frame)
        except ConnectionClosed:
            pass

    # A computer that wants to compute

    async def client(self, socket: ServerConnection) -> None:
        now = time.monotonic()
        self.attempts = [t for t in self.attempts if t > now - 60]
        if len(self.attempts) >= ATTEMPTS:
            return await socket.close(4029, "too many attempts, wait a minute")
        self.attempts.append(now)
        try:
            hello = json.loads(await asyncio.wait_for(socket.recv(), 10))
            if hello.get("type") == "servers":  # this relay has none, and passes on data itself
                await say(socket, type="servers", servers=[])
                hello = json.loads(await asyncio.wait_for(socket.recv(), 30))
            place, public, sealed = (str(hello[k])[:20_000] for k in ("place", "public", "sealed"))
        except (ValueError, KeyError, TypeError, AttributeError, TimeoutError):
            return await socket.close(4000, "not understood")
        known = lambda t: place in (t.key, t.room if now < t.room_ends else None)
        mine = next((t for t in self.tabs if known(t) and not t.asking), None)
        if not mine:
            return await socket.close(4001, "no tab has this code" if len(place) == 4 else "that tab is gone")
        if place == mine.room:
            mine.room = None  # works once
        mine.asking = socket
        try:
            await say(mine.socket, type="asks", place=place, public=public, sealed=sealed)
            async for message in socket:
                if isinstance(message, bytes) and mine.client is socket:
                    await self.pass_on(mine, mine.socket, message)
        finally:
            if mine.asking is socket:
                mine.asking = None
                await say(mine.socket, type="gone")
                if not mine.client and not mine.key:
                    await self.new_room(mine)
            if mine.client is socket:
                mine.client = None
                await say(mine.socket, type="disconnected")


async def say(socket: ServerConnection, **message) -> None:
    try:
        await socket.send(json.dumps(message))
    except ConnectionClosed:
        pass


async def run(port: int, path: str = "", host: str = "127.0.0.1", ready=lambda address: None, **limits) -> None:
    relay = Relay(path, **limits)
    options = {"process_request": relay.page, "max_size": 2**20, "compression": None, "ping_interval": 30, "ping_timeout": 120}
    async with serve(relay.handle, host, port, **options) as server:
        actual = next(iter(server.sockets)).getsockname()[1]
        ready(f"http://{host}:{actual}{relay.base}")
        await server.serve_forever()
