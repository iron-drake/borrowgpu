"""A direct line to the tab with WebRTC. The relay then only introduces the two, and the data does not pass through it."""

from __future__ import annotations

import asyncio
import queue
import threading
from concurrent.futures import TimeoutError as Late

STUN = ["stun:stun.cloudflare.com:3478", "stun:stun.l.google.com:19302"]  # they tell a computer its public address
GATHERING, OPENING = 2.5, 8  # seconds
MOST_WAITING = 4 * 2**20


class Closed(Exception):
    pass


class DirectLine:
    """Looks like a socket: `send`, `recv`, `close`. The library wants asyncio, so that runs in a thread of its own."""

    def __init__(self, servers: list[dict] | None = None):
        """`servers`: TURN servers, which pass data on if there is no direct way."""
        import webrtc

        self._webrtc = webrtc
        self._received: queue.Queue = queue.Queue()
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True, name="borrowgpu-direct").start()
        self._opened = threading.Event()
        self._over = False
        try:
            self.offer = self._do(self._start(servers or []), 15)
        except BaseException:
            self.close()
            raise

    def _do(self, coroutine, seconds):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(seconds)

    async def _start(self, turn: list[dict]) -> str:
        server = self._webrtc.RTCIceServer
        servers = [server(urls=STUN), *(server(urls=t["urls"], username=t["username"], credential=t["credential"]) for t in turn)]
        self._peer = self._webrtc.RTCPeerConnection(self._webrtc.RTCConfiguration(ice_servers=servers))
        self._channel = self._peer.create_data_channel("borrowgpu")
        self._channel.on("open", lambda *_: self._opened.set())
        self._channel.on("message", lambda event: self._received.put(event.data))
        self._channel.on("close", lambda *_: self._end())
        self._peer.on("connectionstatechange", lambda *_: self._peer.connection_state in ("failed", "closed") and self._end())
        await self._peer.set_local_description(await self._peer.create_offer())
        for _ in range(int(GATHERING * 20)):
            if self._peer.ice_gathering_state == "complete":
                break
            await asyncio.sleep(0.05)
        return self._peer.local_description.sdp

    def _end(self) -> None:
        self._over = True
        self._received.put(None)

    def open(self, answer: str) -> bool:
        """With the answer of the tab. False if there is no direct way between the two networks."""
        try:
            self._do(self._peer.set_remote_description(self._webrtc.RTCSessionDescriptionInit(type="answer", sdp=answer)), 5)
        except (Late, Exception):
            return False
        return self._opened.wait(OPENING)

    def send(self, frame: bytes) -> None:
        async def send():
            while self._channel.buffered_amount > MOST_WAITING and not self._over:
                await asyncio.sleep(0.002)
            self._channel.send(frame)

        if self._over:
            raise Closed("the direct connection ended")
        self._do(send(), 120)

    def recv(self) -> bytes:
        frame = self._received.get()
        if frame is None:
            self._received.put(None)
            raise Closed("the direct connection ended")
        return bytes(frame)

    def close(self) -> None:
        async def stop():
            if peer := getattr(self, "_peer", None):
                result = peer.close()
                if asyncio.iscoroutine(result):
                    await result
            self._loop.stop()

        self._over = True
        if self._loop.is_running():
            asyncio.run_coroutine_threadsafe(stop(), self._loop)
