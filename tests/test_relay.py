"""The relay and the encryption, without a browser."""

import asyncio
import http.client
import json
import threading

import pytest
from borrowgpu import relay, secure
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect


@pytest.fixture(scope="module")
def address():
    found, ready = [], threading.Event()
    threading.Thread(target=lambda: asyncio.run(relay.run(0, "secret", ready=lambda a: (found.append(a), ready.set()), pages=("https://good.example",), most_megabytes=1)), daemon=True).start()
    assert ready.wait(10)
    return found[0]


def get(address, path):
    host = address.split("/")[2]
    connection = http.client.HTTPConnection(host, timeout=5)
    connection.request("GET", path)
    return connection.getresponse()


def test_page(address):
    page = get(address, "/secret/")
    assert page.status == 200 and b"BorrowGPU" in page.read() and "default-src 'none'" in page.headers["content-security-policy"]
    assert get(address, "/secret/assets/worker.js").headers["content-type"] == "text/javascript"
    for path in ("/", "/secret", "/secret/../pyproject.toml", "/secret/relay.py", "/other/"):
        assert get(address, path).status == 404


def test_other_pages_are_refused(address):
    with pytest.raises(InvalidStatus):
        connect(address.replace("http", "ws") + "client", origin="https://example.org")


def test_a_known_page_is_welcome(address):
    with connect(address.replace("http", "ws") + "tab", origin="https://good.example") as tab:
        assert json.loads(tab.recv())["type"] == "room"


def test_limit(address):
    base = address.replace("http", "ws")
    with connect(base + "tab") as tab, connect(base + "client") as client:
        client.send(json.dumps({"place": json.loads(tab.recv())["room"], "public": "p", "sealed": "s"}))
        tab.recv()
        tab.send(json.dumps({"type": "allow", "public": "q", "key": "k" * 24}))
        client.recv()
        for _ in range(9):
            client.send(bytes(2**17))
        with pytest.raises(ConnectionClosed, match="run your own"):
            client.recv()


def test_passing_on(address):
    base = address.replace("http", "ws")
    with connect(base + "tab") as tab, connect(base + "client") as client:
        first = json.loads(tab.recv())["room"]
        tab.send("ping")
        assert tab.recv() == "pong"
        tab.send(json.dumps({"type": "renew"}))  # the code on the page has expired
        room = json.loads(tab.recv())["room"]
        assert room != first
        client.send(json.dumps({"type": "servers", "place": room}))
        assert json.loads(client.recv()) == {"type": "servers", "servers": []}
        client.send(json.dumps({"place": room, "public": "p", "sealed": "s"}))
        assert json.loads(tab.recv()) == {"type": "asks", "place": room, "public": "p", "sealed": "s"}
        client.send(b"too early")
        tab.send(json.dumps({"type": "allow", "public": "q", "key": "k" * 24}))
        assert json.loads(client.recv()) == {"type": "welcome", "public": "q", "key": "k" * 24}
        client.send(b"one")
        assert tab.recv() == b"one"  # and nothing from before
        tab.send(b"two")
        assert client.recv() == b"two"
        with connect(base + "client") as other:  # the room is used up
            other.send(json.dumps({"place": room, "public": "p", "sealed": "s"}))
            with pytest.raises(ConnectionClosed, match="no tab has this code"):
                other.recv()
        tab.send(json.dumps({"type": "end"}))
        with pytest.raises(ConnectionClosed, match="ended on the page"):
            client.recv()
        assert json.loads(tab.recv())["room"] != room


def test_frames_cannot_be_changed_or_repeated():
    a, b = secure.Cipher(b"1" * 32, b"2" * 32), secure.Cipher(b"2" * 32, b"1" * 32)
    first, second = a.seal(0, b"hello"), a.seal(1, b"you")
    assert b"hello" not in first and b.open(first) == b"hello"
    for wrong in (first, b"\0" + second[1:], second[:-1] + bytes([second[-1] ^ 1])):
        with pytest.raises(ValueError):
            b.open(wrong)
    assert b.open(second) == b"you"
