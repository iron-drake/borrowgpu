"""The public relay, worker/index.ts, in Cloudflare's own program for developers."""

import json
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

HERE = Path(__file__).parent
PAGE = "https://good.example"
pytestmark = pytest.mark.skipif(not (HERE.parent / "node_modules/.bin/wrangler").exists() or not shutil.which("node"), reason="needs npm install")


def start_worker(port: int, folder: Path, **settings):
    """Gives the address and the process."""
    variables = [a for k, v in settings.items() for a in ("--var", f"{k}:{v}")]
    command = ["node_modules/.bin/wrangler", "dev", "-c", "worker/wrangler.jsonc", "--port", str(port), "--persist-to", str(folder), *variables]
    environment = {**os.environ, "WRANGLER_SEND_METRICS": "false", "CI": "1", "XDG_CONFIG_HOME": str(folder)}
    log = (folder / "worker.log").open("w")
    process = subprocess.Popen(command, cwd=HERE.parent, env=environment, stdout=log, stderr=log, start_new_session=True)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/nothing", timeout=2)
        except urllib.error.HTTPError:
            return f"ws://127.0.0.1:{port}/", process
        except OSError:
            time.sleep(0.5)
    raise RuntimeError((folder / "worker.log").read_text()[-2000:])


def stop_worker(process) -> None:
    os.killpg(process.pid, signal.SIGTERM)
    process.wait(20)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    address, process = start_worker(4341, tmp_path_factory.mktemp("worker"), PAGES=PAGE, TABS_PER_VISITOR=4, ATTEMPTS_PER_MINUTE=12)
    yield address
    stop_worker(process)


def visitor(number):
    return {"CF-Connecting-IP": f"203.0.113.{number}"}


def open_tab(base, who=1):
    return connect(base + "tab", origin=PAGE, additional_headers=visitor(who), legacy=True)


def open_client(base, who=2):
    return connect(base + "client", additional_headers=visitor(who), legacy=True)


def read(socket):
    return json.loads(socket.recv(timeout=10))


def write(socket, **message):
    socket.send(json.dumps(message))


def closed(socket) -> str:
    with pytest.raises(ConnectionClosed) as error:
        while True:
            socket.recv(timeout=10)
    return error.value.rcvd.reason


def test_introduction(base):
    with open_tab(base) as tab, open_client(base) as client:
        first = read(tab)
        assert first["type"] == "room" and len(first["room"]) == 4
        write(tab, type="renew")
        room = read(tab)["room"]
        assert room != first["room"]
        write(client, type="servers", place=room)
        assert read(client) == {"type": "servers", "servers": []}
        write(client, place=room, public="p", sealed="s")
        assert read(tab) == {"type": "asks", "place": room, "public": "p", "sealed": "s", "servers": []}
        client.send(b"too early")
        write(tab, type="allow", public="q", key="k" * 24)
        assert read(client) == {"type": "welcome", "public": "q", "key": "k" * 24, "passes": False}
        tab.send(b"the answer")
        assert client.recv(timeout=10) == b"the answer"
        client.send(b"short")
        assert tab.recv(timeout=10) == b"short"
        with open_client(base) as other:  # the code is used up
            write(other, place=room, public="p", sealed="s")
            assert closed(other) == "no tab has this code"
        # The same computer comes back with its key
        client.close()
        assert read(tab)["type"] == "disconnected"
        with open_client(base) as again:
            write(again, place="k" * 24, public="p", sealed="s")
            assert read(tab)["place"] == "k" * 24
            write(tab, type="allow", public="q", key="n" * 24)
            assert read(again)["type"] == "welcome"
            write(tab, type="end")
            assert closed(again) == "ended on the page"
        assert read(tab)["type"] == "room"


def test_refused(base):
    with open_tab(base) as tab, open_client(base) as client:
        room = read(tab)["room"]
        write(client, place=room, public="p", sealed="s")
        read(tab)
        write(tab, type="refuse", reason="the code is wrong")
        assert closed(client) == "the code is wrong"
        assert read(tab)["room"] != room


def test_tab_goes(base):
    with open_client(base, 3) as client:
        with open_tab(base) as tab:
            write(client, place=read(tab)["room"], public="p", sealed="s")
            read(tab)
            write(tab, type="allow", public="q", key="k")
            read(client)
        assert closed(client) == "the tab was closed"


def test_it_is_no_tunnel(base):
    with open_tab(base) as tab:
        place = read(tab)["room"]
        for who in (20, 21):
            with open_client(base, who) as client:
                write(client, place=place, public="p", sealed="s")
                while isinstance(message := tab.recv(timeout=10), bytes) or json.loads(message)["type"] != "asks":
                    pass
                place = "k" * 24
                write(tab, type="allow", public="q", key=place)
                read(client)
                for _ in range(5):
                    client.send(bytes(20_000))
                assert "run your own" in closed(client)
    with open_tab(base) as tab, open_client(base, 22) as client:
        write(client, place=read(tab)["room"], public="p", sealed="s")
        read(tab)
        write(tab, type="allow", public="q", key="k")
        read(client)
        write(client, type="no direct way")
        assert "run your own" in closed(client)


def test_only_for_our_page(base):
    for path, origin in (("tab", None), ("tab", "https://other.example"), ("client", PAGE)):
        with pytest.raises(InvalidStatus):
            connect(base + path, origin=origin, additional_headers=visitor(5))


def test_one_visitor_cannot_block_the_others(base):
    tabs = [open_tab(base, 50) for _ in range(4)]
    fifth = open_tab(base, 50)
    assert "too many tabs" in read(fifth)["reason"]
    reasons = []
    for _ in range(14):
        with open_client(base, 51) as client:
            try:
                write(client, place="AAAA", public="p", sealed="s")
                reasons.append(read(client)["reason"])
            except ConnectionClosed as error:
                reasons.append(error.rcvd.reason)
    assert reasons[0] == "no tab has this code" and "too many attempts" in reasons[-1]
    with open_tab(base, 52) as tab, open_client(base, 53) as client:  # somebody else
        write(client, place=read(tab)["room"], public="p", sealed="s")
        assert read(tab)["type"] == "asks"
    for tab in tabs:
        tab.close()


def test_nonsense(base):
    for message in ("no json", "[1", "null", json.dumps({"place": 5}), "x" * 70_000):
        with open_client(base, 60) as client:
            client.send(message)
            assert closed(client) in ("not understood", "that tab is gone", "no tab has this code")
