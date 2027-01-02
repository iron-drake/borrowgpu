"""The side of the computer without a GPU."""

from __future__ import annotations

import itertools
import json
import logging
import os
import platform
import threading
from typing import Any, Callable

import jax
import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as open_socket

from . import files
from .direct import Closed, DirectLine
from .recorder import Program, is_key, record
from .secure import Cipher, Handshake, split_code
from .wire import pack, unpack

RELAY = "https://borrowgpu.irondrake.dev/"  # introduces everybody who has no relay of their own. It does not pass on data
PIECE = 2**17  # WebRTC takes 2**18 at most
ON_THE_WAY = 8  # pieces that the tab has not confirmed yet
CONFIRMATION = 2
log = logging.getLogger("borrowgpu")


class TabError(Exception):
    """Something went wrong on the page, or the connection to it is gone."""


class RemoteArray:
    """A tensor in the memory of the other GPU. `gpu.get` brings it here."""

    def __init__(self, gpu: Tab, name: int, shape, dtype):
        self.gpu, self.id, self.shape, self.dtype = gpu, name, tuple(shape), np.dtype(dtype)

    def __repr__(self):
        return f"RemoteArray({self.dtype}{list(self.shape)})"

    def __del__(self):
        self.gpu._unused.append(self.id)


def connect(code: str | None = None, url: str | None = None, name: str | None = None, direct: bool = True) -> Tab:
    """Connects with a tab. It shows `code`, and somebody has to click "Allow" there.

    Later calls need no code: they use the last connection, until it is ended on the page or the tab is closed. `url` is
    the address of a relay. Without it: BORROWGPU_URL, or a relay that runs on this computer, or the public one.

    The data goes directly to the tab if the two networks allow it. Otherwise, or if `direct` is False, it goes through the
    relay, if that passes on data. The public one does not.
    """
    if code:
        place, secret = split_code(code)
        url = url or os.environ.get("BORROWGPU_URL") or files.read(files.RELAY).get("url") or RELAY
    else:
        saved = files.read(files.KEY)
        if not saved:
            raise TabError("the code from the page is missing")
        place, secret, url = saved["key"], bytes.fromhex(saved["secret"]), url or saved["url"]
    address = url.rstrip("/").replace("http", "ws", 1) + "/client"
    socket = open_socket(address, max_size=2**21, compression=None, ping_interval=20, ping_timeout=120, legacy=True)
    try:
        servers = []
        if direct:
            socket.send(json.dumps({"type": "servers", "place": place}))
            servers = hear(socket, 20)["servers"]
        line = open_line(servers) if direct else None
        message = {"name": name or f"Python on {platform.node()}", "offer": line and line.offer, "confirms": True}
        handshake = Handshake(place, secret, message)
        socket.send(json.dumps(handshake.hello))
        welcome = hear(socket, 300)
    except ConnectionClosed as error:
        raise TabError(f"not connected: {error.rcvd.reason if error.rcvd else error}") from None
    except TimeoutError:
        socket.close()
        raise TabError("nobody allowed the connection on the page") from None
    cipher, later = handshake.finish(welcome["public"])
    tab = Tab(socket, cipher, line)
    files.write(files.KEY, {"url": url, "key": welcome["key"], "secret": later.hex()})
    if not tab.direct and welcome.get("passes") is False:
        socket.send(json.dumps({"type": "no direct way"}))
        try:
            socket.recv(timeout=10)
            reason = "no direct way between the two networks"
        except ConnectionClosed as error:
            reason = error.rcvd.reason if error.rcvd else str(error)
        tab.close()
        raise TabError(f"not connected: {reason}")
    return tab


def hear(socket, seconds: float) -> dict:
    """What the relay says."""
    message = json.loads(socket.recv(timeout=seconds))
    if message["type"] == "refused":
        socket.close()
        raise TabError(f"not connected: {message['reason']}")
    return message


def open_line(servers: list[dict]) -> DirectLine | None:
    try:
        return DirectLine(servers)
    except Exception as error:  # no network for it, or no such library for this computer: the relay can do it
        log.info("no direct connection: %s", error)
        return None


class Tab:
    def __init__(self, relay, cipher: Cipher, line: DirectLine | None = None):
        self._relay, self._line, self._cipher, self._lock = relay, line, cipher, threading.Lock()
        self._socket = relay
        try:
            self.facts, _ = unpack(self._receive())  # proves that the tab knows the secret
        except ValueError:
            self.close()
            raise TabError("the other side does not know the code") from None
        except ConnectionClosed as error:
            raise TabError(f"not connected: {error.rcvd.reason if error.rcvd else error}") from None
        answer = self.facts.pop("answer", None)
        self.direct = bool(line and answer and line.open(answer))
        if self.direct:
            self._socket = line  # the tab answers on the line on which it was asked
        elif line:
            line.close()
        # Ids never come back, also not in a later connection to the same tab, which still has the tensors of this one.
        self._ids = itertools.count(int.from_bytes(os.urandom(5)) << 12)
        self._unused: list[int] = []
        self._programs: dict[Any, tuple[int, Program]] = {}

    def __repr__(self):
        return f"Tab({self.facts['gpu']}, {'directly connected' if self.direct else 'through the relay'})"

    def close(self):
        if self._line:
            self._line.close()
        self._relay.close()

    def _ask(self, header: dict, tensors=(), on_progress: Callable | None = None) -> tuple[dict, list[np.ndarray]]:
        with self._lock:
            unused, self._unused = self._unused, []
            message = pack({"free": unused, "label": header["type"], **header}, list(tensors))
            try:
                open_pieces = 0
                for at in range(0, len(message), PIECE):
                    last = at + PIECE >= len(message)
                    self._socket.send(self._cipher.seal(int(last), message[at : at + PIECE]))
                    open_pieces += 1
                    while open_pieces >= ON_THE_WAY:
                        open_pieces -= self._socket.recv()[0] == CONFIRMATION
                while True:
                    answer, results = unpack(self._receive())
                    if answer["type"] == "failed":
                        raise TabError(answer["error"])
                    if answer["type"] == "done":
                        return answer, results
                    if on_progress:
                        on_progress(answer)
            except (ConnectionClosed, Closed) as error:
                raise TabError(f"the connection is gone: {self._why(error)}") from None

    def _why(self, error) -> str:
        """The relay knows more than the direct line: for example that somebody ended the connection on the page."""
        if isinstance(error, Closed):
            try:
                self._relay.recv(timeout=2)
            except ConnectionClosed as closed:
                error = closed
            except TimeoutError:
                return str(error)
        return error.rcvd.reason if getattr(error, "rcvd", None) else str(error)

    def _receive(self) -> bytes:
        """The next whole message."""
        pieces = []
        while True:
            frame = self._socket.recv()
            if frame[0] == CONFIRMATION:
                continue
            pieces.append(self._cipher.open(frame))
            if self._socket is self._relay:  # it may be slow, and the tab should not send faster than this arrives
                self._socket.send(bytes([CONFIRMATION]))
            if frame[0]:
                return b"".join(pieces)

    def put(self, tree):
        """Copies tensors to the other GPU."""
        leaves, structure = jax.tree.flatten(tree)
        # Inside of the function, a key for random numbers is an array, as from jax.random.PRNGKey.
        leaves = [jax.random.key_data(x) if is_key(x) else x for x in leaves]
        # JAX decides about types: 64 bits become 32.
        arrays = [None if isinstance(x, RemoteArray) else np.asarray(jax.numpy.asarray(x)) for x in leaves]
        new = [RemoteArray(self, next(self._ids), a.shape, a.dtype) if a is not None else x for x, a in zip(leaves, arrays)]
        sent = [(x.id, a) for x, a in zip(new, arrays) if a is not None]
        if sent:
            self._ask({"type": "put", "ids": [i for i, _ in sent]}, [a for _, a in sent])
        return jax.tree.unflatten(structure, new)

    def get(self, tree):
        """Brings tensors here, as NumPy arrays."""
        leaves, structure = jax.tree.flatten(tree)
        _, arrays = self._ask({"type": "get", "ids": [x.id for x in leaves]})
        return jax.tree.unflatten(structure, arrays)

    def _program(self, function: Callable, args: tuple, label: str) -> tuple[int, Program]:
        leaves, structure = jax.tree.flatten(args)
        key = (function, structure, tuple((x.shape, str(x.dtype)) for x in leaves))
        if key not in self._programs:
            program = record(function, *args)
            name = next(self._ids)
            self._ask({"type": "program", "id": name, "program": program.header(), "label": label}, program.constants)
            self._programs[key] = name, program
        return self._programs[key]

    def _new(self, types: list[dict]) -> list[RemoteArray]:
        return [RemoteArray(self, next(self._ids), t["shape"], t["dtype"]) for t in types]

    def run(self, function: Callable, *args):
        """Computes `function(*args)` there. The results stay there, too."""
        label = getattr(function, "__name__", "function")
        args = self.put(args)
        name, program = self._program(function, args, label)
        results = self._new(program.out_types)
        header = {"type": "run", "program": name, "inputs": ids(args), "outputs": ids(results), "label": label}
        self.last, _ = self._ask(header)
        return jax.tree.unflatten(program.out_tree, results)

    def loop(self, step: Callable, state, steps: int, *rest, first: int = 0, on_progress: Callable | None = None, label=None):
        """Computes `state, report = step(state, number, *rest)` there again and again.

        `report` is a dictionary of single numbers, for example `{"loss": loss}`. Returns the last state, which stays
        there, and for every name all numbers in a row. `on_progress` is called several times per second with them.
        """
        state, rest = self.put((state, rest))
        args = (state, jax.ShapeDtypeStruct((), np.int32), *rest)
        label = label or getattr(step, "__name__", "step")
        name, program = self._program(step, args, label)
        kinds = [(x.shape, str(x.dtype)) for x in jax.tree.leaves(state)]
        after = [(tuple(t["shape"]), t["dtype"]) for t in program.out_types]
        empty = jax.tree.unflatten(program.out_tree, range(len(after)))
        if not (isinstance(empty, tuple) and len(empty) == 2 and isinstance(empty[1], dict)):
            raise TypeError("the step has to return the new state and a dictionary of numbers")
        if jax.tree.structure(empty[0]) != jax.tree.structure(state) or after[: len(kinds)] != kinds:
            raise TypeError("the new state has to have the same form, shapes and types as the old one")
        if any(shape for shape, _ in after[len(kinds) :]):
            raise TypeError("only single numbers can be reported")
        names = list(jax.tree.leaves({k: k for k in empty[1]}))
        results = self._new(program.out_types[: len(kinds)])
        reported = []

        def progress(news):
            reported.extend(news["values"])
            if on_progress:
                on_progress({**news, "values": {n: [row[i] for row in news["values"]] for i, n in enumerate(names)}})

        header = {"type": "loop", "program": name, "state": ids(state), "rest": ids(rest), "outputs": ids(results)}
        header |= {"first": first, "steps": steps, "names": names, "label": label}
        self.last, _ = self._ask(header, on_progress=progress)
        return jax.tree.unflatten(jax.tree.structure(state), results), {n: [r[i] for r in reported] for i, n in enumerate(names)}


def ids(tree) -> list[int]:
    return [x.id for x in jax.tree.leaves(tree)]
