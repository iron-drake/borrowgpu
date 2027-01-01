"""One message for everything: a line of JSON, then the numbers of the tensors, each starting at a multiple of 4 bytes."""

import json
import struct

import numpy as np


def pack(header: dict, tensors: list[np.ndarray]) -> bytes:
    tensors = [np.ascontiguousarray(t) if t.ndim else t for t in tensors]
    described = [{"shape": list(t.shape), "dtype": t.dtype.name} for t in tensors]
    text = json.dumps({**header, "tensors": described}, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    parts = [struct.pack("<I", len(text)), text]
    for t in tensors:
        data = t.tobytes()
        parts += [data, b"\0" * (-len(data) % 4)]
    return b"".join(parts)


def unpack(message: bytes) -> tuple[dict, list[np.ndarray]]:
    (length,) = struct.unpack_from("<I", message)
    header = json.loads(message[4 : 4 + length])
    at, tensors = 4 + length, []
    for t in header.pop("tensors"):
        dtype = np.dtype(t["dtype"])
        count = int(np.prod(t["shape"], dtype=np.int64))
        tensors.append(np.frombuffer(message, dtype, count, at).reshape(t["shape"]))
        at += -(-count * dtype.itemsize // 4) * 4
    return header, tensors
