"""Encryption between Python and the tab. The relay in between only sees how much is sent, and when.

The code on the page has two parts. The first four letters are the room: the relay uses them to find the tab. The other
twelve are a secret that the relay never gets. Both sides make new keys for every connection (ECDH with P-256), and mix
in the secret. So whoever does not know the secret can neither listen nor step in between, and a code that becomes known
later does not open what was sent before. The other half of this is src/secure.ts.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

ROOM, SECRET = 4, 12


def split_code(code: str) -> tuple[str, bytes]:
    letters = "".join(c for c in code.upper() if c.isalnum())
    if len(letters) != ROOM + SECRET:
        raise ValueError(f"a code has {ROOM + SECRET} letters and digits, this one has {len(letters)}")
    return letters[:ROOM], letters[ROOM:].encode()


def derive(secret: bytes, salt: bytes, purpose: str, length: int) -> bytes:
    return HKDF(hashes.SHA256(), length, salt, f"borrowgpu {purpose}".encode()).derive(secret)


def encode(data: bytes) -> str:
    return base64.b64encode(data).decode()


class Handshake:
    """Python starts. `place` is the room, or the key of an earlier connection; `secret` belongs to it."""

    def __init__(self, place: str, secret: bytes, message: dict):
        self._own = ec.generate_private_key(ec.SECP256R1())
        self._secret = secret
        self._public = self._own.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        nonce = os.urandom(12)
        # The tab can open this only if both have the same secret. Until then it does not even ask its user.
        sealed = AESGCM(derive(secret, place.encode(), "hello", 32)).encrypt(nonce, json.dumps(message).encode(), self._public)
        self.hello = {"place": place, "public": encode(self._public), "sealed": encode(nonce + sealed)}

    def finish(self, public: str) -> tuple[Cipher, bytes]:
        """With the answer of the tab. Returns the cipher and the secret for the next connection."""
        theirs = base64.b64decode(public)
        shared = self._own.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), theirs))
        salt = hashlib.sha256(self._public + theirs).digest()
        keys = derive(shared + self._secret, salt, "session", 96)
        return Cipher(keys[:32], keys[32:64]), keys[64:]


class Cipher:
    """Every frame has the next number, so none can be left out, repeated or moved. Its first byte stays readable."""

    def __init__(self, sending: bytes, receiving: bytes):
        self._sending, self._receiving = AESGCM(sending), AESGCM(receiving)
        self._sent = self._received = 0

    def seal(self, flag: int, data: bytes) -> bytes:
        head = bytes([flag])
        frame = head + self._sending.encrypt(self._sent.to_bytes(12), data, head)
        self._sent += 1
        return frame

    def open(self, frame: bytes) -> bytes:
        try:
            data = self._receiving.decrypt(self._received.to_bytes(12), frame[1:], frame[:1])
        except InvalidTag:
            raise ValueError("a message was changed on its way, or the code is wrong") from None
        self._received += 1
        return data
