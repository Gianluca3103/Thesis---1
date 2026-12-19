"""Lossless storage for little-endian float32 point-cloud rows."""

import zlib

import numpy as np


MAGIC = b"SF32\0GZ\x01"


def encode_rows(raw: bytes) -> bytes:
    if len(raw) % 4:
        raise ValueError("Point-cloud bytes must contain whole float32 values")
    # Group corresponding bytes across floats before applying DEFLATE, without
    # changing any bit of the source values or their logical row order.
    shuffled = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4).T.tobytes()
    encoded = MAGIC + zlib.compress(shuffled, level=1)
    return encoded if len(encoded) < len(raw) else raw


def decode_rows(encoded: bytes) -> bytes:
    if not encoded.startswith(MAGIC):
        raise ValueError("Invalid compressed point-cloud header")
    shuffled = zlib.decompress(encoded[len(MAGIC):])
    return np.frombuffer(shuffled, dtype=np.uint8).reshape(4, -1).T.tobytes()
