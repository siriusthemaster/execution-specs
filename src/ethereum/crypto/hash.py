"""
Cryptographic Hash Functions.

.. contents:: Table of Contents
    :backlinks: none
    :local:

Introduction
------------

Cryptographic hashing functions.
"""

import hashlib

from Crypto.Hash import keccak as _pycryptodome_keccak
from ethereum_types.bytes import Bytes32, Bytes64

Hash32 = Bytes32
Hash64 = Bytes64


def _hashlib_has_keccak() -> bool:
    """Return `True` if `hashlib` can compute pre-NIST Keccak digests."""
    try:
        hashlib.new("keccak-256", b"")
    except ValueError:
        return False
    return True


# Decide once at import time whether to dispatch to hashlib (linked OpenSSL)
# or to pycryptodome's bundled implementation. OpenSSL only gained
# default-provider Keccak in 3.2.0 (Nov 2023); LTS 3.0.x and 3.1.x (still
# shipped by Debian 12, RHEL 9, etc.) do not provide it. We probe with
# `hashlib.new()` because `hashlib.algorithms_available` omits some
# OpenSSL-provider digests on common builds (e.g. python-build-standalone /
# uv-managed CPython on OpenSSL 3.5.x), yielding false negatives.
_USE_HASHLIB = _hashlib_has_keccak()


if _USE_HASHLIB:

    def _keccak256_digest(buffer: bytes | bytearray) -> bytes:
        return hashlib.new("keccak-256", buffer).digest()

    def _keccak512_digest(buffer: bytes | bytearray) -> bytes:
        return hashlib.new("keccak-512", buffer).digest()
else:

    def _keccak256_digest(buffer: bytes | bytearray) -> bytes:
        return (
            _pycryptodome_keccak.new(digest_bits=256).update(buffer).digest()
        )

    def _keccak512_digest(buffer: bytes | bytearray) -> bytes:
        return (
            _pycryptodome_keccak.new(digest_bits=512).update(buffer).digest()
        )


def keccak256(buffer: bytes | bytearray) -> Hash32:
    """
    Computes the keccak256 hash of the input `buffer`.

    Parameters
    ----------
    buffer :
        Input for the hashing function.

    Returns
    -------
    hash : `ethereum.base_types.Hash32`
        Output of the hash function.

    """
    return Hash32(_keccak256_digest(buffer))


def keccak512(buffer: bytes | bytearray) -> Hash64:
    """
    Computes the keccak512 hash of the input `buffer`.

    Parameters
    ----------
    buffer :
        Input for the hashing function.

    Returns
    -------
    hash : `ethereum.base_types.Hash32`
        Output of the hash function.

    """
    return Hash64(_keccak512_digest(buffer))


KECCAK_F1600_STATE_SIZE = 200
"""Size in bytes of the Keccak-f[1600] state (25 lanes of 64 bits)."""

_KECCAK_ROUND_CONSTANTS = (
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
)

# Rotation offsets of the rho step, indexed `[x][y]`.
_KECCAK_RHO_OFFSETS = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)

_LANE_MASK = (1 << 64) - 1


def _rotate_lane(lane: int, offset: int) -> int:
    """Rotate a 64-bit lane left by `offset` bits."""
    offset %= 64
    return ((lane << offset) | (lane >> (64 - offset))) & _LANE_MASK


def keccak_f1600(state: bytes | bytearray) -> bytes:
    """
    Apply the 24-round Keccak-f[1600] permutation to a 200-byte state.

    The state is read as 25 little-endian 64-bit lanes, lane `(x, y)` at
    byte offset `8 * (x + 5 * y)`, as in FIPS 202 Section 3.1.2 and
    Appendix B.1. Each round applies the theta, rho, pi, chi and iota steps
    of FIPS 202 Sections 3.2 and 3.3.
    """
    if len(state) != KECCAK_F1600_STATE_SIZE:
        raise ValueError("Keccak-f[1600] state must be 200 bytes")

    lanes = [
        [
            int.from_bytes(
                state[8 * (x + 5 * y) : 8 * (x + 5 * y) + 8], "little"
            )
            for y in range(5)
        ]
        for x in range(5)
    ]

    for round_constant in _KECCAK_ROUND_CONSTANTS:
        # Theta: add the parity of two neighbouring columns to each lane.
        parity = [
            lanes[x][0] ^ lanes[x][1] ^ lanes[x][2] ^ lanes[x][3] ^ lanes[x][4]
            for x in range(5)
        ]
        for x in range(5):
            effect = parity[(x - 1) % 5] ^ _rotate_lane(parity[(x + 1) % 5], 1)
            for y in range(5):
                lanes[x][y] ^= effect

        # Rho and pi: rotate each lane and move it to its new position.
        moved = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                moved[y][(2 * x + 3 * y) % 5] = _rotate_lane(
                    lanes[x][y], _KECCAK_RHO_OFFSETS[x][y]
                )

        # Chi: combine each lane with the two lanes after it in its row.
        for x in range(5):
            for y in range(5):
                lanes[x][y] = moved[x][y] ^ (
                    (~moved[(x + 1) % 5][y] & _LANE_MASK)
                    & moved[(x + 2) % 5][y]
                )

        # Iota: add the round constant to lane (0, 0).
        lanes[0][0] ^= round_constant

    return b"".join(
        lanes[x][y].to_bytes(8, "little") for y in range(5) for x in range(5)
    )
