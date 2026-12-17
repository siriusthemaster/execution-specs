"""Defines EIP-8563 specification constants and functions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceSpec:
    """Defines the reference spec version and git path."""

    git_path: str
    version: str


ref_spec_8563 = ReferenceSpec(
    "EIPS/eip-8563.md", "4a517e9d3743109a70a68129b26613d559d0eefa"
)

_ROUND_CONSTANTS = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A,
    0x8000000080008000, 0x000000000000808B, 0x0000000080000001,
    0x8000000080008081, 0x8000000000008009, 0x000000000000008A,
    0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089,
    0x8000000000008003, 0x8000000000008002, 0x8000000000000080,
    0x000000000000800A, 0x800000008000000A, 0x8000000080008081,
    0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)  # fmt: skip

_ROTATIONS = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)

_MASK = (1 << 64) - 1


def _rotate(lane: int, offset: int) -> int:
    offset %= 64
    return ((lane << offset) | (lane >> (64 - offset))) & _MASK


class Spec:
    """Constants and helpers for the KECCAKF1600 opcode."""

    KECCAKF1600 = 0x21
    GAS = 60
    STATE_SIZE = 200

    # The two vectors of the EIP's Test Cases section.
    VECTOR_ALL_ZERO_OUTPUT = bytes.fromhex(
        "e7dde140798f25f18a47c033f9ccd584eea95aa61e2698d54d49806f304715bd"
        "57d05362054e288bd46f8e7f2da497ffc44746a4a0e5fe90762e19d60cda5b8c"
        "9c05191bf7a630ad64fc8fd0b75a933035d617233fa95aeb0321710d26e6a6a9"
        "5f55cfdb167ca58126c84703cd31b8439f56a5111a2ff20161aed9215a63e505"
        "f270c98cf2febe641166c47b95703661cb0ed04f555a7cb8c832cf1c8ae83e8c"
        "14263aae22790c94e409c5a224f94118c26504e72635f5163ba1307fe944f675"
        "49a2ec5c7bfff1ea"
    )
    VECTOR_SHA3_256_EMPTY_OUTPUT = bytes.fromhex(
        "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        "5266beb7346bf3e26695ccca215987ff89bab376577bd9803b316afc55bdde28"
        "cc8ee4f1193dac03e934e4c1ec3a1978791ee8af23a987c2331f6001e34a6821"
        "5fe7099e467e2e28b8b682c2d21e7dd14e43afadd2e050f0b089a96afbf67553"
        "1ef1fa3260b9c6c2b2a155f0d34d6863b2c28e988b3908d926d30b3e90103f91"
        "1798474d6634fc3358de8f071a5c712b79973651927c0b145eebbdaaa7437385"
        "e5707bfb0e6e1392"
    )

    @staticmethod
    def permute(state: bytes) -> bytes:
        """
        Apply Keccak-f[1600] to a 200-byte state of little-endian lanes,
        lane `(x, y)` at byte `8 * (x + 5 * y)`.
        """
        assert len(state) == Spec.STATE_SIZE
        a = [
            [
                int.from_bytes(state[8 * (x + 5 * y) :][:8], "little")
                for y in range(5)
            ]
            for x in range(5)
        ]
        for constant in _ROUND_CONSTANTS:
            c = [
                a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4]
                for x in range(5)
            ]
            d = [c[(x - 1) % 5] ^ _rotate(c[(x + 1) % 5], 1) for x in range(5)]
            b = [[0] * 5 for _ in range(5)]
            for x in range(5):
                for y in range(5):
                    b[y][(2 * x + 3 * y) % 5] = _rotate(
                        a[x][y] ^ d[x], _ROTATIONS[x][y]
                    )
            a = [
                [
                    b[x][y] ^ (~b[(x + 1) % 5][y] & _MASK & b[(x + 2) % 5][y])
                    for y in range(5)
                ]
                for x in range(5)
            ]
            a[0][0] ^= constant
        return b"".join(
            a[x][y].to_bytes(8, "little") for y in range(5) for x in range(5)
        )

    @staticmethod
    def keccak256_padded_blocks(message: bytes) -> list[bytes]:
        """Split `message` into Keccak-256 rate blocks, with pad10*1."""
        rate = 136
        padded = bytearray(message) + b"\x01"
        padded += bytes(-len(padded) % rate)
        padded[-1] |= 0x80
        return [
            bytes(padded[i : i + rate]) for i in range(0, len(padded), rate)
        ]


assert Spec.permute(bytes(Spec.STATE_SIZE)) == Spec.VECTOR_ALL_ZERO_OUTPUT
