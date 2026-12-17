"""
Tests [EIP-8563: Keccak-f[1600] Permutation Opcode](https://eips.ethereum.org/EIPS/eip-8563).
"""

from typing import Dict

import pytest
from execution_testing import (
    Account,
    Alloc,
    Bytecode,
    Fork,
    Op,
    StateTestFiller,
    Transaction,
    keccak256,
)

from .spec import Spec, ref_spec_8563

REFERENCE_SPEC_GIT_PATH = ref_spec_8563.git_path
REFERENCE_SPEC_VERSION = ref_spec_8563.version

pytestmark = pytest.mark.valid_from("Bogota")

# Storage slots of the permutation test: the state's seven words, then the
# measured gas and `MSIZE`.
STATE_WORDS = 7
GAS_SLOT = 0x10
MSIZE_SLOT = 0x11

TX_GAS_LIMIT = 5_000_000


def write_memory(image: bytes) -> Bytecode:
    """Write `image`, a whole number of words, to memory from offset 0."""
    assert len(image) % 32 == 0
    code = Bytecode()
    for start in range(0, len(image), 32):
        code += Op.MSTORE(start, int.from_bytes(image[start : start + 32]))
    return code


def store_state_words(offset: int) -> Bytecode:
    """Store the seven words of memory from `offset` in slots 0 to 6."""
    code = Bytecode()
    for word in range(STATE_WORDS):
        code += Op.SSTORE(word, Op.MLOAD(offset + 32 * word))
    return code


def state_word_storage(memory: bytes, offset: int) -> Dict[int, int]:
    """Return the storage `store_state_words(offset)` writes over `memory`."""
    end = offset + 32 * STATE_WORDS
    padded = memory + bytes(max(0, end - len(memory)))
    return {
        word: int.from_bytes(
            padded[offset + 32 * word : offset + 32 * (word + 1)]
        )
        for word in range(STATE_WORDS)
    }


@pytest.mark.parametrize(
    "memory,offset,expected_msize,expected_gas",
    [
        # Vector 1: all-zero state, from empty memory to 7 words.
        pytest.param(b"", 0, 224, 81, id="vector_all_zero"),
        # Vector 2: the padded empty SHA3-256 block, 5 words to 7.
        pytest.param(
            bytes([0x06]) + bytes(134) + bytes([0x80]) + bytes(24),
            0,
            224,
            66,
            id="vector_sha3_256_empty_block",
        ),
        # Word boundary: offset 24 ends at 224, offset 25 at 225.
        pytest.param(b"", 24, 224, 81, id="offset_24"),
        pytest.param(b"", 25, 256, 84, id="offset_25"),
        # Adjacent bytes: 0xFF around the state at [25, 225), no expansion.
        pytest.param(
            b"\xff" * 25 + bytes(i % 256 for i in range(200)) + b"\xff" * 31,
            25,
            256,
            60,
            id="adjacent_bytes",
        ),
        # Quadratic memory expansion: 22 words to 23.
        pytest.param(bytes(704), 505, 736, 64, id="quadratic_expansion"),
    ],
)
def test_permutation(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    memory: bytes,
    offset: int,
    expected_msize: int,
    expected_gas: int,
) -> None:
    """
    Permute 200 bytes of memory in place, and check the result, the bytes
    around it, `MSIZE`, and the gas charged.
    """
    # GAS, then KECCAKF1600 with its PUSH, then GAS: the difference is the
    # instruction's gas plus the PUSH and the second GAS.
    overhead = Op.PUSH1.gas_cost(fork) + Op.GAS.gas_cost(fork)
    code = (
        write_memory(memory)
        + Op.GAS
        + Op.KECCAKF1600(offset)
        + Op.GAS
        + Op.SWAP1
        + Op.SUB
        + Op.PUSH1(GAS_SLOT)
        + Op.SSTORE
        + Op.SSTORE(MSIZE_SLOT, Op.MSIZE)
        + store_state_words(offset)
    )
    contract = pre.deploy_contract(code)

    expected_memory = bytearray(memory + bytes(expected_msize - len(memory)))
    expected_memory[offset : offset + Spec.STATE_SIZE] = Spec.permute(
        bytes(expected_memory[offset : offset + Spec.STATE_SIZE])
    )
    if offset == 0 and memory == b"":
        assert expected_memory[:200] == Spec.VECTOR_ALL_ZERO_OUTPUT
    if offset == 0 and len(memory) == 160:
        assert expected_memory[:200] == Spec.VECTOR_SHA3_256_EMPTY_OUTPUT

    storage = state_word_storage(bytes(expected_memory), offset)
    storage[GAS_SLOT] = expected_gas + overhead
    storage[MSIZE_SLOT] = expected_msize

    tx = Transaction(
        to=contract, sender=pre.fund_eoa(), gas_limit=TX_GAS_LIMIT
    )
    state_test(pre=pre, post={contract: Account(storage=storage)}, tx=tx)


def test_adjacent_bytes_unchanged(
    state_test: StateTestFiller,
    pre: Alloc,
) -> None:
    """
    The 25 bytes before the state and the 31 after it keep their `0xFF`.
    """
    memory = b"\xff" * 25 + bytes(200) + b"\xff" * 31
    code = (
        write_memory(memory)
        + Op.KECCAKF1600(25)
        + Op.SSTORE(0, Op.MLOAD(0))
        + Op.SSTORE(1, Op.MLOAD(224))
    )
    contract = pre.deploy_contract(code)
    permuted = Spec.permute(bytes(200))
    tx = Transaction(
        to=contract, sender=pre.fund_eoa(), gas_limit=TX_GAS_LIMIT
    )
    state_test(
        pre=pre,
        post={
            contract: Account(
                storage={
                    # 25 bytes of 0xFF, then the first 7 permuted bytes.
                    0: int.from_bytes(b"\xff" * 25 + permuted[:7]),
                    # The last permuted byte, then 31 bytes of 0xFF.
                    1: int.from_bytes(permuted[199:] + b"\xff" * 31),
                }
            )
        },
        tx=tx,
    )


@pytest.mark.parametrize(
    "memory_size",
    [
        pytest.param(0, id="empty_memory"),
        pytest.param(224, id="memory_224"),
    ],
)
@pytest.mark.parametrize(
    "gas_short,succeeds",
    [
        pytest.param(0, True, id="exact_gas"),
        pytest.param(1, False, id="one_short"),
    ],
)
def test_out_of_gas(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    memory_size: int,
    gas_short: int,
    succeeds: bool,
) -> None:
    """
    Call `KECCAKF1600` with exactly the gas it needs (81 from empty memory,
    60 over 224 bytes), and with one gas less (80 and 59), which halts.
    """
    prelude = Bytecode()
    if memory_size:
        prelude = Op.MSTORE(
            memory_size - 32, 0, old_memory_size=0, new_memory_size=memory_size
        )
    instruction = Op.KECCAKF1600(
        0, old_memory_size=memory_size, new_memory_size=224
    )
    callee = pre.deploy_contract(prelude + instruction + Op.STOP)
    gas = prelude.gas_cost(fork) + instruction.gas_cost(fork) - gas_short
    instruction_gas = Spec.GAS + (21 if memory_size == 0 else 0)
    assert instruction.gas_cost(fork) == Op.PUSH1.gas_cost(fork) + (
        instruction_gas
    )

    caller = pre.deploy_contract(
        Op.SSTORE(0, Op.CALL(gas=gas, address=callee)) + Op.SSTORE(1, 1)
    )
    tx = Transaction(to=caller, sender=pre.fund_eoa(), gas_limit=TX_GAS_LIMIT)
    state_test(
        pre=pre,
        post={caller: Account(storage={0: int(succeeds), 1: 1})},
        tx=tx,
    )


@pytest.mark.parametrize(
    "callee_code,succeeds",
    [
        pytest.param(Op.KECCAKF1600, False, id="empty_stack"),
        pytest.param(Op.KECCAKF1600(0), True, id="one_item"),
    ],
)
def test_stack_underflow(
    state_test: StateTestFiller,
    pre: Alloc,
    callee_code: Bytecode,
    succeeds: bool,
) -> None:
    """With an empty stack, `KECCAKF1600` halts with stack underflow."""
    callee = pre.deploy_contract(callee_code + Op.STOP)
    caller = pre.deploy_contract(
        Op.SSTORE(0, Op.CALL(gas=100_000, address=callee)) + Op.SSTORE(1, 1)
    )
    tx = Transaction(to=caller, sender=pre.fund_eoa(), gas_limit=TX_GAS_LIMIT)
    state_test(
        pre=pre,
        post={caller: Account(storage={0: int(succeeds), 1: 1})},
        tx=tx,
    )


@pytest.mark.parametrize(
    "offset",
    [
        pytest.param(2**64 - 200, id="2_64_minus_200"),
        pytest.param(2**64, id="2_64"),
        pytest.param(2**256 - 231, id="2_256_minus_231"),
        pytest.param(2**256 - 200, id="2_256_minus_200"),
        pytest.param(2**256 - 1, id="2_256_minus_1"),
    ],
)
def test_overflow_offset(
    state_test: StateTestFiller,
    pre: Alloc,
    offset: int,
) -> None:
    """An offset whose memory cannot be paid for halts with out-of-gas."""
    callee = pre.deploy_contract(Op.KECCAKF1600(offset) + Op.STOP)
    caller = pre.deploy_contract(
        Op.SSTORE(0, Op.CALL(gas=1_000_000, address=callee)) + Op.SSTORE(1, 1)
    )
    tx = Transaction(to=caller, sender=pre.fund_eoa(), gas_limit=TX_GAS_LIMIT)
    state_test(
        pre=pre,
        post={caller: Account(storage={0: 0, 1: 1})},
        tx=tx,
    )


def test_staticcall(
    state_test: StateTestFiller,
    pre: Alloc,
) -> None:
    """
    `KECCAKF1600` only writes the frame's memory, so it runs in a
    `STATICCALL` frame and gives Vector 1.
    """
    callee = pre.deploy_contract(
        Op.KECCAKF1600(0) + Op.RETURN(0, Spec.STATE_SIZE)
    )
    caller = pre.deploy_contract(
        Op.SSTORE(
            0x10,
            Op.STATICCALL(
                gas=100_000,
                address=callee,
                ret_offset=0,
                ret_size=Spec.STATE_SIZE,
            ),
        )
        + store_state_words(0)
    )
    storage = state_word_storage(Spec.VECTOR_ALL_ZERO_OUTPUT, 0)
    storage[0x10] = 1
    tx = Transaction(to=caller, sender=pre.fund_eoa(), gas_limit=TX_GAS_LIMIT)
    state_test(pre=pre, post={caller: Account(storage=storage)}, tx=tx)


MESSAGE_OFFSET = 1024


@pytest.mark.parametrize("length", [0, 135, 136, 137, 300])
def test_keccak256_sponge_equivalence(
    state_test: StateTestFiller,
    pre: Alloc,
    length: int,
) -> None:
    """
    A Keccak-256 sponge built on `KECCAKF1600` gives the same digest as
    `KECCAK256` over the byte ramp of `length` bytes.

    Each block is absorbed byte by byte into the state at offset 0, since
    the 136-byte rate is not a whole number of words.
    """
    message = bytes(i % 256 for i in range(length))
    code = write_memory_at(MESSAGE_OFFSET, message)
    for block in Spec.keccak256_padded_blocks(message):
        for index, value in enumerate(block):
            if value:
                code += Op.MSTORE8(
                    index, Op.XOR(Op.BYTE(0, Op.MLOAD(index)), value)
                )
        code += Op.KECCAKF1600(0)
    code += (
        Op.SSTORE(0, Op.MLOAD(0))
        + Op.SSTORE(1, Op.SHA3(MESSAGE_OFFSET, length))
        + Op.SSTORE(2, Op.EQ(Op.MLOAD(0), Op.SHA3(MESSAGE_OFFSET, length)))
    )
    contract = pre.deploy_contract(code)
    digest = int.from_bytes(keccak256(message))
    tx = Transaction(
        to=contract, sender=pre.fund_eoa(), gas_limit=TX_GAS_LIMIT
    )
    state_test(
        pre=pre,
        post={contract: Account(storage={0: digest, 1: digest, 2: 1})},
        tx=tx,
    )


def write_memory_at(offset: int, data: bytes) -> Bytecode:
    """Write `data`, zero-padded to whole words, to memory at `offset`."""
    padded = data + bytes(-len(data) % 32)
    code = Bytecode()
    for start in range(0, len(padded), 32):
        code += Op.MSTORE(
            offset + start, int.from_bytes(padded[start : start + 32])
        )
    return code
