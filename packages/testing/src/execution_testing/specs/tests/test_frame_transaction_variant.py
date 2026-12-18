"""Tests for the frame-transaction state-test variant."""

from typing import Any, Dict

import pytest

from execution_testing.base_types import SECP256K1_VERIFIER, Address, Bytes
from execution_testing.forks import Bogota
from execution_testing.test_types import (
    Account,
    Alloc,
    Environment,
    FrameFlag,
    FrameMode,
    GasFee,
    Tip,
    Transaction,
)
from execution_testing.tools import Initcode
from execution_testing.vm import Bytecode, Macros, Op

from ..frame_transaction_variant import (
    convert_to_frame_transaction_variant,
    may_run_selfdestruct,
    runs_selfdestruct,
)
from ..state import StateTest


def test_frame_transaction_variant_preserves_chain_id() -> None:
    """The frame transaction uses the state test's configured chain ID."""
    chain_id = 12345
    test = StateTest(
        fork=Bogota,
        pre=Alloc(),
        post=Alloc(),
        tx=Transaction(chain_id=chain_id),
        chain_id=chain_id,
    )

    variant = convert_to_frame_transaction_variant(test)

    assert variant.tx.chain_id == chain_id


def test_frame_transaction_variant_preserves_block_gas_limit() -> None:
    """Leave the observable block gas limit unchanged."""
    gas_limit = 4_000_000
    test = StateTest(
        fork=Bogota,
        env=Environment(gas_limit=gas_limit),
        pre=Alloc(),
        post=Alloc(),
        tx=Transaction(),
    )

    variant = convert_to_frame_transaction_variant(test)

    assert variant.env.gas_limit == gas_limit


def test_frame_transaction_variant_strips_gas_balance_terms() -> None:
    """
    Drop balance changes built from gas-pinning terms, keeping the
    account's other expectations and untouched accounts as they are.
    """
    tx = Transaction()
    assert tx.sender is not None
    coinbase = Address(0x100)
    recipient = Address(0x200)
    test = StateTest(
        fork=Bogota,
        pre=Alloc(),
        post=Alloc(
            {
                tx.sender: Account(
                    nonce=1, balance_change=-1 - GasFee(tx, gas=21_000)
                ),
                coinbase: Account(balance_change=Tip(tx, gas=21_000)),
                recipient: Account(balance_change=1),
            }
        ),
        tx=tx,
    )

    variant = convert_to_frame_transaction_variant(test)

    sender_post = variant.post[tx.sender]
    assert sender_post is not None
    assert sender_post.model_fields_set == {"nonce"}
    assert sender_post.nonce == 1
    coinbase_post = variant.post[coinbase]
    assert coinbase_post is not None
    assert coinbase_post.model_fields_set == set()
    assert variant.post[recipient] is test.post[recipient]


def test_frame_transaction_variant_keeps_post_without_gas_terms() -> None:
    """Leave the post-state object alone when nothing pins gas."""
    recipient = Address(0x200)
    test = StateTest(
        fork=Bogota,
        pre=Alloc(),
        post=Alloc({recipient: Account(balance_change=1)}),
        tx=Transaction(),
    )

    variant = convert_to_frame_transaction_variant(test)

    assert variant.post is test.post


def test_frame_transaction_variant_keeps_genesis() -> None:
    """
    Leave the pre-allocation and environment alone, so the variant
    shares its base test's pre-allocation group.
    """
    tx = Transaction(to=Address(0x200))
    test = StateTest(
        fork=Bogota,
        pre=Alloc({Address(0x200): Account(code=b"\x00")}),
        post=Alloc(),
        tx=tx,
    )

    variant = convert_to_frame_transaction_variant(test)

    assert variant.tx is not test.tx
    assert variant.pre is test.pre
    assert variant.env is test.env


@pytest.mark.parametrize(
    "call",
    [
        pytest.param({"value": 1}, id="transfer"),
        pytest.param({"data": b"\x01\x02"}, id="contract_call"),
    ],
)
def test_frame_transaction_variant_frames(call: Dict[str, Any]) -> None:
    """
    The variant is the canonical frame transaction of an account without
    code: the sender's secp256k1 proof frame, a `VERIFY` frame with empty
    data, as the default code requires, and a `SENDER` frame making the
    original call.
    """
    tx = Transaction(to=Address(0x200), **call)
    test = StateTest(fork=Bogota, pre=Alloc(), post=Alloc(), tx=tx)

    variant = convert_to_frame_transaction_variant(test)

    assert variant.tx.frames is not None
    proof, verify, sender_frame = variant.tx.frames
    assert proof.mode == FrameMode.PROOF
    assert proof.target == SECP256K1_VERIFIER
    assert proof.signed_by == variant.tx.sender
    assert verify.mode == FrameMode.VERIFY
    assert verify.target is None
    assert verify.data == Bytes(b"")
    assert verify.flags == (
        FrameFlag.APPROVE_EXECUTION | FrameFlag.APPROVE_PAYMENT
    )
    assert sender_frame.mode == FrameMode.SENDER
    assert sender_frame.target == tx.to
    assert sender_frame.value == tx.value
    assert sender_frame.data == tx.data


@pytest.mark.parametrize(
    "env",
    [
        pytest.param(Environment(), id="default_base_fee"),
        pytest.param(
            Environment(base_fee_per_gas=100), id="explicit_base_fee"
        ),
    ],
)
def test_frame_transaction_variant_keeps_gas_price(env: Environment) -> None:
    """
    Take the tip above the base fee the fill applies, the fork's default
    when the test sets none, so `GASPRICE` reads the original gas price.
    """
    base_fee = env.set_fork_requirements(Bogota).base_fee_per_gas
    assert base_fee is not None
    tip = 3
    test = StateTest(
        fork=Bogota,
        env=env,
        pre=Alloc(),
        post=Alloc(),
        tx=Transaction(gas_price=int(base_fee) + tip),
    )

    variant = convert_to_frame_transaction_variant(test)

    assert variant.tx.max_priority_fee_per_gas == tip


SELFDESTRUCT_INITCODE = Initcode(deploy_code=Op.SELFDESTRUCT(Op.ADDRESS))
"""Init code deploying a contract that runs `SELFDESTRUCT`."""


@pytest.mark.parametrize(
    "code,expected",
    [
        pytest.param(Op.SELFDESTRUCT(Op.ADDRESS), True, id="direct"),
        pytest.param(Op.PUSH1[0xFF] + Op.POP, False, id="push1_data"),
        pytest.param(Op.PUSH32[2**256 - 1] + Op.POP, False, id="push32_data"),
        pytest.param(
            Op.MSTORE(0, 2**256 - 1) + Op.RETURN(0, 32),
            False,
            id="stored_without_create",
        ),
        pytest.param(
            Macros.MSTORE(SELFDESTRUCT_INITCODE, 0)
            + Op.CREATE(0, 0, len(SELFDESTRUCT_INITCODE)),
            True,
            id="create_from_memory",
        ),
        pytest.param(
            Macros.MSTORE(SELFDESTRUCT_INITCODE, 0)
            + Op.MSTORE(0, 0)
            + Op.CREATE(0, 0, len(SELFDESTRUCT_INITCODE)),
            False,
            id="init_code_overwritten_before_create",
        ),
        pytest.param(
            Macros.MSTORE(SELFDESTRUCT_INITCODE, 0)
            + Op.CREATE2(0, 0, len(SELFDESTRUCT_INITCODE), 0)
            + Op.MSTORE(0, 0),
            True,
            id="create2_then_overwritten",
        ),
    ],
)
def test_runs_selfdestruct(code: Bytecode, expected: bool) -> None:
    """Find `SELFDESTRUCT` in code and in init code it creates."""
    assert runs_selfdestruct(bytes(code)) is expected


@pytest.mark.parametrize(
    "factory_code,expected",
    [
        pytest.param(
            Op.CALLDATACOPY(0, 0, Op.CALLDATASIZE)
            + Op.CREATE(0, 0, Op.CALLDATASIZE),
            True,
            id="creates_from_calldata",
        ),
        pytest.param(
            Op.CALLDATACOPY(0, 0, Op.CALLDATASIZE) + Op.RETURN(0, 32),
            False,
            id="copies_without_create",
        ),
    ],
)
def test_may_run_selfdestruct_from_calldata(
    factory_code: Bytecode, expected: bool
) -> None:
    """Calldata counts as init code only for a contract creating from it."""
    factory = Address(0x1000)
    pre = Alloc({factory: Account(code=factory_code)})
    tx = Transaction(to=factory, data=SELFDESTRUCT_INITCODE)
    assert may_run_selfdestruct(tx, pre) is expected


@pytest.mark.parametrize(
    "caller_code_names_factory,expected",
    [
        pytest.param(False, False, id="factory_not_reached"),
        pytest.param(True, True, id="caller_names_factory"),
    ],
)
def test_may_run_selfdestruct_from_calldata_through_caller(
    caller_code_names_factory: bool, expected: bool
) -> None:
    """
    A contract creating from calldata counts when another account's code
    names it, and not when the transaction never reaches it.
    """
    factory = Address(0x1000)
    caller = Address(0x2000)
    caller_code = (
        Op.CALL(address=factory) if caller_code_names_factory else Op.STOP
    )
    pre = Alloc(
        {
            factory: Account(
                code=Op.CALLDATACOPY(0, 0, Op.CALLDATASIZE)
                + Op.CREATE(0, 0, Op.CALLDATASIZE)
            ),
            caller: Account(code=caller_code),
        }
    )
    tx = Transaction(to=caller, data=SELFDESTRUCT_INITCODE)
    assert may_run_selfdestruct(tx, pre) is expected


@pytest.mark.parametrize(
    "code,expected",
    [
        pytest.param(bytes([0xE6, 0xFF, 0x00]), False, id="dupn_immediate"),
        pytest.param(bytes([0xE7, 0xFF, 0x00]), False, id="swapn_immediate"),
        pytest.param(
            bytes([0xE8, 0xFF, 0x00]), False, id="exchange_immediate"
        ),
        pytest.param(bytes([0x00, 0xFF]), False, id="after_stop"),
        pytest.param(bytes([0xF3, 0x60, 0xFF]), False, id="after_return"),
        pytest.param(bytes([0x00, 0x5B, 0xFF]), True, id="after_jumpdest"),
        pytest.param(bytes([0x60, 0x00, 0xFF]), True, id="reachable"),
    ],
)
def test_may_run_selfdestruct_reachable_code(
    code: bytes, expected: bool
) -> None:
    """
    Read immediates as data, and skip code after a terminating
    instruction until the next `JUMPDEST`.
    """
    pre = Alloc({Address(0x1000): Account(code=code)})
    tx = Transaction(to=Address(0x1000))
    assert may_run_selfdestruct(tx, pre) is expected


def test_may_run_selfdestruct_dead_code_copied_into_init_code() -> None:
    """
    Keep dead code when some account copies code and creates from it,
    since the copied bytes may become init code.
    """
    pre = Alloc(
        {
            Address(0x1000): Account(code=bytes([0x00, 0xFF])),
            Address(0x2000): Account(
                code=Op.EXTCODECOPY(0x1000, 0, 0, 2) + Op.CREATE(0, 0, 2)
            ),
        }
    )
    tx = Transaction(to=Address(0x2000))
    assert may_run_selfdestruct(tx, pre) is True


@pytest.mark.parametrize(
    "create,expected",
    [
        pytest.param(Op.CREATE(0, 0, 32), False, id="size_skips_written_ff"),
        pytest.param(Op.CREATE(0, 0, 64), True, id="size_covers_written_ff"),
        pytest.param(Op.CREATE(0, 32, 1), True, id="offset_selects_ff"),
        pytest.param(
            Op.CREATE(0, 0, Op.CALLDATASIZE), True, id="size_not_constant"
        ),
    ],
)
def test_may_run_selfdestruct_created_code_bounds(
    create: Bytecode, expected: bool
) -> None:
    """
    Read a `CREATE`'s init code from the memory its constant offset and
    size select, and from all written memory when either is computed.
    """
    code = Op.MSTORE(32, 2**256 - 1) + create
    pre = Alloc({Address(0x1000): Account(code=code)})
    tx = Transaction(to=Address(0x1000))
    assert may_run_selfdestruct(tx, pre) is expected


DETERMINISTIC_FACTORY_ADDRESS = Address(
    0x4E59B44847B379578588920CA78FBF26C0B4956C
)
"""The deterministic deployment factory, called with a salt first."""


@pytest.mark.parametrize(
    "data,caller_names_factory,expected",
    [
        pytest.param(b"\xff" * 32, False, False, id="ff_only_in_salt"),
        pytest.param(
            bytes(32) + bytes(SELFDESTRUCT_INITCODE),
            False,
            True,
            id="init_code_holds_selfdestruct",
        ),
        pytest.param(b"\xff" * 32, True, True, id="factory_also_named"),
    ],
)
def test_may_run_selfdestruct_deterministic_factory_salt(
    data: bytes, caller_names_factory: bool, expected: bool
) -> None:
    """
    Skip the salt of calldata sent straight to the deterministic factory,
    unless another account's code names the factory and may forward it
    other calldata.
    """
    factory_code = Op.CALLDATACOPY(
        0, 32, Op.SUB(Op.CALLDATASIZE, 32)
    ) + Op.CREATE2(0, 0, Op.SUB(Op.CALLDATASIZE, 32), Op.CALLDATALOAD(0))
    accounts: Dict[Address, Account | None] = {
        DETERMINISTIC_FACTORY_ADDRESS: Account(code=factory_code)
    }
    if caller_names_factory:
        accounts[Address(0x2000)] = Account(
            code=Op.CALL(address=DETERMINISTIC_FACTORY_ADDRESS)
        )
    tx = Transaction(to=DETERMINISTIC_FACTORY_ADDRESS, data=data)
    assert may_run_selfdestruct(tx, Alloc(accounts)) is expected


@pytest.mark.parametrize(
    "code,expected",
    [
        pytest.param(bytes([0x40, 0xFF]), False, id="underflow_first"),
        pytest.param(bytes([0x5F, 0x40, 0xFF]), True, id="enough_stack"),
        pytest.param(bytes([0x5B, 0x40, 0xFF]), True, id="behind_jumpdest"),
        pytest.param(bytes([0xFF]), False, id="selfdestruct_underflows"),
        pytest.param(
            bytes([0x5F, 0x5F, 0x57, 0x40, 0xFF]), True, id="after_jumpi"
        ),
        pytest.param(bytes([0x0C, 0x40, 0xFF]), True, id="after_undefined"),
        pytest.param(
            bytes([0x00, 0x40, 0x5B, 0xFF]),
            True,
            id="dead_underflow_then_jumpdest",
        ),
        pytest.param(
            bytes([0x5F, 0x00, 0x5F, 0xFF]), False, id="dead_after_stop"
        ),
    ],
)
def test_may_run_selfdestruct_straight_line_underflow(
    code: bytes, expected: bool
) -> None:
    """
    Treat code after a stack underflow in the straight-line start of the
    code as unreachable, including the instruction that underflows. Stop
    tracking the stack height at a `JUMPDEST`, a `JUMPI` or an undefined
    opcode, and keep dead code dead without checking it for underflow.
    """
    pre = Alloc({Address(0x1000): Account(code=code)})
    tx = Transaction(to=Address(0x1000))
    assert may_run_selfdestruct(tx, pre) is expected


def test_frame_transaction_variant_skips_selfdestruct() -> None:
    """A test whose contract runs `SELFDESTRUCT` gets no frame variant."""
    contract = Address(0x1000)
    test = StateTest(
        fork=Bogota,
        pre=Alloc({contract: Account(code=Op.SELFDESTRUCT(Op.ADDRESS))}),
        post=Alloc(),
        tx=Transaction(to=contract),
    )
    with pytest.raises(pytest.skip.Exception, match="SELFDESTRUCT"):
        convert_to_frame_transaction_variant(test)
