"""
`SELFDESTRUCT` tests for
[EIP-8141: Frame Transaction](https://eips.ethereum.org/EIPS/eip-8141).

EIP-8141 §`SELFDESTRUCT`: "In a frame transaction, executing
`SELFDESTRUCT` (`0xFF`) at any call depth reverts the current EVM call
frame with empty return data, before it reads the stack or charges gas.
Other transaction types are unaffected."

A reverted call frame keeps its unused gas, where an exceptional halt
forfeits it. The nested cases tell the two apart by the gas the caller
gets back, which also separates the revert from the stack underflow of
an empty stack and from the static-context halt of a `STATICCALL`.
"""

from typing import Any, Callable, Dict

import pytest
from execution_testing import (
    Account,
    Address,
    Alloc,
    Bytecode,
    Fork,
    Frame,
    FrameOutcome,
    Op,
    StateTestFiller,
    Transaction,
)

from .spec import Spec, ref_spec_8141

REFERENCE_SPEC_GIT_PATH = ref_spec_8141.git_path
REFERENCE_SPEC_VERSION = ref_spec_8141.version

pytestmark = pytest.mark.valid_from("Bogota")

DESTRUCTED_BALANCE = 7
"""Wei held by the account that runs `SELFDESTRUCT`."""

NESTED_GAS = 100_000
"""Execution gas the caller forwards to the nested call."""

SLOT_SUCCESS = 0
"""The nested call's success flag."""

SLOT_RETURN_SIZE = 1
"""The return data size after the nested call."""

SLOT_GAS_KEPT = 2
"""1 when the nested call gave back gas, which an exceptional halt
does not."""

SLOT_AFTER = 3
"""Written by a later frame, showing the transaction carried on."""


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(Spec.MODE_DEFAULT, id="default_frame"),
        pytest.param(Spec.MODE_SENDER, id="sender_frame"),
    ],
)
def test_selfdestruct_reverts_frame(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    mode: int,
) -> None:
    """
    Run `SELFDESTRUCT` as a frame's top-level code: the frame reverts,
    is charged only the `PUSH` of the beneficiary before it, and moves
    no balance; the next frame runs.
    """
    beneficiary = pre.deploy_contract(Op.STOP)
    destructed = pre.deploy_contract(
        Op.SELFDESTRUCT(beneficiary), balance=DESTRUCTED_BALANCE
    )
    later = pre.deploy_contract(Op.SSTORE(SLOT_AFTER, 1) + Op.STOP)
    sender = pre.fund_eoa()

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            Frame(
                mode=mode,
                target=destructed,
                # The gas charged: the `PUSH20` of the beneficiary, and
                # nothing for `SELFDESTRUCT` itself.
                code=Op.PUSH20[beneficiary],
                outcome=FrameOutcome.REVERT,
            ),
            Frame.default(target=later, code=Op.SSTORE(SLOT_AFTER, 1)),
        ],
    ).resolve_frames(fork)

    state_test(
        pre=pre,
        tx=tx,
        post={
            destructed: Account(
                balance=DESTRUCTED_BALANCE,
                code=bytes(Op.SELFDESTRUCT(beneficiary)),
            ),
            beneficiary: Account(balance=0),
            later: Account(storage={SLOT_AFTER: 1}),
        },
    )


Callee = Callable[[Address], Bytecode]

CALLEES = [
    pytest.param(lambda to: Op.SELFDESTRUCT(to), id="selfdestruct"),
    # With an empty stack the instruction would underflow; it reverts
    # before reading the stack.
    pytest.param(lambda _: Op.SELFDESTRUCT, id="empty_stack"),
]


def nested_caller(call_opcode: Op, callee: Address) -> Bytecode:
    """
    Return code that calls `callee` with `NESTED_GAS` and records the
    success flag, the return data size, and whether gas came back.
    """
    kwargs: Dict[str, Any] = {"gas": NESTED_GAS, "address": callee}
    if call_opcode in (Op.CALL, Op.CALLCODE):
        kwargs["value"] = 0
    return (
        # Only the call lies between the two `GAS` readings.
        Op.GAS
        + call_opcode(**kwargs)
        + Op.GAS
        + Op.SWAP1
        + Op.PUSH1[SLOT_SUCCESS]
        + Op.SSTORE
        # The call used less than the gas it forwarded only if the
        # callee gave gas back.
        + Op.SWAP1
        + Op.SUB
        + Op.PUSH3[NESTED_GAS]
        + Op.GT
        + Op.PUSH1[SLOT_GAS_KEPT]
        + Op.SSTORE
        + Op.SSTORE(SLOT_RETURN_SIZE, Op.RETURNDATASIZE)
        + Op.STOP
    )


@pytest.mark.parametrize("callee_code", CALLEES)
@pytest.mark.parametrize(
    "call_opcode",
    [Op.CALL, Op.CALLCODE, Op.DELEGATECALL, Op.STATICCALL],
)
def test_selfdestruct_reverts_nested_call(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    call_opcode: Op,
    callee_code: Callee,
) -> None:
    """
    Reach `SELFDESTRUCT` through each call opcode: the nested call
    fails, returns no data and gives back its unused gas, and no balance
    moves, also from the caller's own account under `DELEGATECALL` and
    `CALLCODE`, and also in the static context of a `STATICCALL`.
    """
    beneficiary = pre.deploy_contract(Op.STOP)
    callee = pre.deploy_contract(
        callee_code(beneficiary) + Op.STOP, balance=DESTRUCTED_BALANCE
    )
    caller = pre.deploy_contract(
        nested_caller(call_opcode, callee), balance=DESTRUCTED_BALANCE
    )
    sender = pre.fund_eoa()

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            Frame.default(
                target=caller,
                pin_gas=False,
                # Of the caller's slots only `SLOT_GAS_KEPT` becomes
                # non-zero, creating one slot.
                state_gas_used=Op.SSTORE(SLOT_GAS_KEPT, 1).state_cost(fork),
            ),
        ],
    ).resolve_frames(fork)

    state_test(
        pre=pre,
        tx=tx,
        post={
            caller: Account(
                balance=DESTRUCTED_BALANCE,
                storage={
                    SLOT_SUCCESS: 0,
                    SLOT_RETURN_SIZE: 0,
                    SLOT_GAS_KEPT: 1,
                },
            ),
            callee: Account(balance=DESTRUCTED_BALANCE),
            beneficiary: Account(balance=0),
        },
    )


def test_selfdestruct_outside_frame_transaction(
    state_test: StateTestFiller,
    pre: Alloc,
) -> None:
    """
    Run the same nested `SELFDESTRUCT` from an ordinary transaction,
    which the ban leaves alone: the call succeeds and the balance moves.
    """
    beneficiary = pre.deploy_contract(Op.STOP)
    callee = pre.deploy_contract(
        Op.SELFDESTRUCT(beneficiary), balance=DESTRUCTED_BALANCE
    )
    caller = pre.deploy_contract(nested_caller(Op.CALL, callee))

    tx = Transaction(sender=pre.fund_eoa(), to=caller, gas_limit=1_000_000)

    state_test(
        pre=pre,
        tx=tx,
        post={
            caller: Account(
                storage={
                    SLOT_SUCCESS: 1,
                    SLOT_RETURN_SIZE: 0,
                    SLOT_GAS_KEPT: 1,
                }
            ),
            callee: Account(balance=0),
            beneficiary: Account(balance=DESTRUCTED_BALANCE),
        },
    )
