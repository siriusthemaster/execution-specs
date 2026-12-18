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
    Initcode,
    Op,
    StateTestFiller,
    Transaction,
    compute_create_address,
)
from execution_testing import Macros as Om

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


SLOT_CREATED = 0
"""The address `CREATE` returns."""

SLOT_CALL_SUCCESS = 1
"""The success flag of the call to the created contract."""

SLOT_CODE_SIZE = 2
"""The created contract's code size after that call."""


@pytest.mark.parametrize(
    "in_initcode",
    [
        pytest.param(False, id="runtime_code"),
        pytest.param(True, id="initcode"),
    ],
)
def test_selfdestruct_of_contract_created_in_transaction(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    in_initcode: bool,
) -> None:
    """
    Create a contract in a default frame and run `SELFDESTRUCT` in it in
    the same transaction, the case [EIP-6780] still deletes outside frame
    transactions: the instruction reverts its call frame, so the contract
    is not deleted and keeps its balance.

    With `SELFDESTRUCT` in the runtime code, the contract is created and a
    later call to it fails. With `SELFDESTRUCT` in the initcode, the
    creation itself reverts, so no contract exists and the endowment stays
    with the factory.

    [EIP-6780]: https://eips.ethereum.org/EIPS/eip-6780
    """
    beneficiary = pre.deploy_contract(Op.STOP)
    selfdestruct = Op.SELFDESTRUCT(beneficiary)
    initcode = (
        Bytecode(selfdestruct)
        if in_initcode
        else Initcode(deploy_code=selfdestruct)
    )
    initcode_bytes = bytes(initcode)
    factory_code = (
        Om.MSTORE(initcode_bytes, 0)
        + Op.SSTORE(
            SLOT_CREATED,
            Op.CREATE(
                value=DESTRUCTED_BALANCE,
                offset=0,
                size=len(initcode_bytes),
            ),
        )
        + Op.SSTORE(
            SLOT_CALL_SUCCESS,
            Op.CALL(gas=NESTED_GAS, address=Op.SLOAD(SLOT_CREATED)),
        )
        + Op.SSTORE(SLOT_CODE_SIZE, Op.EXTCODESIZE(Op.SLOAD(SLOT_CREATED)))
        + Op.STOP
    )
    factory = pre.deploy_contract(factory_code, balance=DESTRUCTED_BALANCE)
    created = compute_create_address(address=factory, nonce=1)
    sender = pre.fund_eoa()

    slot_state_gas = Op.SSTORE(0, 1).state_cost(fork)
    if in_initcode:
        # `CREATE` charges the new account before the initcode runs and
        # gives it back when the creation reverts; the only new slot is
        # the call's success flag (a call to the zero address succeeds).
        state_gas_limit = fork.create_state_gas() + slot_state_gas
        state_gas = slot_state_gas
    else:
        # The new account with its code, the stored address and the
        # stored code size: more than the default frame state budget.
        state_gas = (
            fork.create_state_gas(code_size=len(selfdestruct))
            + 2 * slot_state_gas
        )
        state_gas_limit = state_gas

    tx = Transaction(
        sender=sender,
        frames=[
            Frame.verify(),
            Frame.default(
                target=factory,
                pin_gas=False,
                state_gas_limit=state_gas_limit,
                state_gas_used=state_gas,
            ),
        ],
    ).resolve_frames(fork)

    if in_initcode:
        post = {
            factory: Account(
                balance=DESTRUCTED_BALANCE,
                storage={
                    SLOT_CREATED: 0,
                    SLOT_CALL_SUCCESS: 1,
                    SLOT_CODE_SIZE: 0,
                },
            ),
            created: Account.NONEXISTENT,
            beneficiary: Account(balance=0),
        }
    else:
        post = {
            factory: Account(
                balance=0,
                storage={
                    SLOT_CREATED: created,
                    SLOT_CALL_SUCCESS: 0,
                    SLOT_CODE_SIZE: len(selfdestruct),
                },
            ),
            created: Account(
                balance=DESTRUCTED_BALANCE, code=bytes(selfdestruct)
            ),
            beneficiary: Account(balance=0),
        }
    state_test(pre=pre, tx=tx, post=post)
