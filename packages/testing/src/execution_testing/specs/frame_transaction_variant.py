"""
Refill state tests with their transaction rewritten as an EIP-8141
frame transaction.

A legacy-shaped transaction — a plain call carrying ``to``, ``value``
and ``data`` — has a canonical frame-transaction equivalent: a
``VERIFY`` frame approving execution and payment against the sender's
default code, followed by a ``SENDER`` frame performing the original
call. Re-filling an existing test with that shape gives differential
coverage of the frame transaction plumbing while reusing each test's
own post-state assertions unchanged.

`FrameTransactionVariant` labels an existing fixture format as its
``frame_tx`` variant; `StateTest` fills the variant by passing itself
through `convert_to_frame_transaction_variant` first.
"""

import functools
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Set, Type

import pytest

from execution_testing.fixtures import BaseFixture, LabeledFixtureFormat
from execution_testing.fixtures.base import FixtureFillingPhase
from execution_testing.forks import Fork, TransitionFork
from execution_testing.test_types import (
    DEFAULT_FRAME_GAS_LIMIT,
    DEFAULT_FRAME_STATE_GAS_LIMIT,
    Account,
    Alloc,
    Frame,
    FrameFlag,
    FrameMode,
    GasFee,
    Tip,
    Transaction,
)

if TYPE_CHECKING:
    from .state import StateTest

FRAME_TRANSACTION_TYPE = 6
"""
Transaction type of the EIP-8141 frame transaction; its presence in a
fork's transaction types gates the ``frame_tx`` variant.
"""

APPROVE_EXECUTION_AND_PAYMENT = (
    FrameFlag.APPROVE_EXECUTION | FrameFlag.APPROVE_PAYMENT
)
"""Flags approving both the transaction's execution and its payment."""

FRAME_TRANSACTION_VARIANT = "frame_tx"
"""Variant name a spec type checks via ``fixture_format.is_variant``."""


def has_frame_transactions(fork: Fork | TransitionFork) -> bool:
    """
    Check whether the fork supports frame transactions.

    Transition forks carry no transaction types of their own and never
    receive the frame variant.
    """
    return (
        hasattr(fork, "tx_types") and FRAME_TRANSACTION_TYPE in fork.tx_types()
    )


FRAME_STATE_GAS_BUDGET_MAX = 104_000_000
"""
Upper bound on the ``SENDER`` frame's state gas budget.

Sized so the most storage-hungry conversion — depositing a
maximum-size contract's code, roughly 100M state gas — keeps
headroom under the default block gas limit; the state dimension is
exempt from the EIP-7825 cap.
"""

FRAME_INTRINSIC_HEADROOM = 150_000
"""
Execution gas reserved out of the EIP-7825 cap for everything beyond
the ``SENDER`` frame's budget and the calldata cost: the VERIFY
frame's budget, the proof frame's budget, and the base and
per-frame intrinsic charges.
"""

FRAME_VERIFY_TOTAL_GAS = (
    DEFAULT_FRAME_GAS_LIMIT + DEFAULT_FRAME_STATE_GAS_LIMIT
)
"""
The VERIFY frame's default budgets across both dimensions, counted
against the block gas limit when sizing the ``SENDER`` frame.
"""

FRAME_BLOCK_HEADROOM = 500_000
"""
Block gas left unclaimed by the rewritten transaction, so a test whose
block holds more than the one transaction still fits it.
"""

FRAME_BUDGET_FLOOR = 1_000_000
"""
Minimum viable budget per dimension; an environment too small to
grant it cannot hold the rewritten transaction.
"""

FRAME_SKIP_CATEGORY = "frame-unconvertible"
"""
Terminal reporting category for frame variants that cannot be
generated; a conftest can group them into one summary block instead
of thousands of skip lines.
"""


SELFDESTRUCT_OPCODE = 0xFF
MSTORE_OPCODE = 0x52
OR_OPCODE = 0x17
CREATE_OPCODES = (0xF0, 0xF5)
CALLDATACOPY_OPCODE = 0x37
CODECOPY_OPCODES = {0x39, 0x3C}
JUMPDEST_OPCODE = 0x5B
TERMINATING_OPCODES = {0x00, 0x56, 0xF3, 0xFD, 0xFE, 0xFF}
ONE_BYTE_IMMEDIATE_OPCODES = {0xE6, 0xE7, 0xE8}
MEMORY_REPLAY_LIMIT = 0x10000
JUMP_OPCODES = {0x56, 0x57}
PUSH_OPCODES = range(0x5F, 0x80)
DETERMINISTIC_FACTORY = bytes.fromhex(
    "4e59b44847b379578588920ca78fbf26c0b4956c"
)
"""
The deterministic deployment factory, present in every pre-state, which
takes a 32-byte salt and then the init code as calldata.
"""
DETERMINISTIC_FACTORY_SALT_SIZE = 32


@functools.lru_cache(maxsize=None)
def _stack_table() -> Dict[int, tuple[int, int]]:
    """
    Return the (popped, pushed) stack item counts of each opcode whose
    stack use is fixed, keyed by its first byte.
    """
    # Imported here: the package imports this module while it loads.
    from execution_testing.vm import Op

    table: Dict[int, tuple[int, int]] = {}
    for name in dir(Op):
        op = getattr(Op, name)
        if name.isupper() and hasattr(op, "popped_stack_items"):
            code = bytes(op)
            if len(code) >= 1 and not getattr(op, "unchecked_stack", False):
                table.setdefault(
                    code[0], (op.popped_stack_items, op.pushed_stack_items)
                )
    return table


def _immediate_size(opcode: int) -> int:
    """Return the number of immediate bytes following `opcode`."""
    if 0x60 <= opcode <= 0x7F:
        return opcode - 0x5F
    if opcode in ONE_BYTE_IMMEDIATE_OPCODES:
        return 1
    return 0


def _instructions(code: bytes) -> List[tuple[int, bytes]]:
    """
    Split `code` into (opcode, immediate data) pairs from its first byte:
    the data of a `PUSH`, or the one-byte immediate of `DUPN`, `SWAPN`
    and `EXCHANGE`.
    """
    instructions = []
    position = 0
    while position < len(code):
        opcode = code[position]
        size = _immediate_size(opcode)
        instructions.append((opcode, code[position + 1 : position + 1 + size]))
        position += 1 + size
    return instructions


def _reachable_instructions(code: bytes) -> List[tuple[int, bytes]]:
    """
    Return the instructions of `code` that execution can reach: after a
    terminating instruction, none until the next `JUMPDEST`, and none
    after an instruction that underflows the stack in the straight-line
    start of the code, which halts every call of it.
    """
    reachable: List[tuple[int, bytes]] = []
    dead = False
    stack = _stack_table()
    height: int | None = 0
    for opcode, data in _instructions(code):
        if dead:
            height = None
        if height is not None:
            # A jump target's stack height is not known statically.
            if (
                opcode in JUMP_OPCODES
                or opcode == JUMPDEST_OPCODE
                or opcode not in stack
            ):
                height = None
            else:
                popped, pushed = stack[opcode]
                if height < popped:
                    return reachable
                height += pushed - popped
        if opcode == JUMPDEST_OPCODE:
            dead = False
        if not dead:
            reachable.append((opcode, data))
        if opcode in TERMINATING_OPCODES:
            dead = True
    return reachable


def _holds_selfdestruct(code: bytes, *, reachable_only: bool = False) -> bool:
    """
    Check whether `code` holds a `SELFDESTRUCT` instruction, only among
    its reachable instructions if `reachable_only`.
    """
    instructions = (
        _reachable_instructions(code)
        if reachable_only
        else _instructions(code)
    )
    return any(opcode == SELFDESTRUCT_OPCODE for opcode, _ in instructions)


def _creates_from_code(code: bytes) -> bool:
    """Check whether `code` copies code and creates a contract."""
    opcodes = {opcode for opcode, _ in _instructions(code)}
    return bool(opcodes & CODECOPY_OPCODES) and any(
        opcode in opcodes for opcode in CREATE_OPCODES
    )


def _memory_runs(memory: Dict[int, int]) -> List[bytes]:
    """Return each run of consecutive written bytes in `memory`."""
    runs: List[bytes] = []
    run = bytearray()
    previous = None
    for position in sorted(memory):
        if previous is not None and position != previous + 1:
            runs.append(bytes(run))
            run = bytearray()
        run.append(memory[position])
        previous = position
    if run:
        runs.append(bytes(run))
    return runs


def _created_code(code: bytes) -> List[bytes]:
    """
    Replay the constant memory writes of `code` and return the init code
    of each `CREATE` or `CREATE2`: the memory its offset and size select
    when both are pushed constants, else the written memory, run by run.

    Tests write init code to memory as `PUSH value, PUSH offset, MSTORE`,
    with an `OR` before the offset for a final partial chunk
    (`Om.MSTORE`); only writes of that shape are replayed.
    """
    memory: Dict[int, int] = {}
    created: List[bytes] = []
    instructions = _instructions(code)
    for index, (opcode, _) in enumerate(instructions):
        if opcode in CREATE_OPCODES:
            # The value, offset and size operands are pushed last to
            # first, so `PUSH size, PUSH offset, PUSH value` precede the
            # instruction for both CREATE and CREATE2.
            operands = instructions[index - 3 : index] if index >= 3 else []
            if len(operands) == 3 and all(
                op in PUSH_OPCODES for op, _ in operands
            ):
                size = int.from_bytes(operands[0][1] or b"\x00", "big")
                offset = int.from_bytes(operands[1][1] or b"\x00", "big")
                if size <= MEMORY_REPLAY_LIMIT:
                    created.append(
                        bytes(
                            memory.get(offset + position, 0)
                            for position in range(size)
                        )
                    )
                    continue
            created.extend(_memory_runs(memory))
            continue
        if opcode != MSTORE_OPCODE or index < 2:
            continue
        offset_op, offset_data = instructions[index - 1]
        value_index = index - 2
        if instructions[value_index][0] == OR_OPCODE and value_index > 0:
            value_index -= 1
        value_op, value_data = instructions[value_index]
        if not (0x5F <= offset_op <= 0x7F and 0x5F <= value_op <= 0x7F):
            continue
        offset = int.from_bytes(offset_data, "big") if offset_data else 0
        if offset > MEMORY_REPLAY_LIMIT:
            continue
        word = value_data.rjust(32, b"\x00")
        for position, byte in enumerate(word):
            memory[offset + position] = byte
    return created


def runs_selfdestruct(code: bytes, *, reachable_only: bool = False) -> bool:
    """
    Check whether `code` may run `SELFDESTRUCT`: it holds the
    instruction (among its reachable instructions if `reachable_only`),
    or creates a contract from init code it wrote to memory that holds
    it.
    """
    if _holds_selfdestruct(code, reachable_only=reachable_only):
        return True
    return any(_holds_selfdestruct(run) for run in _created_code(code))


def _creates_from_calldata(code: bytes) -> bool:
    """Check whether `code` copies calldata and creates a contract."""
    opcodes = {opcode for opcode, _ in _instructions(code)}
    return CALLDATACOPY_OPCODE in opcodes and any(
        opcode in opcodes for opcode in CREATE_OPCODES
    )


def _pushes_address(code: bytes, address: bytes) -> bool:
    """
    Check whether `code` pushes `address`, in full or without its leading
    zero bytes, as a `PUSH` operand.
    """
    return any(
        0 < len(data) <= len(address)
        and data.rjust(len(address), b"\x00") == address
        for _, data in _instructions(code)
    )


def may_run_selfdestruct(tx: Transaction, pre: "Alloc | None") -> bool:
    """
    Check whether the transaction may run `SELFDESTRUCT`: an account's
    code may run it, or creates a contract from calldata whose init code
    holds it.

    A contract creating from calldata counts only when the transaction
    calls it or another account's code names it, so a factory that is
    present in every pre-state but never reached does not count.
    """
    if pre is None:
        return False
    codes = [
        bytes(account.code)
        for account in pre.root.values()
        if account is not None
    ]
    # Dead code can still become init code when some account copies code
    # and creates from it, so it is skipped only when none does.
    reachable_only = not any(_creates_from_code(code) for code in codes)
    if any(
        runs_selfdestruct(code, reachable_only=reachable_only)
        for code in codes
    ):
        return True
    data = bytes(tx.data)
    if not _holds_selfdestruct(data):
        return False
    target = None if tx.to is None else bytes(tx.to)
    # Called directly, the deterministic factory creates from the calldata
    # after its salt, so a salt holding 0xFF creates nothing that does.
    if (
        target == DETERMINISTIC_FACTORY
        and not _holds_selfdestruct(data[DETERMINISTIC_FACTORY_SALT_SIZE:])
        and not any(
            _pushes_address(code, DETERMINISTIC_FACTORY) for code in codes
        )
    ):
        return False
    creators = [
        bytes(address)
        for address, account in pre.root.items()
        if account is not None and _creates_from_calldata(bytes(account.code))
    ]
    return any(
        creator == target
        or any(_pushes_address(code, creator) for code in codes)
        for creator in creators
    )


def skip_frame_variant(reason: str) -> None:
    """
    Skip generating this frame variant, tagged for terminal reporting
    hooks keyed on `FRAME_SKIP_CATEGORY`.
    """
    pytest.skip(f"{FRAME_SKIP_CATEGORY}: {reason}")


def frame_budgets(
    fork: Fork, tx: Transaction, env_gas_limit: int
) -> tuple[int, int]:
    """
    Derive the ``SENDER`` frame's (execution, state) budgets for a
    rewritten transaction.

    The legacy tests leave the transaction gas limit unset and
    receive the implicit block-sized limit, so the frame analog gives
    execution everything the EIP-7825 cap allows after the calldata
    intrinsic, and state everything the block gas limit allows after
    that — the transaction's derived gas is its intrinsic cost plus
    every frame's budgets in both dimensions.
    """
    calldata_cost = fork.calldata_gas_calculator()(data=tx.data)
    cap = fork.transaction_gas_limit_cap()
    # Frame transactions postdate EIP-7825, so the fork always caps
    # the transaction gas limit.
    assert cap is not None, "fork with frame transactions has no gas cap"
    available = (
        env_gas_limit
        - calldata_cost
        - FRAME_VERIFY_TOTAL_GAS
        - FRAME_BLOCK_HEADROOM
    )
    execution = min(
        cap - calldata_cost - FRAME_INTRINSIC_HEADROOM,
        available // 2,
    )
    state = min(FRAME_STATE_GAS_BUDGET_MAX, available - execution)
    if execution < FRAME_BUDGET_FLOOR or state < FRAME_BUDGET_FLOOR:
        skip_frame_variant("environment gas limit below the frame budgets")
    return execution, state


RECEIPT_GAS_PINS = {"cumulative_gas_used", "gas_used"}
"""Receipt fields pinning gas usage, stripped for frame variants."""

HEADER_GAS_PINS = {"gas_used"}
"""Header fields pinning gas usage, stripped for frame variants."""

GAS_BALANCE_TERMS = (GasFee, Tip)
"""Balance terms pinning gas usage, stripped for frame variants."""


def without_gas_pins(pinned: Any, gas_fields: Set[str]) -> Any:
    """
    Return a copy of a pinned model without its gas-usage pins, or
    ``None`` when nothing else was pinned.

    Frame transactions have different intrinsic and per-frame costs,
    so a pinned gas value can never match; the remaining pins — logs,
    status, non-gas header fields — carry over unchanged, and the
    fixture's post-state root still captures gas indirectly through
    the sender and coinbase balances.
    """
    kept = {
        field: getattr(pinned, field)
        for field in pinned.model_fields_set
        if field not in gas_fields
    }
    if not kept:
        return None
    return type(pinned)(**kept)


def without_gas_balance_terms(account: Account) -> Account:
    """
    Return a copy of a post-state account without a ``balance_change``
    that pins gas usage, or the account itself when it pins none.

    A balance change built from `GasFee` or `Tip` terms encodes the
    exact gas a transaction spends, which the frame shape changes, so
    the expectation is dropped the way receipt gas pins are; the
    account's other pins carry over unchanged.
    """
    if "balance_change" not in account.model_fields_set:
        return account
    if not any(
        isinstance(term, GAS_BALANCE_TERMS)
        for _, term in account.balance_change.terms
    ):
        return account
    kept = {
        field: getattr(account, field)
        for field in account.model_fields_set
        if field != "balance_change"
    }
    return type(account)(**kept)


def as_frame_transaction(
    tx: Transaction,
    fork: Fork,
    env_gas_limit: int,
    chain_id: int,
    base_fee_per_gas: int,
    pre: Any = None,
) -> Transaction:
    """
    Rewrite a legacy-shaped transaction as its canonical frame
    transaction equivalent, skipping the test when the transaction
    carries a feature a frame transaction cannot express.

    The rewrite builds a fresh ``Transaction`` rather than copying:
    a model copy round-trips through serialization and loses the
    sender's private key, which the sender's proof frame needs.
    """
    if int(tx.ty) == FRAME_TRANSACTION_TYPE:
        skip_frame_variant("the transaction is already a frame transaction")
    if int(tx.ty) not in (0, 2, 3):
        skip_frame_variant(
            f"type-{int(tx.ty)} features have no frame equivalent"
        )
    if tx.to is None:
        skip_frame_variant("frame transactions cannot create contracts")
    if tx.access_list:
        skip_frame_variant("frame transactions carry no access list")
    if "gas_limit" in tx.model_fields_set:
        skip_frame_variant(
            "an explicit gas limit does not map to frame budgets"
        )
    if tx.error is not None:
        skip_frame_variant("transaction-validity errors do not carry over")
    if tx.sender is None or tx.sender.key is None:
        skip_frame_variant("the sender's proof frame needs its key")
    if "state_gas_reservoir" in tx.model_fields_set:
        skip_frame_variant("frame budgets replace the state gas reservoir")
    if may_run_selfdestruct(tx, pre):
        # EIP-8141 reverts `SELFDESTRUCT` in a frame transaction, so a
        # test expecting its effects has no frame equivalent.
        skip_frame_variant("SELFDESTRUCT reverts in a frame transaction")
    if pre is not None:
        sender_account = pre[tx.sender] if tx.sender in pre else None
        if sender_account is not None and sender_account.code:
            # A delegated sender's VERIFY frame dispatches the
            # delegation's code instead of the protocol default code,
            # so the canonical wrapper never grants approval.
            skip_frame_variant("delegated senders approve via their own code")

    # The rewrite keeps the default `max_fee` budget, which never binds,
    # so it pays the base fee plus its tip per gas. Carrying over the
    # tip the original pays above the base fee keeps the gas price and
    # the coinbase's fee identical.
    if tx.gas_price is not None:
        tip = int(tx.gas_price) - base_fee_per_gas
    else:
        assert tx.max_fee_per_gas is not None
        assert tx.max_priority_fee_per_gas is not None
        tip = min(
            int(tx.max_priority_fee_per_gas),
            int(tx.max_fee_per_gas) - base_fee_per_gas,
        )
    assert tip >= 0, "a valid transaction pays at least the base fee"
    fee_fields: Dict[str, Any] = dict(max_priority_fee_per_gas=tip)

    blob_fields: Dict[str, Any] = {}
    if int(tx.ty) == 3:
        # Frame transactions carry blobs natively, paying for them from
        # the `max_fee` budget, so only the versioned hashes transfer.
        blob_fields = dict(
            blob_versioned_hashes=tx.blob_versioned_hashes,
        )

    expected_receipt = None
    if tx.expected_receipt is not None:
        expected_receipt = without_gas_pins(
            tx.expected_receipt, RECEIPT_GAS_PINS
        )

    execution_budget, state_budget = frame_budgets(fork, tx, env_gas_limit)

    return Transaction(
        chain_id=chain_id,
        sender=tx.sender,
        nonce=tx.nonce,
        expected_receipt=expected_receipt,
        frames=[
            Frame(
                mode=FrameMode.VERIFY,
                flags=APPROVE_EXECUTION_AND_PAYMENT,
            ),
            Frame(
                mode=FrameMode.SENDER,
                target=tx.to,
                value=tx.value,
                data=tx.data,
                gas_limit=execution_budget,
                state_gas_limit=state_budget,
            ),
        ],
        **fee_fields,
        **blob_fields,
    )


def convert_to_frame_transaction_variant(test: "StateTest") -> "StateTest":
    """
    Return a copy of a state test with its transaction rewritten as a
    frame transaction, skipping the test when the transaction carries
    a feature a frame transaction cannot express.

    Along with the transaction rewrite, the copy strips the test's
    gas-usage pins, which cannot carry over to the frame shape.
    """
    update: Dict[str, Any] = {}

    env = test.env

    if test.blockchain_test_header_verify is not None:
        update["blockchain_test_header_verify"] = without_gas_pins(
            test.blockchain_test_header_verify, HEADER_GAS_PINS
        )

    # The variant never fills at a transition fork, so this names the
    # concrete fork whose gas schedule sizes the frame budgets.
    fork = test.fork.fork_at(
        block_number=test.env.number, timestamp=test.env.timestamp
    )
    tx = as_frame_transaction(
        test.tx,
        fork=fork,
        env_gas_limit=int(env.gas_limit),
        chain_id=test.chain_id,
        # The fill applies the fork's default base fee when the test
        # sets none, so the tip is taken above that same base fee.
        base_fee_per_gas=int(
            env.set_fork_requirements(fork).base_fee_per_gas or 0
        ),
        pre=test.pre,
    )
    update["tx"] = tx

    # A pinned sender balance encodes the exact gas spent, which a
    # frame transaction cannot reproduce. Fail with the fix rather
    # than surfacing an opaque balance mismatch from the fill.
    sender = tx.sender
    post_entry = (
        test.post[sender]
        if sender is not None and sender in test.post
        else None
    )
    if (
        isinstance(post_entry, Account)
        and "balance" in post_entry.model_fields_set
    ):
        pytest.fail(
            "the sender's pinned post balance encodes the exact gas"
            " spent, which a frame transaction cannot reproduce; pin"
            " gas via expected_receipt(cumulative_gas_used=...)"
            " instead",
            pytrace=False,
        )

    post = {
        address: (
            without_gas_balance_terms(account)
            if isinstance(account, Account)
            else account
        )
        for address, account in test.post.root.items()
    }
    if any(
        post[address] is not account
        for address, account in test.post.root.items()
    ):
        update["post"] = Alloc(post)

    return test.model_copy(update=update)


class FrameTransactionVariant(LabeledFixtureFormat):
    """
    Label a fixture format as its ``frame_tx`` variant: the same
    fixture refilled with the test's transaction rewritten as a frame
    transaction.

    The variant fills only at forks whose transaction types include
    the frame transaction, and never for exception tests or tests
    marked ``frame_tx_incompatible``, whose oracles depend on the
    transaction type.
    """

    def __init__(
        self,
        fixture_format: "Type[BaseFixture] | LabeledFixtureFormat",
    ) -> None:
        """
        Label the wrapped format's id with a ``_frame_tx`` suffix.

        The variant asks the transition tool for a different
        transaction than the wrapped format, so it derives its own
        cache key from the wrapped format's rather than sharing it.
        """
        format_id = (
            fixture_format.format_id()
            if isinstance(fixture_format, LabeledFixtureFormat)
            else fixture_format.format_name
        )
        wrapped_cache_key = fixture_format.transition_tool_cache_key
        super().__init__(
            fixture_format,
            f"{format_id}_frame_tx",
            f"A {format_id} refilled with the test's transaction"
            " rewritten as a frame transaction",
            transition_tool_cache_key=(
                f"{wrapped_cache_key}_frame_tx" if wrapped_cache_key else ""
            ),
            variant=FRAME_TRANSACTION_VARIANT,
        )

    def supports_fork(self, fork: Fork | TransitionFork) -> bool:
        """
        Fill the variant only at forks with frame transactions, on top
        of whatever the wrapped format requires of the fork.
        """
        return has_frame_transactions(fork) and super().supports_fork(fork)

    def discard_fixture_format_by_marks(
        self,
        fork: Fork | TransitionFork,
        markers: List[pytest.Mark],
    ) -> bool:
        """
        Discard the variant for tests whose oracle depends on the
        transaction type: exception tests assert the original shape's
        validity, and ``frame_tx_incompatible`` marks the rest.
        """
        if any(
            marker.name in ("exception_test", "frame_tx_incompatible")
            for marker in markers
        ):
            return True
        return super().discard_fixture_format_by_marks(fork, markers)


def frame_transaction_variants(
    fixture_formats: Sequence["Type[BaseFixture] | LabeledFixtureFormat"],
) -> List[LabeledFixtureFormat]:
    """
    Return the ``frame_tx`` variant of every format that fills from the
    test's own genesis.

    The rewrite changes only the transaction and the post-state
    expectations, never the pre-allocation or the environment, so a
    variant derives the same genesis as the test it rewrites. Formats
    filled through pre-allocation grouping therefore get a variant
    that joins its base test's group. Formats filled against a state
    snapshot do not.
    """
    return [
        FrameTransactionVariant(fixture_format)
        for fixture_format in fixture_formats
        if FixtureFillingPhase.FILL_STATEFUL
        not in fixture_format.format_phases
    ]
