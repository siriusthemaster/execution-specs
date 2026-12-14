"""
Deposit request tests for
[EIP-8141: Frame Transaction](https://eips.ethereum.org/EIPS/eip-8141)
and [EIP-6110: Supply validator deposits on chain](https://eips.ethereum.org/EIPS/eip-6110).

A frame transaction's receipt has no top-level logs: its logs are the logs
of its frame receipts. The block's deposit requests are therefore read from
the frames' logs, in frame order, and a frame that fails, or is undone by
its atomic batch, contributes none. Each test checks the requests the block
header commits to, so a client that scans the wrong logs, in the wrong order,
or counts a rolled back deposit builds a different requests hash and the
block is invalid.

The deposit contract numbers deposits by its own counter. A rolled back
deposit does not advance it, so the first deposit after a rolled back one
reuses its index, and the expected requests are built with that in mind.
"""

from typing import List, Tuple

import pytest
from execution_testing import (
    Account,
    Address,
    Alloc,
    Block,
    BlockchainTestFiller,
    Bytes,
    DepositRequest,
    Fork,
    Frame,
    FrameOutcome,
    Header,
    Op,
    Requests,
    Transaction,
)

from .spec import ref_spec_8141

REFERENCE_SPEC_GIT_PATH = ref_spec_8141.git_path
REFERENCE_SPEC_VERSION = ref_spec_8141.version

pytestmark = pytest.mark.valid_from("Bogota")

DEPOSIT_CONTRACT = DepositRequest.system_contract_address
"""Beacon chain deposit contract, a system contract of the fork."""

DEPOSIT_FRAME_GAS = 300_000
"""Execution budget of a frame that makes one deposit."""

DEPOSIT_TX_GAS = 400_000
"""Gas limit of a regular transaction that makes one deposit."""

ONE_ETH_IN_GWEI = 1_000_000_000


def make_deposit(marker: int, index: int) -> DepositRequest:
    """
    Return a deposit whose public key is `marker`, so that the order of
    the requests shows which deposit each one came from, and whose amount
    grows with the marker for the same reason.
    """
    return DepositRequest(
        pubkey=marker,
        withdrawal_credentials=0x1000 + marker,
        amount=(marker + 1) * ONE_ETH_IN_GWEI,
        signature=0x2000 + marker,
        index=index,
    )


def deposit_frame(
    deposit: DepositRequest, *, outcome: FrameOutcome = FrameOutcome.SUCCESS
) -> Frame:
    """Return a `SENDER` frame that calls the deposit contract."""
    return Frame.sender(
        outcome=outcome,
        target=DEPOSIT_CONTRACT,
        gas_limit=DEPOSIT_FRAME_GAS,
        value=deposit.value,
        data=Bytes(deposit.calldata),
        pin_gas=False,
    )


def deposit_proxy(pre: Alloc, *, reverts: bool) -> Address:
    """
    Deploy a contract that forwards its calldata and value to the deposit
    contract and then stops, or reverts when `reverts`.

    A reverting proxy emits the deposit log and then loses it, which a
    deposit that the contract itself rejects does not.
    """
    ending = Op.REVERT(0, 0) if reverts else Op.STOP
    return pre.deploy_contract(
        code=Op.CALLDATACOPY(0, 0, Op.CALLDATASIZE)
        + Op.POP(
            Op.CALL(
                gas=Op.GAS,
                address=DEPOSIT_CONTRACT,
                value=Op.CALLVALUE,
                args_offset=0,
                args_size=Op.CALLDATASIZE,
            )
        )
        + ending
    )


def proxy_frame(
    proxy: Address, deposit: DepositRequest, *, outcome: FrameOutcome
) -> Frame:
    """Return a `SENDER` frame that deposits through `proxy`."""
    return Frame.sender(
        target=proxy,
        gas_limit=DEPOSIT_FRAME_GAS,
        value=deposit.value,
        data=Bytes(deposit.calldata),
        pin_gas=False,
        outcome=outcome,
    )


def resolve_deposit_frames(tx: Transaction, fork: Fork) -> Transaction:
    """
    Resolve `tx` and leave the state gas of its frame receipts unpinned.

    The deposit contract is a compiled predeploy whose storage writes
    depend on how many deposits it has seen, so the state gas of a deposit
    frame follows from the contract's history rather than from the test's
    code. The block's requests pin the outcome of every deposit instead.
    """
    tx.resolve_frames(fork)
    assert tx.expected_receipt is not None
    assert tx.expected_receipt.frame_receipts is not None
    for frame_receipt in tx.expected_receipt.frame_receipts:
        frame_receipt.state_gas_used = None
    return tx


def expect_requests(deposits: List[DepositRequest]) -> Header:
    """
    Return the header check that the block commits to exactly `deposits`
    as its requests, in this order.
    """
    return Header(requests_hash=Requests(*deposits))


def regular_deposit_tx(pre: Alloc, deposit: DepositRequest) -> Transaction:
    """Return a non-frame transaction that makes `deposit`."""
    return Transaction(
        sender=pre.fund_eoa(),
        to=DEPOSIT_CONTRACT,
        value=deposit.value,
        data=deposit.calldata,
        gas_limit=DEPOSIT_TX_GAS,
    )


@pytest.mark.parametrize(
    "deposit_count",
    [
        pytest.param(1, id="one_frame"),
        pytest.param(2, id="two_frames"),
        pytest.param(4, id="four_frames"),
    ],
)
@pytest.mark.parametrize(
    "through_proxy",
    [
        pytest.param(False, id="direct_call"),
        pytest.param(True, id="through_proxy"),
    ],
)
def test_deposits_in_frame_order(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
    deposit_count: int,
    through_proxy: bool,
) -> None:
    """
    Deposit from several frames of one transaction.

    The block's requests list one deposit per frame, in frame order, with
    the contract's own deposit indexes counting up from zero. Each frame
    makes a different deposit, so a client that reads the frames' logs in
    another order commits to a different requests hash. Through a proxy,
    the deposit is made by a nested call and the proxy's frame succeeds, so
    the log the proxy forwards counts the same as a direct one.
    """
    sender = pre.fund_eoa()
    deposits = [make_deposit(i, index=i) for i in range(deposit_count)]
    if through_proxy:
        proxy = deposit_proxy(pre, reverts=False)
        deposit_frames = [
            proxy_frame(proxy, d, outcome=FrameOutcome.SUCCESS)
            for d in deposits
        ]
    else:
        deposit_frames = [deposit_frame(d) for d in deposits]

    tx = resolve_deposit_frames(
        Transaction(sender=sender, frames=[Frame.verify(), *deposit_frames]),
        fork,
    )

    blockchain_test(
        pre=pre,
        post={sender: Account(nonce=1)},
        blocks=[Block(txs=[tx], header_verify=expect_requests(deposits))],
    )


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(
            "proxy_reverts_after_deposit", id="reverts_after_deposit"
        ),
        pytest.param(
            "rejected_by_contract", id="rejected_by_deposit_contract"
        ),
    ],
)
def test_failed_frame_between_deposits(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
    failure: str,
) -> None:
    """
    Fail a frame between two frames that deposit.

    A failed frame's receipt carries no logs, so its deposit is absent while
    the deposits of the frames on either side are present. The deposit that
    follows the failed frame takes the index the failed one would have used,
    because the contract's counter only advances for deposits that stay.

    The frame either deposits and then reverts, so the log exists for a
    moment, or sends a deposit the contract itself rejects, because the
    amount is not a whole number of gwei.
    """
    sender = pre.fund_eoa()
    first = make_deposit(0, index=0)
    failed = make_deposit(1, index=1)
    last = make_deposit(2, index=1)

    if failure == "proxy_reverts_after_deposit":
        reverter = deposit_proxy(pre, reverts=True)
        failing_frame = proxy_frame(
            reverter, failed, outcome=FrameOutcome.REVERT
        )
    else:
        rejected = failed.copy(extra_wei=1)
        failing_frame = deposit_frame(rejected, outcome=FrameOutcome.REVERT)

    tx = resolve_deposit_frames(
        Transaction(
            sender=sender,
            frames=[
                Frame.verify(),
                deposit_frame(first),
                failing_frame,
                deposit_frame(last),
            ],
        ),
        fork,
    )

    blockchain_test(
        pre=pre,
        post={sender: Account(nonce=1)},
        blocks=[Block(txs=[tx], header_verify=expect_requests([first, last]))],
    )


@pytest.mark.parametrize(
    "batch_size",
    [
        pytest.param(2, id="two_frame_batch"),
        pytest.param(3, id="three_frame_batch"),
    ],
)
def test_failed_atomic_batch_discards_its_deposits(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
    batch_size: int,
) -> None:
    """
    Fail the last frame of an atomic batch whose earlier frames deposit.

    The frames that succeeded earlier in the batch are rolled back and their
    logs emptied, so none of the batch's deposits appear. The deposits
    before and after the batch do, and the one after reuses the index the
    batch's first deposit would have taken.
    """
    sender = pre.fund_eoa()
    before = make_deposit(0, index=0)
    batched = [make_deposit(1 + i, index=1 + i) for i in range(batch_size - 1)]
    after = make_deposit(9, index=1)
    reverter = deposit_proxy(pre, reverts=True)
    discarded = make_deposit(8, index=1 + batch_size - 1)

    batch = Frame.batch(
        *[deposit_frame(d) for d in batched],
        proxy_frame(reverter, discarded, outcome=FrameOutcome.REVERT),
    )

    tx = resolve_deposit_frames(
        Transaction(
            sender=sender,
            frames=[
                Frame.verify(),
                deposit_frame(before),
                *batch,
                deposit_frame(after),
            ],
        ),
        fork,
    )

    blockchain_test(
        pre=pre,
        post={sender: Account(nonce=1)},
        blocks=[
            Block(txs=[tx], header_verify=expect_requests([before, after]))
        ],
    )


@pytest.mark.parametrize(
    "order",
    [
        pytest.param(("frame", "regular"), id="frame_then_regular"),
        pytest.param(("regular", "frame"), id="regular_then_frame"),
        pytest.param(
            ("regular", "frame", "regular"), id="frame_between_regular"
        ),
        pytest.param(
            ("frame", "regular", "frame"), id="regular_between_frame"
        ),
    ],
)
def test_frame_and_regular_transactions_in_one_block(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
    order: Tuple[str, ...],
) -> None:
    """
    Put frame transactions and regular transactions in one block, each
    making deposits.

    The block's requests follow transaction order, and within a frame
    transaction its frame order. A regular transaction's deposit comes from
    its receipt's own logs, so a client must read both receipt shapes in
    one pass.
    """
    txs: List[Transaction] = []
    expected: List[DepositRequest] = []
    for position, kind in enumerate(order):
        index = len(expected)
        if kind == "regular":
            deposit = make_deposit(position * 2, index=index)
            txs.append(regular_deposit_tx(pre, deposit))
            expected.append(deposit)
        else:
            first = make_deposit(position * 2, index=index)
            second = make_deposit(position * 2 + 1, index=index + 1)
            txs.append(
                resolve_deposit_frames(
                    Transaction(
                        sender=pre.fund_eoa(),
                        frames=[
                            Frame.verify(),
                            deposit_frame(first),
                            deposit_frame(second),
                        ],
                    ),
                    fork,
                )
            )
            expected.extend([first, second])

    blockchain_test(
        pre=pre,
        post={},
        blocks=[Block(txs=txs, header_verify=expect_requests(expected))],
    )
