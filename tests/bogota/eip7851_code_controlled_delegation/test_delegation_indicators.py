"""
Tests of how a contract tells the delegation indicators of
[EIP-7851: Code-Controlled EOA Delegation](https://eips.ethereum.org/EIPS/eip-7851)
from other code.
"""

from pathlib import Path
from typing import List, Optional

import pytest
from execution_testing import (
    Account,
    Address,
    Alloc,
    Bytes,
    Hash,
    Op,
    StateTestFiller,
    Storage,
    Transaction,
)
from execution_testing.base_types import CamelModel
from pydantic import TypeAdapter

from .spec import ref_spec_7851

REFERENCE_SPEC_GIT_PATH = ref_spec_7851.git_path
REFERENCE_SPEC_VERSION = ref_spec_7851.version

pytestmark = pytest.mark.valid_from("EIP7851")


class DelegationIndicatorVector(CamelModel):
    """An account's code and what it says about the account."""

    name: str
    description: str
    code: Bytes
    code_hash: Hash
    delegate: Optional[Address]
    """The address the account delegates to, if its code is an indicator."""
    ecdsa_disabled: bool
    reachable: bool
    """Whether an account can come to hold the code."""


VECTORS = TypeAdapter(List[DelegationIndicatorVector]).validate_json(
    (Path(__file__).parent / "delegation_indicator_vectors.json").read_text()
)
"""
Codes and their classification. The file stands on its own, so a tool
that reads account code without running the EVM can check itself with it.
"""


@pytest.mark.pre_alloc_mutable()
@pytest.mark.parametrize(
    "vector", [pytest.param(vector, id=vector.name) for vector in VECTORS]
)
def test_code_reads_tell_a_delegation_from_other_code(
    state_test: StateTestFiller,
    pre: Alloc,
    vector: DelegationIndicatorVector,
) -> None:
    """
    Return an account's own code to `EXTCODESIZE`, `EXTCODECOPY` and
    `EXTCODEHASH`, whether or not it is a delegation indicator, so that
    its size and prefix tell a contract if the account delegates, to
    which address, and if its ECDSA key is disabled.
    """
    account = pre.fund_eoa(code=vector.code)
    size = Op.EXTCODESIZE(account)
    prefix = Op.SHR(232, Op.MLOAD(0))
    is_enabled = Op.AND(Op.EQ(size, 23), Op.EQ(prefix, 0xEF0100))
    is_disabled = Op.AND(Op.EQ(size, 23), Op.EQ(prefix, 0xEF0101))
    # The address follows the prefix: drop the 9 bytes after it, then the
    # prefix before it.
    address = Op.AND(Op.SHR(72, Op.MLOAD(0)), 2**160 - 1)

    storage = Storage()
    code = (
        Op.EXTCODECOPY(account, 0, 0, 32)
        + Op.SSTORE(storage.store_next(len(vector.code), "size"), size)
        + Op.SSTORE(
            storage.store_next(
                Hash(vector.code, right_padding=True), "copied code"
            ),
            Op.MLOAD(0),
        )
        + Op.SSTORE(
            storage.store_next(vector.code_hash, "code hash"),
            Op.EXTCODEHASH(account),
        )
        + Op.SSTORE(
            storage.store_next(vector.delegate or 0, "delegate"),
            Op.MUL(Op.OR(is_enabled, is_disabled), address),
        )
        + Op.SSTORE(
            storage.store_next(vector.ecdsa_disabled, "ECDSA disabled"),
            is_disabled,
        )
    )
    # No slot starts out with the value expected of it.
    observer = pre.deploy_contract(code=code, storage=storage.canary())
    state_test(
        pre=pre,
        tx=Transaction(sender=pre.fund_eoa(), to=observer),
        post={
            observer: Account(storage=storage),
            account: Account(code=vector.code),
        },
    )
