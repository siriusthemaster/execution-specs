"""
Ethereum Virtual Machine (EVM) VOUCH PRECOMPILED CONTRACT.

.. contents:: Table of Contents
    :backlinks: none
    :local:

Introduction
------------

Implementation of the `VOUCH` precompiled contract.
"""

from ethereum_types.numeric import U256

from ethereum.crypto.hash import keccak256

from ...vm import Evm
from ...vm.exceptions import WriteInStaticContext
from ...vm.gas import GasCosts, charge_gas
from ...vm.memory import buffer_read
from . import VOUCH_ADDRESS


def vouch(evm: Evm) -> None:
    """
    Vouch for one `ecRecover` input on behalf of the caller.

    Add the caller and the hash of the four input words to the
    transaction's vouched signatures, so that `ecRecover` returns the
    caller's address for that input even though the caller holds code.
    The set lasts until the transaction ends and follows reverts like any
    other change.

    A vouch is a change that later calls observe, so it halts in a
    static context. Reached through `DELEGATECALL` or `CALLCODE`, the
    call would vouch for whoever called the delegating code, so it
    vouches for nothing and returns empty output.
    """
    if evm.is_static:
        raise WriteInStaticContext

    data = evm.call_data

    # GAS
    charge_gas(evm, GasCosts.PRECOMPILE_VOUCH)

    # OPERATION
    if evm.current_target != VOUCH_ADDRESS:
        return

    # The key covers the four words as `ecRecover` reads them, so call
    # data that is shorter or longer than 128 bytes vouches as its
    # zero-padded or truncated form.
    signature_key = keccak256(buffer_read(data, U256(0), U256(128)))
    evm.tx_env.state.vouched_signatures.add((evm.caller, signature_key))
