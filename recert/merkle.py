"""Binary Merkle tree with domain separation (paper Section 4.3, ref. [34])."""
from __future__ import annotations

import hashlib
from typing import List, Sequence, Tuple

EMPTY_ROOT = hashlib.sha256(b"recert:empty").digest()


def H(*parts: bytes) -> bytes:
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, "big"))  # length-prefix: unambiguous concatenation
        h.update(p)
    return h.digest()


def _leaf(x: bytes) -> bytes:
    return H(b"\x00", x)


def _node(a: bytes, b: bytes) -> bytes:
    return H(b"\x01", a, b)


# Odd levels are padded with a constant, not by duplicating the last node. With
# duplication, the sibling of the last leaf would be the leaf itself, and an updated
# leaf would change its own proof. Constant padding keeps every sibling path
# independent of the leaf it authenticates, which the "only this leaf changed" check
# (V2) relies on.
PAD = H(b"recert:pad")


def root(leaves: Sequence[bytes]) -> bytes:
    if not leaves:
        return EMPTY_ROOT
    level = [_leaf(x) for x in leaves]
    while len(level) > 1:
        if len(level) % 2:
            level.append(PAD)
        level = [_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


Proof = List[Tuple[bytes, bool]]  # (sibling hash, sibling_is_left)


def prove(leaves: Sequence[bytes], index: int) -> Proof:
    level = [_leaf(x) for x in leaves]
    proof: Proof = []
    i = index
    while len(level) > 1:
        if len(level) % 2:
            level.append(PAD)
        sib = i ^ 1
        proof.append((level[sib], sib < i))
        level = [_node(level[k], level[k + 1]) for k in range(0, len(level), 2)]
        i //= 2
    return proof


def root_from_proof(leaf: bytes, proof: Proof) -> bytes:
    h = _leaf(leaf)
    for sib, sib_left in proof:
        h = _node(sib, h) if sib_left else _node(h, sib)
    return h


def verify(leaf: bytes, proof: Proof, expected_root: bytes) -> bool:
    return root_from_proof(leaf, proof) == expected_root
