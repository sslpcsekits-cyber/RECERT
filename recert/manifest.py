"""Salted training-record commitments, chains, transparency log, deletion transcripts
and the auditor's checks V1-V5 (paper Section 4.3, Proposition 2).

What the checks establish: the provider is bound to a training record, and a deletion
changed exactly the listed leaves, restarted from a logged pre-deletion checkpoint,
left every other component untouched, and the served model is the committed one.
What they do NOT establish: that retraining was actually computed. That needs spot
re-execution (see `reexecute_and_compare` in pipeline.py).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import merkle
from .merkle import H
from .regions import View
from .sharding import keyed

FLAGS = ("visible", "redacted", "dropped")


def _canon(obj) -> bytes:
    def conv(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):  # e.g. a segmentation label map: commit to its bytes
            a = np.ascontiguousarray(o)
            return {"nd": H(a.tobytes()).hex(), "shape": list(a.shape), "dtype": str(a.dtype)}
        raise TypeError(type(o))

    return json.dumps(obj, sort_keys=True, default=conv, separators=(",", ":")).encode()


def commit_view(view: Optional[View], salt: bytes) -> bytes:
    """Hiding commitment to exactly what a component trains on for one record."""
    if view is None:
        return H(b"view:none", salt)
    img = np.ascontiguousarray(view.image)
    regs = [(r.region_id, merkle.H(np.packbits(r.mask).tobytes()).hex()) for r in view.visible_regions]
    return H(b"view", salt, str(img.shape).encode(), str(img.dtype).encode(), img.tobytes(),
             _canon(view.labels), _canon(regs))


@dataclass
class LeafOpening:
    component: int
    slice: int
    position: int
    image_id: str
    view_commit: str  # hex
    flag: str
    salt: str  # hex; revealed only to the auditor, never logged

    def value(self) -> bytes:
        return H(b"leaf", str(self.component).encode(), str(self.slice).encode(),
                 str(self.position).encode(), self.image_id.encode(),
                 bytes.fromhex(self.view_commit), self.flag.encode(), bytes.fromhex(self.salt))


def chain_init(component: int, init_ckpt_hash: bytes) -> bytes:
    return H(b"chain-init", str(component).encode(), init_ckpt_hash)


def chain_step(prev: bytes, slice_root: bytes, ckpt_hash: bytes, seed: int) -> bytes:
    return H(b"chain", prev, slice_root, ckpt_hash, str(seed).encode())


def model_commitment(final_chains: Dict[int, bytes], spec: str, deployed_hash: bytes) -> bytes:
    parts = [final_chains[k] for k in sorted(final_chains)]
    return H(b"model", *parts, spec.encode(), deployed_hash)


@dataclass
class LogEntry:
    index: int
    commitment: str
    prev_entry: str
    timestamp: float
    note: str

    def digest(self) -> str:
        return H(b"log", str(self.index).encode(), bytes.fromhex(self.commitment),
                 bytes.fromhex(self.prev_entry), repr(self.timestamp).encode(), self.note.encode()).hex()


class TransparencyLog:
    """Append-only, hash-chained log of model commitments (stand-in for an RFC 6962
    log or a signed public bulletin; swap in a real one for deployment)."""

    def __init__(self) -> None:
        self.entries: List[LogEntry] = []

    def append(self, commitment: bytes, note: str = "") -> int:
        prev = self.entries[-1].digest() if self.entries else "00" * 32
        e = LogEntry(len(self.entries), commitment.hex(), prev, time.time(), note)
        self.entries.append(e)
        return e.index

    def consistent(self) -> bool:
        prev = "00" * 32
        for i, e in enumerate(self.entries):
            if e.index != i or e.prev_entry != prev:
                return False
            prev = e.digest()
        return True


# --------------------------------------------------------------------------- transcripts


@dataclass
class LeafChange:
    region_ids: List[str]   # regions of one image erased from this shard in this batch
    subjects: List[str]
    old: LeafOpening
    new: LeafOpening
    proof: List[List[str]]  # sibling path, identical before and after the change


@dataclass
class ShardTranscript:
    component: int
    restart_slice: int
    seeds: List[int]                 # seeds for slices 1..L
    old_roots: List[str]             # roots for slices 1..L
    new_roots: List[str]
    old_ckpt_hashes: List[str]       # checkpoints 0..L (0 = init)
    new_ckpt_hashes: List[str]
    changes: List[LeafChange]


@dataclass
class DeletionTranscript:
    batch_id: str
    spec: str
    shards: List[ShardTranscript]
    final_chains_old: Dict[int, str]
    final_chains_new: Dict[int, str]
    deployed_hash_old: str
    deployed_hash_new: str
    log_index_old: int
    log_index_new: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    def size_bytes(self) -> int:
        return len(self.to_json().encode())

    @classmethod
    def from_json(cls, s: str) -> "DeletionTranscript":
        d = json.loads(s)
        shards = [ShardTranscript(**{**sh, "changes": [
            LeafChange(**{**c, "old": LeafOpening(**c["old"]), "new": LeafOpening(**c["new"])})
            for c in sh["changes"]]}) for sh in d["shards"]]
        return cls(**{**d, "shards": shards})


def _proof_from_json(p: List[List[str]]) -> merkle.Proof:
    return [(bytes.fromhex(h), bool(left)) for h, left in p]


def _replay_chain(component: int, ckpts: List[str], roots: List[str], seeds: List[int]) -> bytes:
    c = chain_init(component, bytes.fromhex(ckpts[0]))
    for j in range(1, len(ckpts)):
        c = chain_step(c, bytes.fromhex(roots[j - 1]), bytes.fromhex(ckpts[j]), seeds[j - 1])
    return c


def verify_transcript(
    t: DeletionTranscript,
    log: TransparencyLog,
    hmac_key: bytes,
    num_shards: int,
    served_model_hash: Optional[bytes] = None,
) -> Dict[str, bool]:
    """Auditor-side checks. Needs no pixels: only openings, hashes and the escrowed key."""
    from .sharding import shard_of

    r: Dict[str, bool] = {}
    old_e, new_e = log.entries[t.log_index_old], log.entries[t.log_index_new]
    fc_old = {int(k): bytes.fromhex(v) for k, v in t.final_chains_old.items()}
    fc_new = {int(k): bytes.fromhex(v) for k, v in t.final_chains_new.items()}

    r["log_consistent"] = log.consistent() and t.log_index_new > t.log_index_old
    r["old_commitment_logged"] = model_commitment(fc_old, t.spec, bytes.fromhex(t.deployed_hash_old)).hex() == old_e.commitment
    r["new_commitment_logged"] = model_commitment(fc_new, t.spec, bytes.fromhex(t.deployed_hash_new)).hex() == new_e.commitment

    touched = {s.component for s in t.shards}
    # V4: every component not named in the transcript is bit-for-bit unchanged.
    r["V4_other_components_unchanged"] = set(fc_old) == set(fc_new) and all(
        fc_old[k] == fc_new[k] for k in fc_old if k not in touched) and 0 not in touched

    v1 = v2 = v3 = shard_ok = chains_ok = True
    for s in t.shards:
        k, j = s.component, s.restart_slice
        L = len(s.seeds)
        chains_ok &= _replay_chain(k, s.old_ckpt_hashes, s.old_roots, s.seeds) == fc_old[k]
        chains_ok &= _replay_chain(k, s.new_ckpt_hashes, s.new_roots, s.seeds) == fc_new[k]
        # V3: restart from the logged pre-deletion checkpoint; earlier slices untouched.
        v3 &= s.new_ckpt_hashes[:j] == s.old_ckpt_hashes[:j] and s.new_roots[: j - 1] == s.old_roots[: j - 1]
        v3 &= j == min(c.old.slice for c in s.changes)
        # V1 + V2: replay the listed leaf changes on each slice tree.
        cur = {i + 1: bytes.fromhex(s.old_roots[i]) for i in range(L)}
        for c in s.changes:
            shard_ok &= all(shard_of(hmac_key, s, num_shards) == k for s in c.subjects)
            same_slot = (c.old.component, c.old.slice, c.old.position, c.old.image_id) == (
                c.new.component, c.new.slice, c.new.position, c.new.image_id)
            v2 &= same_slot and c.old.component == k and c.new.flag in ("redacted", "dropped")
            v2 &= c.old.flag in ("visible", "redacted")
            proof = _proof_from_json(c.proof)
            v1 &= merkle.verify(c.old.value(), proof, cur[c.old.slice])
            cur[c.old.slice] = merkle.root_from_proof(c.new.value(), proof)
        v2 &= all(cur[i + 1].hex() == s.new_roots[i] for i in range(L))
    r["V1_old_record_included"] = v1
    r["V2_only_listed_records_changed"] = v2
    r["V3_restart_from_logged_checkpoint"] = v3
    r["shard_assignment_matches_key"] = shard_ok
    r["chains_replay"] = chains_ok
    # V5: the served weights are the committed ones.
    r["V5_served_model_committed"] = (
        served_model_hash is None or served_model_hash.hex() == t.deployed_hash_new)
    r["ALL"] = all(r.values())
    return r


def fresh_salt(rng: Optional[np.random.Generator] = None) -> bytes:
    import os

    return os.urandom(32) if rng is None else rng.bytes(32)


def leaf_salt_from_key(key: bytes, k: int, image_id: str, version: int) -> bytes:
    """Deterministic salts (tests / reproducible demos only). Production uses fresh_salt."""
    return keyed(key, f"salt|{k}|{image_id}|{version}")
