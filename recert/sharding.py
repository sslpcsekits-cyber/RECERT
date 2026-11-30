"""Keyed shard assignment, slice assignment and data order (paper Section 4.2).

Every placement decision depends only on identifiers and the secret key K, never on
pixel content or on the arrival order of the data. That is assumption (i) and (iii)
of Theorem 1: removing a record cannot move any other record to a different shard,
slice or position.
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .regions import ImageRecord, Region

CONTEXT = 0  # component index of the context adapter A0; shard adapters are 1..S


def keyed(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def keyed_int(key: bytes, msg: str) -> int:
    return int.from_bytes(keyed(key, msg)[:8], "big")


def shard_of(key: bytes, subject: str, num_shards: int) -> int:
    """pi(r) = HMAC_K(s_r) mod S, mapped to 1..S. Keyed on the subject, so a person's
    full erasure request touches exactly one shard."""
    return keyed_int(key, "shard|" + subject) % num_shards + 1


def slice_of(key: bytes, image_id: str, component: int, num_slices: int) -> int:
    return keyed_int(key, f"slice|{component}|{image_id}") % num_slices + 1


def order_key(key: bytes, image_id: str, component: int) -> bytes:
    return keyed(key, f"order|{component}|{image_id}")


def slice_seed(key: bytes, component: int, j: int) -> int:
    return keyed_int(key, f"seed|{component}|{j}") % (2**63)


@dataclass(frozen=True)
class PlanEntry:
    image_id: str
    component: int
    slice: int
    position: int


class Plan:
    """For every component k and slice j, the ordered image ids whose k-view is trained
    in slice j. Tombstones (records dropped by deletion) keep their manifest position
    but are not trained on."""

    def __init__(self, slices: Dict[Tuple[int, int], List[str]], tombstones: Dict[Tuple[int, int], List[str]]):
        self.slices = slices
        self.tombstones = tombstones

    def records(self, k: int, j: int) -> List[str]:
        return self.slices.get((k, j), [])

    def cumulative(self, k: int, j: int) -> List[str]:
        out: List[str] = []
        for i in range(1, j + 1):
            out.extend(self.records(k, i))
        return out

    def manifest_order(self, k: int, j: int, key: bytes) -> List[str]:
        ids = self.records(k, j) + self.tombstones.get((k, j), [])
        return sorted(ids, key=lambda i: order_key(key, i, k))


def shard_regions(rec: ImageRecord, key: bytes, num_shards: int) -> Dict[int, List[Region]]:
    out: Dict[int, List[Region]] = {}
    for r in rec.regions:
        out.setdefault(shard_of(key, r.subject, num_shards), []).append(r)
    return out


def assign_slice_hints(records: Dict[str, ImageRecord], key: bytes, num_shards: int,
                       num_slices: int) -> None:
    """Subject-aligned slicing, fixed at ingestion. For each image and each shard it
    touches, the slice is chosen by that shard's *anchor* subject in the image (the one
    with the smallest keyed hash). In the common case of one subject per shard per image,
    all of a person's records in a shard share one slice, so erasing that person
    retrains only slices j..L of one shard instead of the whole shard.

    The hint is part of the stored record and is NOT recomputed after a deletion: the
    counterfactual D (-) r keeps it, which is what makes Theorem 1 hold with it.
    Records that already carry a hint for a shard keep it."""
    for rec in records.values():
        for k, regs in shard_regions(rec, key, num_shards).items():
            if k not in rec.slice_hint:
                anchor = min((r.subject for r in regs), key=lambda s: keyed(key, "anchor|" + s))
                rec.slice_hint[k] = keyed_int(key, "slice|subject|" + anchor) % num_slices + 1


def record_slice(rec: ImageRecord, key: bytes, k: int, num_slices: int, context_slices: int) -> int:
    if k == CONTEXT:
        return slice_of(key, rec.image_id, CONTEXT, context_slices)
    return rec.slice_hint.get(k) or slice_of(key, rec.image_id, k, num_slices)


def image_shard(key: bytes, image_id: str, num_shards: int) -> int:
    """SISA baseline: whole images are the data points, placed by keyed image id."""
    return keyed_int(key, "image-shard|" + image_id) % num_shards + 1


def build_plan(
    records: Dict[str, ImageRecord],
    key: bytes,
    num_shards: int,
    num_slices: int,
    context_slices: int,
    tombstones: Dict[Tuple[int, int], List[str]] | None = None,
    mode: str = "rvsa",
) -> Plan:
    slices: Dict[Tuple[int, int], List[str]] = {}
    for iid, rec in records.items():
        slices.setdefault((CONTEXT, record_slice(rec, key, CONTEXT, num_slices, context_slices)), []).append(iid)
        if mode == "sisa_image":
            k = image_shard(key, iid, num_shards)
            slices.setdefault((k, slice_of(key, iid, k, num_slices)), []).append(iid)
            continue
        for k in shard_regions(rec, key, num_shards):
            slices.setdefault((k, record_slice(rec, key, k, num_slices, context_slices)), []).append(iid)
    for kj in slices:
        slices[kj].sort(key=lambda i: order_key(key, i, kj[0]))
    return Plan(slices, tombstones or {})
