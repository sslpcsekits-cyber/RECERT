"""Forgetting measurement by region re-identification (paper Section 6.4, "identity
retrieval"), with never-trained subjects as the yardstick.

For every shard k, build a gallery of ORIGINAL (unredacted) regions whose subject hashes
to k: trained subjects (including any erased ones) and held-out subjects never trained
on. Embed with A0 + A_k (a white-box attacker on that shard) and score leave-one-out
nearest-neighbour re-identification. Pool the hits over shards by group:

  memorised:  erased  ~ other trained  >  held-out
  forgotten:  erased  ~ held-out

Note: retraining shard k changes its adapter, so "other trained" and "held-out" can move
in retrained shards too. The comparison that matters is erased vs held-out, before and
after, in the same model.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np

from .regions import ImageRecord, Region, View
from .sharding import CONTEXT, shard_of


def region_views(records: Dict[str, ImageRecord], keep: Callable[[Region], bool]) -> List[View]:
    out = []
    for rec in records.values():
        img = None
        for r in rec.regions:
            if keep(r):
                img = rec.load() if img is None else img
                out.append(View(img, {}, [r]))
    return out


def loo_nn_accuracy(X: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Per-query hit (1/0): is the nearest other region the same subject?"""
    sim = X @ X.T
    np.fill_diagonal(sim, -np.inf)
    return (subjects[sim.argmax(1)] == subjects).astype(float)


def wilson(hits: np.ndarray, z: float = 1.96) -> Tuple[float, float, float, int]:
    n = len(hits)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    p = hits.mean()
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(float(p), 3), round(c - h, 3), round(c + h, 3), n


def reid_report(pipe, trainer, train_records, reference_records, erased: Iterable[str],
                use_adapters: bool = True) -> Dict[str, Tuple[float, float, float, int]]:
    erased = set(erased)
    S = pipe.cfg.num_shards
    ctx = trainer.deserialize(pipe.ckpt[(CONTEXT, pipe.L(CONTEXT))]) if use_adapters else None
    groups = {"erased": [], "other_trained": [], "held_out": []}
    for k in range(1, S + 1):
        owned = lambda r, k=k: shard_of(pipe.key, r.subject, S) == k
        views = region_views(train_records, owned) + region_views(reference_records, owned)
        if len(views) < 2:
            continue
        subj = np.array([v.visible_regions[0].subject for v in views])
        st = trainer.deserialize(pipe.ckpt[(k, pipe.cfg.num_slices)]) if use_adapters else None
        hit = loo_nn_accuracy(trainer.embed_regions(views, ctx, st), subj)
        for h, s in zip(hit, subj):
            g = "erased" if s in erased else ("held_out" if s.startswith("hold") else "other_trained")
            groups[g].append(h)
    return {g: wilson(np.array(v)) for g, v in groups.items()}
