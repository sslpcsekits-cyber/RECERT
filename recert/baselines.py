"""Alternatives to exact RVSA deletion, applied to the same trained model, for the
certificate comparison (paper Section 7):

  noop      dishonest provider: claims the erasure, changes nothing
  finetune  continue training the affected shard adapters on the remaining data only
            ("catastrophic forgetting" baseline)
  neggrad   NegGrad+: gradient ascent on the erased photos plus descent on the
            remaining data, on the affected shard adapters
  scrub     SCRUB (Kurmanji et al., 2023): teacher-student; push away from the original on
            the erased photos, stay close on the remaining data (torch trainer only)
  salun     SalUn (Fan et al., 2024): saliency-masked random labelling (torch trainer only)

All three work on a pipeline loaded from the PRE-deletion snapshot and return a
deployable model without touching the manifest: they are what a provider might do
instead of retraining. Exact deletion is `pipe.delete(...)`.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

from .regions import View
from .sharding import CONTEXT


def _split_shard(pipe, k: int, erased: set) -> Tuple[List[str], List[str]]:
    ids = pipe.plan.cumulative(k, pipe.cfg.num_slices)
    forget, retain = [], []
    for iid in ids:
        v = pipe.view(iid, k)
        (forget if any(r.subject in erased for r in v.visible_regions) else retain).append(iid)
    return forget, retain


def _batches(pipe, k, ids, steps, bs, rng) -> Iterable[List[View]]:
    for _ in range(steps):
        yield [pipe.view(ids[i], k) for i in rng.integers(0, len(ids), size=bs)]


def apply_baseline(pipe, method: str, erased_subjects: Iterable[str], steps: int,
                   seed: int = 0, forget_weight: float = 1.0):
    """Returns (model, info). `pipe` must be the pre-deletion pipeline."""
    tr, cfg = pipe.trainer, pipe.cfg
    erased = set(erased_subjects)
    ctx = tr.deserialize(pipe.ckpt[(CONTEXT, pipe.L(CONTEXT))])
    shards = {k: tr.deserialize(pipe.ckpt[(k, cfg.num_slices)]) for k in range(1, cfg.num_shards + 1)}
    affected = sorted({pipe.shard(s) for s in erased})
    info = {"method": method, "affected_shards": affected, "steps_per_shard": 0 if method == "noop" else steps}
    for k in affected:
        if method == "noop":
            continue
        forget, retain = _split_shard(pipe, k, erased)
        rng = np.random.default_rng(seed * 1000 + k)
        if method == "finetune":
            shards[k] = tr.train_slice(shards[k], _batches(pipe, k, retain, steps, cfg.batch_size, rng), ctx, seed)
        elif method == "neggrad":
            half = max(1, cfg.batch_size // 2)
            pairs = ((next(_batches(pipe, k, retain, 1, half, rng)), next(_batches(pipe, k, forget, 1, half, rng)))
                     for _ in range(steps))
            shards[k] = tr.neggrad_plus(shards[k], pairs, ctx, seed, forget_weight)
        elif method in ("scrub", "salun"):
            half = max(1, cfg.batch_size // 2)
            pairs = [(next(_batches(pipe, k, retain, 1, half, rng)), next(_batches(pipe, k, forget, 1, half, rng)))
                     for _ in range(steps)]
            if method == "scrub":
                shards[k] = tr.scrub(shards[k], pairs, ctx, seed, max_steps=max(1, steps // 3))
            else:
                bs = cfg.batch_size
                mask_batches = [[pipe.view(i, k) for i in forget[j: j + bs]] for j in range(0, len(forget), bs)]
                shards[k] = tr.salun(shards[k], mask_batches, pairs, ctx, seed)
        else:
            raise ValueError(method)
    return tr.aggregate(ctx, shards, cfg.aggregation), info
