"""LiRA (Carlini et al., S&P 2022) with shard-level shadow adapters (paper Section 4.5).

Why shard-level shadows are faithful: a person's photos only ever reach the shard their
subject hashes to. A shadow of the deployed model is the deployed model with THAT shard
replaced by a shadow adapter trained on a random half of the shard's photo pool, with
the same optimiser, steps, batch size and subject-aligned slices as RVSA. Each shadow
costs one shard's training, not the whole model's.

For every pool photo x we record its score under each shadow and whether x was IN that
shadow's training half. A target model's score s(x) is then turned into the online LiRA
statistic with a fixed (pooled) variance, recommended when shadows are few:

    lira(x) = log N(s; mu_in(x), sigma_in) - log N(s; mu_out(x), sigma_out)

Higher = more member-like. Shadow scores do not depend on which erasure method is being
audited, so they are computed once per experiment and reused for every method.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from .regions import View

PoolItem = Tuple[str, View, str]  # (photo id, view, subject)


def train_shadows(trainer, ctx_state, pools: Dict[int, List[PoolItem]], n_shadows: int,
                  num_slices: int, steps_per_slice: int, batch_size: int, seed: int,
                  log: Callable[[str], None] = print):
    """Returns {shard: [(serialised shadow state, list of IN photo ids)]}."""
    bank: Dict[int, list] = {}
    for k, pool in sorted(pools.items()):
        bank[k] = []
        for m in range(n_shadows):
            rng = np.random.default_rng([seed, k, m])
            inside = [pool[i] for i in np.flatnonzero(rng.random(len(pool)) < 0.5)]
            subj_slice = {s: int(rng.integers(1, num_slices + 1)) for s in sorted({x[2] for x in inside})}
            st = trainer.init_state(k, int(rng.integers(2**62)))
            for j in range(1, num_slices + 1):
                cum = [x for x in inside if subj_slice[x[2]] <= j]
                if not cum:
                    continue
                batches = ([cum[i][1] for i in rng.integers(0, len(cum), size=batch_size)]
                           for _ in range(steps_per_slice))
                st = trainer.train_slice(st, batches, ctx_state, int(rng.integers(2**62)))
            bank[k].append((trainer.serialize(st), [x[0] for x in inside]))
            log(f"  shadow {m + 1}/{n_shadows} for shard {k} trained")
    return bank


def shadow_scores(trainer, ctx_state, target_shards: Dict[int, object], bank, pools,
                  score_fn: Callable[[object, List[PoolItem]], np.ndarray], mode: str):
    """{photo id: [(score, is_in)]} for every pool photo under every shadow of its shard."""
    out: Dict[str, List[Tuple[float, bool]]] = {}
    for k, shadows in sorted(bank.items()):
        for blob, in_ids in shadows:
            shards = dict(target_shards)
            shards[k] = trainer.deserialize(blob)
            model = trainer.aggregate(ctx_state, shards, mode)
            s = score_fn(model, pools[k])
            ins = set(in_ids)
            for (pid, _, _), v in zip(pools[k], s):
                out.setdefault(pid, []).append((float(v), pid in ins))
    return out


def lira(target: Dict[str, float], shadows: Dict[str, List[Tuple[float, bool]]]) -> Dict[str, float]:
    """Online LiRA with fixed variance. Photos lacking IN (or OUT) shadows fall back to
    the pooled IN (or OUT) mean."""
    ins = {p: [s for s, i in v if i] for p, v in shadows.items()}
    outs = {p: [s for s, i in v if not i] for p, v in shadows.items()}

    def pooled(d):
        res = [x - np.mean(v) for v in d.values() if len(v) >= 2 for x in v]
        allv = [x for v in d.values() for x in v]
        return (float(np.mean(allv)) if allv else 0.0), max(float(np.std(res)) if res else 1.0, 1e-3)

    m_in, s_in = pooled(ins)
    m_out, s_out = pooled(outs)
    stat = {}
    for p, s in target.items():
        mu_i = float(np.mean(ins[p])) if ins.get(p) else m_in
        mu_o = float(np.mean(outs[p])) if outs.get(p) else m_out
        stat[p] = float(norm.logpdf(s, mu_i, s_in) - norm.logpdf(s, mu_o, s_out))
    return stat
