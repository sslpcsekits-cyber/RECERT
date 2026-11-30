"""Forgetting certificates (paper Section 4.5).

Design (randomised inclusion within person): each person's photos were split at random
into training members and held-back photos. Under exact forgetting, a person's member
photos are exchangeable with that SAME person's held-back photos, so a within-person
permutation test is exactly valid, with no assumption that different persons are alike.
A stratified permutation test (labels shuffled only within each person) gives the batch
decision.

Attack family (higher score = more member-like), from the deployed model's identity
probabilities p (one row per photo):
  conf    log(p_true / (1 - p_true))           confidence on the true identity
  margin  log p_true - log max_{c != true} p_c how far the true identity leads the rest
They are correlated but not monotone transforms of each other. Shadow-model attacks
(LiRA) plug in as further entries.

Effect size: mean within-person AUC (members vs held-back), with a PERSON-level
(cluster) bootstrap interval: photos of one person are not independent.

Two certificates are reported:
  fail-to-detect   issued if (a) power: on the PRE-deletion model the batch test rejects,
                   and (b) after deletion the batch test does not reject and no person
                   is flagged after Bonferroni correction over persons and attacks.
  equivalence      issued if (a) holds and, for EVERY attack, the person-bootstrap upper
                   confidence bound (level 1 - alpha/#attacks) on the mean within-person
                   AUC is below a pre-registered margin (default 0.60). This certifies
                   that residual distinguishability is small, rather than merely that it
                   was not detected.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np
from scipy.stats import beta as _beta

# ---------------------------------------------------------------------------- attacks


def attack_scores(p: np.ndarray, true_idx: np.ndarray) -> Dict[str, np.ndarray]:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    true_idx = np.asarray(true_idx)
    rows = np.arange(len(p))
    pt = np.clip(p[rows, true_idx], 1e-12, 1 - 1e-12)
    other = p.copy()
    other[rows, true_idx] = 0.0
    return {"conf": np.log(pt) - np.log1p(-pt),
            "margin": np.log(pt) - np.log(np.clip(other.max(axis=1), 1e-12, 1.0))}


# ---------------------------------------------------------------------------- statistics


def conformal_pvalues(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """p(r) = (1 + #{h : s(h) >= s(r)}) / (|H| + 1), for randomised canary pools."""
    ref = np.sort(np.asarray(reference))
    ge = len(ref) - np.searchsorted(ref, np.asarray(scores), side="left")
    return (1 + ge) / (len(ref) + 1)


def cp_upper(k: int, n: int, a: float) -> float:
    return 1.0 if k >= n else float(_beta.ppf(1 - a, k + 1, n - k))


def cp_lower(k: int, n: int, a: float) -> float:
    return 0.0 if k <= 0 else float(_beta.ppf(a, k, n - k + 1))


def advantage_upper_bound(member_scores, reference_scores, threshold, alpha_each):
    """Upper confidence bound on TPR - FPR at a pre-registered threshold (canary pools)."""
    m, r = np.asarray(member_scores), np.asarray(reference_scores)
    k1, k0 = int((m >= threshold).sum()), int((r >= threshold).sum())
    return cp_upper(k1, len(m), alpha_each / 2) - cp_lower(k0, len(r), alpha_each / 2), k1 / len(m), k0 / len(r)


def auc(pos, neg) -> float:
    """P(pos > neg) + 0.5 P(tie)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def _person_boot(members, heldback, n_boot, seed):
    subs = sorted(members)
    per = np.array([auc(members[s], heldback[s]) for s in subs])
    rng = np.random.default_rng(seed)
    return per, np.array([per[rng.integers(0, len(per), len(per))].mean() for _ in range(n_boot)])


def within_person_auc(members: Dict[str, np.ndarray], heldback: Dict[str, np.ndarray],
                      n_boot: int = 2000, seed: int = 0):
    """Mean over persons of AUC(members, held-back); 95% CI by resampling PERSONS."""
    per, boots = _person_boot(members, heldback, n_boot, seed)
    return (round(float(per.mean()), 3), round(float(np.quantile(boots, 0.025)), 3),
            round(float(np.quantile(boots, 0.975)), 3))


def auc_upper_bound(members, heldback, level: float, n_boot: int = 2000, seed: int = 0) -> float:
    """One-sided person-bootstrap upper confidence bound on the mean within-person AUC."""
    _, boots = _person_boot(members, heldback, n_boot, seed)
    return round(float(np.quantile(boots, level)), 3)


def perm_test(members, heldback, n_perm: int = 5000, seed: int = 0) -> float:
    """One-sided test of mean(members) > mean(held-back). Exact over all splits when
    feasible (6 + 6 photos: 924 splits), otherwise Monte Carlo with (1 + #)/(B + 1)."""
    m, r = np.asarray(members, float), np.asarray(heldback, float)
    x, n = np.concatenate([m, r]), len(m)
    obs = m.mean() - r.mean() - 1e-12
    total = math.comb(len(x), n)
    if total <= n_perm:
        tot, hits = x.sum(), 0
        for idx in itertools.combinations(range(len(x)), n):
            sm = x[list(idx)].sum()
            hits += (sm / n - (tot - sm) / (len(x) - n)) >= obs
        return hits / total
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(len(x))
        hits += x[p[:n]].mean() - x[p[n:]].mean() >= obs
    return (1 + hits) / (n_perm + 1)


def stratified_perm_test(groups, n_perm: int = 5000, seed: int = 0) -> float:
    """groups: [(members, held-back)] per person; shuffle only within each person."""
    rng = np.random.default_rng(seed)
    data = [(np.concatenate([np.asarray(m, float), np.asarray(r, float)]), len(m)) for m, r in groups]
    stat = lambda xs: sum(x[:n].mean() - x[n:].mean() for x, n in xs)
    obs = stat(data) - 1e-12
    hits = sum(stat([(x[rng.permutation(len(x))], n) for x, n in data]) >= obs for _ in range(n_perm))
    return (1 + hits) / (n_perm + 1)


# ---------------------------------------------------------------------------- certificate


@dataclass
class PersonResult:
    subject: str
    n_members: int
    n_heldback: int
    p_value: float   # within-person test, Bonferroni over attacks
    flagged: bool    # p <= alpha / #persons


@dataclass
class CertificateReport:
    alpha: float
    attacks: List[str]
    persons: List[PersonResult]
    batch_p: Dict[str, float]
    batch_reject: bool                    # any attack rejects at alpha / #attacks
    person_flag_rate_uncorrected: float   # descriptive
    within_person_auc: Dict[str, tuple]   # attack -> (mean AUC, 2.5%, 97.5%) person bootstrap
    auc_upper: Dict[str, float]           # attack -> upper bound at level 1 - alpha/#attacks
    margin: float
    power_before: bool = False
    issued: bool = False                  # fail-to-detect certificate
    equivalence_issued: bool = False      # equivalence certificate

    def to_dict(self):
        return asdict(self)


def evaluate(members: Dict[str, Dict[str, np.ndarray]],
             heldback: Dict[str, Dict[str, np.ndarray]],
             alpha: float = 0.05, n_boot: int = 2000, n_perm: int = 5000,
             margin: float = 0.60) -> CertificateReport:
    """members[subject][attack], heldback[subject][attack]: scores of that person's
    training photos and of the same person's held-back photos."""
    subs = sorted(members)
    attacks = sorted(members[subs[0]])
    persons = []
    for i, s in enumerate(subs):
        p = min(1.0, len(attacks) * min(perm_test(members[s][a], heldback[s][a], n_perm, seed=i)
                                        for a in attacks))
        persons.append(PersonResult(s, len(members[s][attacks[0]]), len(heldback[s][attacks[0]]),
                                    round(p, 4), p <= alpha / len(subs)))
    batch_p = {a: round(float(stratified_perm_test([(members[s][a], heldback[s][a]) for s in subs],
                                                   n_perm, seed=7)), 4) for a in attacks}
    wauc = {a: within_person_auc({s: members[s][a] for s in subs}, {s: heldback[s][a] for s in subs},
                                 n_boot) for a in attacks}
    upper = {a: auc_upper_bound({s: members[s][a] for s in subs}, {s: heldback[s][a] for s in subs},
                                1 - alpha / len(attacks), n_boot) for a in attacks}
    return CertificateReport(alpha, attacks, persons, batch_p,
                             any(v <= alpha / len(attacks) for v in batch_p.values()),
                             float(np.mean([p.p_value <= alpha for p in persons])), wauc, upper, margin)


def issue(before: CertificateReport, after: CertificateReport) -> CertificateReport:
    after.power_before = before.batch_reject
    after.issued = bool(before.batch_reject and not after.batch_reject
                        and not any(p.flagged for p in after.persons))
    after.equivalence_issued = bool(before.batch_reject
                                    and all(u < after.margin for u in after.auc_upper.values()))
    return after
