"""Statistical checks for recert.certify: validity under the null, power under
memorisation, coverage of the advantage bound. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recert.certify import (advantage_upper_bound, attack_scores, auc, conformal_pvalues, evaluate,
                            issue, perm_test, stratified_perm_test, within_person_auc)


def test_conformal_pvalue_is_valid_under_exchangeability():
    rng = np.random.default_rng(0)
    alpha, hits, trials = 0.1, 0, 4000
    for _ in range(trials):
        x = rng.normal(size=51)
        hits += conformal_pvalues(x[:1], x[1:])[0] <= alpha
    assert hits / trials <= alpha + 0.015, hits / trials


def test_exact_permutation_test_valid_and_attains_small_p():
    rng = np.random.default_rng(1)
    ps = [perm_test(rng.normal(size=6), rng.normal(size=6)) for _ in range(1500)]
    assert np.mean(np.array(ps) <= 0.05) <= 0.05 + 0.012
    assert perm_test(np.arange(10, 16), np.arange(6)) == 1 / 924  # smallest attainable


def test_stratified_test_valid_with_person_effects():
    """Persons differ wildly in baseline (person effects); the test must stay valid."""
    rng = np.random.default_rng(2)
    rej = 0
    for t in range(300):
        groups = []
        for _ in range(8):
            mu = rng.normal(0, 5)  # person effect
            groups.append((rng.normal(mu, 1, 6), rng.normal(mu, 1, 6)))
        rej += stratified_perm_test(groups, n_perm=300, seed=t) <= 0.05
    assert rej / 300 <= 0.05 + 0.03, rej / 300


def test_power_and_issue_logic():
    rng = np.random.default_rng(3)

    def scores(shift):
        mem, hb = {}, {}
        for i in range(8):
            mu = rng.normal(0, 3)
            mem[f"p{i}"] = {"loss": rng.normal(mu + shift, 1, 6)}
            hb[f"p{i}"] = {"loss": rng.normal(mu, 1, 6)}
        return mem, hb

    before = evaluate(*scores(2.0), n_boot=20, n_perm=500)
    after = evaluate(*scores(0.0), n_boot=20, n_perm=500)
    assert before.batch_reject and before.person_flag_rate_uncorrected > 0.5
    rep = issue(before, after)
    assert rep.power_before and rep.issued == (not after.batch_reject and not any(p.flagged for p in after.persons))
    weak = evaluate(*scores(0.0), n_boot=20, n_perm=500)
    if not weak.batch_reject:
        assert issue(weak, evaluate(*scores(0.0), n_boot=20, n_perm=500)).issued is False


def test_advantage_bound_covers_truth():
    rng = np.random.default_rng(4)
    mu = norm.ppf(0.8)  # TPR 0.8, FPR 0.5 at threshold 0 -> advantage 0.3
    cover = sum(advantage_upper_bound(rng.normal(mu, 1, 200), rng.normal(0, 1, 200), 0.0, 0.05)[0] >= 0.3
                for _ in range(1000))
    assert cover / 1000 >= 0.95, cover / 1000


def test_auc_basic():
    assert auc([3, 4], [1, 2]) == 1.0 and auc([1, 2], [3, 4]) == 0.0 and auc([1], [1]) == 0.5


def test_attacks_are_distinct_and_oriented():
    p = np.array([[0.7, 0.2, 0.1], [0.7, 0.29, 0.01], [0.1, 0.8, 0.1]])
    sc = attack_scores(p, np.array([0, 0, 0]))
    assert sc["conf"][0] == sc["conf"][1] and sc["margin"][0] > sc["margin"][1]  # not monotone twins
    assert sc["conf"][2] < sc["conf"][0] and sc["margin"][2] < 0


def test_person_bootstrap_is_wider_than_photo_bootstrap_with_person_effects():
    rng = np.random.default_rng(5)
    mem, hb = {}, {}
    for i in range(8):
        shift = rng.normal(0, 1.5)  # memorisation varies strongly by person
        mem[f"p{i}"], hb[f"p{i}"] = rng.normal(shift, 1, 6), rng.normal(0, 1, 6)
    lo, hi = within_person_auc(mem, hb, n_boot=1000)[1:]
    allm, allh = np.concatenate(list(mem.values())), np.concatenate(list(hb.values()))
    photo = [auc(rng.choice(allm, 48), rng.choice(allh, 48)) for _ in range(1000)]
    assert hi - lo > np.quantile(photo, 0.975) - np.quantile(photo, 0.025)


def test_equivalence_certificate():
    rng = np.random.default_rng(6)

    def scores(shift, n_persons):
        mem, hb = {}, {}
        for i in range(n_persons):
            mu = rng.normal(0, 3)
            mem[f"p{i}"] = {"conf": rng.normal(mu + shift, 1, 6)}
            hb[f"p{i}"] = {"conf": rng.normal(mu, 1, 6)}
        return mem, hb

    before = evaluate(*scores(2.0, 24), n_boot=500, n_perm=300)
    clean = issue(before, evaluate(*scores(0.0, 60), n_boot=500, n_perm=300))
    leaky = issue(before, evaluate(*scores(1.0, 60), n_boot=500, n_perm=300))
    assert clean.equivalence_issued and clean.auc_upper["conf"] < 0.60
    assert not leaky.equivalence_issued  # AUC around 0.76: residual leakage is not certified


def test_lira_calibration_beats_raw_score_with_example_difficulty():
    """Per-example difficulty hides membership from a raw score; LiRA's per-example
    IN/OUT calibration recovers it."""
    from recert.lira import lira
    rng = np.random.default_rng(7)
    n, M = 400, 8
    diff = rng.normal(0, 3, n)                # example difficulty dominates raw scores
    member = rng.random(n) < 0.5
    shadows = {}
    for i in range(n):
        shadows[f"x{i}"] = [(diff[i] + (1.0 if inn else 0.0) + rng.normal(0, 0.3), bool(inn))
                            for inn in rng.random(M) < 0.5]
    target = {f"x{i}": diff[i] + (1.0 if member[i] else 0.0) + rng.normal(0, 0.3) for i in range(n)}
    stat = lira(target, shadows)
    s_raw = np.array([target[f"x{i}"] for i in range(n)])
    s_lira = np.array([stat[f"x{i}"] for i in range(n)])
    raw_auc, lira_auc = auc(s_raw[member], s_raw[~member]), auc(s_lira[member], s_lira[~member])
    assert lira_auc > 0.9 and lira_auc > raw_auc + 0.15, (raw_auc, lira_auc)
