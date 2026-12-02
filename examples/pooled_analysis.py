"""Recompute the paper's pooled CelebA results (Table 2, Tables 3–4, Section 7.2 checks) from the
per-seed result files in results/. No GPU or dataset needed.

  python examples/pooled_analysis.py                  # uses ./results
  python examples/pooled_analysis.py --results /path/to/results
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(os.path.dirname(__file__), "..", "results"))
args = ap.parse_args()


def load(folder):
    files = sorted(glob.glob(os.path.join(folder, "seed[0-9].json")),
                   key=lambda f: int(re.findall(r"seed(\d)", f)[0]))
    return [json.load(open(f)) for f in files]


A = ["conf", "lira", "margin"]
R = load(os.path.join(args.results, "celeba_certificates"))
methods = [m for m in ["exact", "noop", "finetune", "neggrad", "scrub", "salun"] if all(m in r["methods"] for r in R)]
n = len(R)
t = stats.t.ppf(1 - 0.05 / 3, n - 1)
print(f"Table 2: certificates on CelebA, {n} seeds")
print(f"{'method':9} {'fail-to-detect':>14} {'equivalence':>12}   AUC mean [random-effects interval] per attack")
for m in methods:
    iss = sum(r["methods"][m].get("issued", False) for r in R)
    eq = sum(r["methods"][m].get("equivalence_issued", False) for r in R)
    parts = []
    for a in A:
        v = np.array([r["methods"][m]["wauc_erased"][a][0] for r in R])
        se = v.std(ddof=1) / np.sqrt(n)
        parts.append(f"{a} {v.mean():.3f} [{v.mean() - t * se:.3f}, {v.mean() + t * se:.3f}]")
    print(f"{m:9} {iss:>11}/{n} {eq:>9}/{n}   " + "  ".join(parts))

print("\nPaired differences from exact erasure (conf)")
for m in methods:
    if m == "exact":
        continue
    d = np.array([r["methods"][m]["wauc_erased"]["conf"][0] - r["methods"]["exact"]["wauc_erased"]["conf"][0] for r in R])
    print(f"{m:9} mean {d.mean():+.3f}, higher in {int((d > 0).sum())}/{n}, "
          f"paired t p={stats.ttest_1samp(d, 0, alternative='greater').pvalue:.4f}")

print("\nCalibration after exact erasure (per-person p-values)")
for a in A:
    p = np.concatenate([r["methods"]["exact"]["raw_person_p"][a] for r in R])
    print(f"{a:7} n={len(p)} share p<=0.05 {np.mean(p <= 0.05):.3f}  KS p={stats.kstest(p, 'uniform').pvalue:.3f}")

b = [r["before"]["utility"] for r in R]
ex = [r["methods"]["exact"]["utility"] for r in R]
mono = [r["monolithic_v3"] for r in R if "monolithic_v3" in r]
print(f"\nUtility: RVSA before {np.mean(b):.3f}, after exact {np.mean(ex):.3f}; non-sharded all "
      f"{np.mean([x['all']['utility'] for x in mono]):.3f}, without erased "
      f"{np.mean([x['without_erased']['utility'] for x in mono]):.3f}")

RL = load(os.path.join(args.results, "celeba_relearning"))
if RL:
    print(f"\nTable 4: relearning test, {len(RL)} seeds (conf AUC, member vs remaining held-back)")
    rm = [m for m in ["exact", "salun", "neggrad", "scrub", "noop"] if all(m in r["methods"] for r in RL)]
    k = len(RL)
    t2 = stats.t.ppf(1 - 0.05 / 2, k - 1)
    for step in sorted(RL[0]["methods"]["exact"], key=int):
        print(f"after {step} steps:")
        for m in rm:
            v = np.array([r["methods"][m][step]["conf"]["auc"] for r in RL])
            se = v.std(ddof=1) / np.sqrt(k)
            acc = np.mean([r["methods"][m][step]["id_acc_heldback"] for r in RL])
            line = f"  {m:8} {v.mean():.3f} [{v.mean() - t2 * se:.3f}, {v.mean() + t2 * se:.3f}]  id-acc {acc:.3f}"
            if m != "exact":
                d = v - np.array([r["methods"]["exact"][step]["conf"]["auc"] for r in RL])
                line += f"  vs exact {d.mean():+.3f}, higher in {int((d > 0).sum())}/{k}"
            print(line)

# ---------------------------------------------------------------- confirmatory 52-person run
C = sorted(glob.glob(os.path.join(args.results, "celeba_n52", "seed1[0-9][0-9].json")))
if C:
    C = [json.load(open(f)) for f in C]
    print(f"\nConfirmatory run: {len(C)} batches of {C[0]['methods']['exact']['n_persons']} erased persons "
          f"(predictions: results/celeba_n52/predictions.json, committed before the runs)")
    for m in ["exact", "noop", "neggrad", "salun", "neggrad130", "salun130"]:
        if not all(m in r["methods"] for r in C):
            continue
        row = []
        for r in C:
            x = r["methods"][m]
            verdict = "equivalent" if x["equivalence_issued"] else ("refused" if not x["issued"] else "fail-to-detect only")
            row.append(f"seed {r['seed']}: {verdict} (lira AUC {x['wauc_erased']['lira'][0]:.3f}, "
                       f"max upper {max(x['auc_upper'].values()):.3f})")
        print(f"{m:9} " + "; ".join(row))
    for a in A:
        p = np.concatenate([r["methods"]["exact"]["raw_person_p"][a] for r in C])
        ks = [stats.kstest(r["methods"]["exact"]["raw_person_p"][a], "uniform").pvalue for r in C]
        print(f"exact {a:7} per-batch KS p {', '.join(f'{k:.3f}' for k in ks)}; pooled n={len(p)} "
              f"share p<=0.05 {np.mean(p <= 0.05):.3f}, KS p={stats.kstest(p, 'uniform').pvalue:.3f}")
