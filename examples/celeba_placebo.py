"""Placebo check for the within-person certificates (CelebA).

Question: after exact erasure, per-person p-values showed a slight excess of small values
(7.5-8.3% at or below 0.05). Is that leakage from member photos, or a property of the
statistic itself?

Placebo: for each trained person, take only photos the model NEVER trained on (the 6
held-back photos plus the 4 validation photos) and split them at random 5 vs 5 into
pseudo-members and pseudo-held-back. Both halves are unseen, so the null holds exactly:
any excess of small p-values here comes from the test, not from leakage.

Run on two models per seed, both reusing the saved snapshot (no RVSA training):
  pre     the trained model before erasure, all 80 persons (the person IS known to the model)
  exact   the model after exact erasure of the same 24 persons as the main run (their class is
          untrained: the same situation as the main test after exact erasure)

  !python -u examples/celeba_placebo.py --rvsa-lr 1e-3 \
       --main-dir /content/drive/MyDrive/recert_runs/celeba_main_lr1e-3

About 4-5 minutes per seed (mostly the exact erasure); resumable per seed. --no-exact skips
the erasure (about 1 minute per seed).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy import stats

from recert import DiffusionFill, RVSAPipeline
from recert.certify import attack_scores, perm_test
from recert.datasets.celeba import build_celeba
from recert.regions import View
from recert.sharding import shard_of
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

ap = argparse.ArgumentParser()
ap.add_argument("--img-dir", default="/content/celeba/img_align_celeba")
ap.add_argument("--anno-dir", default="/content/drive/MyDrive/datasets/celeba")
ap.add_argument("--main-dir", default="/content/drive/MyDrive/recert_runs/celeba_main_lr1e-3")
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
ap.add_argument("--rvsa-lr", type=float, default=1e-3, help="must equal the main run's --rvsa-lr")
ap.add_argument("--train-ids", type=int, default=80)
ap.add_argument("--imgs-per-id", type=int, default=12)
ap.add_argument("--erase-per-shard", type=int, default=6)
ap.add_argument("--splits", type=int, default=20, help="random 5/5 pseudo-splits per person")
ap.add_argument("--no-exact", action="store_true")
args = ap.parse_args()

make_deterministic()
log = lambda m: print(m, flush=True)
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")
trainer = TorchLoRATrainer(TorchLoRAConfig(
    backbone="dinov2_vits14", scene_key=None, num_scene_classes=1,
    num_identities=args.train_ids, rank=8, alpha=8.0, lr=args.rvsa_lr))
out_dir = os.path.join(args.main_dir, "placebo")
os.makedirs(out_dir, exist_ok=True)
ATTACKS = ("conf", "margin")


def placebo_stats(scores, subjects, seed):
    """scores[s][a]: array of 10 unseen-photo scores for person s. Returns per-split p-values
    and AUCs (persons x splits) for each attack."""
    rng = np.random.default_rng(50_000 + seed)
    res = {a: {"p": [], "auc": []} for a in ATTACKS}
    for s in subjects:
        n = len(scores[s][ATTACKS[0]])
        h = n // 2
        perms = [rng.permutation(n) for _ in range(args.splits)]  # same splits for every attack
        for a in ATTACKS:
            x = np.asarray(scores[s][a], float)
            ps, aucs = [], []
            for k, pm in enumerate(perms):
                m, r = x[pm[:h]], x[pm[h:2 * h]]
                ps.append(perm_test(m, r, seed=k))
                aucs.append(float(((m[:, None] > r[None, :]) + 0.5 * (m[:, None] == r[None, :])).mean()))
            res[a]["p"].append(ps)
            res[a]["auc"].append(aucs)
    return res


def run_seed(seed):
    path = os.path.join(out_dir, f"seed{seed}.json")
    if os.path.exists(path):
        log(f"seed {seed}: done earlier, loading")
        return json.load(open(path))
    main = json.load(open(os.path.join(args.main_dir, f"seed{seed}.json")))
    split = build_celeba(args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                         n_train_ids=args.train_ids, n_heldout_ids=0, imgs_per_id=args.imgs_per_id, seed=seed)
    key = np.random.default_rng(10_000 + seed).bytes(32)
    S = 4
    rng = np.random.default_rng(seed + 7)
    persons = sorted(split.id_index)
    erased = []
    for k in range(1, S + 1):
        mine = [s for s in persons if shard_of(key, s, S) == k]
        erased += [str(x) for x in rng.choice(mine, size=min(args.erase_per_shard, len(mine)), replace=False)]
    assert erased == main["erased"], "erased persons differ from the main run: check --train-ids/--imgs-per-id"

    unseen = list(split.nonmembers_same_id.values()) + list((split.validation or {}).values())
    its = [(rec.image_id, View(rec.load(), dict(rec.labels), [rec.regions[0]]), rec.regions[0].subject)
           for rec in unseen]
    counts = {}
    for _, _, s in its:
        counts[s] = counts.get(s, 0) + 1
    log(f"seed {seed}: {len(its)} unseen photos, {min(counts.values())}-{max(counts.values())} per person")

    def score_model(model):
        P = np.concatenate([trainer.predict(model, [v for _, v, _ in its[i: i + 32]])[1]
                            for i in range(0, len(its), 32)])
        true = np.array([split.id_index[s] for _, _, s in its])
        sc = attack_scores(P, true)
        subj = np.array([s for _, _, s in its])
        return {s: {a: sc[a][subj == s].tolist() for a in ATTACKS} for s in sorted(set(subj))}

    pre_path = os.path.join(args.main_dir, f"seed{seed}_pre.pkl")
    t0 = time.time()
    pipe = RVSAPipeline.load(pre_path, trainer, DiffusionFill(64))
    res = {"seed": seed, "erased": erased}
    sc = score_model(pipe.model)
    res["pre_all"] = placebo_stats(sc, sorted(sc), seed)
    res["pre_erased"] = placebo_stats(sc, sorted(erased), seed)
    log(f"seed {seed}: pre-erasure model scored ({time.time() - t0:.0f}s)")
    if not args.no_exact:
        regions = [r.region_id for rec in pipe.records.values() for r in rec.regions if r.subject in erased]
        pipe.delete(regions, batch_id=f"placebo-seed{seed}")
        sc = score_model(pipe.model)
        res["exact_erased"] = placebo_stats(sc, sorted(erased), seed)
        log(f"seed {seed}: exact erasure redone and scored ({time.time() - t0:.0f}s)")
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return res


R = [run_seed(s) for s in args.seeds]

log("\n================ placebo: random 5/5 splits of photos the model never trained on")
log("under the null, share(p<=0.05) should be <= 0.05 and the AUC should be 0.5")
for name, label in (("pre_all", "before erasure, all trained persons"),
                    ("pre_erased", "before erasure, persons later erased"),
                    ("exact_erased", "after exact erasure, erased persons")):
    if name not in R[0]:
        continue
    log(f"\n{label}:")
    for a in ATTACKS:
        P = np.concatenate([np.array(r[name][a]["p"]) for r in R])        # persons x splits
        A = [np.array(r[name][a]["auc"]).mean() for r in R]                # per-seed mean AUC
        first = P[:, 0]                                                    # one split per person: independent
        n = len(A)
        se = np.std(A, ddof=1) / np.sqrt(n)
        t = stats.t.ppf(1 - 0.05 / 3, n - 1)
        log(f"  {a:6} persons={P.shape[0]:4}  share p<=0.05: {np.mean(P <= 0.05):.3f} (all splits), "
            f"{np.mean(first <= 0.05):.3f} (first split)  share p<=0.10: {np.mean(P <= 0.10):.3f}  "
            f"KS first split p={stats.kstest(first, 'uniform').pvalue:.3f}  "
            f"AUC {np.mean(A):.3f} [{np.mean(A) - t * se:.3f}, {np.mean(A) + t * se:.3f}]")
log("\nreference, main run (members vs held-back after exact erasure): share p<=0.05 = 0.075 / 0.083 "
    "(conf / margin), mean AUC 0.527 / 0.526")
json.dump(R, open(os.path.join(out_dir, "summary.json"), "w"))
log("saved " + os.path.join(out_dir, "summary.json"))
