"""Relearning test (H4): does a few-step fine-tune bring erased persons' MEMBER photos back?

Membership tests could not separate SalUn from exact erasure. A relearning attack can find
traces that membership tests miss: if an approximate method only hid what was memorised,
a short fine-tune on a few OTHER photos of the person tends to bring the member photos back
first. After exact erasure there is nothing to bring back.

Per seed, from the saved snapshot, for each method (exact, salun, neggrad, scrub, noop):
  1. erase the same 24 persons as the main run;
  2. for each erased person, pick 3 of their 6 held-back photos at random as the RELEARN
     set; fine-tune each shard adapter on its erased persons' relearn photos
     (--relearn-steps checkpoints, batch 8, the RVSA learning rate);
  3. test: member photos (6) vs the REMAINING held-back photos (3), within person.
Relearn photos are disjoint from both test groups, and after exact erasure members and the
remaining held-back photos are equally unseen, so the null (AUC 0.5) holds exactly for
exact erasure at every step. An AUC above exact erasure's after relearning = a trace.

  !python -u examples/celeba_relearn.py --rvsa-lr 1e-3 \
       --main-dir /content/drive/MyDrive/recert_runs/celeba_main_lr1e-3

About 7 minutes per seed; resumable per seed (results in <main-dir>/relearn/).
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
from recert.baselines import apply_baseline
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
ap.add_argument("--methods", nargs="+", default=["exact", "salun", "neggrad", "scrub", "noop"])
ap.add_argument("--rvsa-lr", type=float, default=1e-3)
ap.add_argument("--train-ids", type=int, default=80)
ap.add_argument("--imgs-per-id", type=int, default=12)
ap.add_argument("--erase-per-shard", type=int, default=6)
ap.add_argument("--baseline-steps", type=int, default=60)
ap.add_argument("--relearn-photos", type=int, default=3)
ap.add_argument("--relearn-steps", type=int, nargs="+", default=[0, 10, 30])
ap.add_argument("--relearn-batch", type=int, default=8)
args = ap.parse_args()

make_deterministic()
log = lambda m: print(m, flush=True)
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")
trainer = TorchLoRATrainer(TorchLoRAConfig(
    backbone="dinov2_vits14", scene_key=None, num_scene_classes=1,
    num_identities=args.train_ids, rank=8, alpha=8.0, lr=args.rvsa_lr))
S = 4
out_dir = os.path.join(args.main_dir, "relearn")
os.makedirs(out_dir, exist_ok=True)
ATTACKS = ("conf", "margin")
STEPS = sorted(set(args.relearn_steps))


def view(rec):
    return View(rec.load(), dict(rec.labels), [rec.regions[0]])


def run_seed(seed):
    path = os.path.join(out_dir, f"seed{seed}.json")
    res = json.load(open(path)) if os.path.exists(path) else {"seed": seed, "methods": {}}
    todo = [m for m in args.methods if m not in res["methods"]]
    if not todo:
        log(f"seed {seed}: done earlier, loading")
        return res
    main = json.load(open(os.path.join(args.main_dir, f"seed{seed}.json")))
    split = build_celeba(args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                         n_train_ids=args.train_ids, n_heldout_ids=0, imgs_per_id=args.imgs_per_id, seed=seed)
    key = np.random.default_rng(10_000 + seed).bytes(32)
    rng = np.random.default_rng(seed + 7)
    persons = sorted(split.id_index)
    erased = []
    for k in range(1, S + 1):
        mine = [s for s in persons if shard_of(key, s, S) == k]
        erased += [str(x) for x in rng.choice(mine, size=min(args.erase_per_shard, len(mine)), replace=False)]
    assert erased == main["erased"], "erased persons differ from the main run"
    E = set(erased)

    members = {s: [] for s in erased}
    held = {s: [] for s in erased}
    for rec in split.train.values():
        if rec.regions[0].subject in E:
            members[rec.regions[0].subject].append(rec)
    for rec in split.nonmembers_same_id.values():
        if rec.regions[0].subject in E:
            held[rec.regions[0].subject].append(rec)
    r2 = np.random.default_rng(70_000 + seed)
    relearn, test_hb = {}, {}
    for s in erased:
        hb = sorted(held[s], key=lambda r: r.image_id)
        idx = r2.permutation(len(hb))
        relearn[s] = [hb[i] for i in idx[:args.relearn_photos]]
        test_hb[s] = [hb[i] for i in idx[args.relearn_photos:]]
    by_shard = {k: [view(r) for s in erased if shard_of(key, s, S) == k for r in relearn[s]] for k in range(1, S + 1)}
    test_items = [(s, "m", view(r)) for s in erased for r in members[s]] + \
                 [(s, "h", view(r)) for s in erased for r in test_hb[s]]

    def evaluate_model(model):
        P = np.concatenate([trainer.predict(model, [v for _, _, v in test_items[i: i + 32]])[1]
                            for i in range(0, len(test_items), 32)])
        true = np.array([split.id_index[s] for s, _, _ in test_items])
        sc = attack_scores(P, true)
        out = {"id_acc_heldback": float(np.mean([P[i].argmax() == true[i]
                                                   for i, (_, g, _) in enumerate(test_items) if g == "h"]))}
        for a in ATTACKS:
            per_p, per_auc = [], []
            for j, s in enumerate(erased):
                m = np.array([sc[a][i] for i, (t, g, _) in enumerate(test_items) if t == s and g == "m"])
                h = np.array([sc[a][i] for i, (t, g, _) in enumerate(test_items) if t == s and g == "h"])
                per_p.append(perm_test(m, h, seed=j))
                per_auc.append(float(((m[:, None] > h[None, :]) + 0.5 * (m[:, None] == h[None, :])).mean()))
            out[a] = {"auc": float(np.mean(per_auc)), "person_p": per_p}
        return out

    pre_path = os.path.join(args.main_dir, f"seed{seed}_pre.pkl")
    for m in todo:
        t0 = time.time()
        pipe = RVSAPipeline.load(pre_path, trainer, DiffusionFill(64))
        if m == "exact":
            regions = [r.region_id for rec in pipe.records.values() for r in rec.regions if r.subject in E]
            pipe.delete(regions, batch_id=f"relearn-seed{seed}")
            model = pipe.model
        else:
            model, _ = apply_baseline(pipe, m, erased, args.baseline_steps, seed)
        ctx, mode = model["ctx"], model["mode"]
        shards = {k: model["shards"][k - 1] for k in range(1, S + 1)}
        out, done = {}, 0
        for step in STEPS:
            extra = step - done
            if extra > 0:
                for k in range(1, S + 1):
                    vs = by_shard[k]
                    if not vs:
                        continue
                    g = np.random.default_rng(seed * 100 + k * 10 + step)
                    batches = ([vs[i] for i in g.integers(0, len(vs), size=args.relearn_batch)] for _ in range(extra))
                    shards[k] = trainer.train_slice(shards[k], batches, ctx, seed * 100 + k + step)
                done = step
            out[str(step)] = evaluate_model(trainer.aggregate(ctx, shards, mode))
        res["methods"][m] = out
        json.dump(res, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
        log(f"seed {seed}: {m:8} " + "  ".join(
            f"step {st}: AUC conf {out[st]['conf']['auc']:.3f} margin {out[st]['margin']['auc']:.3f} "
            f"id-acc {out[st]['id_acc_heldback']:.2f}" for st in map(str, STEPS)) + f"  ({time.time() - t0:.0f}s)")
    return res


R = [run_seed(s) for s in args.seeds]

log("\n================ relearning: member vs remaining held-back photos of ERASED persons, after a few-step fine-tune")
log("exact erasure is the null (AUC 0.5 at every step); a method above exact erasure keeps a trace that relearning recovers")
methods = [m for m in args.methods if all(m in r["methods"] for r in R)]
n = len(R)
t = stats.t.ppf(1 - 0.05 / len(ATTACKS), n - 1) if n > 1 else float("nan")
for st in map(str, STEPS):
    log(f"\nafter {st} relearning steps:")
    for m in methods:
        parts = []
        for a in ATTACKS:
            v = np.array([r["methods"][m][st][a]["auc"] for r in R])
            se = v.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
            p = np.concatenate([r["methods"][m][st][a]["person_p"] for r in R])
            parts.append(f"{a} {v.mean():.3f} [{v.mean() - t * se:.3f}, {v.mean() + t * se:.3f}] p<=.05 {np.mean(p <= 0.05):.3f}")
        acc = np.mean([r["methods"][m][st]["id_acc_heldback"] for r in R])
        line = f"  {m:8} " + "  ".join(parts) + f"  id-acc {acc:.3f}"
        if m != "exact" and "exact" in methods and n > 1:
            d = np.array([r["methods"][m][st]["conf"]["auc"] - r["methods"]["exact"][st]["conf"]["auc"] for r in R])
            line += (f"  | vs exact (conf): diff {d.mean():+.3f}, higher in {int((d > 0).sum())}/{n}, "
                     f"paired t p={stats.ttest_1samp(d, 0, alternative='greater').pvalue:.4f}")
        log(line)
json.dump(R, open(os.path.join(out_dir, "summary.json"), "w"))
log("saved " + os.path.join(out_dir, "summary.json"))
