"""Price of sharding, measured fairly: utility vs number of shards S, with the learning
rate TUNED for every S on validation photos (never trained on, never tested on).
About 1.5-2 h on a free T4; resumable.

  !python -u examples/celeba_utility_vs_shards.py

Equal total compute for every S: 960 optimiser steps in all.
  S = 1   1 adapter,  16 slices x 60 steps   (the non-sharded baseline)
  S = 2   2 adapters,  4 slices x 120 steps
  S = 4   4 adapters,  4 slices x 60 steps   (the main experiment's setting)
  S = 8   8 adapters,  4 slices x 30 steps
Tuning: every (S, lr) is trained on seed 0 and scored on validation photos; the best lr
per S is then trained on seeds 1 and 2 as well. Utility = identity accuracy on the
held-back photos of all persons (ensemble over shards).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from recert import DiffusionFill, RVSAConfig, RVSAPipeline, clone_records
from recert.datasets.celeba import build_celeba
from recert.regions import View
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

ap = argparse.ArgumentParser()
ap.add_argument("--img-dir", default="/content/celeba/img_align_celeba")
ap.add_argument("--anno-dir", default="/content/drive/MyDrive/datasets/celeba")
ap.add_argument("--save-dir", default="/content/drive/MyDrive/recert_runs/utility_vs_shards")
ap.add_argument("--shards", type=int, nargs="+", default=[1, 2, 4, 8])
ap.add_argument("--lrs", type=float, nargs="+", default=[3e-3, 1e-3, 3e-4, 1e-4, 3e-5])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="first seed is used for tuning")
ap.add_argument("--total-steps", type=int, default=960)
ap.add_argument("--train-ids", type=int, default=80)
ap.add_argument("--imgs-per-id", type=int, default=12)
args = ap.parse_args()

make_deterministic()
os.makedirs(args.save_dir, exist_ok=True)
res_path = os.path.join(args.save_dir, "results.json")
res = json.load(open(res_path)) if os.path.exists(res_path) else {}
log = lambda m: print(m, flush=True)
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")

_tr = {}


def trainer_for(lr):
    if lr not in _tr:
        _tr[lr] = TorchLoRATrainer(TorchLoRAConfig(
            backbone="dinov2_vits14", scene_key=None, num_scene_classes=1,
            num_identities=args.train_ids, rank=8, alpha=8.0, lr=lr))
    return _tr[lr]


def cfg_for(S):
    if S == 1:
        return RVSAConfig(num_shards=1, num_slices=16, steps_per_slice=args.total_steps // 16,
                          context_steps_per_slice=0, batch_size=16, aggregation="ensemble", slicing="subject")
    return RVSAConfig(num_shards=S, num_slices=4, steps_per_slice=args.total_steps // (4 * S),
                      context_steps_per_slice=0, batch_size=16, aggregation="ensemble", slicing="subject")


_splits = {}


def split_for(seed):
    if seed not in _splits:
        _splits[seed] = build_celeba(args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                                     n_train_ids=args.train_ids, n_heldout_ids=0,
                                     imgs_per_id=args.imgs_per_id, seed=seed)
    return _splits[seed]


def accuracy(tr, model, recs, id_index):
    views = [View(r.load(), dict(r.labels), [r.regions[0]]) for r in recs]
    true = np.array([id_index[r.regions[0].subject] for r in recs])
    P = np.concatenate([tr.predict(model, views[i: i + 32])[1] for i in range(0, len(views), 32)])
    return float((P.argmax(1) == true).mean()) if np.isfinite(P).all() else float("nan")


def run(S, lr, seed):
    k = f"S{S}_lr{lr:g}_seed{seed}"
    if k in res:
        return res[k]
    sp, tr = split_for(seed), trainer_for(lr)
    key = np.random.default_rng(10_000 + seed).bytes(32)
    t0 = time.time()
    pipe = RVSAPipeline(clone_records(sp.train), tr, DiffusionFill(64), cfg_for(S), key).fit()
    secs = round(time.time() - t0)
    out = {"val": accuracy(tr, pipe.model, list(sp.validation.values()), sp.id_index),
           "test": accuracy(tr, pipe.model, list(sp.nonmembers_same_id.values()), sp.id_index),
           "train_seconds": secs}
    res[k] = out
    json.dump(res, open(res_path + ".tmp", "w"), indent=1)
    os.replace(res_path + ".tmp", res_path)
    log(f"S={S} lr={lr:g} seed={seed}: validation {out['val']:.3f}  test {out['test']:.3f}  ({secs}s)")
    return out


tune_seed, other_seeds = args.seeds[0], args.seeds[1:]
best = {}
for S in args.shards:
    scores = {lr: run(S, lr, tune_seed)["val"] for lr in args.lrs}
    best[S] = max(scores, key=lambda lr: -1 if np.isnan(scores[lr]) else scores[lr])
    edge = " (at the edge of the grid: consider extending it)" if best[S] in (max(args.lrs), min(args.lrs)) else ""
    log(f"S={S}: best lr {best[S]:g} on validation{edge}")
for S in args.shards:
    for seed in other_seeds:
        run(S, best[S], seed)

log("\n================ utility vs number of shards (tuned lr per S, equal total steps)")
log(f"{'S':>3}{'best lr':>10}{'test accuracy, mean over seeds':>34}{'per seed':>30}{'train (s)':>11}")
summary = {}
for S in args.shards:
    rs = [res[f"S{S}_lr{best[S]:g}_seed{s}"] for s in args.seeds]
    t = [r["test"] for r in rs]
    summary[S] = {"lr": best[S], "test_mean": float(np.nanmean(t)), "test": t,
                  "train_seconds": float(np.mean([r["train_seconds"] for r in rs]))}
    log(f"{S:>3}{best[S]:>10g}{np.nanmean(t):>34.3f}{str([round(x, 3) for x in t]):>30}"
        f"{summary[S]['train_seconds']:>11.0f}")
log("\nmain experiment used S=4 with lr 3e-3: test accuracy there is comparable to the S=4, lr 3e-3 "
    "row of results.json for seed 0.")
json.dump({"best_lr": {str(k): v for k, v in best.items()}, "summary": {str(k): v for k, v in summary.items()}},
          open(os.path.join(args.save_dir, "summary.json"), "w"), indent=1)
log("saved " + os.path.join(args.save_dir, "summary.json"))
