"""Is the main CelebA run's erased model really the from-scratch model on D (-) r?

The placebo check showed the within-person test is calibrated on photos the model never
saw, yet members vs held-back after exact erasure gave a slightly high AUC (0.527). By
Theorem 1 that cannot come from member photos, unless deletion in the main setting is not
bitwise equal to retraining from scratch. This script checks that directly, per seed:

  A  load the saved snapshot, erase the same 24 persons with pipe.delete (as the main run)
  B  build the redacted dataset D (-) r and train RVSA from scratch with the same key/seeds

and compares every component's state hash and the deployed model hash.

  !python -u examples/celeba_exact_check.py --rvsa-lr 1e-3 --seeds 6 5 0 \
       --main-dir /content/drive/MyDrive/recert_runs/celeba_main_lr1e-3

About 8 minutes per seed (one erasure + one full training).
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
from recert.regions import redact_region_in_record
from recert.sharding import shard_of
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

ap = argparse.ArgumentParser()
ap.add_argument("--img-dir", default="/content/celeba/img_align_celeba")
ap.add_argument("--anno-dir", default="/content/drive/MyDrive/datasets/celeba")
ap.add_argument("--main-dir", default="/content/drive/MyDrive/recert_runs/celeba_main_lr1e-3")
ap.add_argument("--seeds", type=int, nargs="+", default=[6, 5, 0])
ap.add_argument("--rvsa-lr", type=float, default=1e-3)
ap.add_argument("--train-ids", type=int, default=80)
ap.add_argument("--imgs-per-id", type=int, default=12)
ap.add_argument("--erase-per-shard", type=int, default=6)
ap.add_argument("--steps", type=int, default=60)
args = ap.parse_args()

make_deterministic()
log = lambda m: print(m, flush=True)
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")
trainer = TorchLoRATrainer(TorchLoRAConfig(
    backbone="dinov2_vits14", scene_key=None, num_scene_classes=1,
    num_identities=args.train_ids, rank=8, alpha=8.0, lr=args.rvsa_lr))
S, L = 4, 4
cfg = RVSAConfig(num_shards=S, num_slices=L, steps_per_slice=args.steps, context_steps_per_slice=0,
                 batch_size=16, aggregation="ensemble", slicing="subject")
out_path = os.path.join(args.main_dir, "exact_check.json")
results = json.load(open(out_path)) if os.path.exists(out_path) else []  # earlier seeds are kept
for seed in args.seeds:
    if any(r["seed"] == seed for r in results):
        log(f"seed {seed}: checked earlier")
        continue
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

    t0 = time.time()
    A = RVSAPipeline.load(os.path.join(args.main_dir, f"seed{seed}_pre.pkl"), trainer, DiffusionFill(64))
    cfg_saved = A.cfg  # use the snapshot's own config for the reference
    regions = [r.region_id for rec in A.records.values() for r in rec.regions if r.subject in erased]
    A.delete(regions, batch_id=f"check-seed{seed}")
    log(f"seed {seed}: A (delete from snapshot) done in {time.time() - t0:.0f}s")

    t0 = time.time()
    ref = clone_records(split.train)
    idx = {r.region_id: rec.image_id for rec in ref.values() for r in rec.regions}
    for rid in regions:
        redact_region_in_record(ref[idx[rid]], rid)
    B = RVSAPipeline(ref, trainer, DiffusionFill(64), cfg_saved, key).fit()
    log(f"seed {seed}: B (from scratch on D minus r) done in {time.time() - t0:.0f}s")

    ha, hb = A.state_hashes(), B.state_hashes()
    same = {str(c): ha[c] == hb.get(c) for c in ha}
    dep = A.deployed_hash == B.deployed_hash
    log(f"seed {seed}: components equal {same}  deployed model equal: {dep}")
    results.append({"seed": seed, "components_equal": same, "deployed_equal": dep})
    json.dump(results, open(out_path, "w"), indent=1)  # saved after every seed

log("\n================ exactness in the main CelebA setting")
for r in results:
    log(f"seed {r['seed']}: {'BITWISE EQUAL' if r['deployed_equal'] and all(r['components_equal'].values()) else 'DIFFERENT'}"
        f"  {r['components_equal']}")
log(f"saved {out_path} ({len(results)} seeds)")
