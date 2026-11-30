"""RVSA on real faces (CelebA, task T1): train, erase whole persons, audit, measure cost.

  !python -u examples/celeba_rvsa.py \
      --img-dir /content/celeba/img_align_celeba \
      --anno-dir /content/drive/MyDrive/datasets/celeba \
      --save-dir /content/drive/MyDrive/recert_runs/celeba_s4 [--exact-check]

Saves the pipeline to Drive after every component; re-running the same command after
a disconnect resumes where it stopped (unzip the images to the same --img-dir first).
Membership / forgetting certificates are the next module; this run establishes the
real-data pipeline, its cost, and (with --exact-check) Theorem 1 on real faces.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from recert import DiffusionFill, RVSAConfig, RVSAPipeline, clone_records, redact_region_in_record
from recert import verify_transcript
from recert.datasets.celeba import build_celeba
from recert.sharding import assign_slice_hints, shard_of
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

ap = argparse.ArgumentParser()
ap.add_argument("--img-dir", default="/content/celeba/img_align_celeba")
ap.add_argument("--anno-dir", default="/content/drive/MyDrive/datasets/celeba")
ap.add_argument("--save-dir", default="/content/drive/MyDrive/recert_runs/celeba_s4")
ap.add_argument("--train-ids", type=int, default=80)
ap.add_argument("--heldout-ids", type=int, default=40)
ap.add_argument("--imgs-per-id", type=int, default=12)
ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--slices", type=int, default=4)
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--exact-check", action="store_true", help="also retrain from scratch (doubles time)")
args = ap.parse_args()

make_deterministic()
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")
split = build_celeba(args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                     n_train_ids=args.train_ids, n_heldout_ids=args.heldout_ids,
                     imgs_per_id=args.imgs_per_id, seed=args.seed)
print(split.summary(), flush=True)

trainer = TorchLoRATrainer(TorchLoRAConfig(
    backbone="dinov2_vits14", scene_key=None, num_scene_classes=1,
    num_identities=args.train_ids, rank=8, alpha=8.0, lr=3e-3, id_loss_weight=1.0))
cfg = RVSAConfig(num_shards=args.shards, num_slices=args.slices, steps_per_slice=args.steps,
                 context_steps_per_slice=0,  # faces cover the image: the context view has no task
                 batch_size=16, aggregation="ensemble", slicing="subject")
os.makedirs(args.save_dir, exist_ok=True)
state_path = os.path.join(args.save_dir, "pipeline.pkl")
key_path = os.path.join(args.save_dir, "shard_key.bin")  # K: secret; escrow with the auditor
if os.path.exists(key_path):
    KEY = open(key_path, "rb").read()
else:
    KEY = os.urandom(32)
    open(key_path, "wb").write(KEY)

t0 = time.time()
if os.path.exists(state_path):
    print("resuming from", state_path, flush=True)
    pipe = RVSAPipeline.load(state_path, trainer, DiffusionFill(64)).fit(state_path)
else:
    pipe = RVSAPipeline(clone_records(split.train), trainer, DiffusionFill(64), cfg, KEY).fit(state_path)
train_s = time.time() - t0
print(f"training finished in {train_s:.0f}s this session; slices trained: {pipe.stats['slices_trained']}", flush=True)

# erase one randomly chosen trained person per shard (randomised, not hand-picked)
rng = np.random.default_rng(args.seed + 1)
present = sorted({r.subject for rec in pipe.records.values() for r in rec.regions})
erased = []
for k in range(1, cfg.num_shards + 1):
    mine = [s for s in present if shard_of(KEY, s, cfg.num_shards) == k]
    if mine:
        erased.append(str(rng.choice(mine)))
regions = [r.region_id for rec in pipe.records.values() for r in rec.regions if r.subject in erased]
before_slices = pipe.stats["slices_trained"]
t0 = time.time()
t = pipe.delete(regions, batch_id=f"celeba-erasure-{len(pipe.log.entries)}")
erase_s = time.time() - t0
pipe.save(state_path)
open(os.path.join(args.save_dir, f"transcript_{t.batch_id}.json"), "w").write(t.to_json())

rep = verify_transcript(t, pipe.log, KEY, cfg.num_shards, served_model_hash=pipe.deployed_hash)
retrained = pipe.stats["slices_trained"] - before_slices
total = cfg.num_shards * cfg.num_slices
print(f"erased {len(erased)} persons ({len(regions)} face regions) in {erase_s:.0f}s")
print(f"restart slices per shard: {[s.restart_slice for s in t.shards]} -> retrained {retrained} of "
      f"{total} shard slices ({retrained / total:.0%}); expected about "
      f"{(cfg.num_slices + 1) / (2 * cfg.num_slices):.0%} for random persons")
print("auditor checks pass:", rep["ALL"], f"| transcript {t.size_bytes() / 1024:.1f} KB")

if args.exact_check:
    ref_recs = clone_records(split.train)
    assign_slice_hints(ref_recs, KEY, cfg.num_shards, cfg.num_slices)
    idx = {r.region_id: rec.image_id for rec in ref_recs.values() for r in rec.regions}
    all_erased = [rid for rid in idx if rid not in pipe.region_index]  # every erasure so far
    for rid in all_erased:
        redact_region_in_record(ref_recs[idx[rid]], rid)
    ref = RVSAPipeline(ref_recs, trainer, DiffusionFill(64), cfg, KEY).fit()
    same = ref.state_hashes() == pipe.state_hashes() and ref.deployed_hash == pipe.deployed_hash
    print("bitwise equal to retraining from scratch on the redacted data:", same)

summary = {"erased": erased, "regions": len(regions), "restart_slices": [s.restart_slice for s in t.shards],
           "retrained_slices": retrained, "total_shard_slices": total, "erase_seconds": round(erase_s),
           "audit_pass": rep["ALL"], "transcript_kb": round(t.size_bytes() / 1024, 1)}
json.dump(summary, open(os.path.join(args.save_dir, "erasure_summary.json"), "w"), indent=1)
print("saved to", args.save_dir)
