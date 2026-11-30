"""Does RVSA erasure actually remove what the model memorised? (~12-15 min on a T4)

  !python examples/forgetting_check.py

1. Calibrate canary difficulty: pick a setting where the FROZEN backbone re-identifies
   subjects only partly (0.2-0.6), so training has memorisation to add.
2. Train RVSA; measure region re-identification (crop embeddings, each shard's own
   adapters) for: subjects to be erased, other trained subjects, held-out subjects.
3. Erase every region of one subject per shard, verify the transcript, measure again.

Expected if it works: before, erased ~ other_trained > held_out; after, erased ~ held_out.
Brackets are 95% Wilson intervals.
"""
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from recert import DiffusionFill, RVSAConfig, RVSAPipeline, clone_records, verify_transcript
from recert.evaluate import loo_nn_accuracy, region_views, reid_report
from recert.sharding import shard_of
from recert.synthetic import make_canary_benchmark
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

make_deterministic()
N_SUBJ, N_HOLD, N_CLS = 40, 16, 4
trainer = TorchLoRATrainer(TorchLoRAConfig(backbone="dinov2_vits14", num_scene_classes=N_CLS,
                                           num_identities=N_SUBJ, rank=8, alpha=8.0, lr=3e-3,
                                           id_loss_weight=2.0))

# ---------------------------------------------------------------- 1. calibrate
settings = [0.0, 0.15, 0.3, 0.45, 0.6]  # fraction of grid cells re-drawn per appearance
print("frozen-backbone re-id by difficulty (target about 0.4):", flush=True)
results = {}
for corrupt in settings:
    tr, _ = make_canary_benchmark(n_images=120, n_reference_images=0, n_subjects=N_SUBJ,
                                  n_holdout_subjects=0, corrupt=corrupt, seed=1)
    views = region_views(tr, lambda r: True)
    subj = np.array([v.visible_regions[0].subject for v in views])
    results[corrupt] = float(loo_nn_accuracy(trainer.embed_regions(views), subj).mean())
    print(f"  cells re-drawn per appearance {corrupt:.2f}: {results[corrupt]:.3f}", flush=True)
chosen = min(results, key=lambda k: abs(results[k] - 0.4))
print("using corrupt =", chosen, flush=True)

# ---------------------------------------------------------------- 2. train
records, reference = make_canary_benchmark(n_images=240, n_reference_images=120, n_subjects=N_SUBJ,
                                           n_holdout_subjects=N_HOLD, corrupt=chosen, seed=0)
KEY = os.urandom(32)
cfg = RVSAConfig(num_shards=4, num_slices=4, steps_per_slice=60, context_steps_per_slice=80,
                 batch_size=16, aggregation="ensemble")
t0 = time.time()
pipe = RVSAPipeline(clone_records(records), trainer, DiffusionFill(64), cfg, KEY).fit()
print(f"trained in {time.time() - t0:.0f}s", flush=True)

# erase, in every shard, the trained subject with the most regions
count = {}
for rec in records.values():
    for r in rec.regions:
        count[r.subject] = count.get(r.subject, 0) + 1
erased = []
for k in range(1, cfg.num_shards + 1):
    mine = [s for s in count if shard_of(KEY, s, cfg.num_shards) == k]
    if mine:
        erased.append(max(mine, key=lambda s: (count[s], s)))

frozen = reid_report(pipe, trainer, records, reference, erased, use_adapters=False)
before = reid_report(pipe, trainer, records, reference, erased)

# ---------------------------------------------------------------- 3. erase
regions = [r.region_id for rec in records.values() for r in rec.regions if r.subject in erased]
t0 = time.time()
t = pipe.delete(regions, batch_id="erasure-request-0004")
print(f"erased {len(regions)} regions of {len(erased)} subjects in {time.time() - t0:.0f}s; "
      f"restart slices {[s.restart_slice for s in t.shards]}", flush=True)
ok = verify_transcript(t, pipe.log, KEY, cfg.num_shards, served_model_hash=pipe.deployed_hash)["ALL"]
print("auditor checks pass:", ok, f"| transcript {t.size_bytes() / 1024:.1f} KB")
after = reid_report(pipe, trainer, records, reference, erased)

fmt = lambda r: f"{r[0]:.3f} [{r[1]:.2f},{r[2]:.2f}] n={r[3]}"
print("\nleave-one-out re-identification accuracy, pooled over shards")
print(f"{'':16}{'erased subjects':>28}{'other trained':>28}{'held-out':>28}")
for name, r in (("frozen backbone", frozen), ("BEFORE erasure", before), ("AFTER erasure", after)):
    print(f"{name:16}{fmt(r['erased']):>28}{fmt(r['other_trained']):>28}{fmt(r['held_out']):>28}")
print("\ngain over frozen backbone (what training added; groups differ in baseline difficulty)")
for name, r in (("BEFORE", before), ("AFTER", after)):
    g = {k: r[k][0] - frozen[k][0] for k in r}
    print(f"  {name:6}  erased {g['erased']:+.3f}   other trained {g['other_trained']:+.3f}   "
          f"held-out {g['held_out']:+.3f}")
