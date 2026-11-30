"""End-to-end smoke test of the exact path on a GPU (free Colab T4 is enough, ~5-10 min).

  !git clone <your repo> recert && cd recert   # or upload and unzip recert.zip
  !python examples/colab_smoke_test.py

What it does
  1. builds 224px synthetic scenes with pasted synthetic identities (no real people)
  2. trains RVSA (DINOv2 ViT-S/14 + LoRA, S=4 shards, L=4 slices)
  3. measures re-identification accuracy on one subject's regions
  4. erases every region of that subject, verifies the auditor transcript (V1-V5)
  5. re-measures re-identification accuracy
  6. retrains from scratch on the redacted dataset and checks the hashes are identical
     (Theorem 1 on real hardware)
"""
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch is imported
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from recert import (DiffusionFill, RVSAConfig, RVSAPipeline, clone_records,
                    redact_region_in_record, verify_transcript)
from recert.regions import View
from recert.synthetic import make_dataset
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

make_deterministic()
KEY = os.urandom(32)  # shard key K; escrow a copy with the auditor

N_SUBJ, N_CLS = 40, 4
records, _ = make_dataset(n_images=240, size=224, n_classes=N_CLS, n_subjects=N_SUBJ,
                          patch=56, max_regions=3, seed=0)
cfg = RVSAConfig(num_shards=4, num_slices=4, steps_per_slice=25, context_steps_per_slice=80,
                 batch_size=16, aggregation="merged")
trainer = TorchLoRATrainer(TorchLoRAConfig(backbone="dinov2_vits14", num_scene_classes=N_CLS,
                                           num_identities=N_SUBJ, rank=8, alpha=8.0, lr=1e-3))
redactor = DiffusionFill(iters=64)


def reid_accuracy(pipe, subject):
    """Re-identify `subject` in its ORIGINAL (unredacted) regions."""
    views = []
    for rec in records.values():
        for r in rec.regions:
            if r.subject == subject:
                views.append(View(rec.load(), {f"id:{r.region_id}": rec.labels[f"id:{r.region_id}"],
                                               "scene": rec.labels["scene"]}, [r]))
    _, p_id = trainer.predict(pipe.model, views)
    y = np.array([int(v.labels[f"id:{v.visible_regions[0].region_id}"]) for v in views])
    return float((p_id.argmax(1) == y).mean()), len(views)


t0 = time.time()
pipe = RVSAPipeline(clone_records(records), trainer, redactor, cfg, KEY).fit()
print(f"trained in {time.time() - t0:.0f}s; slices trained: {pipe.stats['slices_trained']}")

subject = "subj007"
acc_before, n = reid_accuracy(pipe, subject)
regions = [r.region_id for rec in records.values() for r in rec.regions if r.subject == subject]

t0 = time.time()
transcript = pipe.delete(regions, batch_id="erasure-request-0001")
print(f"erased {len(regions)} regions in {time.time() - t0:.0f}s "
      f"(restart slice {transcript.shards[0].restart_slice} of shard {transcript.shards[0].component})")
report = verify_transcript(transcript, pipe.log, KEY, cfg.num_shards,
                           served_model_hash=pipe.deployed_hash)
print("auditor checks:", {k: v for k, v in report.items()})
print(f"transcript size: {transcript.size_bytes() / 1024:.1f} KB")

acc_after, _ = reid_accuracy(pipe, subject)
print(f"re-id accuracy on {subject} ({n} regions): before {acc_before:.2f}, after {acc_after:.2f}, "
      f"chance {1 / N_SUBJ:.3f}")

# Theorem 1 on this hardware: from-scratch training on D (-) subject must match bitwise.
ref_records = clone_records(records)
for rec in ref_records.values():
    for rid in [r.region_id for r in rec.regions if r.subject == subject]:
        redact_region_in_record(rec, rid)
ref = RVSAPipeline(ref_records, trainer, redactor, cfg, KEY).fit()
same = ref.state_hashes() == pipe.state_hashes() and ref.deployed_hash == pipe.deployed_hash
print("bitwise equal to retraining from scratch on the redacted data:", same)
