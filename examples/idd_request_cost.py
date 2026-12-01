"""Cost of single-person erasure requests on road scenes: RVSA (region-level) vs SISA
(image-level). About 50-60 min on a T4.

  !python -u examples/idd_request_cost.py

The redaction-invariant self-check (verified by the unit tests) is switched off here, as
it would be in production, and pure training time is recorded separately from wall time.
Both models are trained on the same IDD Lite scenes with pasted faces (seed 0). Then the
same sequence of single-person requests is applied to each. Per request we record which
shards had to retrain, how many slices, wall-clock time, how many scenes were removed,
and how many faces of OTHER persons were deleted with them (collateral).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from recert import DiffusionFill, RVSAConfig, RVSAPipeline, clone_records, verify_transcript
from recert.datasets.idd_faces import build_idd_faces
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

ap = argparse.ArgumentParser()
ap.add_argument("--idd-root", default="/content/idd/idd20k_lite")
ap.add_argument("--img-dir", default="/content/celeba/img_align_celeba")
ap.add_argument("--anno-dir", default="/content/drive/MyDrive/datasets/celeba")
ap.add_argument("--save-dir", default="/content/drive/MyDrive/recert_runs/idd_region")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--requests", type=int, default=10)
ap.add_argument("--persons", type=int, default=100)
ap.add_argument("--faces-per-person", type=int, default=8)
ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--slices", type=int, default=4)
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--ctx-steps", type=int, default=240)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--coverage", type=float, default=None)
ap.add_argument("--methods", nargs="+", default=["rvsa", "sisa", "sisa_redact"],
                help="methods already in the saved JSON are loaded, not re-run")
args = ap.parse_args()

make_deterministic()
log = lambda m: print(m, flush=True)
os.makedirs(args.save_dir, exist_ok=True)
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")
S, L = args.shards, args.slices
total = args.ctx_steps + S * L * args.steps

data = build_idd_faces(args.idd_root, args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                       n_persons=args.persons, faces_per_person=args.faces_per_person, seed=args.seed,
                       coverage=args.coverage)
log(data.summary())
trainer = TorchLoRATrainer(TorchLoRAConfig(
    backbone="dinov2_vits14", scene_key=None, num_scene_classes=1, num_identities=len(data.id_index),
    rank=8, alpha=8.0, lr=args.lr, seg_classes=7))
key = np.random.default_rng(20_000 + args.seed).bytes(32)
cfgs = {
    "rvsa": RVSAConfig(num_shards=S, num_slices=L, steps_per_slice=args.steps, context_slices=1,
                       context_steps_per_slice=args.ctx_steps, batch_size=16, aggregation="ensemble",
                       mode="rvsa", slicing="subject", check_invariants=False),
    "sisa": RVSAConfig(num_shards=S, num_slices=L, steps_per_slice=total // (S * L), context_slices=1,
                       context_steps_per_slice=0, batch_size=16, aggregation="ensemble",
                       mode="sisa_image", slicing="image"),
    # SISA placement (whole images by keyed image id), but faces redacted in place
    "sisa_redact": RVSAConfig(num_shards=S, num_slices=L, steps_per_slice=total // (S * L), context_slices=1,
                              context_steps_per_slice=0, batch_size=16, aggregation="ensemble",
                              mode="sisa_image", slicing="image", check_invariants=False),
}
rng = np.random.default_rng(777 + args.seed)
stream = [str(p) for p in rng.choice(sorted(data.id_index), size=args.requests, replace=False)]
path = os.path.join(args.save_dir, f"request_cost_seed{args.seed}.json")
out = {"data": data.summary(), "stream": stream, "methods": {}}
if os.path.exists(path):
    prev = json.load(open(path))
    if prev.get("stream") == stream:
        out["methods"] = prev["methods"]
for method in args.methods:
    cfg = cfgs[method]
    if method in out["methods"]:
        log(f"{method}: loaded from {path}")
        continue
    t0 = time.time()
    pipe = RVSAPipeline(clone_records(data.train), trainer, DiffusionFill(64), cfg, key).fit()
    full = time.time() - t0
    log(f"{method}: full training {full:.0f}s")
    rows = []
    for n, person in enumerate(stream, 1):
        faces_before = len(pipe.region_index)
        own = sum(1 for rid, iid in pipe.region_index.items() if pipe.records[iid].region(rid).subject == person)
        scenes_before = len(pipe.records)
        before = pipe.stats["slices_trained"]
        train_before = pipe.stats["train_seconds"]
        t0 = time.time()
        if method in ("rvsa", "sisa_redact"):
            regions = [rid for rid, iid in pipe.region_index.items() if pipe.records[iid].region(rid).subject == person]
            t = pipe.delete(regions, batch_id=f"req{n}")
            shards = [s.component for s in t.shards]
            audit = (verify_transcript(t, pipe.log, key, S, served_model_hash=pipe.deployed_hash)["ALL"]
                     if method == "rvsa" else None)  # V-checks assume subject-keyed shards
        else:
            imgs = sorted({iid for iid, rec in pipe.records.items() if any(r.subject == person for r in rec.regions)})
            st = pipe.delete_images(imgs)
            shards, audit = st["shards_touched"], None
        secs = time.time() - t0
        row = {"person": person, "own_faces": own, "shards_touched": shards,
               "retrained_slices": pipe.stats["slices_trained"] - before, "seconds": round(secs, 1),
               "train_seconds": round(pipe.stats["train_seconds"] - train_before, 1),
               "scenes_removed": scenes_before - len(pipe.records),
               "collateral_faces": faces_before - len(pipe.region_index) - own, "audit": audit}
        rows.append(row)
        log(f"{method} request {n:2d}: {own} faces, shards {shards}, retrained {row['retrained_slices']}/"
            f"{S * L} slices in {secs:.0f}s, scenes removed {row['scenes_removed']}, "
            f"other people's faces deleted {row['collateral_faces']}")
    out["methods"][method] = {"full_training_seconds": round(full), "requests": rows}
    del pipe
    json.dump(out, open(path + ".tmp", "w"), indent=1, default=float)
    os.replace(path + ".tmp", path)

log("\n================ single-person erasure requests (mean per request)")
log(f"{'method':12}{'shards':>8}{'slices':>9}{'time (s)':>10}{'training (s)':>14}{'vs full retrain':>17}"
    f"{'scenes removed':>16}{'others faces lost':>19}")
for m, d in out["methods"].items():
    rs = d["requests"]
    secs = np.mean([r["seconds"] for r in rs])
    log(f"{m:12}{np.mean([len(r['shards_touched']) for r in rs]):>8.2f}"
        f"{np.mean([r['retrained_slices'] for r in rs]):>9.2f}{secs:>10.0f}"
        f"{np.mean([r.get('train_seconds', np.nan) for r in rs]):>14.0f}"
        f"{d['full_training_seconds'] / secs:>16.1f}x{np.mean([r['scenes_removed'] for r in rs]):>16.1f}"
        f"{np.mean([r['collateral_faces'] for r in rs]):>19.2f}")
json.dump(out, open(path, "w"), indent=1, default=float)
log("saved " + path)
