"""Cost of a single erasure request: a stream of one-person erasures on the saved seed-0
RVSA model of the main experiment, compared with full retraining. About 15-20 min.

  !python -u examples/celeba_request_cost.py \
      --main-dir "/content/drive/MyDrive/recert_runs/celeba_main"

Each request erases every photo of one randomly chosen person (a Data Principal's
erasure request). Requests are processed one after another on the same model, as a
deployed system would. For each: retrained slices, wall-clock seconds, auditor checks.
Reference: full RVSA retraining and full non-sharded retraining times from the main run.
Expected retrained fraction for one person (Proposition 4): (L + 1) / (2 L S).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from recert import DiffusionFill, RVSAPipeline, verify_transcript
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

ap = argparse.ArgumentParser()
ap.add_argument("--main-dir", default="/content/drive/MyDrive/recert_runs/celeba_main")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--requests", type=int, default=16)
ap.add_argument("--train-ids", type=int, default=80)
ap.add_argument("--rvsa-lr", type=float, default=3e-3, help="must equal the --rvsa-lr of the run in --main-dir")
args = ap.parse_args()

make_deterministic()
log = lambda m: print(m, flush=True)
trainer = TorchLoRATrainer(TorchLoRAConfig(  # MUST match the training run's lr for exactness
    backbone="dinov2_vits14", scene_key=None, num_scene_classes=1,
    num_identities=args.train_ids, rank=8, alpha=8.0, lr=args.rvsa_lr))
pre_path = os.path.join(args.main_dir, f"seed{args.seed}_pre.pkl")
seed_json = json.load(open(os.path.join(args.main_dir, f"seed{args.seed}.json")))
pipe = RVSAPipeline.load(pre_path, trainer, DiffusionFill(64))
S, L = pipe.cfg.num_shards, pipe.cfg.num_slices
total_slices = S * L

rng = np.random.default_rng(1234 + args.seed)
persons = sorted({r.subject for rec in pipe.records.values() for r in rec.regions})
stream = [str(p) for p in rng.choice(persons, size=min(args.requests, len(persons)), replace=False)]
rows = []
for n, person in enumerate(stream, 1):
    regions = [r.region_id for rec in pipe.records.values() for r in rec.regions if r.subject == person]
    before = pipe.stats["slices_trained"]
    t0 = time.time()
    t = pipe.delete(regions, batch_id=f"request-{n:03d}")
    secs = time.time() - t0
    ok = verify_transcript(t, pipe.log, pipe.key, S, served_model_hash=pipe.deployed_hash)["ALL"]
    retrained = pipe.stats["slices_trained"] - before
    rows.append({"person": person, "photos": len(regions), "shard": t.shards[0].component,
                 "restart_slice": t.shards[0].restart_slice, "retrained_slices": retrained,
                 "seconds": round(secs, 1), "audit_pass": ok, "transcript_kb": round(t.size_bytes() / 1024, 1)})
    log(f"request {n:2d}: {len(regions)} photos, shard {rows[-1]['shard']}, restart slice "
        f"{rows[-1]['restart_slice']}, retrained {retrained}/{total_slices} slices, {secs:.0f}s, audit {ok}")

full_rvsa = seed_json.get("train_seconds", float("nan"))
mono = seed_json.get("monolithic_v3", {}).get("all", {}).get("train_seconds", float("nan"))
frac = np.mean([r["retrained_slices"] for r in rows]) / total_slices
secs = np.mean([r["seconds"] for r in rows])
log("\n================ cost per single-person erasure request")
log(f"retrained fraction of all slices: mean {frac:.3f} (Proposition 4 predicts {(L + 1) / (2 * L * S):.3f})")
log(f"time per request: mean {secs:.0f}s, median {np.median([r['seconds'] for r in rows]):.0f}s")
log(f"full RVSA retraining: {full_rvsa:.0f}s  -> speed-up x{full_rvsa / secs:.1f}")
log(f"full non-sharded retraining: {mono:.0f}s -> speed-up x{mono / secs:.1f}")
log(f"auditor checks pass: {sum(r['audit_pass'] for r in rows)}/{len(rows)}; "
    f"transcript {np.mean([r['transcript_kb'] for r in rows]):.1f} KB per request")
out = os.path.join(args.main_dir, f"request_cost_seed{args.seed}.json")
json.dump({"rows": rows, "mean_fraction": frac, "mean_seconds": secs, "full_rvsa_seconds": full_rvsa,
           "full_nonsharded_seconds": mono}, open(out, "w"), indent=1)
log("saved " + out)
