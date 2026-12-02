"""Forgetting certificates on road scenes (IDD Lite + pasted faces): exact region-level
erasure vs approximate baselines, one batch of erased persons per seed. About 25-35 min
per seed on a T4 at 90% face density.

  !python -u examples/idd_certify.py --coverage 0.9 --seeds 0

Per seed: build the benchmark (same construction and seed as idd_region.py), train RVSA
and snapshot it, then erase --erase-per-shard persons from every shard in ONE batch with:
  exact     RVSA delete (redact + retrain affected slices), auditor checks
  noop      dishonest provider
  neggrad   NegGrad+ on the affected shard adapters (identity + segmentation losses)
  salun     SalUn on the affected shard adapters
A numeric suffix sets the step budget per affected shard (neggrad130 = 130 steps).

Membership is randomised within each person: of a person's photos, those pasted into
training scenes are members, the rest are held back. Attacks: conf and margin on the face
crop (no LiRA: shadow scene models would cost a full training each). Certificates as in
Section 4.4: fail-to-detect (power before + no detection after) and equivalence (upper
bound on within-person AUC < margin). Validation mIoU is recorded for every method.
Results are saved per method; a disconnected seed resumes from its saved snapshot.
"""
import argparse
import json
import os
import re
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from recert import DiffusionFill, RVSAConfig, RVSAPipeline, clone_records, verify_transcript
from recert.baselines import apply_baseline
from recert.certify import attack_scores, evaluate, issue
from recert.datasets.idd_faces import _face, build_idd_faces, probe_view
from recert.regions import View
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

ap = argparse.ArgumentParser()
ap.add_argument("--idd-root", default="/content/idd/idd20k_lite")
ap.add_argument("--img-dir", default="/content/celeba/img_align_celeba")
ap.add_argument("--anno-dir", default="/content/drive/MyDrive/datasets/celeba")
ap.add_argument("--save-dir", default="/content/drive/MyDrive/recert_runs/idd_certify")
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--coverage", type=float, default=0.9)
ap.add_argument("--persons", type=int, default=100)
ap.add_argument("--faces-per-person", type=int, default=8)
ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--slices", type=int, default=4)
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--ctx-steps", type=int, default=240)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--erase-per-shard", type=int, default=13)
ap.add_argument("--baseline-steps", type=int, default=60)
ap.add_argument("--alpha", type=float, default=0.05)
ap.add_argument("--margin", type=float, default=0.60)
ap.add_argument("--methods", nargs="+", default=["exact", "noop", "neggrad", "salun"])
args = ap.parse_args()

make_deterministic()
args.save_dir = os.path.join(args.save_dir, f"cov{args.coverage:g}")
os.makedirs(args.save_dir, exist_ok=True)
log = lambda m: print(m, flush=True)
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")
S, L = args.shards, args.slices


def jdump(obj, path):
    json.dump(obj, open(path + ".tmp", "w"), indent=1, default=float)
    os.replace(path + ".tmp", path)


def miou(trainer, model, val, n_classes=7):
    conf = np.zeros((n_classes, n_classes), np.int64)
    for i in range(0, len(val), 16):
        chunk = val[i: i + 16]
        pred = trainer.predict_seg(model, [View(img, {}, []) for img, _ in chunk])
        for (_, lbl), p in zip(chunk, pred):
            ok = lbl < n_classes
            conf += np.bincount(lbl[ok].astype(np.int64) * n_classes + p[ok], minlength=n_classes ** 2
                                ).reshape(n_classes, n_classes)
    inter = np.diag(conf)
    union = conf.sum(0) + conf.sum(1) - inter
    return float(np.nanmean(np.where(union > 0, inter / np.maximum(union, 1), np.nan)))


def run_seed(seed):
    path = os.path.join(args.save_dir, f"seed{seed}.json")
    res = json.load(open(path)) if os.path.exists(path) else {"seed": seed, "methods": {}}
    if all(m in res["methods"] for m in args.methods):
        log(f"seed {seed}: done earlier")
        return res
    data = build_idd_faces(args.idd_root, args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                           n_persons=args.persons, faces_per_person=args.faces_per_person, seed=seed,
                           coverage=args.coverage)
    log(f"seed {seed}: {data.summary()}")
    res["data"] = data.summary()
    trainer = TorchLoRATrainer(TorchLoRAConfig(
        backbone="dinov2_vits14", scene_key=None, num_scene_classes=1, num_identities=len(data.id_index),
        rank=8, alpha=8.0, lr=args.lr, seg_classes=7))
    key = np.random.default_rng(20_000 + seed).bytes(32)  # same key as idd_region.py
    cfg = RVSAConfig(num_shards=S, num_slices=L, steps_per_slice=args.steps, context_slices=1,
                     context_steps_per_slice=args.ctx_steps, batch_size=16, aggregation="ensemble",
                     mode="rvsa", slicing="subject", check_invariants=False)
    pre_path = os.path.join(args.save_dir, f"seed{seed}_pre.pkl")
    t0 = time.time()
    if os.path.exists(pre_path):
        pre = RVSAPipeline.load(pre_path, trainer, DiffusionFill(64)).fit(pre_path)
    else:
        pre = RVSAPipeline(clone_records(data.train), trainer, DiffusionFill(64), cfg, key).fit(pre_path)
    log(f"seed {seed}: RVSA model ready ({time.time() - t0:.0f}s)")

    # the erased batch: --erase-per-shard random persons from every shard
    rng = np.random.default_rng(seed + 7)
    persons = sorted({f["subject"] for f in data.member_faces})
    erased = []
    for k in range(1, S + 1):
        mine = [s for s in persons if pre.shard(s) == k]
        erased += [str(x) for x in rng.choice(mine, size=min(args.erase_per_shard, len(mine)), replace=False)]
    res["erased"] = erased
    es = set(erased)
    mem = [(f["subject"], _face(f["path"], f["px"])) for f in data.member_faces if f["subject"] in es]
    held = [(f["subject"], _face(f["path"], f["px"])) for f in data.heldback_faces if f["subject"] in es]
    mem_o = [(f["subject"], _face(f["path"], f["px"])) for f in data.member_faces if f["subject"] not in es]
    held_o = [(f["subject"], _face(f["path"], f["px"])) for f in data.heldback_faces if f["subject"] not in es]

    def scores(model, faces):
        out, acc = {}, []
        for i in range(0, len(faces), 32):
            chunk = faces[i: i + 32]
            views = [probe_view(face, 224, "id:probe", data.id_index[s], "probe", s) for s, face in chunk]
            P = trainer.predict(model, views)[1]
            true = np.array([data.id_index[s] for s, _ in chunk])
            sc = attack_scores(P, true)
            acc += list(P.argmax(1) == true)
            for j, (s, _) in enumerate(chunk):
                for a in ("conf", "margin"):
                    out.setdefault(s, {}).setdefault(a, []).append(float(sc[a][j]))
        return {s: {a: np.array(v) for a, v in d.items()} for s, d in out.items()}, float(np.mean(acc))

    def report(model, before=None):
        m, _ = scores(model, mem)
        h, _ = scores(model, held)
        subs = sorted(set(m) & set(h))
        rep = evaluate({s: m[s] for s in subs}, {s: h[s] for s in subs}, args.alpha, margin=args.margin)
        if before is not None:
            rep = issue(before, rep)
        _, util = scores(model, held_o)
        return rep, {"wauc_erased": rep.within_person_auc, "auc_upper": rep.auc_upper, "batch_p": rep.batch_p,
                     "batch_reject": rep.batch_reject, "n_persons": len(rep.persons),
                     "id_utility_not_erased": util, "miou": miou(trainer, model, data.val)}

    before_rep, before = report(pre.model)
    res["before"] = before
    log(f"seed {seed}: BEFORE  batch p {before['batch_p']}  AUC erased "
        f"{ {a: v[0] for a, v in before['wauc_erased'].items()} }  utility {before['id_utility_not_erased']:.3f}  "
        f"mIoU {before['miou']:.3f}  ({len(erased)} persons in the batch)")
    regions = [r.region_id for rec in pre.records.values() for r in rec.regions if r.subject in es]

    for meth in args.methods:
        if meth in res["methods"]:
            continue
        pipe = RVSAPipeline.load(pre_path, trainer, DiffusionFill(64))
        pipe.cfg.check_invariants = False
        t0 = time.time()
        if meth == "exact":
            t = pipe.delete(regions, batch_id=f"seed{seed}")
            model = pipe.model
            extra = {"audit_pass": verify_transcript(t, pipe.log, key, S, served_model_hash=pipe.deployed_hash)["ALL"],
                     "restart_slices": [s.restart_slice for s in t.shards]}
        else:
            base, steps = re.fullmatch(r"([a-z_]+?)(\d*)", meth).groups()
            model, info = apply_baseline(pipe, base, erased, int(steps) if steps else args.baseline_steps, seed)
            extra = {"steps_per_shard": info["steps_per_shard"]}
        secs = round(time.time() - t0)
        rep, d = report(model, before_rep)
        d.update({"issued": rep.issued, "equivalence_issued": rep.equivalence_issued, "seconds": secs, **extra})
        res["methods"][meth] = d
        jdump(res, path)
        log(f"seed {seed}: {meth:11} certified={d['issued']!s:5} equivalence={d['equivalence_issued']!s:5} "
            f"AUC erased { {a: v[0] for a, v in d['wauc_erased'].items()} } upper {d['auc_upper']} "
            f"utility {d['id_utility_not_erased']:.3f} mIoU {d['miou']:.3f} ({secs}s)")
    return res


all_res = [run_seed(s) for s in args.seeds]
log(f"\n================ IDD certificates, {len(all_res)} seed(s), coverage {args.coverage:g}")
log(f"{'method':12}{'certified':>10}{'equivalence':>12}{'AUC conf':>10}{'max upper':>11}{'utility':>9}{'mIoU':>8}")
for meth in args.methods:
    rs = [r["methods"][meth] for r in all_res if meth in r["methods"]]
    if rs:
        log(f"{meth:12}{sum(x['issued'] for x in rs):>8}/{len(rs)}{sum(x['equivalence_issued'] for x in rs):>10}/{len(rs)}"
            f"{np.mean([x['wauc_erased']['conf'][0] for x in rs]):>10.3f}"
            f"{np.mean([max(x['auc_upper'].values()) for x in rs]):>11.3f}"
            f"{np.mean([x['id_utility_not_erased'] for x in rs]):>9.3f}{np.mean([x['miou'] for x in rs]):>8.3f}")
log("saved to " + args.save_dir)
