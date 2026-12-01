"""Region-level vs image-level erasure on Indian road scenes (IDD Lite + pasted faces).
The paper's central experiment (H2: context retention). About 70-80 min per seed on a T4.

  !python -u examples/idd_region.py --seeds 0

Both methods are EXACT (each equals retraining from scratch on its own counterfactual);
they differ only in the unit of deletion:
  rvsa   region-level: an erased person's faces are redacted, the scenes stay in training
  sisa   image-level (SISA, Bourtoule et al.): every scene containing the person is removed
  sisa_redact  SISA with image-level shards, but the person's faces are redacted in place
         (scene kept) and the image's shard is retrained from its slice: isolates the
         effect of subject-keyed sharding from that of redaction
A stream of erasure requests removes 25% of persons per round (4 rounds = everyone).
After every round: validation mIoU (scene context), identity accuracy for persons not yet
erased, within-person AUC for erased persons (forgetting) and for the others, the share
of training scenes still used, and the retraining cost.
Results are saved per seed; a disconnected seed restarts from the beginning.
"""
import argparse
import gc
import json
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from recert import DiffusionFill, RVSAConfig, RVSAPipeline, clone_records, verify_transcript
from recert.certify import attack_scores, within_person_auc
from recert.datasets.idd_faces import IDD_LITE_CLASSES, _face, build_idd_faces, probe_view
from recert.regions import View
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

ap = argparse.ArgumentParser()
ap.add_argument("--idd-root", default="/content/idd/idd20k_lite")
ap.add_argument("--img-dir", default="/content/celeba/img_align_celeba")
ap.add_argument("--anno-dir", default="/content/drive/MyDrive/datasets/celeba")
ap.add_argument("--save-dir", default="/content/drive/MyDrive/recert_runs/idd_region")
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--persons", type=int, default=100)
ap.add_argument("--faces-per-person", type=int, default=8)
ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--slices", type=int, default=4)
ap.add_argument("--steps", type=int, default=60, help="steps per shard slice (RVSA)")
ap.add_argument("--ctx-steps", type=int, default=240, help="steps for the RVSA context adapter")
ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--methods", nargs="+", default=["rvsa", "sisa"],
                help="any of: rvsa sisa sisa_redact")
ap.add_argument("--max-train-scenes", type=int, default=None)
ap.add_argument("--coverage", type=float, default=None,
                help="density sweep: fraction of scenes containing faces (persons derived); "
                     "results go to <save-dir>/cov<d>")
args = ap.parse_args()

make_deterministic()
if args.coverage is not None:
    args.save_dir = os.path.join(args.save_dir, f"cov{args.coverage:g}")
os.makedirs(args.save_dir, exist_ok=True)
log = lambda m: print(m, flush=True)
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")
S, L = args.shards, args.slices
total_steps = args.ctx_steps + S * L * args.steps  # SISA gets the same total


def cfg_for(method):
    if method == "rvsa":
        return RVSAConfig(num_shards=S, num_slices=L, steps_per_slice=args.steps, context_slices=1,
                          context_steps_per_slice=args.ctx_steps, batch_size=16, aggregation="ensemble",
                          mode="rvsa", slicing="subject")
    return RVSAConfig(num_shards=S, num_slices=L, steps_per_slice=total_steps // (S * L), context_slices=1,
                      context_steps_per_slice=0, batch_size=16, aggregation="ensemble",
                      mode="sisa_image", slicing="image")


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
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    return float(np.nanmean(iou)), [None if np.isnan(x) else round(float(x), 3) for x in iou]


def run_seed(seed):
    out_path = os.path.join(args.save_dir, f"seed{seed}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"seed": seed, "methods": {}}
    if all(m in res["methods"] for m in args.methods):
        log(f"seed {seed}: done earlier")
        return res
    t0 = time.time()
    data = build_idd_faces(args.idd_root, args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                           n_persons=args.persons, faces_per_person=args.faces_per_person, seed=seed,
                           max_train_scenes=args.max_train_scenes, coverage=args.coverage)
    log(f"seed {seed}: {data.summary()} ({time.time() - t0:.0f}s)")
    res["data"] = data.summary()
    trainer = TorchLoRATrainer(TorchLoRAConfig(
        backbone="dinov2_vits14", scene_key=None, num_scene_classes=1, num_identities=len(data.id_index),
        rank=8, alpha=8.0, lr=args.lr, seg_classes=7))
    key = np.random.default_rng(20_000 + seed).bytes(32)

    rng = np.random.default_rng(seed + 11)
    persons = [str(p) for p in rng.permutation(sorted(data.id_index))]
    per_round = int(np.ceil(len(persons) / args.rounds))
    rounds = [persons[r * per_round:(r + 1) * per_round] for r in range(args.rounds)]

    # probe faces (members: exactly the pasted photos; held-back: never pasted), same construction
    mem_faces = [(f["subject"], _face(f["path"], f["px"])) for f in data.member_faces]
    held_faces = [(f["subject"], _face(f["path"], f["px"])) for f in data.heldback_faces]

    def conf_by_person(model, faces):
        out = {}
        for i in range(0, len(faces), 32):
            chunk = faces[i: i + 32]
            views = [probe_view(face, 224, "id:probe", data.id_index[s], "probe", s) for s, face in chunk]
            P = trainer.predict(model, views)[1]
            true = np.array([data.id_index[s] for s, _ in chunk])
            sc = attack_scores(P, true)["conf"]
            acc = P.argmax(1) == true
            for (s, _), c, a in zip(chunk, sc, acc):
                out.setdefault(s, {"conf": [], "acc": []})
                out[s]["conf"].append(float(c))
                out[s]["acc"].append(bool(a))
        return out

    faces_of = {}
    for f in data.member_faces:
        faces_of[f["subject"]] = faces_of.get(f["subject"], 0) + 1

    def evaluate(pipe, erased):
        mi, per_class = miou(trainer, pipe.model, data.val)
        m, h = conf_by_person(pipe.model, mem_faces), conf_by_person(pipe.model, held_faces)
        keep = [s for s in m if s not in erased and s in h]
        gone = [s for s in m if s in erased and s in h]
        auc = lambda ss: within_person_auc({s: np.array(m[s]["conf"]) for s in ss},
                                           {s: np.array(h[s]["conf"]) for s in ss}) if ss else None
        util = float(np.mean([a for s in keep for a in h[s]["acc"]])) if keep else float("nan")
        kept_faces = sum(n for s, n in faces_of.items() if s not in erased)
        remaining = len(pipe.region_index)  # every remaining face belongs to a person not erased
        collateral = 1 - remaining / kept_faces if kept_faces else float("nan")
        return {"miou": mi, "iou_per_class": per_class, "id_utility_not_erased": util,
                "collateral_face_loss": collateral,
                "auc_erased": auc(gone), "auc_not_erased": auc(keep),
                "scenes_used": len(pipe.records), "scenes_total": len(data.train),
                "faces_remaining": len(pipe.region_index)}

    for method in args.methods:
        if method in res["methods"]:
            continue
        cfg = cfg_for(method)
        t0 = time.time()
        pipe = RVSAPipeline(clone_records(data.train), trainer, DiffusionFill(64), cfg, key).fit()
        train_s = round(time.time() - t0)
        rows = [{"round": 0, "persons_erased": 0, **evaluate(pipe, set())}]
        log(f"seed {seed} {method}: trained in {train_s}s | round 0: mIoU {rows[0]['miou']:.3f}, "
            f"id utility {rows[0]['id_utility_not_erased']:.3f}, AUC (memorisation) {rows[0]['auc_not_erased']}")
        erased = set()
        for r, batch in enumerate(rounds, 1):
            erased |= set(batch)
            before = pipe.stats["slices_trained"]
            t0 = time.time()
            extra = {}
            if method == "rvsa":
                regions = [rid for rid, iid in pipe.region_index.items()
                           if pipe.records[iid].region(rid).subject in set(batch)]
                t = pipe.delete(regions, batch_id=f"seed{seed}-round{r}")
                extra["audit_pass"] = verify_transcript(t, pipe.log, key, S, served_model_hash=pipe.deployed_hash)["ALL"]
            elif method == "sisa_redact":
                regions = [rid for rid, iid in pipe.region_index.items()
                           if pipe.records[iid].region(rid).subject in set(batch)]
                t = pipe.delete(regions, batch_id=f"seed{seed}-round{r}")
                extra["shards_touched"] = sorted(st.component for st in t.shards)
            else:
                imgs = sorted({iid for iid, rec in pipe.records.items()
                               if any(x.subject in set(batch) for x in rec.regions)})
                extra.update(pipe.delete_images(imgs))
            secs = round(time.time() - t0)
            row = {"round": r, "persons_erased": len(erased), "seconds": secs,
                   "retrained_slices": pipe.stats["slices_trained"] - before, **extra, **evaluate(pipe, erased)}
            rows.append(row)
            log(f"seed {seed} {method}: round {r} ({len(erased)}/{len(persons)} persons erased): "
                f"mIoU {row['miou']:.3f}, scenes used {row['scenes_used']}/{row['scenes_total']}, "
                f"id utility {row['id_utility_not_erased']:.3f}, AUC erased {row['auc_erased']}, "
                f"retrained {row['retrained_slices']} slices in {secs}s"
                + (f", audit {row['audit_pass']}" if method == "rvsa" else ""))
        res["methods"][method] = {"train_seconds": train_s, "rounds": rows}
        json.dump(res, open(out_path + ".tmp", "w"), indent=1, default=float)
        os.replace(out_path + ".tmp", out_path)
        del pipe
        gc.collect()
    return res


all_res = [run_seed(s) for s in args.seeds]

log("\n================ context retention under a stream of erasure requests (mean over seeds)")
log("collateral = share of NOT-erased persons' training faces that were deleted anyway; "
    "AUC others = memorisation of persons not erased (stays high if nothing collateral is lost)")
log(f"{'round':>5}{'persons erased':>16}{'method':>12}{'val mIoU':>10}{'scenes used':>13}"
    f"{'collateral':>12}{'AUC others':>12}{'AUC erased':>12}{'time (s)':>10}")
for r in range(args.rounds + 1):
    for m in args.methods:
        rows = [x["methods"][m]["rounds"][r] for x in all_res if m in x["methods"]]
        if not rows:
            continue
        ae = [x["auc_erased"][0] for x in rows if x["auc_erased"]]
        ao = [x["auc_not_erased"][0] for x in rows if x["auc_not_erased"]]
        col = [x["collateral_face_loss"] for x in rows
               if not np.isnan(x.get("collateral_face_loss", float("nan")))]
        f3 = lambda v: f"{np.mean(v):.3f}" if v else "-"
        log(f"{r:>5}{rows[0]['persons_erased']:>16}{m:>12}{np.mean([x['miou'] for x in rows]):>10.3f}"
            f"{np.mean([x['scenes_used'] / x['scenes_total'] for x in rows]):>12.0%}"
            f"{(f'{np.mean(col):.0%}' if col else '-'):>12}{f3(ao):>12}{f3(ae):>12}"
            f"{np.mean([x.get('seconds', 0) for x in rows]):>10.0f}")
json.dump(all_res, open(os.path.join(args.save_dir, "summary.json"), "w"), indent=1, default=float)
log("saved " + os.path.join(args.save_dir, "summary.json"))
