"""Qualitative figures for the paper (no training needed for Fig. A; Fig. B uses the
snapshot saved by idd_certify.py). About 1 min for Fig. A, about 12 min for Fig. B.

  !python -u examples/make_figures.py                 # Fig. A: what each party sees
  !python -u examples/make_figures.py --with-seg      # also Fig. B: segmentation before/after

Fig. A, one real training scene from the IDD Lite benchmark with two pasted faces from
different shards (persons A and B):
  (a) the training record, faces outlined by shard
  (b) the context adapter's view: every face redacted
  (c) person A's shard view: only A's face visible, B's redacted
  (d) after A's erasure under RVSA: A's face redacted in the record, B and the scene kept
  (e) after A's erasure under image-level SISA: the whole scene is deleted, B's face too

Faces are pixelated in the figure by default (--no-pixelate to disable): CelebA's terms
restrict reproducing its images, and a privacy paper should not print identifiable faces.
Redacted areas are shown exactly as the training views contain them.

Fig. B (--with-seg): a validation scene, its ground truth, and RVSA's segmentation before
and after erasing the 52-person batch of idd_certify.py seed 0 (needs its saved snapshot).
"""
import argparse
import copy
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from recert import DiffusionFill, RVSAConfig, RVSAPipeline
from recert.datasets.idd_faces import build_idd_faces
from recert.regions import View, make_view, redact_region_in_record
from recert.sharding import CONTEXT

ap = argparse.ArgumentParser()
ap.add_argument("--idd-root", default="/content/idd/idd20k_lite")
ap.add_argument("--img-dir", default="/content/celeba/img_align_celeba")
ap.add_argument("--anno-dir", default="/content/drive/MyDrive/datasets/celeba")
ap.add_argument("--out-dir", default="/content/drive/MyDrive/recert_runs/figures")
ap.add_argument("--certify-dir", default="/content/drive/MyDrive/recert_runs/idd_certify/cov0.9")
ap.add_argument("--coverage", type=float, default=0.9)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--faces-per-person", type=int, default=8)
ap.add_argument("--pick", type=int, default=0, help="which candidate scene to use (try 1, 2, ... for another)")
ap.add_argument("--no-pixelate", action="store_true")
ap.add_argument("--with-seg", action="store_true")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
log = lambda m: print(m, flush=True)
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")

data = build_idd_faces(args.idd_root, args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                       n_persons=100, faces_per_person=args.faces_per_person, seed=args.seed, coverage=args.coverage)
log(data.summary())
S = 4
key = np.random.default_rng(20_000 + args.seed).bytes(32)  # same key as idd_region.py / idd_certify.py
cfg = RVSAConfig(num_shards=S, num_slices=4, mode="rvsa", slicing="subject", check_invariants=False)
red = DiffusionFill(64)
pipe = RVSAPipeline(data.train, None, red, cfg, key)  # views only, no training

# candidate scenes: exactly two faces, of two persons in different shards, both reasonably large
cands = []
for iid, rec in sorted(data.train.items()):
    if len(rec.regions) == 2:
        a, b = rec.regions
        if a.subject != b.subject and pipe.shard(a.subject) != pipe.shard(b.subject):
            cands.append((-min(a.mask.sum(), b.mask.sum()), iid))
cands.sort()
iid = cands[args.pick][1]
rec = data.train[iid]
A, B = rec.regions
kA, kB = pipe.shard(A.subject), pipe.shard(B.subject)
log(f"scene {iid}: person A = {A.subject} (shard {kA}), person B = {B.subject} (shard {kB}); "
    f"{len(cands)} candidate scenes")

SHARD_COL = {1: "#1f77b4", 2: "#d62728", 3: "#2ca02c", 4: "#9467bd"}


def bbox(mask):
    ys, xs = np.where(mask)
    return xs.min(), ys.min(), xs.max(), ys.max()


def pixelate(img, regions, block=7):
    out = img.copy()
    if args.no_pixelate:
        return out
    for r in regions:
        x0, y0, x1, y1 = bbox(r.mask)
        patch = out[y0:y1 + 1, x0:x1 + 1]
        h, w = patch.shape[:2]
        for yy in range(0, h, block):
            for xx in range(0, w, block):
                cell = patch[yy:yy + block, xx:xx + block]
                cell[...] = cell.reshape(-1, cell.shape[-1]).mean(0)
        m = r.mask[y0:y1 + 1, x0:x1 + 1]
        out[y0:y1 + 1, x0:x1 + 1] = np.where(m[..., None], patch, img[y0:y1 + 1, x0:x1 + 1])
    return out


def show(ax, img, title, boxes=(), dim=False):
    img = blur_people(img, rec)
    ax.imshow(img if not dim else (img * 0.35 + 255 * 0.65).astype(np.uint8))
    for r, label, ls in boxes:
        x0, y0, x1, y1 = bbox(r.mask)
        k = pipe.shard(r.subject)
        ax.add_patch(Rectangle((x0 - 1.5, y0 - 1.5), x1 - x0 + 3, y1 - y0 + 3, fill=False,
                               edgecolor=SHARD_COL[k], linewidth=1.8, linestyle=ls))
        if label:
            below = y0 < 18  # no room above the box: write the label under it
            ax.text(x0, (y1 + 4) if below else (y0 - 4), label, color=SHARD_COL[k], fontsize=7,
                    fontweight="bold", va="top" if below else "bottom",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


def blur_people(img, rec):
    """Blur IDD 'living things' (pedestrians, riders) for publication, from the patch labels;
    the pasted faces are handled separately (pixelated)."""
    if args.no_pixelate or "seg_patch" not in rec.labels:
        return img
    from scipy import ndimage
    g = np.asarray(rec.labels["seg_patch"]).reshape(int(np.sqrt(np.size(rec.labels["seg_patch"]))), -1)
    cell = img.shape[0] // g.shape[0]
    m = ndimage.binary_dilation(g == 2, iterations=1).repeat(cell, 0).repeat(cell, 1)
    for r in rec.regions:
        m &= ~r.mask
    soft = np.stack([ndimage.gaussian_filter(img[..., c].astype(float), 6) for c in range(3)], -1)
    return np.where(m[..., None], soft, img).astype(img.dtype)


orig = rec.load()
ctx = pipe.view(iid, CONTEXT).image
shardA = pipe.view(iid, kA)
rec_after = copy.deepcopy(rec)
redact_region_in_record(rec_after, A.region_id)
after_img = make_view(rec_after, [], red).image

fig, axs = plt.subplots(1, 5, figsize=(12.5, 3.3))
show(axs[0], pixelate(orig, [A, B]), "(a) training record",
     [(A, f"A (shard {kA})", "-"), (B, f"B (shard {kB})", "-")])
show(axs[1], ctx, "(b) context adapter's view:\nall faces redacted",
     [(A, "", ":"), (B, "", ":")])
show(axs[2], pixelate(shardA.image, [A]), f"(c) shard {kA}'s view:\nonly A visible",
     [(A, "A", "-"), (B, "", ":")])
show(axs[3], pixelate(after_img, [B]), "(d) after A's erasure, RVSA:\nA redacted; B and scene kept",
     [(A, "", ":"), (B, "B", "-")])
show(axs[4], pixelate(orig, [A, B]), "(e) after A's erasure, SISA:\nwhole scene deleted, B's face too", dim=True)
axs[4].plot([0, orig.shape[1] - 1], [0, orig.shape[0] - 1], color="#555555", linewidth=1.2)
axs[4].plot([0, orig.shape[1] - 1], [orig.shape[0] - 1, 0], color="#555555", linewidth=1.2)
note = "faces pixelated for publication; " if not args.no_pixelate else ""
fig.text(0.01, 0.01, f"IDD Lite scene with CelebA faces pasted at exact masks ({note}"
         f"dotted outline = redacted region). Colours: shard of each person.", fontsize=7, color="#444444")
fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.08, wspace=0.06)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(args.out_dir, f"fig_views.{ext}"), dpi=300)
log("saved " + os.path.join(args.out_dir, "fig_views.png"))

# ---------------------------------------------------------------- Fig. B: segmentation
if args.with_seg:
    from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic
    import json
    make_deterministic()
    trainer = TorchLoRATrainer(TorchLoRAConfig(
        backbone="dinov2_vits14", scene_key=None, num_scene_classes=1, num_identities=len(data.id_index),
        rank=8, alpha=8.0, lr=1e-3, seg_classes=7))
    pre_path = os.path.join(args.certify_dir, f"seed{args.seed}_pre.pkl")
    res = json.load(open(os.path.join(args.certify_dir, f"seed{args.seed}.json")))
    pre = RVSAPipeline.load(pre_path, trainer, red)
    vi = int(np.argmax([len(np.unique(l[l < 7])) for _, l in data.val]))  # a scene with many classes
    img, lbl = data.val[vi]
    before = trainer.predict_seg(pre.model, [View(img, {}, [])])[0]
    es = set(res["erased"])
    regions = [r.region_id for rc in pre.records.values() for r in rc.regions if r.subject in es]
    pre.cfg.check_invariants = False
    pre.delete(regions, batch_id="figure")
    after_seg = trainer.predict_seg(pre.model, [View(img, {}, [])])[0]
    cmap = plt.get_cmap("tab10", 8)
    lab = np.where(lbl < 7, lbl, 7)
    shown = img
    if not args.no_pixelate:  # blur vehicles (licence plates) and persons for publication
        from scipy import ndimage
        m = ndimage.binary_dilation(np.isin(lbl, [2, 3]), iterations=8)
        soft = np.stack([ndimage.gaussian_filter(img[..., c].astype(float), 6) for c in range(3)], -1)
        shown = np.where(m[..., None], soft, img).astype(img.dtype)
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.6))
    for ax, im, t in zip(axs, [shown, lab, before, after_seg],
                         ["(a) validation scene", "(b) ground truth",
                          "(c) RVSA before erasure", f"(d) RVSA after erasing {len(es)} persons"]):
        ax.imshow(im if im.ndim == 3 else im, cmap=None if im.ndim == 3 else cmap, vmin=0, vmax=7,
                  interpolation="nearest")
        ax.set_title(t, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    from matplotlib.patches import Patch
    from recert.datasets.idd_faces import IDD_LITE_CLASSES
    fig.legend(handles=[Patch(color=cmap(i), label=c) for i, c in enumerate(IDD_LITE_CLASSES)],
               loc="lower center", ncol=7, fontsize=9, frameon=False)
    agree = float((before == after_seg).mean())
    log(f"validation mIoU {res['before']['miou']:.3f} before, {res['methods']['exact']['miou']:.3f} after")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.04)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out_dir, f"fig_segmentation.{ext}"), dpi=300)
    log(f"saved fig_segmentation.png (pixel agreement {agree:.1%})")
