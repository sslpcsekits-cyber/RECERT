"""IDD Lite road scenes with CelebA faces pasted in: the region-level benchmark (task T3).

Why paste faces: IDD Lite has no face annotations, and region-level forgetting must be
measured against ground truth. Pasting real faces of known identities gives exact
masks, a known person per region, and randomised inclusion within each person (half of
every person's photos are pasted into training scenes, half are held back).

Scenes are resized to img_size x img_size (labels with nearest-neighbour). Pixels under a
pasted face are set to 255 (ignore) in the segmentation label, so the segmentation task
never learns from face pixels and redacting a face changes no segmentation target.
Patch-level targets (grid x grid, majority class of each patch, 255 if no valid pixel)
are what the model trains on; validation mIoU is computed per pixel.

Expected IDD Lite layout (as distributed):
  idd20k_lite/leftImg8bit/{train,val}/<seq>/<name>_image.jpg
  idd20k_lite/gtFine/{train,val}/<seq>/<name>_label.png   (values 0-6, 255 = ignore)
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..regions import ImageRecord, Region, View
from .celeba import FACE_BOX, build_celeba

IDD_LITE_CLASSES = ["drivable", "non-drivable", "living things", "vehicles",
                    "roadside objects", "far objects", "sky"]


def _pairs(root: str, split: str) -> List[Tuple[str, str]]:
    imgs = sorted(glob.glob(os.path.join(root, "leftImg8bit", split, "*", "*_image.jpg")))
    if not imgs:
        raise FileNotFoundError(f"no *_image.jpg under {root}/leftImg8bit/{split}/*/")
    out = []
    for p in imgs:
        q = p.replace(os.sep + "leftImg8bit" + os.sep, os.sep + "gtFine" + os.sep).replace("_image.jpg", "_label.png")
        if not os.path.exists(q):
            near = sorted(glob.glob(os.path.join(os.path.dirname(q), "*")))[:5]
            raise FileNotFoundError(f"label for {p} not found at {q}; files there: {near}")
        out.append((p, q))
    return out


def _load_scene(img_path: str, lbl_path: str, size: int):
    from PIL import Image

    with Image.open(img_path) as im:
        img = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
    with Image.open(lbl_path) as lb:
        lbl = np.asarray(lb.resize((size, size), Image.NEAREST)).astype(np.uint8)
    if lbl.ndim == 3:
        lbl = lbl[..., 0]
    return img, lbl


def patch_targets(lbl: np.ndarray, grid: int, n_classes: int) -> np.ndarray:
    """Majority valid class per patch; 255 where a patch has no valid pixel."""
    p = lbl.shape[0] // grid
    blocks = lbl[: grid * p, : grid * p].reshape(grid, p, grid, p).transpose(0, 2, 1, 3).reshape(grid, grid, -1)
    out = np.full((grid, grid), 255, np.uint8)
    for i in range(grid):
        for j in range(grid):
            v = blocks[i, j]
            v = v[v < n_classes]
            if len(v):
                out[i, j] = np.bincount(v, minlength=n_classes).argmax()
    return out


def _face(celeba_path: str, px: int) -> np.ndarray:
    from PIL import Image

    x0, y0, x1, y1 = FACE_BOX
    with Image.open(celeba_path) as im:
        return np.asarray(im.convert("RGB").crop((x0, y0, x1, y1)).resize((px, px), Image.BILINEAR))


def probe_view(face: np.ndarray, size: int, label_key: str, label: int, rid: str, subject: str) -> View:
    """Scoring view for one face: the face on a blank canvas at its assigned size. Members
    and held-back photos are scored through exactly this construction (exchangeability);
    the identity path only sees the face crop."""
    px = face.shape[0]
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:px, :px] = face
    m = np.zeros((size, size), bool)
    m[:px, :px] = True
    return View(canvas, {label_key: label}, [Region(rid, subject, m, (label_key,))])


@dataclass
class IDDFaces:
    train: Dict[str, ImageRecord]          # composite training scenes (RVSA / SISA train on these)
    val: List[Tuple[np.ndarray, np.ndarray]]  # (image, pixel label) validation scenes, no faces
    member_faces: List[dict]               # {subject, path, px, rid, image_id}: pasted faces
    heldback_faces: List[dict]             # {subject, path, px}: never pasted, for the forgetting test
    id_index: Dict[str, int]
    n_classes: int = 7

    def summary(self) -> str:
        with_faces = sum(1 for r in self.train.values() if r.regions)
        return (f"{len(self.train)} training scenes ({with_faces} with faces), {len(self.val)} validation scenes; "
                f"{len(self.id_index)} persons, {len(self.member_faces)} pasted faces, "
                f"{len(self.heldback_faces)} held-back faces")


def build_idd_faces(
    idd_root: str,
    celeba_img_dir: str,
    identity_txt: str,
    partition_file: str,
    n_persons: int = 100,
    faces_per_person: int = 8,
    sizes=(42, 56, 70),
    max_faces_per_scene: int = 3,
    img_size: int = 224,
    grid: int = 16,
    seed: int = 0,
    max_train_scenes: int = None,
    coverage: float = None,
) -> IDDFaces:
    """coverage=None: faces of n_persons placed in random scenes (up to max_faces_per_scene).
    coverage=d: exactly round(d * scenes) scenes contain faces, 1 to max_faces_per_scene each,
    and n_persons is derived (faces / faces_per_person). Used for the density sweep."""
    rng = np.random.default_rng(seed)
    tr_pairs, va_pairs = _pairs(idd_root, "train"), _pairs(idd_root, "val")
    if max_train_scenes:
        tr_pairs = tr_pairs[:max_train_scenes]
    slots = None
    if coverage is not None:
        crng = np.random.default_rng([seed, 99])
        chosen = crng.choice(len(tr_pairs), size=int(round(coverage * len(tr_pairs))), replace=False)
        slots = [int(i) for i in chosen for _ in range(int(crng.integers(1, max_faces_per_scene + 1)))]
        crng.shuffle(slots)
        n_persons = int(np.ceil(len(slots) / faces_per_person))

    # label sanity check
    vals = set()
    for p, q in tr_pairs[:40]:
        vals |= set(np.unique(_load_scene(p, q, img_size)[1]).tolist())
    bad = {v for v in vals if not (0 <= v < 7 or v == 255)}
    if bad:
        raise ValueError(f"unexpected label values {sorted(bad)} (expected 0-6 and 255)")

    cel = build_celeba(celeba_img_dir, identity_txt, partition_file, n_train_ids=n_persons, n_heldout_ids=0,
                       imgs_per_id=2 * faces_per_person, val_per_id=0, seed=seed)
    id_index = cel.id_index
    members = [{"subject": r.regions[0].subject, "path": r.image.path} for r in cel.train.values()]
    held = [{"subject": r.regions[0].subject, "path": r.image.path,
             "px": int(rng.choice(sizes))} for r in cel.nonmembers_same_id.values()]

    scenes = []
    for p, q in tr_pairs:
        img, lbl = _load_scene(p, q, img_size)
        scenes.append({"id": "idd_" + os.path.basename(p).replace("_image.jpg", "") + "_" +
                       os.path.basename(os.path.dirname(p)), "img": img.copy(), "lbl": lbl.copy(),
                       "occ": np.zeros((img_size, img_size), bool), "regions": [], "labels": {}})
    order = rng.permutation(len(members))
    for n, mi in enumerate(order):
        f = members[mi]
        px = int(rng.choice(sizes))
        if slots is not None and n >= len(slots):
            break
        for _ in range(50):
            sc = scenes[slots[n]] if slots is not None else scenes[int(rng.integers(len(scenes)))]
            if len(sc["regions"]) >= max_faces_per_scene:
                continue
            y0, x0 = (int(v) for v in rng.integers(0, img_size - px + 1, size=2))
            m = np.zeros((img_size, img_size), bool)
            m[y0: y0 + px, x0: x0 + px] = True
            if (m & sc["occ"]).any():
                continue
            sc["occ"] |= m
            sc["img"][m] = _face(f["path"], px).reshape(-1, 3)
            sc["lbl"][m] = 255
            rid = f"{sc['id']}_f{len(sc['regions'])}"
            sc["labels"][f"id:{rid}"] = id_index[f["subject"]]
            sc["regions"].append(Region(rid, f["subject"], m, (f"id:{rid}",)))
            f.update({"px": px, "rid": rid, "image_id": sc["id"]})
            break
    members = [f for f in members if "rid" in f]  # a face that found no slot is simply not used

    train = {}
    for sc in scenes:
        labels = dict(sc["labels"])
        labels["seg_patch"] = patch_targets(sc["lbl"], grid, 7)
        train[sc["id"]] = ImageRecord(sc["id"], sc["img"], labels, sc["regions"])
    val = [_load_scene(p, q, img_size) for p, q in va_pairs]
    return IDDFaces(train, val, members, held, id_index)
