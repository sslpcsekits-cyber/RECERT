"""CelebA (aligned & cropped) -> RECERT records, with randomised inclusion.

Task T1 of the paper: face identity, where the sensitive region is the face and covers
most of the image (the image-level control). Every selected identity contributes K
images; for TRAINED identities a random half of them are training members and the
other half are kept out (same-identity non-members). HELD-OUT identities are never
trained. This gives the two reference populations the certificates need:

  members              trained on            -> what deletion must make forgettable
  nonmembers_same_id   person trained on, this image not
  heldout              person never trained on

Inputs (official CelebA files):
  img_align_celeba/   178 x 218 JPEGs
  identity_CelebA.txt "000001.jpg 2880"
  list_eval_partition.txt (or Kaggle's .csv) "000001.jpg 0"   0=train 1=val 2=test

CelebA is for non-commercial research use only (dataset terms of use).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..regions import ImageRecord, PathImage, Region

W0, H0 = 178, 218                  # aligned CelebA image size
FACE_BOX = (28, 55, 150, 195)      # approximate face box in aligned images (x0, y0, x1, y1)


def _read_pairs(path: str) -> Dict[str, int]:
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip().replace(",", " ")
            if not line or line.lower().startswith("image"):
                continue  # Kaggle CSV header
            name, val = line.split()[:2]
            out[name] = int(val)
    return out


def _face_mask(size: int) -> np.ndarray:
    x0, y0, x1, y1 = FACE_BOX
    m = np.zeros((size, size), dtype=bool)
    m[int(y0 * size / H0): int(np.ceil(y1 * size / H0)),
      int(x0 * size / W0): int(np.ceil(x1 * size / W0))] = True
    return m


@dataclass
class CelebASplit:
    train: Dict[str, ImageRecord]            # members only: this is what RVSA trains on
    nonmembers_same_id: Dict[str, ImageRecord]
    heldout: Dict[str, ImageRecord]
    id_index: Dict[str, int]                 # subject -> identity class (trained ids only)
    validation: Dict[str, ImageRecord] = None  # extra photos of trained ids: tuning only

    def summary(self) -> str:
        n = lambda d: len(d)
        return (f"{len(self.id_index)} trained identities, {n(self.train)} member images, "
                f"{n(self.nonmembers_same_id)} same-identity non-members, "
                f"{len({r.regions[0].subject for r in self.heldout.values()})} held-out identities "
                f"({n(self.heldout)} images)")


def build_celeba(
    img_dir: str,
    identity_txt: str,
    partition_file: str,
    n_train_ids: int = 80,
    n_heldout_ids: int = 40,
    imgs_per_id: int = 12,
    val_per_id: int = 4,
    member_frac: float = 0.5,
    img_size: int = 224,
    partition: int = 0,
    seed: int = 0,
    check_files: bool = True,
) -> CelebASplit:
    ident = _read_pairs(identity_txt)
    part = _read_pairs(partition_file)
    by_id: Dict[int, List[str]] = {}
    for name, pid in ident.items():
        if part.get(name) == partition:
            by_id.setdefault(pid, []).append(name)
    eligible = sorted(i for i, v in by_id.items() if len(v) >= imgs_per_id)
    need = n_train_ids + n_heldout_ids
    if len(eligible) < need:
        raise ValueError(f"only {len(eligible)} identities have >= {imgs_per_id} images")
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(eligible)[:need]
    train_ids, held_ids = chosen[:n_train_ids], chosen[n_train_ids:]
    mask = _face_mask(img_size)
    n_mem = int(round(member_frac * imgs_per_id))

    def record(name: str, pid: int, label: int) -> ImageRecord:
        path = os.path.join(img_dir, name)
        if check_files and not os.path.exists(path):
            raise FileNotFoundError(path)
        stem = os.path.splitext(name)[0]
        rid = f"celeba_{stem}_face"
        return ImageRecord(f"celeba_{stem}", PathImage(path, img_size), {f"id:{rid}": label},
                           [Region(rid, f"celeb{pid}", mask, (f"id:{rid}",))])

    train, nonmem, held, val, id_index = {}, {}, {}, {}, {}
    for idx, pid in enumerate(train_ids):
        id_index[f"celeb{pid}"] = idx
        perm = rng.permutation(sorted(by_id[pid]))  # one draw: same selection as before
        for n, name in enumerate(perm[:imgs_per_id]):
            rec = record(name, int(pid), idx)
            (train if n < n_mem else nonmem)[rec.image_id] = rec
        for name in perm[imgs_per_id: imgs_per_id + val_per_id]:  # never trained or tested on
            rec = record(name, int(pid), idx)
            val[rec.image_id] = rec
    for pid in held_ids:
        for name in rng.permutation(sorted(by_id[pid]))[:imgs_per_id]:
            rec = record(name, int(pid), -1)
            held[rec.image_id] = rec
    return CelebASplit(train, nonmem, held, id_index, val)
