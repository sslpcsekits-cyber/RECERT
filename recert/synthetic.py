"""Procedural scenes with pasted synthetic identities ("canaries").

Each scene has a class (background texture) that is lawful context, plus 0-3 identity
patches, each belonging to a synthetic subject with its own fixed pattern. No real
person appears. Used by the tests and the Colab smoke test; real benchmarks
(CelebA / CCPD / IDD) load through recert.data instead."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .regions import ImageRecord, Region


def make_dataset(
    n_images: int = 120,
    size: int = 16,
    n_classes: int = 3,
    n_subjects: int = 24,
    patch: int = 5,
    max_regions: int = 3,
    seed: int = 0,
) -> Tuple[Dict[str, ImageRecord], Dict[str, int]]:
    rng = np.random.default_rng(seed)
    class_tex = rng.integers(0, 256, size=(n_classes, size, size, 3))
    subj_pat = rng.integers(0, 256, size=(n_subjects, patch, patch, 3))
    subjects = {f"subj{s:03d}": s for s in range(n_subjects)}
    records: Dict[str, ImageRecord] = {}
    for i in range(n_images):
        c = int(rng.integers(n_classes))
        img = np.clip(class_tex[c] + rng.normal(0, 20, size=(size, size, 3)), 0, 255).astype(np.uint8)
        regions, labels = [], {"scene": c}
        for q in range(int(rng.integers(0, max_regions + 1))):
            s = int(rng.integers(n_subjects))
            y0, x0 = rng.integers(0, size - patch + 1, size=2)
            mask = np.zeros((size, size), dtype=bool)
            mask[y0: y0 + patch, x0: x0 + patch] = True
            img[mask] = subj_pat[s].reshape(-1, 3)
            rid = f"img{i:04d}_r{q}"
            labels[f"id:{rid}"] = s
            regions.append(Region(rid, f"subj{s:03d}", mask, (f"id:{rid}",)))
        records[f"img{i:04d}"] = ImageRecord(f"img{i:04d}", img, labels, regions)
    return records, subjects


# --------------------------------------------------------------------------- grid canaries

PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                    [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230]])


def _render(code: np.ndarray, px: int, rng, jitter: float, noise: float,
            corrupt: float = 0.0, n_colours: int = 4) -> np.ndarray:
    """One appearance of a subject: its colour grid with a fraction `corrupt` of cells
    re-drawn at random (occlusion / appearance change), random 90-degree rotation,
    per-channel lighting gain and sensor noise. `corrupt` is the main difficulty knob."""
    g = code.shape[0]
    cell = px // g
    code = code.copy()
    hit = rng.random(code.shape) < corrupt
    code[hit] = rng.integers(0, n_colours, size=int(hit.sum()))
    code = np.rot90(code, int(rng.integers(4)))
    img = np.repeat(np.repeat(PALETTE[code].astype(np.float64), cell, 0), cell, 1)
    img = img * (1 + rng.uniform(-jitter, jitter, size=3)) + rng.normal(0, noise, img.shape)
    if rng.random() < 0.5:
        img = img[:, ::-1]  # mirror: a mild pose change
    return np.clip(img, 0, 255)


def make_canary_benchmark(
    n_images: int = 240,
    n_reference_images: int = 80,
    size: int = 224,
    n_classes: int = 4,
    n_subjects: int = 40,
    n_holdout_subjects: int = 16,
    grid: int = 4,
    n_colours: int = 4,
    sizes=(48, 56, 64),
    jitter: float = 0.3,
    noise: float = 25.0,
    corrupt: float = 0.35,
    max_regions: int = 3,
    seed: int = 0,
):
    """Training scenes with subjects subj000.. and a separate reference set with
    held-out subjects hold000.. that are never trained on (randomised-inclusion
    reference set, paper Section 4.5). Returns (train_records, reference_records)."""
    rng = np.random.default_rng(seed)
    total = n_subjects + n_holdout_subjects
    codes, seen = [], set()
    while len(codes) < total:
        c = rng.integers(0, n_colours, size=(grid, grid))
        if c.tobytes() not in seen:
            seen.add(c.tobytes())
            codes.append(c)
    smooth = np.linspace(0, 1, size)
    bases = rng.integers(40, 216, size=(n_classes, 2, 3))

    def scene(c):
        grad = np.outer(smooth, np.ones(size))[..., None]
        img = bases[c, 0] * (1 - grad) + bases[c, 1] * grad
        return img + rng.normal(0, 6, size=(size, size, 3))

    def build(prefix, n, subj_names, subj_offset):
        out: Dict[str, ImageRecord] = {}
        for i in range(n):
            c = int(rng.integers(n_classes))
            img = scene(c)
            occupied = np.zeros((size, size), dtype=bool)
            regions, labels = [], {"scene": c}
            for q in range(int(rng.integers(1, max_regions + 1))):
                s = int(rng.integers(len(subj_names)))
                px = int(rng.choice(sizes))
                for _ in range(30):  # non-overlapping placement
                    y0, x0 = rng.integers(0, size - px + 1, size=2)
                    m = np.zeros((size, size), dtype=bool)
                    m[y0: y0 + px, x0: x0 + px] = True
                    if not (m & occupied).any():
                        break
                else:
                    continue
                occupied |= m
                img[m] = _render(codes[subj_offset + s], px, rng, jitter, noise, corrupt, n_colours).reshape(-1, 3)
                rid = f"{prefix}{i:04d}_r{q}"
                labels[f"id:{rid}"] = s if subj_offset == 0 else -1
                regions.append(Region(rid, subj_names[s], m, (f"id:{rid}",)))
            iid = f"{prefix}{i:04d}"
            out[iid] = ImageRecord(iid, np.clip(img, 0, 255).astype(np.uint8), labels, regions)
        return out

    train = build("img", n_images, [f"subj{s:03d}" for s in range(n_subjects)], 0)
    ref = build("ref", n_reference_images, [f"hold{s:03d}" for s in range(n_holdout_subjects)], n_subjects)
    return train, ref
