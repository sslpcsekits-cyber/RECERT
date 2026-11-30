"""Images, sensitive regions and the redaction operator rho (paper Section 3.1, Section 5).

Redaction convention (Section 5): every view of an image is produced by ONE joint call
to the redactor on the union of (permanently deleted masks) and (masks the view hides).
The fill function only ever receives pixels outside that union: masked pixels are
zeroed before the fill is called, so the fill cannot depend on what it replaces.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np

ImageSource = Union[np.ndarray, str, Callable[[], np.ndarray]]


@dataclass(eq=False)
class Region:
    """A sensitive region r = (m_r, s_r, a_r)."""

    region_id: str
    subject: str                      # data-subject pseudonym s_r (drives shard assignment)
    mask: np.ndarray                  # bool array, H x W
    derived_labels: Sequence[str] = ()  # keys in ImageRecord.labels derived from this region

    def __post_init__(self) -> None:
        self.mask = np.asarray(self.mask, dtype=bool)


@dataclass(eq=False)
class ImageRecord:
    image_id: str
    image: ImageSource                # HxWxC uint8/float array, a file path, or a loader
    labels: Dict[str, object]         # task annotations; region-derived ones are listed on the Region
    regions: List[Region] = field(default_factory=list)
    deleted_masks: List[np.ndarray] = field(default_factory=list)  # Delta_x
    # shard -> slice number, fixed at ingestion (see sharding.assign_slice_hints).
    # Stored as plain integers: no subject identifier survives in the hint.
    slice_hint: Dict[int, int] = field(default_factory=dict)

    def load(self) -> np.ndarray:
        src = self.image
        if isinstance(src, np.ndarray):
            return src
        if callable(src):
            return np.asarray(src())
        from PIL import Image  # lazy: only needed for path-based datasets

        return np.asarray(Image.open(src).convert("RGB"))

    def region(self, region_id: str) -> Region:
        for r in self.regions:
            if r.region_id == region_id:
                return r
        raise KeyError(f"{region_id} not in image {self.image_id}")


class PathImage:
    """Picklable lazy loader: reads an image file and resizes it to a square. Use it
    instead of a closure so pipelines can be saved and resumed."""

    def __init__(self, path: str, size: int):
        self.path, self.size = path, size

    def __call__(self) -> np.ndarray:
        from PIL import Image

        with Image.open(self.path) as im:
            return np.asarray(im.convert("RGB").resize((self.size, self.size), Image.BILINEAR))


# --------------------------------------------------------------------------- redactors


class Redactor:
    """Base redaction operator. Subclasses implement `fill(visible, mask)`."""

    name = "base"

    def fill(self, visible: np.ndarray, mask: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return image.copy()
        m = mask[..., None] if image.ndim == 3 else mask
        visible = np.where(m, 0, image)  # the fill never sees the original masked pixels
        filled = self.fill(visible.astype(np.float64), mask)
        out = np.where(m, filled, image.astype(np.float64))
        if np.issubdtype(image.dtype, np.integer):
            out = np.clip(np.rint(out), 0, np.iinfo(image.dtype).max)
        return out.astype(image.dtype)

    def spec(self) -> str:
        return self.name


class MeanFill(Redactor):
    """Replace the masked area with the per-channel mean of the unmasked pixels."""

    name = "mean-fill"

    def fill(self, visible, mask):
        keep = ~mask
        if visible.ndim == 3:
            mean = visible[keep].mean(axis=0) if keep.any() else np.zeros(visible.shape[-1])
            return np.broadcast_to(mean, visible.shape)
        return np.full(visible.shape, visible[keep].mean() if keep.any() else 0.0)


class DiffusionFill(Redactor):
    """Harmonic in-fill: iterate 4-neighbour averaging inside the mask, boundary from
    unmasked pixels. A cheap stand-in for inpainting that cannot read masked content."""

    name = "diffusion-fill"

    def __init__(self, iters: int = 64):
        self.iters = iters

    def spec(self) -> str:
        return f"{self.name}:{self.iters}"

    def fill(self, visible, mask):
        x = MeanFill().fill(visible, mask).copy()
        x = np.where(mask[..., None] if visible.ndim == 3 else mask, x, visible)
        m = mask[..., None] if visible.ndim == 3 else mask
        pad = ((1, 1), (1, 1)) + ((0, 0),) * (visible.ndim - 2)
        for _ in range(self.iters):
            p = np.pad(x, pad, mode="edge")
            avg = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4.0
            x = np.where(m, avg, x)
        return x


class CallableInpainter(Redactor):
    """Wrap any inpainting model `f(visible_image, mask) -> image`. The wrapper guarantees
    the model is handed an image whose masked pixels are already zeroed."""

    def __init__(self, fn: Callable[[np.ndarray, np.ndarray], np.ndarray], name: str):
        self.fn, self.name = fn, name

    def fill(self, visible, mask):
        return np.asarray(self.fn(visible, mask), dtype=np.float64)


# --------------------------------------------------------------------------- views


@dataclass
class View:
    image: np.ndarray
    labels: Dict[str, object]
    visible_regions: List[Region]


def union_mask(shape_hw, masks: Sequence[np.ndarray]) -> np.ndarray:
    out = np.zeros(shape_hw, dtype=bool)
    for m in masks:
        out |= m
    return out


def make_view(rec: ImageRecord, hide: Sequence[Region], redactor: Redactor) -> View:
    """One joint redaction call on Delta_x U (masks of `hide`)."""
    img = rec.load()
    hidden_ids = {r.region_id for r in hide}
    mask = union_mask(img.shape[:2], list(rec.deleted_masks) + [r.mask for r in hide])
    dropped = {k for r in hide for k in r.derived_labels}
    labels = {k: v for k, v in rec.labels.items() if k not in dropped}
    visible = [r for r in rec.regions if r.region_id not in hidden_ids]
    return View(redactor(img, mask), labels, visible)


def redact_region_in_record(rec: ImageRecord, region_id: str) -> ImageRecord:
    """D (-) r for one image: move m_r into Delta_x, drop r and its derived labels.

    This is the *definition* of the counterfactual dataset; both the deletion procedure
    and the from-scratch reference in the tests go through it."""
    r = rec.region(region_id)
    rec.deleted_masks.append(r.mask.copy())
    rec.regions = [q for q in rec.regions if q.region_id != region_id]
    for k in r.derived_labels:
        rec.labels.pop(k, None)
    return rec


def clone_records(records: Dict[str, ImageRecord]) -> Dict[str, ImageRecord]:
    return {k: copy.deepcopy(v) for k, v in records.items()}
