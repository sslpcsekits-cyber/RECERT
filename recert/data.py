"""Load real datasets into ImageRecords from a JSONL manifest.

One JSON object per line:

  {"image_id": "idd_000123",
   "path": "/content/idd/leftImg8bit/train/0/000123_leftImg8bit.png",
   "labels": {"scene": 2, "id:idd_000123_f0": 17},
   "regions": [{"region_id": "idd_000123_f0", "subject": "pseudo-8f3a",
                "bbox": [x0, y0, x1, y1]            # or "polygon": [[x, y], ...]
                "derived_labels": ["id:idd_000123_f0"]}]}

Write one converter per benchmark (CelebA identities, CCPD plate boxes, IDD + detector
output + canaries) that emits this format; the pipeline never needs to know which.
Images and masks are resized to a square `img_size` at load time.
"""
from __future__ import annotations

import json
from typing import Dict, Optional

import numpy as np

from .regions import ImageRecord, PathImage, Region


def _mask(spec: dict, w: int, h: int, size: int) -> np.ndarray:
    from PIL import Image, ImageDraw

    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)
    sx, sy = size / w, size / h
    if "bbox" in spec:
        x0, y0, x1, y1 = spec["bbox"]
        d.rectangle([x0 * sx, y0 * sy, x1 * sx - 1, y1 * sy - 1], fill=1)
    elif "polygon" in spec:
        d.polygon([(x * sx, y * sy) for x, y in spec["polygon"]], fill=1)
    else:
        raise ValueError("region needs 'bbox' or 'polygon'")
    return np.asarray(m, dtype=bool)


def load_jsonl(path: str, img_size: int = 224, limit: Optional[int] = None,
               preload: bool = False) -> Dict[str, ImageRecord]:
    """preload=True keeps uint8 arrays in RAM (fast; ~150 KB per 224px image)."""
    from PIL import Image

    records: Dict[str, ImageRecord] = {}
    with open(path) as f:
        for n, line in enumerate(f):
            if limit is not None and n >= limit:
                break
            o = json.loads(line)
            with Image.open(o["path"]) as im:
                w, h = im.size
            regions = [Region(r["region_id"], r["subject"], _mask(r, w, h, img_size),
                              tuple(r.get("derived_labels", ()))) for r in o.get("regions", [])]
            src = PathImage(o["path"], img_size)
            records[o["image_id"]] = ImageRecord(o["image_id"], src() if preload else src,
                                                 dict(o["labels"]), regions)
    return records
