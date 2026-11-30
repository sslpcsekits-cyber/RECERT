"""A tiny, fully deterministic learner with the same structure as the real one:
frozen random-feature "backbone", low-rank adapters (context A0 + shard A_k), and a
linear head with shard residuals. Used to test Theorem 1 bit-for-bit without a GPU."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np

from ..regions import View


def pack_arrays(d: Dict[str, np.ndarray]) -> bytes:
    """Deterministic serialisation: sorted keys, dtype, shape, raw bytes."""
    out = [struct.pack(">I", len(d))]
    for k in sorted(d):
        a = np.ascontiguousarray(d[k])
        for s in (k, a.dtype.str, ",".join(map(str, a.shape))):
            b = s.encode()
            out.append(struct.pack(">I", len(b)) + b)
        raw = a.tobytes()
        out.append(struct.pack(">Q", len(raw)) + raw)
    return b"".join(out)


def unpack_arrays(blob: bytes) -> Dict[str, np.ndarray]:
    off = 0

    def take(n):
        nonlocal off
        b = blob[off: off + n]
        off += n
        return b

    (n,) = struct.unpack(">I", take(4))
    d = {}
    for _ in range(n):
        k, dt, shp = (take(struct.unpack(">I", take(4))[0]).decode() for _ in range(3))
        (ln,) = struct.unpack(">Q", take(8))
        shape = tuple(int(x) for x in shp.split(",")) if shp else ()
        d[k] = np.frombuffer(take(ln), dtype=np.dtype(dt)).reshape(shape).copy()
    return d


@dataclass
class NumpyRefTrainer:
    image_shape: tuple
    num_classes: int
    dim: int = 32
    rank: int = 4
    lr: float = 0.2
    label_key: str = "scene"

    def __post_init__(self):
        p = int(np.prod(self.image_shape))
        rng = np.random.default_rng(12345)  # the frozen "pretrained backbone"
        self.W_b = rng.normal(0, 1 / np.sqrt(p), size=(self.dim, p))

    # -------------------------------------------------------------- features
    def features(self, images: np.ndarray) -> np.ndarray:
        x = images.reshape(len(images), -1).astype(np.float64) / 255.0
        return np.tanh(x @ self.W_b.T)

    def init_state(self, component: int, seed: int):
        rng = np.random.default_rng(seed)
        return {
            "A": rng.normal(0, 1 / np.sqrt(self.dim), size=(self.rank, self.dim)),
            "B": np.zeros((self.dim, self.rank)),
            "H": np.zeros((self.num_classes, self.dim)),
            "b": np.zeros(self.num_classes),
        }

    def _step(self, st, f, y, frozen):
        n = len(f)
        u = f @ st["A"].T
        fp = f + u @ st["B"].T
        Wt, bt = st["H"].copy(), st["b"].copy()
        if frozen is not None:
            fp = fp + (f @ frozen["A"].T) @ frozen["B"].T
            Wt, bt = Wt + frozen["H"], bt + frozen["b"]
        z = fp @ Wt.T + bt
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        G = p
        G[np.arange(n), y] -= 1.0
        G /= n
        dH, db = G.T @ fp, G.sum(axis=0)
        dfp = G @ Wt
        dB = dfp.T @ u
        dA = (dfp @ st["B"]).T @ f
        for k, g in (("A", dA), ("B", dB), ("H", dH), ("b", db)):
            st[k] = st[k] - self.lr * g
        return st

    def train_slice(self, state, batches: Iterable[List[View]], context_state, seed):
        st = {k: v.copy() for k, v in state.items()}
        for batch in batches:
            imgs = np.stack([v.image for v in batch])
            y = np.array([int(v.labels[self.label_key]) for v in batch])
            st = self._step(st, self.features(imgs), y, context_state)
        return st

    def ce(self, st, f, y, frozen) -> float:
        fp = f + (f @ st["A"].T) @ st["B"].T
        W, b = st["H"], st["b"]
        if frozen is not None:
            fp = fp + (f @ frozen["A"].T) @ frozen["B"].T
            W, b = W + frozen["H"], b + frozen["b"]
        z = fp @ W.T + b
        z = z - z.max(axis=1, keepdims=True)
        return float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(axis=1))).mean())

    def neggrad_plus(self, state, pairs, context_state, seed, forget_weight: float = 1.0,
                     feats=None, labels=None):
        """Same capped rule as the torch trainer: no ascent once the forget loss is above
        chance level. `feats`/`labels` let subclasses choose inputs and targets."""
        feats = feats or (lambda views: self.features(np.stack([v.image for v in views])))
        labels = labels or (lambda views: np.array([int(v.labels[self.label_key]) for v in views]))
        cap = float(np.log(max(2, self.num_classes))) + 1.0
        st = {k: v.copy() for k, v in state.items()}
        lr = self.lr
        try:
            for retain, forget in pairs:
                for views, sign in ((retain, 1.0), (forget, -forget_weight)):
                    if not views:
                        continue
                    f, y = feats(views), labels(views)
                    if sign < 0 and self.ce(st, f, y, context_state) >= cap:
                        continue
                    self.lr = sign * lr
                    st = self._step(st, f, y, context_state)
        finally:
            self.lr = lr
        return st

    def serialize(self, state) -> bytes:
        return pack_arrays(state)

    def deserialize(self, blob: bytes):
        return unpack_arrays(blob)

    # -------------------------------------------------------------- Gamma
    def aggregate(self, ctx, shards: Dict[int, dict], mode: str):
        S = len(shards)
        D0 = ctx["B"] @ ctx["A"]
        if mode == "merged":
            D = D0 + sum(s["B"] @ s["A"] for s in shards.values()) / S
            H = ctx["H"] + sum(s["H"] for s in shards.values()) / S
            b = ctx["b"] + sum(s["b"] for s in shards.values()) / S
            return {"mode": "merged", "D": D, "H": H, "b": b}
        if mode == "ensemble":
            return {"mode": "ensemble", "members": [
                {"D": D0 + shards[k]["B"] @ shards[k]["A"], "H": ctx["H"] + shards[k]["H"],
                 "b": ctx["b"] + shards[k]["b"]} for k in sorted(shards)]}
        raise ValueError(mode)

    def serialize_model(self, model) -> bytes:
        if model["mode"] == "merged":
            return b"merged" + pack_arrays({k: model[k] for k in ("D", "H", "b")})
        return b"ensemble" + b"".join(pack_arrays(m) for m in model["members"])

    def predict_proba(self, model, images: np.ndarray) -> np.ndarray:
        f = self.features(images)
        members = [model] if model["mode"] == "merged" else model["members"]
        out = 0
        for m in members:
            z = (f + f @ m["D"].T) @ m["H"].T + m["b"]
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            out = out + p / p.sum(axis=1, keepdims=True)
        return out / len(members)

    def spec(self) -> str:
        return f"numpy-ref:d={self.dim};r={self.rank};lr={self.lr};C={self.num_classes}"
