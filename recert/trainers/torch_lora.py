"""RVSA trainer for a frozen DINOv2 backbone with LoRA on the q and v projections.

Tasks
  * scene classification from [CLS, mean patch] tokens (label key `scene_key`)
  * semantic segmentation (optional, seg_classes > 0): a linear head on patch tokens,
    trained against patch-level targets (label key `seg_key`, a grid x grid uint8 map,
    255 = ignore). Loss at patch level keeps backward deterministic (no upsampling).
  * region re-identification: patch tokens pooled under each *visible* region's mask,
    classified into identities (label key `id:<region_id>`). This is the memorisation
    risk we audit; the context adapter never sees an identity, by construction.

Determinism (needed for bitwise exactness and spot re-execution)
  * set CUBLAS_WORKSPACE_CONFIG=:4096:8 BEFORE importing torch (see make_deterministic)
  * fp32, backbone in eval mode (no dropout / drop-path), num_workers=0
  * batches come from the pipeline (seeded numpy); this trainer only seeds init
  * fresh AdamW per slice (optimizer state is not carried across checkpoints)
On a different GPU model or driver, results can differ in the last bits; spot
re-execution must use the same hardware and software stack as the provider.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..regions import View
from .numpy_ref import pack_arrays, unpack_arrays


def make_deterministic() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


@dataclass
class TorchLoRAConfig:
    backbone: str = "dinov2_vits14"   # paper setting: dinov2_vitb14 (needs more memory)
    img_size: int = 224                # multiple of 14
    rank: int = 16
    alpha: float = 16.0
    lr: float = 1e-3
    weight_decay: float = 0.0
    num_scene_classes: int = 10
    num_identities: int = 0            # 0 disables the re-identification head
    id_loss_weight: float = 1.0
    region_crop: int = 112             # region re-id runs on resized crops (multiple of 14)
    seg_classes: int = 0               # > 0 enables the segmentation head
    seg_key: str = "seg_patch"         # label key: (grid x grid) uint8 targets, 255 = ignore
    seg_loss_weight: float = 1.0
    scene_key: Optional[str] = "scene"   # None: no scene task (e.g. CelebA, region ~ image)
    device: str = "cuda"


class _LoRAQKV:
    """Replaces block.attn.qkv's forward: out = W x + [dq, 0, dv], summing every
    adapter set currently active with its scale."""

    def __init__(self, base, layer: int, owner: "TorchLoRATrainer"):
        self.base, self.layer, self.owner = base, layer, owner

    def __call__(self, x):
        import torch

        out = self.base(x)
        dim = out.shape[-1] // 3
        dq = dv = 0
        for tensors, scale in self.owner._active:
            aq, bq = tensors[f"l{self.layer}.qA"], tensors[f"l{self.layer}.qB"]
            av, bv = tensors[f"l{self.layer}.vA"], tensors[f"l{self.layer}.vB"]
            dq = dq + scale * ((x @ aq.T) @ bq.T)
            dv = dv + scale * ((x @ av.T) @ bv.T)
        if isinstance(dq, int):
            return out
        zeros = torch.zeros_like(out[..., dim: 2 * dim])
        return out + torch.cat([dq, zeros, dv], dim=-1)


class TorchLoRATrainer:
    def __init__(self, cfg: TorchLoRAConfig):
        import torch

        self.cfg = cfg
        self.torch = torch
        self.dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.backbone = torch.hub.load("facebookresearch/dinov2", cfg.backbone).to(self.dev).eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.dim = self.backbone.embed_dim
        self.n_layers = len(self.backbone.blocks)
        self.patch = self.backbone.patch_size
        assert cfg.img_size % self.patch == 0
        self.grid = cfg.img_size // self.patch
        self._active: List[Tuple[Dict[str, "torch.Tensor"], float]] = []
        for i, blk in enumerate(self.backbone.blocks):
            blk.attn.qkv.forward = _LoRAQKV(blk.attn.qkv.forward, i, self)
        self.scale = cfg.alpha / cfg.rank

    # -------------------------------------------------------------- state
    def _names(self) -> List[str]:
        n = []
        for i in range(self.n_layers):
            n += [f"l{i}.qA", f"l{i}.qB", f"l{i}.vA", f"l{i}.vB"]
        n += ["scene.W", "scene.b"]
        if self.cfg.num_identities:
            n += ["id.W", "id.b"]
        return n

    def init_state(self, component: int, seed: int):
        g = np.random.default_rng(seed)
        r, d = self.cfg.rank, self.dim
        st = {}
        for i in range(self.n_layers):
            for p in ("q", "v"):  # LoRA init: A random, B zero -> adapter starts as identity
                st[f"l{i}.{p}A"] = g.normal(0, 1 / np.sqrt(d), size=(r, d)).astype(np.float32)
                st[f"l{i}.{p}B"] = np.zeros((d, r), np.float32)
        st["scene.W"] = np.zeros((self.cfg.num_scene_classes, 2 * d), np.float32)
        st["scene.b"] = np.zeros(self.cfg.num_scene_classes, np.float32)
        if self.cfg.num_identities:
            st["id.W"] = np.zeros((self.cfg.num_identities, d), np.float32)
            st["id.b"] = np.zeros(self.cfg.num_identities, np.float32)
        if self.cfg.seg_classes:
            st["seg.W"] = np.zeros((self.cfg.seg_classes, d), np.float32)
            st["seg.b"] = np.zeros(self.cfg.seg_classes, np.float32)
        return st

    def serialize(self, state) -> bytes:
        return pack_arrays({k: np.asarray(v, np.float32) for k, v in state.items()})

    def deserialize(self, blob: bytes):
        return unpack_arrays(blob)

    def _to_dev(self, st, grad: bool):
        t = self.torch
        return {k: t.tensor(v, device=self.dev, requires_grad=grad) for k, v in st.items()}

    # -------------------------------------------------------------- data
    def _images(self, views: List[View]):
        x = np.stack([v.image for v in views]).astype(np.float32) / 255.0
        assert x.shape[1] == x.shape[2] == self.cfg.img_size, "resize records to img_size first (recert.data)"
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return self.torch.tensor(x.transpose(0, 3, 1, 2), dtype=self.torch.float32, device=self.dev)

    def _patch_weights(self, mask: np.ndarray) -> np.ndarray:
        g, p = self.grid, self.patch
        cov = mask.reshape(g, p, g, p).mean(axis=(1, 3)).reshape(-1)
        s = cov.sum()
        return cov / s if s > 0 else cov

    def _crops(self, items):
        """items: [(image uint8 HxWx3, bool mask)] -> normalised crop tensor. Each crop is
        the region's bounding box resized on the CPU with PIL (deterministic)."""
        from PIL import Image

        c = self.cfg.region_crop
        out = []
        for img, m in items:
            ys, xs = np.where(m)
            crop = Image.fromarray(img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1])
            out.append(np.asarray(crop.resize((c, c), Image.BILINEAR), dtype=np.float32) / 255.0)
        x = (np.stack(out) - IMAGENET_MEAN) / IMAGENET_STD
        return self.torch.tensor(x.transpose(0, 3, 1, 2), dtype=self.torch.float32, device=self.dev)

    def _forward(self, views, sets, heads):
        """sets: [(lora tensors, scale)], heads: summed head tensors.
        Scene: full image, [CLS, mean patch]. Identity: CLS of each region crop, with the
        same adapters active (detect -> crop -> recognise, as face/plate systems do)."""
        t = self.torch
        self._active = [(s, sc * self.scale) for s, sc in sets]
        try:
            feats = self.backbone.forward_features(self._images(views))
            cls, patches = feats["x_norm_clstoken"], feats["x_norm_patchtokens"]
            z_scene = t.cat([cls, patches.mean(1)], -1) @ heads["scene.W"].T + heads["scene.b"]
            self._last_seg = (patches @ heads["seg.W"].T + heads["seg.b"]) if self.cfg.seg_classes else None
            id_logits, id_targets, items = [], [], []
            if self.cfg.num_identities:
                for v in views:
                    for r in v.visible_regions:
                        key = f"id:{r.region_id}"
                        if key in v.labels:
                            items.append((v.image, r.mask))
                            id_targets.append(int(v.labels[key]))
            if items:
                rc = self.backbone.forward_features(self._crops(items))["x_norm_clstoken"]
                z_id = rc @ heads["id.W"].T + heads["id.b"]
                id_logits = list(z_id)
        finally:
            self._active = []
        return z_scene, id_logits, id_targets

    @staticmethod
    def _sum_heads(*states):
        out = {}
        for st in states:
            for k, v in st.items():
                if k.startswith(("scene.", "id.", "seg.")):
                    out[k] = out[k] + v if k in out else v
        return out

    def _seg_loss(self, views):
        """Patch-level cross-entropy for the logits of the last _forward call (None if the
        task is off or every target in the batch is 'ignore')."""
        if not self.cfg.seg_classes:
            return None
        t = self.torch
        y = np.stack([np.asarray(v.labels[self.cfg.seg_key], dtype=np.int64).reshape(-1) for v in views])
        if (y == 255).all():
            return None
        z = self._last_seg
        return self.cfg.seg_loss_weight * t.nn.functional.cross_entropy(
            z.reshape(-1, z.shape[-1]), t.tensor(y.reshape(-1), device=self.dev), ignore_index=255)

    # -------------------------------------------------------------- training
    def train_slice(self, state, batches: Iterable[List[View]], context_state, seed: int):
        t = self.torch
        F = t.nn.functional
        t.manual_seed(seed)
        train = self._to_dev(state, grad=True)
        frozen = self._to_dev(context_state, grad=False) if context_state is not None else None
        opt = t.optim.AdamW(list(train.values()), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        for views in batches:
            sets = [(train, 1.0)] if frozen is None else [(frozen, 1.0), (train, 1.0)]
            heads = self._sum_heads(train) if frozen is None else self._sum_heads(frozen, train)
            z, id_logits, id_y = self._forward(views, sets, heads)
            loss = None
            if self.cfg.scene_key is not None:
                y = t.tensor([int(v.labels[self.cfg.scene_key]) for v in views], device=self.dev)
                loss = F.cross_entropy(z, y)
            if id_logits:
                l_id = self.cfg.id_loss_weight * F.cross_entropy(
                    t.stack(id_logits), t.tensor(id_y, device=self.dev))
                loss = l_id if loss is None else loss + l_id
            l_seg = self._seg_loss(views)
            if l_seg is not None:
                loss = l_seg if loss is None else loss + l_seg
            if loss is None:
                continue  # nothing to learn from this batch (e.g. context view on CelebA)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return {k: v.detach().cpu().numpy() for k, v in train.items()}

    def neggrad_plus(self, state, pairs, context_state, seed: int, forget_weight: float = 1.0):
        """NegGrad+ baseline: each step descends on the retain batch and ascends on the
        forget batch (identity + scene losses). pairs: iterable of (retain, forget)."""
        t = self.torch
        F = t.nn.functional
        t.manual_seed(seed)
        train = self._to_dev(state, grad=True)
        frozen = self._to_dev(context_state, grad=False) if context_state is not None else None
        opt = t.optim.AdamW(list(train.values()), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        def task_loss(views, sets, heads):
            z, idl, idy = self._forward(views, sets, heads)
            loss = None
            if self.cfg.scene_key is not None:
                y = t.tensor([int(v.labels[self.cfg.scene_key]) for v in views], device=self.dev)
                loss = F.cross_entropy(z, y)
            if idl:
                l = F.cross_entropy(t.stack(idl), t.tensor(idy, device=self.dev))
                loss = l if loss is None else loss + l
            ls = self._seg_loss(views)
            if ls is not None:
                loss = ls if loss is None else loss + ls
            return loss

        # ascent stops once the forget loss reaches chance level (cap), and gradients are
        # clipped: plain gradient ascent otherwise diverges and destroys the model
        cap = float(np.log(max(2, self.cfg.num_identities))) + 1.0
        params = list(train.values())
        for retain, forget in pairs:
            sets = [(train, 1.0)] if frozen is None else [(frozen, 1.0), (train, 1.0)]
            heads = self._sum_heads(train) if frozen is None else self._sum_heads(frozen, train)
            lr_, lf = task_loss(retain, sets, heads), task_loss(forget, sets, heads)
            loss = (lr_ if lr_ is not None else 0) - (
                forget_weight * t.clamp(lf, max=cap) if lf is not None else 0)
            if not t.is_tensor(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            t.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return {k: v.detach().cpu().numpy() for k, v in train.items()}

    def _id_logits(self, views, train, frozen):
        sets = [(train, 1.0)] if frozen is None else [(frozen, 1.0), (train, 1.0)]
        heads = self._sum_heads(train) if frozen is None else self._sum_heads(frozen, train)
        _, idl, idy = self._forward(views, sets, heads)
        if not idl:
            return None, None
        return self.torch.stack(idl), self.torch.tensor(idy, device=self.dev)

    def scrub(self, state, pairs, context_state, seed: int, max_steps: int, alpha: float = 1.0,
              gamma: float = 1.0, temperature: float = 4.0):
        """SCRUB (Kurmanji et al., NeurIPS 2023) on one shard adapter. The original adapter is
        the frozen teacher, the student starts from it. For the first `max_steps` pairs a
        max-step pushes the student AWAY from the teacher on the forget batch (KL ascent);
        every pair then has a min-step that keeps it CLOSE on the retain batch
        (alpha * KL + gamma * cross-entropy). Identity logits only (the CelebA task).
        As for NegGrad+, the ascent term is capped and gradients are clipped for stability."""
        t = self.torch
        F = t.nn.functional
        t.manual_seed(seed)
        train = self._to_dev(state, grad=True)
        teacher = self._to_dev(state, grad=False)
        frozen = self._to_dev(context_state, grad=False) if context_state is not None else None
        params = list(train.values())
        opt = t.optim.AdamW(params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        cap = float(np.log(max(2, self.cfg.num_identities))) + 1.0
        T = temperature

        def kl(views):
            s, y = self._id_logits(views, train, frozen)
            if s is None:
                return None, None, None
            with t.no_grad():
                q, _ = self._id_logits(views, teacher, frozen)
            d = F.kl_div(F.log_softmax(s / T, -1), F.softmax(q / T, -1), reduction="batchmean") * T * T
            return d, s, y

        for i, (retain, forget) in enumerate(pairs):
            if i < max_steps:
                d, _, _ = kl(forget)
                if d is not None:
                    opt.zero_grad(set_to_none=True)
                    (-t.clamp(d, max=cap)).backward()
                    t.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
            d, s, y = kl(retain)
            if d is not None:
                loss = alpha * d + gamma * F.cross_entropy(s, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                t.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
        return {k: v.detach().cpu().numpy() for k, v in train.items()}

    def salun(self, state, mask_batches, pairs, context_state, seed: int, sparsity: float = 0.5):
        """SalUn (Fan et al., ICLR 2024) on one shard adapter. (1) Weight saliency: the
        gradient of the forget loss over all forget photos; parameters whose |gradient| is
        in the top (1 - sparsity) share, over the whole adapter, form the mask. (2) Random
        labelling: each step trains on the retain batch with true labels and on the forget
        batch with random wrong labels, updating only masked parameters."""
        t = self.torch
        F = t.nn.functional
        t.manual_seed(seed)
        g = np.random.default_rng(seed)
        train = self._to_dev(state, grad=True)
        frozen = self._to_dev(context_state, grad=False) if context_state is not None else None
        params = list(train.values())
        for p in params:
            p.grad = None
        for views in mask_batches:
            s, y = self._id_logits(views, train, frozen)
            if s is not None:
                F.cross_entropy(s, y, reduction="sum").backward()
        # saliency over the parameters the forget loss actually reaches (unused heads such as
        # the scene head get no gradient and are frozen, as their mask would be empty anyway)
        used = [p.grad.abs() for p in params if p.grad is not None]
        flat = t.cat([q.reshape(-1) for q in used]).float()
        if flat.numel() > 1_000_000:
            flat = flat[t.randperm(flat.numel(), device=flat.device)[:1_000_000]]
        thr = t.quantile(flat, sparsity)
        masks = [(p.grad.abs() >= thr).float() if p.grad is not None else t.zeros_like(p) for p in params]
        for p in params:
            p.grad = None
        # no weight decay: decay would also move the parameters outside the mask
        opt = t.optim.AdamW(params, lr=self.cfg.lr, weight_decay=0.0)
        C = self.cfg.num_identities
        for retain, forget in pairs:
            loss = None
            s, y = self._id_logits(retain, train, frozen)
            if s is not None:
                loss = F.cross_entropy(s, y)
            s, y = self._id_logits(forget, train, frozen)
            if s is not None:
                yy = y.cpu().numpy()
                rnd = (yy + g.integers(1, C, size=len(yy))) % C  # uniform over the WRONG labels
                l2 = F.cross_entropy(s, t.tensor(rnd, device=self.dev))
                loss = l2 if loss is None else loss + l2
            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for p, m in zip(params, masks):
                if p.grad is not None:
                    p.grad.mul_(m)
            t.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return {k: v.detach().cpu().numpy() for k, v in train.items()}

    # -------------------------------------------------------------- Gamma
    def aggregate(self, ctx, shards: Dict[int, dict], mode: str):
        return {"mode": mode, "ctx": ctx, "shards": [shards[k] for k in sorted(shards)]}

    def serialize_model(self, model) -> bytes:
        return model["mode"].encode() + self.serialize(model["ctx"]) + b"".join(
            self.serialize(s) for s in model["shards"])

    def predict(self, model, views: List[View]):
        """Returns (scene probabilities, list of per-region identity probabilities)."""
        t = self.torch
        with t.no_grad():
            ctx = self._to_dev(model["ctx"], False)
            shards = [self._to_dev(s, False) for s in model["shards"]]
            S = len(shards)
            if model["mode"] == "merged":
                # merged adapters = context + mean of shard deltas (linear, so equal to
                # summing scaled LoRA paths); heads = h0 + mean of residuals
                sets = [(ctx, 1.0)] + [(s, 1.0 / S) for s in shards]
                heads = self._sum_heads(ctx)
                for k, v in self._sum_heads(*shards).items():
                    heads[k] = heads[k] + v / S
                members = [(sets, heads)]
            else:
                members = [([(ctx, 1.0), (s, 1.0)], self._sum_heads(ctx, s)) for s in shards]
            p_scene, p_id = 0, None
            for sets, heads in members:
                z, idl, _ = self._forward(views, sets, heads)
                p_scene = p_scene + t.softmax(z, -1) / len(members)
                if idl:
                    q = t.softmax(t.stack(idl), -1) / len(members)
                    p_id = q if p_id is None else p_id + q
            return p_scene.cpu().numpy(), (None if p_id is None else p_id.cpu().numpy())

    def predict_seg(self, model, views: List[View], out_hw=None):
        """Per-pixel class map (N, H, W): softmax of patch logits averaged over ensemble
        members, upsampled bilinearly to out_hw (default: image size). Inference only."""
        t = self.torch
        g = self.grid
        with t.no_grad():
            ctx = self._to_dev(model["ctx"], False)
            shards = [self._to_dev(s, False) for s in model["shards"]]
            S = len(shards)
            if model["mode"] == "merged":
                heads = self._sum_heads(ctx)
                for k, v in self._sum_heads(*shards).items():
                    heads[k] = heads[k] + v / S
                members = [([(ctx, 1.0)] + [(s, 1.0 / S) for s in shards], heads)]
            else:
                members = [([(ctx, 1.0), (s, 1.0)], self._sum_heads(ctx, s)) for s in shards]
            prob = 0
            for sets, heads in members:
                self._forward(views, sets, heads)
                prob = prob + t.softmax(self._last_seg, -1) / len(members)
            prob = prob.reshape(len(views), g, g, -1).permute(0, 3, 1, 2)
            hw = out_hw or (self.cfg.img_size, self.cfg.img_size)
            prob = t.nn.functional.interpolate(prob, size=hw, mode="bilinear", align_corners=False)
            return prob.argmax(1).cpu().numpy()

    def embed_regions(self, views: List[View], ctx_state=None, shard_state=None, batch: int = 32):
        """L2-normalised region embeddings: CLS token of the first visible region's crop,
        with adapters ctx (+ shard) active. ctx_state=None: frozen backbone."""
        t = self.torch
        sets = []
        if ctx_state is not None:
            sets.append((self._to_dev(ctx_state, False), 1.0))
        if shard_state is not None:
            sets.append((self._to_dev(shard_state, False), 1.0))
        out = []
        with t.no_grad():
            for i in range(0, len(views), batch):
                vb = views[i: i + batch]
                self._active = [(s, sc * self.scale) for s, sc in sets]
                try:
                    crops = self._crops([(v.image, v.visible_regions[0].mask) for v in vb])
                    out.append(self.backbone.forward_features(crops)["x_norm_clstoken"].cpu().numpy())
                finally:
                    self._active = []
        X = np.concatenate(out)
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    def spec(self) -> str:
        c = self.cfg
        return (f"torch-lora:{c.backbone};img={c.img_size};r={c.rank};a={c.alpha};lr={c.lr};"
                f"wd={c.weight_decay};C={c.num_scene_classes};ids={c.num_identities};crop={c.region_crop};"
                + (f"seg={c.seg_classes};" if c.seg_classes else "") + 
                f"torch={self.torch.__version__}")
