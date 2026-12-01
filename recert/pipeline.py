"""Redaction-view sharded adapters: training, deletion, commitments (paper Sections 4.2-4.3).

Typical use:

    pipe = RVSAPipeline(records, trainer, DiffusionFill(), RVSAConfig(num_shards=8), shard_key)
    pipe.fit()
    transcript = pipe.delete(["face_0042", "plate_0913"])
    report = verify_transcript(transcript, pipe.log, shard_key, pipe.cfg.num_shards,
                               served_model_hash=pipe.deployed_hash)
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import merkle
from .manifest import (
    DeletionTranscript, LeafChange, LeafOpening, ShardTranscript, TransparencyLog,
    chain_init, chain_step, commit_view, fresh_salt, leaf_salt_from_key, model_commitment,
)
from .merkle import H
from .regions import ImageRecord, Redactor, View, make_view, redact_region_in_record
from .sharding import (CONTEXT, Plan, assign_slice_hints, build_plan, image_shard, record_slice,
                       shard_of, shard_regions, slice_of, slice_seed)
from .trainers.base import Trainer


@dataclass
class RVSAConfig:
    num_shards: int = 8              # S
    num_slices: int = 4              # L (shard adapters)
    context_slices: int = 1          # A0 is never retrained, so one slice is enough
    steps_per_slice: int = 50        # equal compute per slice (matches Proposition 4)
    context_steps_per_slice: int = 200
    batch_size: int = 16
    aggregation: str = "merged"      # "merged" | "ensemble"
    deterministic_salts: bool = False  # True only for tests / reproducible demos
    mode: str = "rvsa"               # "rvsa" | "sisa_image" (baseline: whole images, by image id)
    slicing: str = "subject"         # "subject": a person's records share a slice; "image"
    cache_views: bool = True
    check_invariants: bool = True    # assert Theorem 1 steps 1-2 at every deletion

    def spec(self) -> str:
        return (f"mode={self.mode};S={self.num_shards};L={self.num_slices};L0={self.context_slices};slicing={self.slicing};"
                f"steps={self.steps_per_slice};steps0={self.context_steps_per_slice};"
                f"bs={self.batch_size};agg={self.aggregation}")


class RVSAPipeline:
    def __init__(
        self,
        records: Dict[str, ImageRecord],
        trainer: Trainer,
        redactor: Redactor,
        cfg: RVSAConfig,
        shard_key: bytes,
        seed_key: Optional[bytes] = None,
        log: Optional[TransparencyLog] = None,
    ):
        self.records = records
        self.trainer = trainer
        self.redactor = redactor
        self.cfg = cfg
        self.key = shard_key                    # K: escrowed with the auditor
        self.seed_key = seed_key or shard_key   # seeds/order may use a separate key
        self.log = log or TransparencyLog()
        self.tombstones: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        self.leaf_state: Dict[Tuple[int, str], Tuple[str, bytes, int]] = {}  # flag, salt, version
        self.ckpt: Dict[Tuple[int, int], bytes] = {}
        self.openings: Dict[Tuple[int, int], List[LeafOpening]] = {}
        self.roots: Dict[Tuple[int, int], bytes] = {}
        self.chains: Dict[int, List[bytes]] = {}
        self.region_index: Dict[str, str] = {
            r.region_id: rec.image_id for rec in records.values() for r in rec.regions}
        self._view_cache: Dict[Tuple[int, str], Optional[View]] = {}
        self.stats = {"slices_trained": 0, "steps": 0, "train_seconds": 0.0}
        self.model = None
        self.deployed_hash = b""
        self.plan: Optional[Plan] = None
        self.log_index = -1

    # ------------------------------------------------------------------ helpers
    def components(self) -> List[int]:
        return [CONTEXT] + list(range(1, self.cfg.num_shards + 1))

    def L(self, k: int) -> int:
        return self.cfg.context_slices if k == CONTEXT else self.cfg.num_slices

    def shard(self, subject: str) -> int:
        return shard_of(self.key, subject, self.cfg.num_shards)

    def _replan(self) -> None:
        self.plan = build_plan(self.records, self.key, self.cfg.num_shards, self.cfg.num_slices,
                               self.cfg.context_slices, dict(self.tombstones), self.cfg.mode)

    def view(self, image_id: str, k: int) -> Optional[View]:
        ck = (k, image_id)
        if self.cfg.cache_views and ck in self._view_cache:
            return self._view_cache[ck]
        rec = self.records[image_id]
        if k == CONTEXT:
            v = make_view(rec, rec.regions, self.redactor)
        elif self.cfg.mode == "sisa_image":  # SISA: the whole image, every region visible
            v = make_view(rec, [], self.redactor) if image_shard(self.key, image_id, self.cfg.num_shards) == k else None
        elif k not in shard_regions(rec, self.key, self.cfg.num_shards):
            v = None
        else:
            hide = [r for r in rec.regions if self.shard(r.subject) != k]
            v = make_view(rec, hide, self.redactor)
        if self.cfg.cache_views:
            self._view_cache[ck] = v
        return v

    def _batches(self, k: int, j: int, seed: int) -> Iterator[List[View]]:
        ids = self.plan.cumulative(k, j)
        if not ids:
            return
        steps = self.cfg.context_steps_per_slice if k == CONTEXT else self.cfg.steps_per_slice
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            idx = rng.integers(0, len(ids), size=self.cfg.batch_size)
            yield [self.view(ids[i], k) for i in idx]

    def _salt(self, k: int, image_id: str, version: int) -> bytes:
        if self.cfg.deterministic_salts:
            return leaf_salt_from_key(self.seed_key, k, image_id, version)
        return fresh_salt()

    # ------------------------------------------------------------------ training
    def _train_component(self, k: int, from_slice: int) -> None:
        tr = self.trainer
        if from_slice == 1:
            state = tr.init_state(k, slice_seed(self.seed_key, k, 0))
            self.ckpt[(k, 0)] = tr.serialize(state)
        else:
            state = tr.deserialize(self.ckpt[(k, from_slice - 1)])
        ctx = None if k == CONTEXT else tr.deserialize(self.ckpt[(CONTEXT, self.L(CONTEXT))])
        for j in range(from_slice, self.L(k) + 1):
            seed = slice_seed(self.seed_key, k, j)
            t0 = time.time()
            state = tr.train_slice(state, self._batches(k, j, seed), ctx, seed)
            self.stats["train_seconds"] += time.time() - t0
            self.stats["slices_trained"] += 1
            self.stats["steps"] += (self.cfg.context_steps_per_slice if k == CONTEXT else self.cfg.steps_per_slice) if self.plan.cumulative(k, j) else 0
            self.ckpt[(k, j)] = tr.serialize(state)

    def _commit_component(self, k: int) -> None:
        chain = [chain_init(k, H(self.ckpt[(k, 0)]))]
        for j in range(1, self.L(k) + 1):
            ops = []
            for t, iid in enumerate(self.plan.manifest_order(k, j, self.key)):
                if (k, iid) not in self.leaf_state:
                    self.leaf_state[(k, iid)] = ("visible", self._salt(k, iid, 0), 0)
                flag, salt, _ = self.leaf_state[(k, iid)]
                v = None if flag == "dropped" else self.view(iid, k)
                ops.append(LeafOpening(k, j, t, iid, commit_view(v, salt).hex(), flag, salt.hex()))
            self.openings[(k, j)] = ops
            self.roots[(k, j)] = merkle.root([o.value() for o in ops])
            chain.append(chain_step(chain[-1], self.roots[(k, j)], H(self.ckpt[(k, j)]),
                                    slice_seed(self.seed_key, k, j)))
        self.chains[k] = chain

    def _aggregate(self) -> None:
        tr = self.trainer
        ctx = tr.deserialize(self.ckpt[(CONTEXT, self.L(CONTEXT))])
        shards = {k: tr.deserialize(self.ckpt[(k, self.cfg.num_slices)])
                  for k in range(1, self.cfg.num_shards + 1)}
        self.model = tr.aggregate(ctx, shards, self.cfg.aggregation)
        self.deployed_hash = H(tr.serialize_model(self.model))

    def _deploy(self, note: str) -> None:
        self._aggregate()
        self.log_index = self.log.append(self.commitment(), note)

    def spec(self) -> str:
        return f"{self.cfg.spec()}|redactor={self.redactor.spec()}|trainer={self.trainer.spec()}"

    def final_chains(self) -> Dict[int, bytes]:
        return {k: self.chains[k][-1] for k in self.components()}

    def commitment(self) -> bytes:
        return model_commitment(self.final_chains(), self.spec(), self.deployed_hash)

    def fit(self, save_path: Optional[str] = None) -> "RVSAPipeline":
        """Train every component not yet trained. With `save_path`, the pipeline is saved
        after each component, so a disconnected session can resume with
        RVSAPipeline.load(save_path, trainer, redactor).fit(save_path)."""
        if self.cfg.slicing == "subject" and self.cfg.mode == "rvsa":
            assign_slice_hints(self.records, self.key, self.cfg.num_shards, self.cfg.num_slices)
        elif self.cfg.slicing != "image":
            raise ValueError(self.cfg.slicing)
        self._replan()
        for k in self.components():  # context first: shards are trained on top of A0
            if k in self.chains:
                continue  # already trained (resumed run)
            self._train_component(k, 1)
            self._commit_component(k)
            if save_path:
                self.save(save_path)
        if self.log_index < 0:
            self._deploy("initial deployment")
        if save_path:
            self.save(save_path)
        return self

    # ------------------------------------------------------------------ persistence
    _STATE = ("records", "tombstones", "leaf_state", "ckpt", "openings", "roots", "chains",
              "region_index", "stats", "deployed_hash", "plan", "log", "log_index", "cfg",
              "key", "seed_key")

    def save(self, path: str) -> None:
        """Write the full provider state (atomic replace). It contains the shard key K
        and the training records: store it where you would store the data itself."""
        import os
        import pickle

        state = {k: getattr(self, k) for k in self._STATE}
        state["tombstones"] = dict(self.tombstones)
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, trainer: Trainer, redactor: Redactor) -> "RVSAPipeline":
        import pickle

        with open(path, "rb") as f:
            st = pickle.load(f)
        pipe = cls(st["records"], trainer, redactor, st["cfg"], st["key"], st["seed_key"], st["log"])
        for k in cls._STATE:
            setattr(pipe, k, st[k])
        pipe.tombstones = defaultdict(list, st["tombstones"])
        if pipe.log_index >= 0:
            pipe._aggregate()
            assert pipe.commitment().hex() == pipe.log.entries[pipe.log_index].commitment, \
                "loaded state does not match its logged commitment"
        return pipe

    # ------------------------------------------------------------------ deletion
    def _invariant_snapshot(self, image_id: str, skip: int) -> Dict[int, bytes]:
        """Commitments (empty salt) of every view of this image except shard `skip`."""
        out = {}
        for k in self.components():
            if k == skip:
                continue
            self._view_cache.pop((k, image_id), None)
            out[k] = commit_view(self.view(image_id, k), b"")
        return out

    def delete(self, region_ids: Sequence[str], batch_id: Optional[str] = None) -> DeletionTranscript:
        """Erase regions: redact in the training record, retrain only the affected shard
        slices, re-commit, re-deploy, and return the auditor transcript."""
        assert self.plan is not None, "call fit() first"
        old_chains = {k: v.hex() for k, v in self.final_chains().items()}
        old_deployed, old_log = self.deployed_hash.hex(), self.log_index

        # group requests per (shard, image): one leaf per (component, image)
        per_leaf: Dict[Tuple[int, str], List[Tuple[str, str]]] = defaultdict(list)
        for rid in region_ids:
            iid = self.region_index[rid]
            r = self.records[iid].region(rid)
            # SISA (image-level placement): the leaf is the image's own shard
            k = (image_shard(self.key, iid, self.cfg.num_shards) if self.cfg.mode == "sisa_image"
                 else self.shard(r.subject))
            per_leaf[(k, iid)].append((rid, r.subject))

        old_state = {}
        for (k, iid), regs in per_leaf.items():
            j = record_slice(self.records[iid], self.key, k, self.cfg.num_slices, self.cfg.context_slices)
            pos = [o.image_id for o in self.openings[(k, j)]].index(iid)
            old_state[(k, iid)] = (j, pos)
            before = self._invariant_snapshot(iid, k) if self.cfg.check_invariants else None
            for rid, _ in regs:
                redact_region_in_record(self.records[iid], rid)
                self.region_index.pop(rid)
            for c in self.components():
                self._view_cache.pop((c, iid), None)
            if before is not None:
                after = self._invariant_snapshot(iid, k)
                assert before == after, f"redaction convention violated for {iid}"
            still_in_shard = (self.cfg.mode == "sisa_image"  # redact-SISA keeps the scene
                              or k in shard_regions(self.records[iid], self.key, self.cfg.num_shards))
            flag = "redacted" if still_in_shard else "dropped"
            if not still_in_shard:
                self.tombstones[(k, j)].append(iid)
            _, _, ver = self.leaf_state[(k, iid)]
            self.leaf_state[(k, iid)] = (flag, self._salt(k, iid, ver + 1), ver + 1)

        self._replan()
        shard_ts: List[ShardTranscript] = []
        for k in sorted({k for k, _ in per_leaf}):
            L = self.cfg.num_slices
            old_roots = [self.roots[(k, j)].hex() for j in range(1, L + 1)]
            old_ckpts = [H(self.ckpt[(k, j)]).hex() for j in range(0, L + 1)]
            old_ops = {j: list(self.openings[(k, j)]) for j in range(1, L + 1)}
            items = sorted([(old_state[(k, i)], i) for kk, i in per_leaf if kk == k])
            j_min = min(js for (js, _), _ in items)

            self._train_component(k, j_min)
            self._commit_component(k)

            changes = []
            cur = {j: [o.value() for o in old_ops[j]] for j in old_ops}
            for (j, pos), iid in items:
                new_op = self.openings[(k, j)][pos]
                assert new_op.image_id == iid
                proof = merkle.prove(cur[j], pos)
                cur[j][pos] = new_op.value()
                assert merkle.prove(cur[j], pos) == proof  # siblings unchanged
                regs = per_leaf[(k, iid)]
                changes.append(LeafChange([r for r, _ in regs], [s for _, s in regs],
                                          old_ops[j][pos], new_op,
                                          [[h.hex(), left] for h, left in proof]))
            for j in cur:  # no other record of this shard changed
                assert merkle.root(cur[j]) == self.roots[(k, j)], "unexpected leaf change"
            shard_ts.append(ShardTranscript(
                k, j_min, [slice_seed(self.seed_key, k, j) for j in range(1, L + 1)],
                old_roots, [self.roots[(k, j)].hex() for j in range(1, L + 1)],
                old_ckpts, [H(self.ckpt[(k, j)]).hex() for j in range(0, L + 1)], changes))

        self._deploy(f"deletion batch {batch_id or ''}".strip())
        return DeletionTranscript(
            batch_id or f"batch-{self.log_index}", self.spec(), shard_ts, old_chains,
            {k: v.hex() for k, v in self.final_chains().items()},
            old_deployed, self.deployed_hash.hex(), old_log, self.log_index)

    def delete_images(self, image_ids: Sequence[str]) -> Dict[str, object]:
        """Image-level erasure (the SISA baseline): drop whole images from every component
        they appear in, and retrain each affected component from its earliest affected
        slice. If the context adapter is affected and actually trains, every shard is
        retrained too, because shards are trained on top of it. Returns cost statistics;
        image-level deletion is a baseline, so no auditor transcript is produced."""
        assert self.plan is not None, "call fit() first"
        restart: Dict[int, int] = {}
        for iid in image_ids:
            rec = self.records.pop(iid)
            for r in rec.regions:
                self.region_index.pop(r.region_id, None)
            for k in self.components():
                ids = self.plan.cumulative(k, self.L(k))
                if iid not in ids:
                    continue
                j = next(jj for jj in range(1, self.L(k) + 1) if iid in self.plan.records(k, jj))
                self.tombstones[(k, j)].append(iid)
                _, _, ver = self.leaf_state[(k, iid)]
                self.leaf_state[(k, iid)] = ("dropped", self._salt(k, iid, ver + 1), ver + 1)
                restart[k] = min(restart.get(k, j), j)
                self._view_cache.pop((k, iid), None)
        self._replan()
        before = self.stats["slices_trained"]
        if CONTEXT in restart and self.cfg.context_steps_per_slice > 0:
            self._train_component(CONTEXT, restart[CONTEXT])
            self._commit_component(CONTEXT)
            restart.update({k: 1 for k in range(1, self.cfg.num_shards + 1)})
        elif CONTEXT in restart:
            self._commit_component(CONTEXT)  # nothing to retrain; record the tombstones
        for k in sorted(c for c in restart if c != CONTEXT):
            self._train_component(k, restart[k])
            self._commit_component(k)
        self._deploy(f"image-level deletion of {len(image_ids)} images")
        return {"images": len(image_ids), "retrained_slices": self.stats["slices_trained"] - before,
                "shards_touched": sorted(c for c in restart if c != CONTEXT)}

    # ------------------------------------------------------------------ audit support
    def reexecute(self, k: int, from_slice: int, restart_ckpt: bytes) -> List[str]:
        """Spot re-execution: recompute shard k's checkpoints from a supplied restart
        checkpoint. Returns hashes of checkpoints from_slice..L, to compare with the
        transcript's new_ckpt_hashes. Run it on the auditor's side in a confidential
        environment with deterministic kernels."""
        tr = self.trainer
        state = tr.deserialize(restart_ckpt)
        ctx = tr.deserialize(self.ckpt[(CONTEXT, self.L(CONTEXT))])
        out = []
        for j in range(from_slice, self.L(k) + 1):
            seed = slice_seed(self.seed_key, k, j)
            state = tr.train_slice(state, self._batches(k, j, seed), ctx, seed)
            out.append(H(tr.serialize(state)).hex())
        return out

    def state_hashes(self) -> Dict[int, str]:
        """Final checkpoint hash per component (for exactness tests)."""
        return {k: H(self.ckpt[(k, self.L(k))]).hex() for k in self.components()}
