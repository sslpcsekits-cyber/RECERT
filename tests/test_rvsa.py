"""Tests for the exact path. Run:  python -m pytest -q tests   (or: python tests/test_rvsa.py)

The central test is Theorem 1: delete-and-retrain must give bit-identical adapters and
deployed model to training from scratch on the redacted dataset D (-) r."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recert import (DiffusionFill, MeanFill, RVSAConfig, RVSAPipeline, clone_records,
                    redact_region_in_record, verify_transcript)
from recert import merkle
from recert.manifest import DeletionTranscript, LeafChange, LeafOpening, ShardTranscript
from recert.sharding import CONTEXT, assign_slice_hints, shard_of
from recert.synthetic import make_dataset
from recert.trainers import NumpyRefTrainer

KEY = b"test-shard-key-escrowed-with-auditor"


def setup(aggregation="merged", redactor=None, slicing="subject", **kw):
    recs, _ = make_dataset(n_images=120, seed=1)
    cfg = RVSAConfig(num_shards=4, num_slices=4, steps_per_slice=15, context_steps_per_slice=40,
                     batch_size=8, aggregation=aggregation, deterministic_salts=True,
                     slicing=slicing, **kw)
    if slicing == "subject":  # hints are part of the dataset record, fixed at ingestion
        assign_slice_hints(recs, KEY, cfg.num_shards, cfg.num_slices)
    tr = NumpyRefTrainer(image_shape=(16, 16, 3), num_classes=3)
    return recs, cfg, tr, (redactor or DiffusionFill(iters=16))


def pick_regions(recs, n=4, seed=0):
    rng = np.random.default_rng(seed)
    all_r = sorted(r.region_id for rec in recs.values() for r in rec.regions)
    return list(rng.choice(all_r, size=n, replace=False))


def from_scratch(recs, cfg, tr, red, deleted):
    ref = clone_records(recs)
    idx = {r.region_id: rec.image_id for rec in ref.values() for r in rec.regions}
    for rid in deleted:
        redact_region_in_record(ref[idx[rid]], rid)
    return RVSAPipeline(ref, tr, red, cfg, KEY).fit()


# ---------------------------------------------------------------------------- Theorem 1


def test_exactness_single_and_batched():
    for agg, slicing in (("merged", "subject"), ("ensemble", "subject"), ("merged", "image")):
        recs, cfg, tr, red = setup(agg, slicing=slicing)
        pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
        first, second = pick_regions(recs, 1, seed=3), pick_regions(recs, 6, seed=4)
        second = [r for r in second if r not in first]
        pipe.delete(first)
        pipe.delete(second)  # sequential batches, several regions, possibly same shard
        ref = from_scratch(recs, cfg, tr, red, first + second)
        assert pipe.state_hashes() == ref.state_hashes(), (agg, slicing)
        assert pipe.deployed_hash == ref.deployed_hash, (agg, slicing)


def test_exactness_whole_subject_and_dropped_images():
    for slicing in ("subject", "image"):
        recs, cfg, tr, red = setup(slicing=slicing)
        pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
        subj = "subj005"
        regs = [r.region_id for rec in recs.values() for r in rec.regions if r.subject == subj]
        assert regs
        t = pipe.delete(regs)
        assert len(t.shards) == 1, "a subject's erasure must touch exactly one shard"
        assert any(pipe.tombstones.values()), "expected at least one image to leave the shard"
        assert any(c.new.flag == "dropped" for c in t.shards[0].changes)
        assert verify_transcript(t, pipe.log, KEY, cfg.num_shards)["ALL"]
        ref = from_scratch(recs, cfg, tr, red, regs)
        assert pipe.state_hashes() == ref.state_hashes()
        assert pipe.deployed_hash == ref.deployed_hash


def test_deletion_is_not_vacuous():
    recs, cfg, tr, red = setup()
    pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
    h0 = pipe.deployed_hash
    pipe.delete(pick_regions(recs, 1, seed=3))
    assert pipe.deployed_hash != h0, "deletion did not change the model"


def test_model_after_deletion_is_independent_of_deleted_pixels():
    """Two worlds that differ ONLY in the pixels of the region later deleted must end
    up with identical models: no information from those pixels survives."""
    recs, cfg, tr, red = setup()
    rid = pick_regions(recs, 1, seed=13)[0]
    other = clone_records(recs)
    iid = next(i for i, rec in other.items() if any(r.region_id == rid for r in rec.regions))
    m = other[iid].region(rid).mask
    other[iid].image = other[iid].image.copy()
    other[iid].image[m] = 255 - other[iid].image[m]
    a = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
    b = RVSAPipeline(other, tr, red, cfg, KEY).fit()
    assert a.deployed_hash != b.deployed_hash, "the region did influence training"
    a.delete([rid])
    b.delete([rid])
    assert a.state_hashes() == b.state_hashes()
    assert a.deployed_hash == b.deployed_hash


def test_context_and_other_shards_untouched():
    recs, cfg, tr, red = setup()
    pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
    before = pipe.state_hashes()
    t = pipe.delete(pick_regions(recs, 1, seed=7))
    k = t.shards[0].component
    after = pipe.state_hashes()
    for c in before:
        if c != k:
            assert before[c] == after[c], f"component {c} changed"
    assert before[CONTEXT] == after[CONTEXT]


def test_cost_only_later_slices_retrained():
    recs, cfg, tr, red = setup()
    pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
    n0 = pipe.stats["slices_trained"]
    t = pipe.delete(pick_regions(recs, 1, seed=11))
    j = t.shards[0].restart_slice
    assert pipe.stats["slices_trained"] - n0 == cfg.num_slices - j + 1


# ---------------------------------------------------------------------------- redaction


def test_subject_slicing_bounds_whole_person_erasure_cost():
    """With subject-aligned slicing, erasing a person whose records share one slice in
    one shard retrains exactly slices j..L of that shard (Proposition 4 for subjects)."""
    recs, cfg, tr, red = setup(slicing="subject")
    pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
    subjects = sorted({r.subject for rec in recs.values() for r in rec.regions})
    restarts = []
    for subj in subjects[:8]:
        regs = [r.region_id for rec in pipe.records.values() for r in rec.regions if r.subject == subj]
        if not regs:
            continue
        hints = {pipe.records[pipe.region_index[r]].slice_hint[shard_of(KEY, subj, cfg.num_shards)]
                 for r in regs}
        n0 = pipe.stats["slices_trained"]
        t = pipe.delete(regs)
        j = t.shards[0].restart_slice
        assert j == min(hints)
        assert pipe.stats["slices_trained"] - n0 == cfg.num_slices - j + 1
        restarts.append(j)
    assert len(set(restarts)) > 1, "restart slices should vary across subjects"


def test_redactor_never_reads_masked_pixels():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(16, 16, 3)).astype(np.uint8)
    mask = np.zeros((16, 16), bool)
    mask[4:9, 5:11] = True
    other = img.copy()
    other[mask] = 255 - other[mask]  # change only the hidden content
    for red in (MeanFill(), DiffusionFill(32)):
        assert np.array_equal(red(img, mask), red(other, mask)), red.name
        assert np.array_equal(red(img, mask)[~mask], img[~mask]), red.name


# ---------------------------------------------------------------------------- audit


def test_merkle_proofs():
    for n in range(1, 12):
        leaves = [bytes([i]) * 4 for i in range(n)]
        r = merkle.root(leaves)
        for i in range(n):
            assert merkle.verify(leaves[i], merkle.prove(leaves, i), r)
            assert not merkle.verify(b"x", merkle.prove(leaves, i), r)


def test_transcript_verifies_and_roundtrips():
    recs, cfg, tr, red = setup()
    pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
    t = pipe.delete(pick_regions(recs, 5, seed=2), batch_id="req-001")
    rep = verify_transcript(t, pipe.log, KEY, cfg.num_shards, served_model_hash=pipe.deployed_hash)
    assert rep["ALL"], rep
    t2 = DeletionTranscript.from_json(t.to_json())  # what actually travels to the auditor
    assert verify_transcript(t2, pipe.log, KEY, cfg.num_shards)["ALL"]
    # openings reveal salted commitments only: no pixel data in the transcript
    assert all(len(c.old.view_commit) == 64 for s in t2.shards for c in s.changes)


def _tampered(t, fn):
    t = copy.deepcopy(t)
    fn(t)
    return t


def test_tampering_is_detected():
    recs, cfg, tr, red = setup()
    pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
    t = pipe.delete(pick_regions(recs, 2, seed=5))
    log, S = pipe.log, cfg.num_shards
    s0 = t.shards[0]

    def other_leaf_changed(x):  # claim a different record also changed silently
        x.shards[0].new_roots[-1] = "ab" * 32

    def restart_from_wrong_ckpt(x):
        j = x.shards[0].restart_slice
        x.shards[0].new_ckpt_hashes[j - 1] = "cd" * 32

    def wrong_shard(x):
        x.shards[0].changes[0].subjects = ["somebody-else"]

    def context_changed(x):
        x.final_chains_new[0] = "ef" * 32

    def flag_not_set(x):
        x.shards[0].changes[0].new.flag = "visible"

    cases = {"V2": other_leaf_changed, "V3": restart_from_wrong_ckpt,
             "shard": wrong_shard, "V4": context_changed, "flag": flag_not_set}
    for name, fn in cases.items():
        rep = verify_transcript(_tampered(t, fn), log, KEY, S)
        assert not rep["ALL"], f"tampering '{name}' not detected"
    rep = verify_transcript(t, log, KEY, S, served_model_hash=b"\x00" * 32)
    assert not rep["V5_served_model_committed"]


def test_spot_reexecution_matches():
    recs, cfg, tr, red = setup()
    pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
    t = pipe.delete(pick_regions(recs, 1, seed=9))
    s = t.shards[0]
    restart = pipe.ckpt[(s.component, s.restart_slice - 1)]
    assert merkle.H(restart).hex() == s.new_ckpt_hashes[s.restart_slice - 1]
    hashes = pipe.reexecute(s.component, s.restart_slice, restart)
    assert hashes == s.new_ckpt_hashes[s.restart_slice:]


def test_save_resume_and_continue_deleting(tmp_path=None):
    import tempfile
    d = tempfile.mkdtemp() if tmp_path is None else str(tmp_path)
    path = f"{d}/pipe.pkl"
    recs, cfg, tr, red = setup()
    # interrupted run: train only the context component and save
    part = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY)
    part._replan = part._replan  # noqa
    from recert.sharding import assign_slice_hints as _a
    _a(part.records, KEY, cfg.num_shards, cfg.num_slices)
    part._replan()
    part._train_component(CONTEXT, 1)
    part._commit_component(CONTEXT)
    part.save(path)
    resumed = RVSAPipeline.load(path, tr, red).fit(path)
    full = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
    assert resumed.state_hashes() == full.state_hashes()
    regs = pick_regions(recs, 2, seed=21)
    t = RVSAPipeline.load(path, tr, red).delete(regs)
    full.delete(regs)
    assert t.deployed_hash_new == full.deployed_hash.hex()


def test_baselines_touch_only_affected_shards():
    from recert.baselines import apply_baseline
    from recert.merkle import H
    import tempfile
    recs, cfg, tr, red = setup()
    path = tempfile.mkdtemp() + "/pre.pkl"
    pre = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit(path)
    subj = "subj005"
    noop, _ = apply_baseline(RVSAPipeline.load(path, tr, red), "noop", [subj], steps=5)
    assert H(tr.serialize_model(noop)) == pre.deployed_hash  # dishonest provider = old model
    k = shard_of(KEY, subj, cfg.num_shards)
    for method in ("finetune", "neggrad"):
        m, info = apply_baseline(RVSAPipeline.load(path, tr, red), method, [subj], steps=5)
        assert info["affected_shards"] == [k]
        assert H(tr.serialize_model(m)) != pre.deployed_hash
        # same effect as replacing only shard k: other shards' adapters untouched
        ref = tr.aggregate(tr.deserialize(pre.ckpt[(CONTEXT, 1)]),
                           {j: tr.deserialize(pre.ckpt[(j, cfg.num_slices)]) for j in range(1, 5)}, "merged")
        assert not np.allclose(m["D"], ref["D"])


def test_sisa_image_deletion_is_exact():
    """The image-level baseline must itself be exact, so that the comparison isolates the
    unit of deletion (image vs region), not exact vs approximate."""
    from dataclasses import replace
    for ctx_steps in (0, 10):
        recs, cfg, tr, red = setup(slicing="image")
        cfg = replace(cfg, mode="sisa_image", context_steps_per_slice=ctx_steps, context_slices=2)
        pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
        h0 = pipe.deployed_hash
        drop = sorted(recs)[3:9]
        st = pipe.delete_images(drop)
        assert pipe.deployed_hash != h0
        ref_recs = {k: v for k, v in clone_records(recs).items() if k not in drop}
        ref = RVSAPipeline(ref_recs, tr, red, cfg, KEY).fit()
        assert pipe.state_hashes() == ref.state_hashes(), ctx_steps
        assert pipe.deployed_hash == ref.deployed_hash
        if ctx_steps:  # context retrained -> every shard retrained
            assert st["shards_touched"] == [1, 2, 3, 4]


def test_sisa_redact_is_exact_and_keeps_scenes():
    """Redact-SISA baseline: image-level shards, but the region is redacted in place and
    the image's shard is retrained. Must equal training from scratch on D (-) r, keep every
    scene, and retrain only the shards that hold the edited images."""
    from dataclasses import replace
    from recert.sharding import image_shard
    for ctx_steps in (0, 10):
        recs, cfg, tr, red = setup(slicing="image")
        cfg = replace(cfg, mode="sisa_image", context_steps_per_slice=ctx_steps, context_slices=2)
        pipe = RVSAPipeline(clone_records(recs), tr, red, cfg, KEY).fit()
        h0, n0 = pipe.deployed_hash, len(pipe.records)
        first, second = pick_regions(recs, 2, seed=5), pick_regions(recs, 5, seed=6)
        second = [r for r in second if r not in first]
        idx = {r.region_id: rec.image_id for rec in recs.values() for r in rec.regions}
        before = pipe.state_hashes()
        t = pipe.delete(first)
        touched = {image_shard(KEY, idx[r], 4) for r in first}
        assert sorted(st.component for st in t.shards) == sorted(touched)
        after = pipe.state_hashes()
        assert all(after[k] == before[k] for k in before if k not in touched)
        pipe.delete(second)
        assert pipe.deployed_hash != h0 and len(pipe.records) == n0
        ref = from_scratch(recs, cfg, tr, red, first + second)
        assert pipe.state_hashes() == ref.state_hashes(), ctx_steps
        assert pipe.deployed_hash == ref.deployed_hash


def test_assignment_is_by_subject():
    recs, cfg, *_ = setup()
    for rec in recs.values():
        for r in rec.regions:
            assert 1 <= shard_of(KEY, r.subject, cfg.num_shards) <= cfg.num_shards


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print("ok ", f.__name__)
    print(f"{len(fns)} tests passed")
