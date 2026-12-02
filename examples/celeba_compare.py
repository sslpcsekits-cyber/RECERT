"""Which erasures earn a certificate? Real faces (CelebA), many seeds, resumable.
About 50-60 min per seed on a free T4 (most of it LiRA shadow training).

  !python -u examples/celeba_compare.py                  # seeds 0-9 by default
  !python -u examples/celeba_compare.py --seeds 0 1      # or a few at a time

Per seed: fresh identity sample and shard key; train RVSA and snapshot it; train LiRA
shadow adapters (8 per shard) once; then, from the same snapshot, erase 6 random persons
per shard with each method:
  exact       RVSA delete (redact + retrain affected slices), with auditor checks
  noop        dishonest provider: claims erasure, changes nothing
  finetune    affected shard adapters fine-tuned on remaining data only
  neggrad     NegGrad+ on affected shard adapters (capped ascent, clipped gradients)
and also train a NON-SHARDED LoRA model with a matched schedule (one shard, S*L slices of
the same steps, same optimiser resets) twice: on all data, and on the data without the
erased persons (the retrain-from-scratch reference for utility after erasure). Its
learning rate is TUNED once, on seed 0, on validation photos never used for training or
testing (--mono-lrs); RVSA keeps its preset rate, so the comparison favours the baseline.
Finished seeds from earlier versions get this baseline added on re-run ("monolithic_v3").

Attack family: conf, margin, and online LiRA (shadow-calibrated). Certificates:
  fail-to-detect  power before + no detection after (permutation tests)
  equivalence     power before + upper bound on within-person AUC < margin (0.60)
Everything is saved to --save-dir as it finishes; re-running resumes.
"""
import argparse
import json
import os
import pickle
import re
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy.stats import kstest

from recert import DiffusionFill, RVSAConfig, RVSAPipeline, clone_records, verify_transcript
from recert.baselines import apply_baseline
from recert.certify import attack_scores, evaluate, issue, perm_test, within_person_auc
from recert.datasets.celeba import build_celeba
from recert.lira import lira, shadow_scores, train_shadows
from recert.regions import View
from recert.sharding import CONTEXT, shard_of
from recert.trainers.torch_lora import TorchLoRAConfig, TorchLoRATrainer, make_deterministic

ap = argparse.ArgumentParser()
ap.add_argument("--img-dir", default="/content/celeba/img_align_celeba")
ap.add_argument("--anno-dir", default="/content/drive/MyDrive/datasets/celeba")
ap.add_argument("--save-dir", default="/content/drive/MyDrive/recert_runs/celeba_main")
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
ap.add_argument("--train-ids", type=int, default=80)
ap.add_argument("--imgs-per-id", type=int, default=12)
ap.add_argument("--erase-per-shard", type=int, default=6)
ap.add_argument("--steps", type=int, default=60, help="steps per slice")
ap.add_argument("--baseline-steps", type=int, default=60, help="steps per affected shard (finetune/neggrad)")
ap.add_argument("--shadows", type=int, default=8, help="LiRA shadow adapters per shard (0 = no LiRA)")
ap.add_argument("--forget-weight", type=float, default=1.0)
ap.add_argument("--alpha", type=float, default=0.05)
ap.add_argument("--margin", type=float, default=0.60)
ap.add_argument("--methods", nargs="+", default=["exact", "noop", "finetune", "neggrad"],
                help="also: scrub, salun (added to finished seeds from their saved snapshot and shadows); "
                     "a numeric suffix overrides the step budget, e.g. neggrad130 salun130")
ap.add_argument("--no-monolithic", action="store_true")
ap.add_argument("--mono-lrs", type=float, nargs="+", default=[1e-3, 3e-4, 1e-4],
                help="learning rates tried for the non-sharded baseline (validation photos, seed 0)")
ap.add_argument("--rvsa-lr", type=float, default=3e-3,
                help="learning rate of the shard adapters (1e-3 = tuned for S=4 by celeba_utility_vs_shards.py); "
                     "use a new --save-dir when changing it")
args = ap.parse_args()

make_deterministic()
part = os.path.join(args.anno_dir, "list_eval_partition.txt")
if not os.path.exists(part):
    part = os.path.join(args.anno_dir, "list_eval_partition.csv")
trainer = TorchLoRATrainer(TorchLoRAConfig(
    backbone="dinov2_vits14", scene_key=None, num_scene_classes=1,
    num_identities=args.train_ids, rank=8, alpha=8.0, lr=args.rvsa_lr))
S, L = 4, 4
cfg = RVSAConfig(num_shards=S, num_slices=L, steps_per_slice=args.steps, context_steps_per_slice=0,
                 batch_size=16, aggregation="ensemble", slicing="subject")
os.makedirs(args.save_dir, exist_ok=True)
log = lambda m: print(m, flush=True)


def jdump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, path)


_trainers = {}


def trainer_for(lr):
    if abs(lr - args.rvsa_lr) < 1e-12:
        return trainer
    if lr not in _trainers:
        _trainers[lr] = TorchLoRATrainer(TorchLoRAConfig(
            backbone="dinov2_vits14", scene_key=None, num_scene_classes=1,
            num_identities=args.train_ids, rank=8, alpha=8.0, lr=lr))
    return _trainers[lr]


def _accuracy(tr, model, recs, id_index):
    its = [View(r.load(), dict(r.labels), [r.regions[0]]) for r in recs]
    true = np.array([id_index[r.regions[0].subject] for r in recs])
    P = np.concatenate([tr.predict(model, its[i: i + 32])[1] for i in range(0, len(its), 32)])
    return float((P.argmax(1) == true).mean()) if np.isfinite(P).all() else float("nan")


def mono_cfg():
    return RVSAConfig(num_shards=1, num_slices=S * L, steps_per_slice=args.steps, context_steps_per_slice=0,
                      batch_size=16, aggregation="ensemble", slicing="subject")


def tuned_mono_lr():
    """Chosen once on seed 0's validation photos, then fixed for every seed."""
    path = os.path.join(args.save_dir, "mono_lr.json")
    if os.path.exists(path):
        return json.load(open(path))["lr"]
    split = build_celeba(args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                         n_train_ids=args.train_ids, n_heldout_ids=0, imgs_per_id=args.imgs_per_id, seed=0)
    key = np.random.default_rng(10_000).bytes(32)
    sweep = {}
    for lr in args.mono_lrs:
        tr = trainer_for(lr)
        mono = RVSAPipeline(clone_records(split.train), tr, DiffusionFill(64), mono_cfg(), key).fit()
        sweep[lr] = _accuracy(tr, mono.model, list(split.validation.values()), split.id_index)
        log(f"non-sharded baseline tuning (seed 0, validation photos): lr {lr:g} -> accuracy {sweep[lr]:.3f}")
    best = max(sweep, key=lambda k: -1 if np.isnan(sweep[k]) else sweep[k])
    jdump({"lr": best, "sweep": {str(k): v for k, v in sweep.items()}, "chosen_on": "seed 0 validation photos"}, path)
    log(f"non-sharded baseline: lr {best:g} fixed for all seeds")
    return best


def monolithic_v3(split, groups, erased, key, seed):
    """Non-sharded LoRA, matched schedule and tuned lr; trained on all members and on
    members without the erased persons. Utility on held-back photos of persons not erased."""
    lr = tuned_mono_lr()
    tr = trainer_for(lr)
    hb_o = [split.nonmembers_same_id[pid] for pid, _, _ in groups["hb_o"]]
    out = {"lr": lr}
    for name, recs in (("all", split.train),
                       ("without_erased", {k: v for k, v in split.train.items()
                                           if v.regions[0].subject not in set(erased)})):
        t0 = time.time()
        mono = RVSAPipeline(clone_records(recs), tr, DiffusionFill(64), mono_cfg(), key).fit()
        out[name] = {"utility": _accuracy(tr, mono.model, hb_o, split.id_index),
                     "train_seconds": round(time.time() - t0)}
        log(f"seed {seed}: non-sharded LoRA (lr {lr:g}, {name}): utility {out[name]['utility']:.3f} "
            f"({out[name]['train_seconds']}s)")
    return out


def run_seed(seed):
    final = os.path.join(args.save_dir, f"seed{seed}.json")
    if os.path.exists(final):
        res = json.load(open(final))
        missing = [m for m in args.methods if m not in res["methods"]]
        if missing and os.path.exists(os.path.join(args.save_dir, f"seed{seed}_pre.pkl")):
            log(f"seed {seed}: done earlier; adding methods {missing} from the saved snapshot")
            return run_seed_methods(seed, res)
        if args.no_monolithic or "monolithic_v3" in res:
            log(f"seed {seed}: done earlier, loading")
            return res
        log(f"seed {seed}: done earlier; adding the matched non-sharded baseline")
        split = build_celeba(args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                             n_train_ids=args.train_ids, n_heldout_ids=0, imgs_per_id=args.imgs_per_id, seed=seed)
        key = np.random.default_rng(10_000 + seed).bytes(32)
        others = set(split.id_index) - set(res["erased"])
        groups = {"hb_o": [(rec.image_id, None, rec.regions[0].subject)
                           for rec in split.nonmembers_same_id.values() if rec.regions[0].subject in others]}
        res["monolithic_v3"] = monolithic_v3(split, groups, res["erased"], key, seed)
        jdump(res, final)
        return res
    partial = os.path.join(args.save_dir, f"seed{seed}_partial.json")
    res = json.load(open(partial)) if os.path.exists(partial) else {"seed": seed, "methods": {}}
    return run_seed_methods(seed, res)


def run_seed_methods(seed, res):
    final = os.path.join(args.save_dir, f"seed{seed}.json")
    partial = os.path.join(args.save_dir, f"seed{seed}_partial.json")

    split = build_celeba(args.img_dir, os.path.join(args.anno_dir, "identity_CelebA.txt"), part,
                         n_train_ids=args.train_ids, n_heldout_ids=0, imgs_per_id=args.imgs_per_id, seed=seed)
    key = np.random.default_rng(10_000 + seed).bytes(32)  # reproducible per seed (experiment only)
    pre_path = os.path.join(args.save_dir, f"seed{seed}_pre.pkl")
    t0 = time.time()
    if os.path.exists(pre_path):
        pre = RVSAPipeline.load(pre_path, trainer, DiffusionFill(64)).fit(pre_path)
    else:
        pre = RVSAPipeline(clone_records(split.train), trainer, DiffusionFill(64), cfg, key).fit(pre_path)
    res.setdefault("train_seconds", round(time.time() - t0))
    log(f"seed {seed}: RVSA model ready ({time.time() - t0:.0f}s)")

    rng = np.random.default_rng(seed + 7)
    persons = sorted(split.id_index)
    erased = []
    for k in range(1, S + 1):
        mine = [s for s in persons if shard_of(key, s, S) == k]
        erased += [str(x) for x in rng.choice(mine, size=min(args.erase_per_shard, len(mine)), replace=False)]
    others = [s for s in persons if s not in erased]
    res["erased"] = erased

    def items(records, subjects):
        return [(rec.image_id, View(rec.load(), dict(rec.labels), [rec.regions[0]]), rec.regions[0].subject)
                for rec in records.values() if rec.regions[0].subject in subjects]

    groups = {"mem_e": items(split.train, set(erased)), "hb_e": items(split.nonmembers_same_id, set(erased)),
              "mem_o": items(split.train, set(others)), "hb_o": items(split.nonmembers_same_id, set(others))}

    def probs(model, its):
        P = [trainer.predict(model, [v for _, v, _ in its[i: i + 32]])[1] for i in range(0, len(its), 32)]
        return np.concatenate(P)

    def conf_scores(model, its):
        P = probs(model, its)
        return attack_scores(P, np.array([split.id_index[s] for _, _, s in its]))["conf"]

    # ---------------- LiRA shadows: trained once per seed, scores reused for every method
    shadow = {}
    if args.shadows > 0:
        sh_path = os.path.join(args.save_dir, f"seed{seed}_shadow_scores.pkl")
        if os.path.exists(sh_path):
            shadow = pickle.load(open(sh_path, "rb"))
        else:
            pools = {k: [] for k in range(1, S + 1)}
            for g in ("mem_e", "hb_e", "mem_o", "hb_o"):
                for it in groups[g]:
                    pools[shard_of(key, it[2], S)].append(it)
            ctx = trainer.deserialize(pre.ckpt[(CONTEXT, pre.L(CONTEXT))])
            tgt = {k: trainer.deserialize(pre.ckpt[(k, L)]) for k in range(1, S + 1)}
            t0 = time.time()
            log(f"seed {seed}: training {args.shadows} shadow adapters per shard ...")
            bank = train_shadows(trainer, ctx, pools, args.shadows, L, args.steps, cfg.batch_size, seed, log)
            shadow = shadow_scores(trainer, ctx, tgt, bank, pools, conf_scores, cfg.aggregation)
            pickle.dump(shadow, open(sh_path, "wb"))
            log(f"seed {seed}: shadows done ({time.time() - t0:.0f}s)")

    class Collapsed(Exception):
        pass

    def score(model):
        """per group: ({subject: {attack: scores}}, identity accuracy)"""
        out = {}
        for g, its in groups.items():
            P = probs(model, its)
            if not np.isfinite(P).all():
                raise Collapsed()
            true = np.array([split.id_index[s] for _, _, s in its])
            sc = attack_scores(P, true)
            if shadow:
                st = lira({pid: float(c) for (pid, _, _), c in zip(its, sc["conf"])}, shadow)
                sc["lira"] = np.array([st[pid] for pid, _, _ in its])
            subj = np.array([s for _, _, s in its])
            out[g] = ({s: {a: v[subj == s] for a, v in sc.items()} for s in sorted(set(subj))},
                      float((P.argmax(1) == true).mean()))
        return out

    def summarise(sc, before_rep=None):
        rep = evaluate(sc["mem_e"][0], sc["hb_e"][0], args.alpha, margin=args.margin)
        if before_rep is not None:
            rep = issue(before_rep, rep)
        oth = {a: within_person_auc({s: sc["mem_o"][0][s][a] for s in sc["mem_o"][0]},
                                    {s: sc["hb_o"][0][s][a] for s in sc["hb_o"][0]}) for a in rep.attacks}
        raw = {a: [perm_test(sc["mem_e"][0][s][a], sc["hb_e"][0][s][a], seed=i)
                   for i, s in enumerate(sorted(sc["mem_e"][0]))] for a in rep.attacks}
        return rep, {"wauc_erased": rep.within_person_auc, "auc_upper": rep.auc_upper, "batch_p": rep.batch_p,
                     "batch_reject": rep.batch_reject, "flagged_bonferroni": sum(p.flagged for p in rep.persons),
                     "n_persons": len(rep.persons), "wauc_others": oth, "utility": sc["hb_o"][1],
                     "raw_person_p": raw}

    before_rep, before = summarise(score(pre.model))
    res["before"] = before
    log(f"seed {seed}: BEFORE  batch p {before['batch_p']}  AUC erased "
        f"{ {a: v[0] for a, v in before['wauc_erased'].items()} }  utility {before['utility']:.3f}")
    regions = [r.region_id for rec in pre.records.values() for r in rec.regions if r.subject in erased]

    for m in args.methods:
        if m in res["methods"]:
            continue
        pipe = RVSAPipeline.load(pre_path, trainer, DiffusionFill(64))
        t0 = time.time()
        if m == "exact":
            t = pipe.delete(regions, batch_id=f"seed{seed}")
            model = pipe.model
            extra = {"audit_pass": verify_transcript(t, pipe.log, key, S, served_model_hash=pipe.deployed_hash)["ALL"],
                     "restart_slices": [s.restart_slice for s in t.shards],
                     "transcript_kb": round(t.size_bytes() / 1024, 1)}
        else:
            # "neggrad130" = NegGrad+ with 130 steps per affected shard (budget override)
            base, steps = re.fullmatch(r"([a-z_]+?)(\d*)", m).groups()
            model, info = apply_baseline(pipe, base, erased, int(steps) if steps else args.baseline_steps,
                                         seed, args.forget_weight)
            extra = {"steps_per_shard": info["steps_per_shard"]}
        secs = round(time.time() - t0)
        try:
            rep, d = summarise(score(model), before_rep)
            d.update({"collapsed": False, "issued": rep.issued, "equivalence_issued": rep.equivalence_issued})
        except Collapsed:
            d = {"collapsed": True, "issued": False, "equivalence_issued": False}
        d.update({"seconds": secs, **extra})
        res["methods"][m] = d
        jdump(res, partial)
        if d["collapsed"]:
            log(f"seed {seed}: {m:9} COLLAPSED: no certificate")
        else:
            log(f"seed {seed}: {m:9} certified={d['issued']!s:5} equivalence={d['equivalence_issued']!s:5} "
                f"AUC erased { {a: v[0] for a, v in d['wauc_erased'].items()} } upper {d['auc_upper']} "
                f"utility {d['utility']:.3f} ({secs}s)")

    if not args.no_monolithic and "monolithic_v3" not in res:
        res["monolithic_v3"] = monolithic_v3(split, groups, erased, key, seed)
        jdump(res, partial)

    jdump(res, final)
    return res


all_res = [run_seed(s) for s in args.seeds]

# ============================================================== summary
A = "lira" if args.shadows > 0 else "conf"
log(f"\n================ summary over {len(all_res)} seeds (main attack for AUC columns: {A})")
b = [r["before"] for r in all_res]
log("before erasure: AUC erased persons " + ", ".join(
    f"{a} {np.mean([x['wauc_erased'][a][0] for x in b]):.3f}" for a in b[0]["wauc_erased"])
    + f"; memorisation detected in {sum(x['batch_reject'] for x in b)}/{len(b)} seeds; "
    f"utility {np.mean([x['utility'] for x in b]):.3f}")
log("AUC: members vs held-back photos of the same person (0.5 = indistinguishable). "
    "utility: identity accuracy on held-back photos of persons not erased.")
log(f"{'method':11}{'certified':>10}{'equivalence':>13}{'collapsed':>10}{'AUC erased':>12}"
    f"{'AUC others':>12}{'utility':>9}{'time (s)':>10}")
for m in args.methods:
    rs = [r["methods"][m] for r in all_res if m in r["methods"]]
    ok = [x for x in rs if not x["collapsed"]]
    f = lambda v: f"{np.mean(v):.3f}" if v else "-"
    log(f"{m:11}{sum(x['issued'] for x in rs):>6}/{len(rs):<3}{sum(x['equivalence_issued'] for x in rs):>9}/{len(rs):<3}"
        f"{len(rs) - len(ok):>10}{f([x['wauc_erased'][A][0] for x in ok]):>12}"
        f"{f([x['wauc_others'][A][0] for x in ok]):>12}{f([x['utility'] for x in ok]):>9}"
        f"{np.mean([x['seconds'] for x in rs]):>10.0f}")
mono = [r["monolithic_v3"] for r in all_res if "monolithic_v3" in r]
if mono:
    have = [r for r in all_res if "monolithic_v3" in r]
    log(f"\nutility (identity accuracy, persons not erased)      before erasure   after erasure")
    log(f"  RVSA (4 shards, exact erasure)                      {np.nanmean([r['before']['utility'] for r in have]):>10.3f}"
        f"   {np.nanmean([r['methods']['exact']['utility'] for r in have]):>12.3f}")
    log(f"  non-sharded LoRA (tuned lr {mono[0]['lr']:g}), retrained     "
        f"{np.nanmean([x['all']['utility'] for x in mono]):>10.3f}   "
        f"{np.nanmean([x['without_erased']['utility'] for x in mono]):>12.3f}")
    log(f"  erasure cost: RVSA exact {np.mean([r['methods']['exact']['seconds'] for r in have]):.0f}s vs "
        f"non-sharded full retrain {np.mean([x['without_erased']['train_seconds'] for x in mono]):.0f}s "
        f"(this experiment erases 30% of persons at once)")

# pooled equivalence across seeds: inverse-variance pooling of the per-seed mean
# within-person AUC, SE from each seed's person-bootstrap 95% interval
from scipy.stats import norm as _norm
log(f"\npooled over seeds: mean within-person AUC of erased persons, one-sided upper bound "
    f"(level 1 - alpha/#attacks), equivalence if every bound < {args.margin}")
for m in args.methods:
    rs = [r["methods"][m] for r in all_res if m in r["methods"] and not r["methods"][m]["collapsed"]]
    if not rs:
        continue
    parts = []
    for a in rs[0]["wauc_erased"]:
        est = np.array([x["wauc_erased"][a][0] for x in rs])
        se = np.array([max((x["wauc_erased"][a][2] - x["wauc_erased"][a][1]) / (2 * 1.96), 1e-3) for x in rs])
        w = 1 / se ** 2
        mu, s_ = float((w * est).sum() / w.sum()), float(np.sqrt(1 / w.sum()))
        ub = mu + _norm.ppf(1 - args.alpha / len(rs[0]["wauc_erased"])) * s_
        parts.append((a, mu, ub))
    ok = all(ub < args.margin for _, _, ub in parts)
    log(f"  {m:9} " + "  ".join(f"{a} {mu:.3f} (<= {ub:.3f})" for a, mu, ub in parts)
        + f"   -> pooled equivalence: {ok}   [{len(rs)} seeds, {sum(x['n_persons'] for x in rs)} persons]")
log(f"per-seed equivalence ({S * args.erase_per_shard} persons per batch) is the operational certificate; the pooled bound is the "
    "paper-level estimate of residual distinguishability.")
if "exact" in args.methods:
    ex = [r["methods"]["exact"] for r in all_res]
    for a in ex[0]["raw_person_p"]:
        ps = np.concatenate([x["raw_person_p"][a] for x in ex])
        log(f"exact, {a}: {len(ps)} per-person p-values after erasure, KS vs uniform p = "
            f"{kstest(ps, 'uniform').pvalue:.3f}")
    log(f"exact: auditor checks pass in {sum(x.get('audit_pass', False) for x in ex)}/{len(ex)} seeds")
jdump(all_res, os.path.join(args.save_dir, "summary.json"))
log("saved " + os.path.join(args.save_dir, "summary.json"))
