# RECERT: exact, auditable, region-level machine unlearning

Code for the paper *Region-Level Machine Unlearning with Auditable Forgetting Certificates for
Pretrained Vision Backbones in Privacy-Sensitive Public Imagery*.

RECERT erases a **region** of an image (a face, a licence plate) from an adapted vision
foundation model, rather than the whole image. It has three parts:

- **Redaction-view sharded adapters (RVSA).** A frozen DINOv2 backbone with a context adapter that
  never sees sensitive pixels and low-rank shard adapters keyed by data subject. Erasing a
  region retrains only the affected slices of one shard, and the result is bit-for-bit equal
  to retraining from scratch on the redacted dataset (Theorem 1).
- **Salted Merkle manifests.** An auditor checks every erasure (checks V1–V5) without seeing
  private pixels.
- **Forgetting certificates.** Within-person randomised inclusion, exact permutation tests,
  an equivalence margin and LiRA with shard-level shadow adapters.

Everything runs on a single free-tier Colab T4 GPU.

## Layout

| Path | Paper section | Contents |
| --- | --- | --- |
| `recert/regions.py` | 3.1, 5 | Records, regions, redaction operators, joint-call views; `redact_region_in_record` defines D ⊖ r |
| `recert/sharding.py` | 4.2 | Keyed shard, slice and order assignment; subject-aligned slicing; SISA image-level plan |
| `recert/pipeline.py` | 4.2 | `RVSAPipeline.fit()`, `.delete()`, `.reexecute()`, save and resume |
| `recert/merkle.py`, `recert/manifest.py` | 4.3 | Salted leaves, roots, checkpoint chains, transparency log, deletion transcripts, `verify_transcript` (V1–V5) |
| `recert/certify.py`, `recert/lira.py` | 4.4 | Within-person permutation tests, AUC bounds, certificates, LiRA with shard-level shadows |
| `recert/baselines.py` | 6.2 | No-op, fine-tuning, NegGrad+, SCRUB, SalUn on the same shard adapters |
| `recert/trainers/torch_lora.py` | 4.2, 6.5 | Frozen DINOv2 ViT-S/14 + LoRA; identity, scene and segmentation heads; merged or ensemble aggregation |
| `recert/trainers/numpy_ref.py` | – | Small deterministic learner with the same structure, used by the tests |
| `recert/datasets/` | 6.1 | CelebA split with randomised inclusion; IDD Lite with pasted CelebA faces |
| `tests/` | Thm 1, Prop. 2–3 | 26 tests (exactness, tampering detection, statistical validity); about 15 s on CPU |
| `examples/` | 7 | One script per experiment (below) |

## Install

```bash
pip install -r requirements.txt
python -m pytest -q tests          # CPU only; no torch needed
```

The DINOv2 trainer needs PyTorch with a GPU and downloads the backbone from `torch.hub`.

## Data

- **CelebA** (aligned images, `identity_CelebA.txt`, `list_eval_partition.txt`):
  <https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html>
- **IDD Lite** (`idd-lite.tar.gz`): <https://idd.insaan.iiit.ac.in/> (registration required)

Neither dataset is redistributed here. Point the scripts at your copies with `--img-dir`,
`--anno-dir` and `--idd-root`.

## Reproducing the paper

All scripts save results as they go and resume after a disconnect.

| Result | Command | Time on a T4 |
| --- | --- | --- |
| Certificates, Table 2 (10 seeds) | `python examples/celeba_compare.py --rvsa-lr 1e-3 --methods exact noop finetune neggrad scrub salun` | about 1 h per seed |
| Relearning test, Table 4 | `python examples/celeba_relearn.py --rvsa-lr 1e-3` | about 8 min per seed |
| Placebo check (Section 7.2) | `python examples/celeba_placebo.py --rvsa-lr 1e-3` | about 5 min per seed |
| Exactness in the main setting (Section 7.1) | `python examples/celeba_exact_check.py --rvsa-lr 1e-3 --seeds 6 5 0` | about 8 min per seed |
| Region vs image erasure, Table 5 and Fig. 2 | `python examples/idd_region.py --seeds 0 1 2` and `--coverage 0.3 / 0.6 / 0.9 --rounds 2` | about 75 min per seed |
| Cost per request (Section 7.4) | `python examples/celeba_request_cost.py --rvsa-lr 1e-3` and `python examples/idd_request_cost.py` | 15–60 min |
| Price of sharding, Tables 6–7 | `python examples/celeba_utility_vs_shards.py` | about 2 h |
| Confirmatory 52-person batches, Table 3 | `python examples/celeba_compare.py --seeds 100 101 102 --train-ids 160 --erase-per-shard 13 --rvsa-lr 1e-3 --no-monolithic --methods exact noop neggrad salun --save-dir <dir>` | about 45 min per seed |
| IDD certificates (Section 7.3) | `python examples/idd_certify.py --coverage 0.9 --seeds 0 1 2` | about 30 min per seed |
| Qualitative figure: what each party sees (Fig. 2) | `python examples/make_figures.py` (add `--with-seg` after `idd_certify.py` for the segmentation panel) | 1–12 min |
| Redact-SISA baseline (Section 7.3) | `python examples/idd_region.py --coverage 0.9 --rounds 2 --methods rvsa sisa sisa_redact` | about 30 min per seed |

### Checking the reported numbers without a GPU

The per-seed result files behind every table are in `results/` (see `results/README.md`).
`python examples/pooled_analysis.py` recomputes Table 2, Table 3, Table 4 and the calibration checks
from them in a few seconds.

## GPU determinism

`make_deterministic()` sets `CUBLAS_WORKSPACE_CONFIG`, disables TF32 and turns on
`torch.use_deterministic_algorithms`. Bitwise equality holds on the same GPU model, driver and
library versions; an auditor's spot re-execution must use the same stack.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

MIT (see `LICENSE`). The datasets keep their own licences.
