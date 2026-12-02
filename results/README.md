# Result files

Per-seed outputs of the experiments reported in the paper, as written by the scripts in
`examples/`. They contain scores, p-values, AUCs, utilities, timings and the CelebA identity
numbers of erased persons. They contain no images, no model weights, and no shard keys or salts.
Model snapshots (`*.pkl`) and keys were deliberately left out.

| Folder or file | Paper | Written by |
| --- | --- | --- |
| `celeba_certificates/` | Table 2, Section 7.2 (10 seeds, learning rate 1e-3) | `celeba_compare.py --rvsa-lr 1e-3` |
| `celeba_relearning/` | Table 4, Section 7.2.1 | `celeba_relearn.py` |
| `celeba_placebo/` | Section 7.2, finding 4 | `celeba_placebo.py` |
| `celeba_exact_check.json` | Section 7.1, bitwise check in the main setting (all 10 seeds) | `celeba_exact_check.py` |
| `celeba_request_cost_seed0.json` | Section 7.4, 16 single-person requests | `celeba_request_cost.py` |
| `celeba_robustness_lr3e-3/` | Section 7.2, finding 7 (5 seeds, learning rate 3e-3) | `celeba_compare.py` |
| `idd_region/unconstrained/` | Table 5, 47% row (seeds 0–2) | `idd_region.py` |
| `idd_region/density_0.3`, `_0.6`, `_0.9` | Table 5 and Fig. 4 (seeds 0–1 at each density) | `idd_region.py --coverage d --rounds 2` |
| `idd_request_cost_seed0.json` | Section 7.4, 10 single-person requests | `idd_request_cost.py` |
| `idd_certify/cov0.9/` | Section 7.3, Table 6 and Fig. 5: certificates on road scenes (seeds 0–2, 52 persons per batch) | `idd_certify.py --coverage 0.9 --seeds 0 1 2 --methods exact noop neggrad130 salun130` |
| `figures/` | Fig. 2 (`fig_views`) and Fig. 5 (`fig_segmentation`) | `make_figures.py [--with-seg]` |
| `utility_vs_shards/` | Table 7 | `celeba_utility_vs_shards.py` |
| `celeba_n52/` | Section 7.2, Table 3 and Fig. 3 (including the 130-step NegGrad+ and SalUn runs added after the predictions): confirmatory batches of 52 persons (seeds 100–102); `predictions.json` was committed (38a2208) before the runs | `celeba_compare.py --train-ids 160 --erase-per-shard 13` |
| `idd_region/density_0.9/` (method `sisa_redact`) | Section 7.3, redact-SISA baseline | `idd_region.py --coverage 0.9 --rounds 2 --methods rvsa sisa sisa_redact` |

To recompute Table 2, Table 3, Table 4 and the calibration checks from these files (no GPU needed):

```bash
python examples/pooled_analysis.py
```
