# Reproduction

## What "reproduce" means here

`python -m fraud.run reproduce-v59 --check` re-runs the stacking stage of
`step59` on the **same artifact set** and asserts that the resulting test
ranking is identical to `reference/submission_v59_best_single_cv.csv`:

| gate | threshold |
|---|---|
| row count / id order | 299,984 rows, ids equal to `test.csv` |
| Spearman (all rows) | ≥ 0.99999 |
| max abs difference of the submitted values | ≤ 1e-9 |

AUC is rank-invariant, so a byte-identical CSV is not the target — an identical
ordering is. In practice both hold.

## The artifact set

The stack reads 531 files (~2.3 GB): every OOF/test pair produced by the base
models, plus the public packs. They live in `artifacts/` and are **not** in git
(`busyaprime/oof.npy` alone is 145 MB, over GitHub's hard limit).

```
artifacts/
├─ public_oofs/     public Kaggle notebook outputs, same split as ours
├─ oof_and_preds/   our 117 (oof, test) pairs
└─ public_frontier/ 3 public frontier csv + 2 pack npz used for the reference blend
```

They are frozen: `reference/assets_manifest.sha256` pins every file.

### Option A — the machine this repo was built on

Nothing to do, run the command.

### Option B — fresh clone

1. Competition data → `data/train.csv`, `data/test.csv`.
2. Public packs → `artifacts/public_oofs/`. Each folder carries the author's
   README and the Kaggle dataset slug; the pinned `README.md` lists all sources:
   goodpjw2008's OOF bank (70 members), mathsonchain, q17 rank-1 streams,
   wide_lm, busyaprime, yekenot TabM, Weni Mohamed's BPE/RealMLP/TabM pack,
   DavutKursun's XGB-GLM bag.
3. Our own 117 pairs → `artifacts/oof_and_preds/`. Either regenerate them
   (`scripts/` in `legacy/` show how; ~hours on a GPU) or restore them from the
   archive you saved next to this repo.
4. `python -m fraud.assets verify` — expects `assets OK`.

If the manifest reports `missing:` lines, the closure is incomplete and the v59
score will drift. Do not prune files to save space before a verified run: the
pool is filtered by AUC and de-duplicated by correlation over the *whole* set,
so removing a member changes which members survive.

## Running the other stages

```bash
python -m fraud.run eda         # shapes, dtypes, fraud rate, per-column report
python -m fraud.run baseline    # 5-fold LightGBM, OOF AUC 0.9458
```

The baseline is the reference point the whole escalation was measured against.

## Costs

`reproduce-v59` is CPU-only and dominated by the nested Powell blend: it fits
one logistic regression per grid point per fold, twice (public tri-space, own
check), then 5 Powell searches over 6 candidates. On the build machine it runs
in minutes; no GPU required. Training the base models from scratch is the
expensive part and is not needed for reproduction.

## Known version sensitivity

Built with `pandas 3.0.5`, `numpy 2.5.2`, `scipy 1.18.1`,
`scikit-learn 1.5.2`, `lightgbm 4.7.0` on Python 3.12. `LogisticRegression`
solver tolerances and LightGBM's `num_boost_round=85` are reproducible across
patch versions, but expect a tiny drift (≪ 1e-9 is not guaranteed) on a
different BLAS. `--check` will tell you.
