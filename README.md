# Kaggle S6E11: Predicting Credit Card Fraud

[![private AUC](https://img.shields.io/badge/private%20AUC-0.94949-2ea44f)](#scoreboard)
[![public AUC](https://img.shields.io/badge/public%20AUC-0.95293-blue)](#scoreboard)

Binary fraud classification on 699,960 transactions (1.67% positive), scored by
ROC-AUC. This repository keeps **the code path that produced the highest private
score** and nothing else.

| | submission | private | public |
|---|---|---|---|
| ★ | `submission_v59_best_single_cv.csv` | **0.94949** | 0.95293 |
| 2 | `submission_v100_logit_clean_g000_private_hedge.csv` | 0.94945 | 0.95306 |
| 3 | `sub_track2_super_cleanshield_v2_z14.csv` | 0.94941 | 0.95253 |
| 4 | `submission_v98_v77_deid_clean.csv` | 0.94941 | 0.95315 |
| ref | `sub_t1_s167_FINAL_S1_consensus_R2_R3_tight92.csv` | 0.94595 | **0.95804** |

The last row is why the repository is pruned around v59: the public-frontier
blend gained **+0.012 public** and gave back **−0.0035 private**.

## Quickstart

```bash
python -m pip install -r requirements.txt

# put the competition data in data/ (train.csv, test.csv)
python -m fraud.run eda            # dataset report
python -m fraud.run baseline       # 5-fold LightGBM, OOF AUC 0.9458

# needs the reference artifact set under artifacts/ (see docs/reproduction.md)
python -m fraud.run reproduce-v59 --check
```

`reproduce-v59 --check` writes `outputs/submission_v59_best_single_cv.csv` and
asserts Spearman ≥ 0.99999 and max |Δrank| ≤ 1e-9 against
`reference/submission_v59_best_single_cv.csv`. It exits non-zero on drift, so it
can be used as a CI gate.

`make reproduce-v59` is the same thing through the Makefile.

## Layout

```
src/fraud/         library: transforms, zones, stacking, assets, CLI
scripts/           thin entry points
configs/           pipeline.yaml: folds, zone thresholds, stack grids
reference/         the five headline submissions + SHA256 asset manifest
docs/              architecture, scoreboard, reproduction guide
legacy/            the original 169-step escalation, zipped read-only
data/              competition csv (gitignored)
artifacts/         OOF packs, caches (gitignored, see reproduction guide)
```

## How it works, in one paragraph

Models are trained on one shared split — `StratifiedKFold(5, shuffle,
random_state=42)`. Every model output is mapped to rank space (probit / logit),
so blending needs no calibration. A plain L2 logistic regression runs on the
*active manifold* only: rows below the fitted `merchant_risk_score` /
`velocity_score` thresholds are known zero-fraud and are removed from the fit,
then pushed to the bottom of the ranking with fixed offsets. The final score is
a Powell-optimised AUC blend over 4 folds and scored on the 5th (fully nested).
See [docs/architecture.md](docs/architecture.md).

## Docs

- [docs/architecture.md](docs/architecture.md) — pipeline, zone table, formulas
- [docs/scoreboard.md](docs/scoreboard.md) — all 148 submissions, public vs private
- [docs/reproduction.md](docs/reproduction.md) — how to obtain the artifact set
- [REPORT.md](REPORT.md) — write-up (Vietnamese)

## Attribution

The OOF packs under `artifacts/public_oofs/` are byte copies of public Kaggle
notebook outputs (goodpjw2008's OOF bank, mathsonchain, q17 streams, wide_lm,
busenur/busyaprime, yekenot, Weni Mohamed, DavutKursun). Credit stays with the
authors; their READMEs sit next to the files.
