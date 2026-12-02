# Architecture

## 1. Problem

| item | value |
|---|---|
| rows (train / test) | 699,960 / 299,984 |
| columns | 26 (25 features + `is_fraud`) |
| positive rate | 1.6699% (11,689 rows) |
| metric | ROC-AUC |
| split used everywhere | `StratifiedKFold(5, shuffle, random_state=42)` |

Two thirds of the score comes from *packing many independent models into one
ranking*, one third from a structural observation about the data generating
process (section 4).

## 2. Pipeline

```
                       data/train.csv, test.csv
                                 │
        ┌────────────────────────┴────────────────────────┐
        │                                                 │
  our base models                                  public OOF packs
  LightGBM / XGBoost / CatBoost /                  (same split, same row order)
  GLM-boost / EBM / RealMLP / TabM /                     │
  TabICLv2 / BPE-digit / GPT-2 LM                        │
        │                                                 │
        └────────────────────┬────────────────────────────┘
                             │
              (oof, test) pair for every member
                             │
        ┌────────────────────▼────────────────────┐
        │ filter: full-OOF AUC >= 0.90            │
        │ dedup: corr > 0.99995 on 60k subsample  │
        └────────────────────┬────────────────────┘
                             │
        per-fold rank alignment:  L64 / P64 / raw-logit
                             │
        ┌────────────────────▼────────────────────┐
        │ L2 logistic on the ACTIVE MANIFOLD      │  <- zones in section 4
        │ (zero-fraud rows removed from the fit)  │
        └────────────────────┬────────────────────┘
                             │
   four extra candidates: tail-weighted L2, smooth context-poly logistic,
   fixed-round residual LightGBM (init_score = base score)
                             │
        ┌────────────────────▼────────────────────┐
        │ nested direct-AUC blend                 │
        │ Powell over 4 folds, scored on the 5th  │
        └────────────────────┬────────────────────┘
                             │
              apply 4-tier rank offsets  ->  submission
```

Every transformation is monotone in the model score, and nothing touches `y`
except the learners themselves, so the stage-wise AUCs are comparable.

## 3. Rank spaces

| name | formula | why |
|---|---|---|
| `U` | `(rank - 0.5) / n` | removes any scale/calibration difference |
| `L64` | `logit(U) / 1.8138` | ~unit std, well behaved in the tails |
| `P64` | `ndtri(U)` | probit; used by the Powell blend |
| raw logit | `logit(prob)` clipped to train quantiles | keeps the model's own scale |

`align_per_fold` re-applies the transform *inside each validation fold*, which
removes the fold-offset drift that otherwise shows up as a 5-fold mean ~15 pts
below the full-OOF AUC.

## 4. Zero-fraud zones

Fitted thresholds on the shared split. `clean` means all six risk flags are
zero **and** `cvv_retry_count == 0` **and** `prior_disputes == 0`.

| tier | condition | offset |
|---|---|---|
| Z1 | `merchant_risk_score < 13.1` | −8 |
| Z2 | `velocity_score ≤ 4.1` and `merchant_risk_score ≤ 20.0` | −6 |
| Z3 | `clean` and `velocity_score ≤ 4.1` and `merchant_risk_score ≤ 33.8` | −4 |
| Z4 | `clean` and `velocity_score ≤ 6.0` and `merchant_risk_score ≤ 25.0` | −2 |
| active | everything else | 0 |

`apply_4tier` ranks inside the active band only and adds the offsets; the result
is re-ranked. Tiers overlap, so they are applied deepest-first (Z1 last).

A second hierarchy (`Z14`) adds time/distance tiers on top for the v100/v164
submissions:

| tier | condition | offset |
|---|---|---|
| base | Z1, or velocity/risk pairs up to (10.0, 13.6) | −6 |
| t1 | clean and (`hours ≤ 1.70`, or `txn_count ≤ 1`, or `distance ≤ 5.3`) | −4 |
| t2 | clean and (Biometric ≤ (8.0, 60.0), PIN ≤ (10.0, 31.5), …) | −2 |

## 5. Why the private score beats the public one

The public leaderboard is 30% of the test set; the private board is the rest.
Blending in public-frontier submissions (`step140…step167`) fits that 30% and
loses ordering information on the remaining rows. The v59 stack never looks at
the leaderboard at all — it only optimises AUC on held-out folds — which is why
it is the most robust of the five kept files. See
[docs/scoreboard.md](scoreboard.md).
