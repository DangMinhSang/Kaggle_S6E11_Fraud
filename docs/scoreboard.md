# Scoreboard — all 148 submissions

Raw table: [`reference/scores.csv`](../reference/scores.csv). The private column
is what decides the medal; the public column is 30% of the test set.

## Top of the private board

| # | submission | private | public | Δ (private − public) |
|---|---|---|---|---|
| 1 | `submission_v59_best_single_cv.csv` | **0.94949** | 0.95293 | −0.0034 |
| 2 | `submission_v100_logit_clean_g000_private_hedge.csv` | 0.94945 | 0.95306 | −0.0036 |
| 3 | `sub_track2_super_cleanshield_v2_z14.csv` | 0.94941 | 0.95253 | −0.0031 |
| 4 | `submission_v98_v77_deid_clean.csv` | 0.94941 | 0.95315 | −0.0037 |
| 5 | `submission_v93_pure201_zeroleak_peak_cv.csv` | 0.94920 | 0.95344 | −0.0042 |

## Top of the public board

| # | submission | public | private | Δ |
|---|---|---|---|---|
| 1 | `sub_t1_s167_FINAL_S1_consensus_R2_R3_tight92.csv` | **0.95804** | 0.94595 | −0.0121 |
| 2 | `sub_t1_s166_R3_tight90_scale450_sharp124.csv` | 0.95804 | 0.94598 | −0.0121 |
| 3 | `sub_t1_s166_R1_q2fam_scale320_sharp116.csv` | 0.95803 | 0.94603 | −0.0120 |
| 4 | `sub_t1_s165_Q2_scale225_sharp108.csv` | 0.95803 | 0.94601 | −0.0120 |

## The lesson

```
public  +0.0120  -->  private -0.0035
```

Every member of the `track1_spearhead` ladder (steps 140–167) is a blend with
public-frontier submissions. It climbs the public board and gives back private
score, because the frontier files are fitted to the 30% slice that the public
board shows. The CV-only stacks (`v59`, `v100`, `v98`, track2) sit 0.0035 above
them privately with **less** public score.

Caveat worth stating in the report: with 3,000+ teams, 0.0035 is roughly a
few hundred places, so this is not noise.

## Middle band (pure-CV stacks, steps 74–93)

| submission | private | public |
|---|---|---|
| `submission_v86_mostfolds_pureL1_cv.csv` | 0.94914 | 0.95353 |
| `submission_v77_pure_L1_peak_cv.csv` | 0.94887 | 0.95356 |
| `submission_v76_super_wide_cv_v2.csv` | 0.94913 | 0.95350 |
| `submission_v74_grandmaster_meta_cv.csv` | 0.94832 | 0.95311 |

## Low band (early pipeline)

| submission | private | public | stage |
|---|---|---|---|
| `submission_baseline.csv` | 0.94313 | 0.94655 | 5-fold LightGBM |
| `submission_top5pct.csv` | 0.94359 | 0.94708 | ensemble |
| `my_best_model.csv` | 0.94678 | 0.94972 | FE + LGB |
| `submission_step3_fe_lgb.csv` | — | — | not scored |

## Progression of the best private score

| step | private best | what changed |
|---|---|---|
| baseline | 0.9431 | plain 5-fold LightGBM |
| 3 | 0.9468 | feature engineering |
| 8 | 0.9487 | multi-model suite |
| 36–54 | 0.9484 | public-frontier blending (public peaks, private does not) |
| 59 | **0.9495** | pure-CV nested direct-AUC stack |
| 74–93 | 0.9492 | pure-L1 / exact Newton variants, no further gain |
| 100–167 | 0.9495 | logit de-id, zone refinements — flat |

The curve plateaus at 0.9495 after step 59. Steps 100–167 add effort, not score
on the private board; steps 140–167 actively subtract from it. That is why this
repository stops at 59.
