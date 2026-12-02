"""Rank-space transforms.

AUC only cares about ordering, so every model score is first mapped to a rank
in (0, 1), then optionally to logit or probit space. Keeping all stages in the
same rank space is what makes the blend stable on the private split.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logit, ndtri

# std of logit(U) for a uniform rank, used to put L64 on a ~unit scale
LOGIT_STD = 1.8137993642342178


def U(v: np.ndarray) -> np.ndarray:
    """Rank transform to (0, 1), ties broken by stable sort order."""
    v = np.asarray(v, dtype=np.float64).ravel()
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), dtype=np.float64)
    ranks[order] = np.arange(1, len(v) + 1, dtype=np.float64)
    return (ranks - 0.5) / float(len(v))


def logit_rank(v: np.ndarray) -> np.ndarray:
    """Raw logit of the rank (step59 lineage)."""
    return logit(np.clip(U(v), 1e-6, 1.0 - 1e-6))


def L64(v: np.ndarray) -> np.ndarray:
    """Logit of the rank scaled to ~unit std (step100 lineage)."""
    return logit_rank(v) / LOGIT_STD


def P64(v: np.ndarray) -> np.ndarray:
    """Probit (inverse normal CDF) of the rank."""
    return ndtri(np.clip(U(v), 1e-6, 1.0 - 1e-6))


def align_per_fold(oof: np.ndarray, folds: list, fn=L64) -> np.ndarray:
    """Re-rank an OOF vector inside each validation fold to remove fold drift.

    ``fn`` is ``L64`` (scaled logit) for the v100 lineage and ``logit_rank`` for
    v59. Any monotone map gives the same per-fold AUC.
    """
    out = np.empty(len(oof), dtype=np.float64)
    for _, va in folds:
        out[va] = fn(oof[va])
    return out


def per_fold_transform_pair(oof_v: np.ndarray, tst_v: np.ndarray, folds: list):
    """Return (Logit, Probit, RawLogit) views of an (oof, test) model pair.

    OOF is normalised inside each fold; test is normalised globally. No target
    values are touched, so this adds no leakage.
    """
    o = np.asarray(oof_v, dtype=np.float64).ravel()
    t = np.asarray(tst_v, dtype=np.float64).ravel()

    vmin = min(float(np.min(o)), float(np.min(t)))
    vmax = max(float(np.max(o)), float(np.max(t)))
    if vmin >= -1e-5 and vmax <= 1.0 + 1e-5:
        o_raw = logit(np.clip(o, 1e-6, 1.0 - 1e-6))
        t_raw = logit(np.clip(t, 1e-6, 1.0 - 1e-6))
    else:
        lo, hi = np.quantile(o, [0.0001, 0.9999])
        o_raw = np.clip(o, lo, hi)
        t_raw = np.clip(t, lo, hi)

    Ro = np.empty(len(o), dtype=np.float32)
    Lo = np.empty(len(o), dtype=np.float32)
    Po = np.empty(len(o), dtype=np.float32)

    for _, va in folds:
        ov = o_raw[va]
        Ro[va] = ((ov - ov.mean()) / (ov.std() + 1e-8)).astype(np.float32)
        u_va = np.clip(U(o[va]), 1e-6, 1.0 - 1e-6)
        Lo[va] = (logit(u_va) / LOGIT_STD).astype(np.float32)
        Po[va] = ndtri(u_va).astype(np.float32)

    Rt = ((t_raw - t_raw.mean()) / (t_raw.std() + 1e-8)).astype(np.float32)
    u_t = np.clip(U(t), 1e-6, 1.0 - 1e-6)
    Lt = (logit(u_t) / LOGIT_STD).astype(np.float32)
    Pt = ndtri(u_t).astype(np.float32)
    return Lo, Lt, Po, Pt, Ro, Rt


def quantile_match(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Reassign ``src`` the sorted value distribution of ``ref``."""
    ref_sorted = np.sort(np.asarray(ref, dtype=np.float64).ravel())
    order = np.argsort(np.asarray(src, dtype=np.float64).ravel(), kind="mergesort")
    out = np.empty_like(ref_sorted)
    out[order] = ref_sorted
    return out
