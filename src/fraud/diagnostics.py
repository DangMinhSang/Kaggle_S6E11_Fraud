"""Forensic diagnostics used to choose between candidate submissions.

All measures are computed on test predictions only (no labels needed except
where stated), which is why they could be used during the competition.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .common import P64, U


def spearman_top(pred: np.ndarray, ref: np.ndarray, q: float = 0.95) -> float:
    """Spearman correlation inside the top (1 - q) fraction of ``pred``."""
    m = pred >= np.quantile(pred, q)
    return float(spearmanr(pred[m], ref[m]).statistic)


def overlap_top_k(pred: np.ndarray, ref: np.ndarray, k: int = 5000) -> float:
    """Percentage of the top-k ids shared with the reference ranking."""
    a = set(np.argsort(-np.asarray(pred))[:k])
    b = set(np.argsort(-np.asarray(ref))[:k])
    return 100.0 * len(a & b) / float(k)


def corr_with_id(pred: np.ndarray, ids: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Correlation of the probit score with the row id (drift / leak detector)."""
    p = P64(pred)
    if mask is not None:
        p, ids = p[mask], ids[mask]
    return float(np.corrcoef(p, ids.astype(np.float64))[0, 1])


def inspect_tail(score: np.ndarray, ids: np.ndarray, n_deciles: int = 10, name: str = "") -> dict:
    """Report mean probit per id-decile: a monotone trend flags id drift."""
    p = P64(score)
    z = U(ids.astype(np.float64))
    n = len(p)
    step = n // n_deciles
    means = [float(p[i * step:(i + 1) * step].mean()) for i in range(n_deciles)]
    vals = dict(enumerate(means))
    if name:
        spread = means[0] - means[-1]
        print(f"  {name:34s} | D0={means[0]:+.4f} D9={means[-1]:+.4f} eff={spread / 1.79228:+.4f}")
    return vals
