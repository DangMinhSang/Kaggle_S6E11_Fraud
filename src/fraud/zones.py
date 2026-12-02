"""Zero-fraud zones and rank-offset post-processing.

A large part of the private-score gain comes from a data-generating-process
observation: below certain ``merchant_risk_score`` / ``velocity_score`` levels
no transaction is fraudulent. Those rows are pushed to the bottom of the ranking
with fixed offsets, which protects the AUC floor while all remaining ranking
power is spent inside the contested band.

Zone definitions are copied verbatim from the v59/v100/v164 lineage; do not
"simplify" the thresholds, they were fitted on the shared split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import U

# columns whose being zero marks a "clean" transaction
CLEAN_FLAGS = [
    "is_new_merchant",
    "is_foreign_transaction",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

# columns read by the zone builders (plus the target when training)
ZONE_COLS = [
    "id",
    "merchant_risk_score",
    "velocity_score",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "customer_age",
    "amount_usd",
    "auth_method",
    "cvv_retry_count",
    "prior_disputes",
    *CLEAN_FLAGS,
]


def build_4tier_masks(df: pd.DataFrame):
    """Four nested zero-fraud tiers (v59 lineage), shallowest first.

    ``cl`` is step59's ``rsum == 0``: all six clean flags zero, no CVV retry and
    no prior dispute. Written out because ``rsum`` is an intermediate there.
    """
    mr = df["merchant_risk_score"].to_numpy(dtype=np.float64)
    vs = df["velocity_score"].to_numpy(dtype=np.float64)
    cl = (df["cvv_retry_count"].to_numpy() == 0) & (df["prior_disputes"].to_numpy() == 0)
    for c in CLEAN_FLAGS:
        cl &= df[c].to_numpy(dtype=np.float64) <= 0.5
    z1 = mr < 13.1
    z2 = (vs <= 4.1) & (mr <= 20.0) & (~z1)
    z3 = cl & (vs <= 4.1) & (mr <= 33.8) & (~(z1 | z2))
    z4 = cl & (vs <= 6.0) & (mr <= 25.0) & (~(z1 | z2 | z3))
    active = ~(z1 | z2 | z3 | z4)
    return z1, z2, z3, z4, active


def get_z14_zones(df: pd.DataFrame):
    """Hierarchical Z1/Z3/Z14 zones used by the v100/v164 submissions."""
    clean = np.ones(len(df), dtype=bool)
    for c in CLEAN_FLAGS:
        clean &= df[c].to_numpy(dtype=np.float64) == 0.0
    r = df["merchant_risk_score"].to_numpy(dtype=np.float64)
    v = df["velocity_score"].to_numpy(dtype=np.float64)
    hrs = df["hours_since_last_txn"].to_numpy(dtype=np.float64)
    txn = df["txn_count_last_24h"].to_numpy(dtype=np.float64)
    dst = df["distance_from_home_km"].to_numpy(dtype=np.float64)
    auth = df["auth_method"].to_numpy()
    bio = auth == "Biometric"
    pin = auth == "PIN"

    z_base = (
        (r < 13.1)
        | ((v <= 4.1) & (r <= 21.5))
        | ((v <= 5.8) & (r <= 20.1))
        | ((v <= 10.0) & (r <= 13.6))
        | (
            clean
            & (
                ((v <= 4.1) & (r <= 34.6))
                | ((v <= 6.0) & (r <= 25.3))
                | ((v <= 10.0) & (r <= 16.8))
            )
        )
    )
    z_t1_new = (
        (clean & (hrs <= 1.70) & (v <= 10.0))
        | (clean & (txn <= 1.0) & (v <= 16.0) & (r <= 25.0))
        | (clean & (dst <= 5.3) & (v <= 16.0) & (r <= 23.5))
    ) & (~z_base)
    z_t2_new = (
        (clean & bio & (v <= 8.0) & (r <= 60.0))
        | (clean & bio & (v <= 16.0) & (r <= 28.0))
        | (clean & pin & (v <= 10.0) & (r <= 31.5))
        | (clean & (v <= 18.0) & (r <= 16.2))
    ) & (~(z_base | z_t1_new))
    return z_base, z_t1_new, z_t2_new


def apply_4tier(score: np.ndarray, masks) -> np.ndarray:
    """Rank inside the active band, push zero-fraud tiers down by 2/4/6/8."""
    z1, z2, z3, z4, active = masks
    full = np.empty(len(score), dtype=np.float64)
    full[active] = U(score[active])
    full[z4] = U(score[z4]) - 2.0
    full[z3] = U(score[z3]) - 4.0
    full[z2] = U(score[z2]) - 6.0
    full[z1] = U(score[z1]) - 8.0
    return U(full)


def apply_hierarchical_z14(score: np.ndarray, z_base, z_t1_new, z_t2_safe) -> np.ndarray:
    """Rank inside the active band, push Z1/Z3/Z14 tiers down by 6/4/2."""
    active = ~(z_base | z_t1_new | z_t2_safe)
    full = np.empty(len(score), dtype=np.float64)
    full[active] = U(score[active])
    if z_t2_safe.any():
        full[z_t2_safe] = U(score[z_t2_safe]) - 2.0
    if z_t1_new.any():
        full[z_t1_new] = U(score[z_t1_new]) - 4.0
    if z_base.any():
        full[z_base] = U(score[z_base]) - 6.0
    return U(full)


def apply_zero_fraud(score: np.ndarray, masks) -> np.ndarray:
    """``apply_4tier`` under its earlier name."""
    return apply_4tier(score, masks)
