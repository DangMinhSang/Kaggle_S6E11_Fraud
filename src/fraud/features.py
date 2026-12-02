"""Feature engineering + leak-free OOF target encoding (step3 lineage).

All group statistics are computed on the concatenated train/test frames, so no
target is involved; the target encoding is fitted out-of-fold with smoothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .io import CAT_COLS, N_SPLITS, SEED, TARGET, reduce_mem_usage
from .zones import CLEAN_FLAGS

CROSSES = {
    "auth_x_channel": ("auth_method", "channel"),
    "mcat_x_auth": ("merchant_category", "auth_method"),
    "channel_x_device": ("channel", "device_type"),
}
TE_COLS = [
    *CAT_COLS,
    "auth_x_channel", "mcat_x_auth", "channel_x_device",
    "cvv_retry_count", "prior_disputes", "total_risk_flags",
]
SMOOTHING = 20.0


def build_features(train: pd.DataFrame, test: pd.DataFrame, orig: pd.DataFrame | None = None):
    """Return ``(train_fe, test_fe, orig_fe, cat_cols)``."""
    dfs = [train, test] + ([orig] if orig is not None else [])
    full = pd.concat(dfs, axis=0, ignore_index=True)

    for c in CLEAN_FLAGS:
        full[c] = full[c].astype(np.int8)

    full["total_risk_flags"] = full[CLEAN_FLAGS].sum(axis=1).astype(np.int8)
    full["risk_flags_x_cvv"] = (full["total_risk_flags"] * (full["cvv_retry_count"] + 1)).astype(np.int16)
    full["risk_flags_x_mscore"] = (full["total_risk_flags"] * full["merchant_risk_score"]).astype(np.float32)

    full["mscore_x_vscore"] = (full["merchant_risk_score"] * full["velocity_score"]).astype(np.float32)
    full["mscore_div_vscore"] = (full["merchant_risk_score"] / (full["velocity_score"] + 1.0)).astype(np.float32)
    full["cvv_x_mscore"] = (full["cvv_retry_count"] * full["merchant_risk_score"]).astype(np.float32)
    full["cvv_x_vscore"] = (full["cvv_retry_count"] * full["velocity_score"]).astype(np.float32)
    full["disputes_x_cvv"] = (full["prior_disputes"] * (full["cvv_retry_count"] + 1)).astype(np.int16)

    full["amount_to_balance_ratio"] = (full["amount_usd"] / (full["account_balance_usd"] + 1.0)).astype(np.float32)
    full["balance_left_usd"] = (full["account_balance_usd"] - full["amount_usd"]).astype(np.float32)
    full["log_amount_usd"] = np.log1p(np.maximum(0, full["amount_usd"])).astype(np.float32)
    full["amount_fractional"] = (full["amount_usd"] - np.floor(full["amount_usd"])).astype(np.float32)

    full["txn_intensity"] = (full["txn_count_last_24h"] / (full["hours_since_last_txn"] + 0.1)).astype(np.float32)
    full["speed_km_per_hour"] = (full["distance_from_home_km"] / (full["hours_since_last_txn"] + 0.1)).astype(np.float32)
    full["card_age_to_cust_age"] = (full["card_age_months"] / (full["customer_age"] * 12.0 + 1.0)).astype(np.float32)

    full["is_late_night"] = ((full["time_of_day_hour"] >= 23) | (full["time_of_day_hour"] <= 5)).astype(np.int8)
    full["is_weekend"] = (full["day_of_week"] >= 5).astype(np.int8)
    full["hour_sin"] = np.sin(2 * np.pi * full["time_of_day_hour"] / 24.0).astype(np.float32)
    full["hour_cos"] = np.cos(2 * np.pi * full["time_of_day_hour"] / 24.0).astype(np.float32)

    for name, (a, b) in CROSSES.items():
        full[name] = full[a].astype(str) + "_" + full[b].astype(str)

    cat_cols = [*CAT_COLS, *CROSSES]

    for grp in ["merchant_category", "auth_method", "auth_x_channel"]:
        for num in ["amount_usd", "merchant_risk_score", "velocity_score"]:
            mean = full.groupby(grp)[num].transform("mean").astype(np.float32)
            std = full.groupby(grp)[num].transform("std").astype(np.float32)
            full[f"{num}_diff_mean_{grp}"] = (full[num] - mean).astype(np.float32)
            full[f"{num}_zscore_{grp}"] = ((full[num] - mean) / (std + 1e-5)).astype(np.float32)

    for col in ["merchant_risk_score", "velocity_score", "amount_usd", "distance_from_home_km", *cat_cols]:
        freq = full[col].value_counts()
        full[f"{col}_freq"] = full[col].map(freq).astype(np.int32)

    for col in cat_cols:
        full[col] = full[col].astype("category")

    n_train, n_test = len(train), len(test)
    train_fe = reduce_mem_usage(full.iloc[:n_train].copy(), name="TRAIN_FE", verbose=True)
    test_fe = reduce_mem_usage(full.iloc[n_train:n_train + n_test].copy(), name="TEST_FE", verbose=True)
    orig_fe = None
    if orig is not None:
        orig_fe = reduce_mem_usage(full.iloc[n_train + n_test:].copy(), name="ORIG_FE", verbose=True)
    return train_fe, test_fe, orig_fe, cat_cols


def add_oof_target_encoding(train_fe: pd.DataFrame, test_fe: pd.DataFrame,
                            orig_fe: pd.DataFrame | None = None, smoothing: float = SMOOTHING):
    """Smoothed out-of-fold target encoding; test uses full-train statistics."""
    y = train_fe[TARGET].astype(np.int8)
    global_mean = float(y.mean())
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for col in TE_COLS:
        name = f"TE_{col}"
        train_fe[name] = np.nan
        for tr_idx, val_idx in skf.split(train_fe, y):
            sub = train_fe.iloc[tr_idx]
            stats = sub.groupby(col, observed=False)[TARGET].agg(["count", "mean"])
            smooth = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
            train_fe.iloc[val_idx, train_fe.columns.get_loc(name)] = (
                train_fe.iloc[val_idx][col].map(smooth).astype(np.float32))
        train_fe[name] = train_fe[name].fillna(global_mean).astype(np.float32)

        full_stats = train_fe.groupby(col, observed=False)[TARGET].agg(["count", "mean"])
        full_smooth = (full_stats["count"] * full_stats["mean"] + smoothing * global_mean) / (full_stats["count"] + smoothing)
        test_fe[name] = test_fe[col].map(full_smooth).astype(np.float32).fillna(global_mean)
        if orig_fe is not None:
            orig_fe[name] = orig_fe[col].map(full_smooth).astype(np.float32).fillna(global_mean)
    return train_fe, test_fe, orig_fe
