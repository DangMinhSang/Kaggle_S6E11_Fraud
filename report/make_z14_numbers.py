"""Recompute the Z1-Z14 hierarchical zone stats described in additional.pdf."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

FLAGS8 = [
    "cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction",
    "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
SIX = FLAGS8[2:]

tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
y = tr["is_fraud"].to_numpy()

out = {
    "n_total": len(tr) + len(te),
    "n_train": len(tr),
    "n_test": len(te),
}


def z14(df):
    clean = np.ones(len(df), dtype=bool)
    for c in SIX:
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
        | (clean & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8))))
    )
    z_t1 = (
        (clean & (hrs <= 1.70) & (v <= 10.0))
        | (clean & (txn <= 1.0) & (v <= 16.0) & (r <= 25.0))
        | (clean & (dst <= 5.3) & (v <= 16.0) & (r <= 23.5))
    ) & (~z_base)
    z_t2 = (
        (clean & bio & (v <= 8.0) & (r <= 60.0))
        | (clean & bio & (v <= 16.0) & (r <= 28.0))
        | (clean & pin & (v <= 10.0) & (r <= 31.5))
        | (clean & (v <= 18.0) & (r <= 16.2))
    ) & (~(z_base | z_t1))
    return z_base, z_t1, z_t2


zb, zt1, zt2 = z14(tr)
tot = zb | zt1 | zt2
for name, m in [("z_base", zb), ("z_t1", zt1), ("z_t2", zt2), ("union", tot)]:
    out[name] = {"n": int(m.sum()), "rate": float(y[m].mean()) if m.sum() else 0.0,
                 "pct": float(100.0 * m.mean())}

# 8-flag clean definition on train (for the "clean" row)
clean8 = np.ones(len(tr), dtype=bool)
for c in FLAGS8:
    clean8 &= tr[c].to_numpy(dtype=np.float64) == 0.0
out["clean8"] = {"n": int(clean8.sum()), "rate": float(y[clean8].mean())}

# test-side counts (so the report can quote them)
zb_t, zt1_t, zt2_t = z14(te)
out["test_union_n"] = int((zb_t | zt1_t | zt2_t).sum())
out["test_active_n"] = int((~(zb_t | zt1_t | zt2_t)).sum())

Path("report/numbers_z14.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
