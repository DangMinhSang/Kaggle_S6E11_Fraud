import json
from pathlib import Path

import numpy as np
import pandas as pd

out = {}
tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
out["n_train"], out["n_test"] = len(tr), len(te)
out["n_cols_train"], out["n_cols_test"] = tr.shape[1], te.shape[1]
y = tr["is_fraud"].to_numpy()
out["n_pos"] = int(y.sum())
out["rate"] = float(y.mean())
out["imbalance"] = int((1 - y.mean()) / y.mean())

# missing values
out["nulls_train"] = int(tr.isna().sum().sum())
out["nulls_test"] = int(te.isna().sum().sum())

# dtypes
cat = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
flags = ["is_new_merchant", "is_foreign_transaction", "used_vpn", "ip_country_mismatch",
         "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
num = [c for c in te.columns if c not in cat and c != "id"]
out["cat_cols"] = cat
out["flag_cols"] = flags
out["num_cols"] = num
out["n_num"], out["n_cat"], out["n_flag"] = len(num), len(cat), len(flags)

# point-biserial correlation with target
corr = {}
for c in num:
    v = tr[c].to_numpy(dtype=float)
    if np.std(v) < 1e-12:
        continue
    corr[c] = float(np.corrcoef(v, y)[0, 1])
out["corr_top"] = sorted(corr.items(), key=lambda kv: -abs(kv[1]))[:12]

# per-zone stats (step59 four-tier)
clean = (tr["cvv_retry_count"].to_numpy() == 0) & (tr["prior_disputes"].to_numpy() == 0)
for c in flags:
    clean &= tr[c].to_numpy() <= 0.5
mr = tr["merchant_risk_score"].to_numpy()
vs = tr["velocity_score"].to_numpy()
z1 = mr < 13.1
z2 = (vs <= 4.1) & (mr <= 20.0) & ~z1
z3 = clean & (vs <= 4.1) & (mr <= 33.8) & ~(z1 | z2)
z4 = clean & (vs <= 6.0) & (mr <= 25.0) & ~(z1 | z2 | z3)
active = ~(z1 | z2 | z3 | z4)
zones = {}
for nm, m in [("z1", z1), ("z2", z2), ("z3", z3), ("z4", z4), ("active", active)]:
    zones[nm] = {"n": int(m.sum()), "rate": float(y[m].mean()) if m.sum() else 0.0}
out["zones"] = zones

# categorical cardinality
out["cardinality"] = {c: int(tr[c].nunique()) for c in cat}

# scoreboard
sc = pd.read_csv("reference/scores.csv")
out["n_submissions"] = len(sc)
out["best_private"] = sc.loc[sc.private.idxmax()].to_dict()
out["best_public"] = sc.loc[sc.public.idxmax()].to_dict()

Path("report/figures").mkdir(parents=True, exist_ok=True)
Path("report/numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k not in ("corr_top", "num_cols", "flag_cols", "cat_cols")}, indent=1, ensure_ascii=False))
print("TOP CORR:")
for k, v in out["corr_top"]:
    print(f"  {k:28s} {v:+.4f}")
