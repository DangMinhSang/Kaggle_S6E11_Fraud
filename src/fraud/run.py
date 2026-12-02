"""Command line entry point.

    python -m fraud.run eda
    python -m fraud.run baseline
    python -m fraud.run reproduce-v59 [--check]

Only ``reproduce-v59`` is required to reach the headline submission; ``eda`` and
``baseline`` exist so the report can be regenerated from scratch.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import assets as assets_mod
from .io import data_dir, load_target, load_train_test, make_folds, resolve_root
from .zones import ZONE_COLS

REFERENCE = "reference/submission_v59_best_single_cv.csv"


def _load_frames(root: Path, full: bool = False):
    usecols = None if full else ZONE_COLS + ["is_fraud"]
    train, test = load_train_test(data_dir(root), usecols=usecols)
    return train, test


def cmd_eda(root: Path, args) -> int:
    train, test = _load_frames(root, full=True)
    print(f"train {train.shape}  test {test.shape}")
    rate = train["is_fraud"].mean()
    print(f"fraud rate {rate:.5f} ({int(train['is_fraud'].sum())} positives)")
    print(f"imbalance 1:{int((1 - rate) / rate)}")
    rows = []
    for c in train.columns:
        in_test = c in test.columns
        rows.append({
            "column": c,
            "dtype": str(train[c].dtype),
            "train_null": int(train[c].isna().sum()),
            "test_null": int(test[c].isna().sum()) if in_test else "n/a",
            "train_nunique": int(train[c].nunique()),
            "test_nunique": int(test[c].nunique()) if in_test else "n/a",
        })
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def cmd_baseline(root: Path, args) -> int:
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    from .io import CAT_COLS

    train, test = _load_frames(root, full=True)
    features = [c for c in test.columns if c != "id"]
    for c in CAT_COLS:
        train[c] = train[c].astype("category")
        test[c] = test[c].astype("category")

    y = load_target(train)
    folds = make_folds(y)
    params = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=63,
                  min_child_samples=100, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=1.0,
                  random_state=42, n_jobs=-1, verbose=-1)

    oof = np.zeros(len(train), dtype=np.float32)
    tst = np.zeros(len(test), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds, 1):
        model = lgb.LGBMClassifier(**params, n_estimators=3000)
        model.fit(train.iloc[tr][features], y[tr], eval_set=[(train.iloc[va][features], y[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(period=0)])
        oof[va] = model.predict_proba(train.iloc[va][features])[:, 1]
        tst += model.predict_proba(test[features])[:, 1] / len(folds)
        print(f"  fold {fold} AUC {roc_auc_score(y[va], oof[va]):.6f}")

    print(f"OOF AUC {roc_auc_score(y, oof):.6f}")
    out = root / "outputs"
    out.mkdir(exist_ok=True)
    np.save(out / "oof_lgb_baseline.npy", oof)
    np.save(out / "test_lgb_baseline.npy", tst)
    return 0


def _gate(repro: np.ndarray, ref: np.ndarray, ids: np.ndarray) -> bool:
    ok = True
    if len(repro) != len(ref):
        print(f"  FAIL length {len(repro)} != {len(ref)}")
        return False
    rho = float(spearmanr(repro, ref).statistic)
    top_rho = float(spearmanr(repro[:5000], ref[:5000]).statistic)
    max_dev = float(np.abs(repro - ref).max())
    print(f"  spearman(all)  = {rho:.8f}")
    print(f"  spearman(top5k)= {top_rho:.8f}")
    print(f"  max|diff|      = {max_dev:.3e}")
    if rho < 0.99999:
        print("  FAIL spearman < 0.99999")
        ok = False
    if max_dev > 1e-9:
        print("  FAIL max deviation > 1e-9")
        ok = False
    print(f"  ids aligned    = {bool(np.all(np.isfinite(ids)))}")
    return ok


def cmd_reproduce(root: Path, args) -> int:
    from .stack import run_v59

    t0 = time.time()
    artifacts = root / "artifacts"
    problems = assets_mod.verify_assets(artifacts, root / "reference" / assets_mod.MANIFEST_NAME)
    if problems:
        print(f"[assets] {len(problems)} problem(s); first 10:")
        for p in problems[:10]:
            print(f"  {p}")
        if args.strict_assets:
            return 1
    else:
        print("[assets] manifest OK")

    train, test = _load_frames(root)
    out = root / "outputs"
    pred, info = run_v59(train, test, artifacts, out)
    print(json.dumps(info, indent=2, default=str))

    if args.check:
        ref_path = root / REFERENCE
        if not ref_path.exists():
            print(f"[check] reference missing: {ref_path}")
            return 1
        ref = pd.read_csv(ref_path).set_index("id").loc[test["id"].to_numpy()]["is_fraud"].to_numpy()
        ok = _gate(pred, ref, test["id"].to_numpy())
        print(f"[check] {'PASS' if ok else 'FAIL'} in {time.time() - t0:.1f}s")
        return 0 if ok else 1
    print(f"done in {time.time() - t0:.1f}s -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraud")
    parser.add_argument("command", choices=["eda", "baseline", "reproduce-v59"])
    parser.add_argument("--root", default=None, help="project root (default: auto)")
    parser.add_argument("--check", action="store_true", help="compare with reference and gate")
    parser.add_argument("--strict-assets", action="store_true", help="abort on manifest mismatch")
    args = parser.parse_args(argv)

    root = resolve_root(args.root)
    handlers = {"eda": cmd_eda, "baseline": cmd_baseline, "reproduce-v59": cmd_reproduce}
    return handlers[args.command](root, args)


if __name__ == "__main__":
    sys.exit(main())
