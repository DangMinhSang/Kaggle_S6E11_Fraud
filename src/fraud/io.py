"""Dataset loading and the shared 5-fold split.

Every model in this project (ours and the public packs under
``artifacts/public_oofs``) is trained on the same split so that OOF columns can
be stacked row by row:

    StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

on ``train.csv`` in file order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

N_TRAIN = 699_960
N_TEST = 299_984
SEED = 42
N_SPLITS = 5
TARGET = "is_fraud"
ID = "id"

CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]


def resolve_root(override: str | None = None) -> Path:
    """Project root: explicit override, ``$FRAUD_ROOT`` or two levels up from src/."""
    if override:
        return Path(override).resolve()
    import os

    env = os.environ.get("FRAUD_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def data_dir(root: Path | None = None) -> Path:
    return (root or resolve_root()) / "data"


def artifacts_dir(root: Path | None = None) -> Path:
    return (root or resolve_root()) / "artifacts"


def reduce_mem_usage(df: pd.DataFrame, name: str = "DataFrame", verbose: bool = False) -> pd.DataFrame:
    """Downcast numeric columns in place; returns ``df``."""
    start_mem = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if pd.api.types.is_bool_dtype(col_type):
            df[col] = df[col].astype(np.int8)
        elif pd.api.types.is_numeric_dtype(col_type):
            c_min, c_max = df[col].min(), df[col].max()
            if pd.isna(c_min) or pd.isna(c_max):
                continue
            if pd.api.types.is_integer_dtype(col_type):
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    if verbose:
        end_mem = df.memory_usage().sum() / 1024**2
        reduction = 100 * (start_mem - end_mem) / start_mem
        print(f"[{name}] RAM: {start_mem:.1f} MB -> {end_mem:.1f} MB (-{reduction:.1f}%)")
    return df


def load_train_test(data_path: Path, usecols: list[str] | None = None):
    """Read train/test csv. Returns ``(train, test)`` without memory downcasting."""
    train = pd.read_csv(data_path / "train.csv", usecols=usecols)
    test_cols = [c for c in train.columns if c != TARGET] if usecols else None
    test = pd.read_csv(data_path / "test.csv", usecols=test_cols)
    return train, test


def load_target(train: pd.DataFrame) -> np.ndarray:
    return train[TARGET].to_numpy(dtype=np.int8)


def make_folds(y: np.ndarray, seed: int = SEED, n_splits: int = N_SPLITS) -> list[tuple[np.ndarray, np.ndarray]]:
    """The shared split. ``y`` is unused beyond stratification, as in the originals."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def find_file(root: Path, patterns: list[str], subdirs: list[str] | None = None) -> Path | None:
    """First ``rglob`` hit for any pattern, searching the usual artifact folders."""
    subdirs = subdirs or ["artifacts/public_frontier", "artifacts/public_oofs", "artifacts/oof_and_preds", "reference"]
    for d in subdirs:
        p = root / d
        if not p.exists():
            continue
        for pat in patterns:
            hits = sorted(p.rglob(pat))
            if hits:
                return hits[0]
    return None


def read_aligned_csv(path: Path, ids: np.ndarray, col: str = TARGET) -> np.ndarray:
    """Read a submission csv and reorder it to ``ids``."""
    df = pd.read_csv(path).set_index(ID, verify_integrity=True)
    return df.loc[ids, col].to_numpy(dtype=np.float64)


def load_csv_aligned(path: Path, ref_ids: np.ndarray) -> np.ndarray:
    """Read an oof/test csv, tolerating ``is_fraud`` / ``pred`` / last column."""
    df = pd.read_csv(path)
    if ID in df.columns:
        df = df.set_index(ID).loc[ref_ids]
        col = TARGET if TARGET in df.columns else ("pred" if "pred" in df.columns else df.columns[-1])
        return df[col].to_numpy(dtype=np.float32)
    return df[df.columns[-1]].to_numpy(dtype=np.float32)
