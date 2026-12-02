"""The stacking core that produced ``submission_v59_best_single_cv.csv``.

Pipeline (no target leakage at any stage):

1. load every (oof, test) pair, keep full-OOF AUC >= 0.90, drop near-duplicates
   (corr > 0.99995 over a 60k subsample);
2. map each member to Logit-Rank / Probit-Rank / Raw-Logit space, aligned per fold;
3. fit a plain L2 logistic regression on the active manifold only (zero-fraud
   rows removed) -> the base "tri-space" score;
4. add a tail-weighted variant and two meta learners (smooth context poly,
   fixed-round residual LightGBM);
5. blend the candidates by optimising ROC-AUC directly with Powell on 4 folds
   and scoring on the 5th (fully nested), then apply the 4-tier zone offsets.

Ported from ``step59_grand_cv_breakthrough.py``; the arithmetic is unchanged.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .common import P64, align_per_fold, logit_rank, per_fold_transform_pair
from .io import N_TEST, N_TRAIN, load_csv_aligned
from .zones import CLEAN_FLAGS, apply_4tier, build_4tier_masks

SKIP_OWN = {"lm_glm_anchor", "v56_grand_nn", "v56_grand_l2", "v58_grand_2level"}
MIN_MODEL_AUC = 0.90
DUP_CORR = 0.99995


# --------------------------------------------------------------------------- #
# context matrix + zones (step59 build_context_and_zones)
# --------------------------------------------------------------------------- #
def build_context(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """Return (ctx_tr, ctx_te, masks_tr, masks_te) with step59's column layout.

    Columns: mr, vs, cvv, age, t24, hrs, log_amount, disputes, flag_sum,
    risk_sum, zone_tier.
    """

    def extract(df):
        def num(c):
            return pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        mr, vs, cvv = num("merchant_risk_score"), num("velocity_score"), num("cvv_retry_count")
        age, t24, hrs = num("customer_age"), num("txn_count_last_24h"), num("hours_since_last_txn")
        amt = np.log1p(np.abs(num("amount_usd")))
        dis = num("prior_disputes")

        flag_sum = np.zeros(len(df), dtype=np.float32)
        for c in CLEAN_FLAGS:
            flag_sum += (num(c) > 0.5).astype(np.float32)
        risk_sum = flag_sum + (cvv > 0).astype(np.float32) + (dis > 0).astype(np.float32)
        clean = risk_sum == 0

        z1 = mr < 13.1
        z2 = (vs <= 4.1) & (mr <= 20.0) & (~z1)
        z3 = clean & (vs <= 4.1) & (mr <= 33.8) & (~(z1 | z2))
        z4 = clean & (vs <= 6.0) & (mr <= 25.0) & (~(z1 | z2 | z3))
        active = ~(z1 | z2 | z3 | z4)
        tier = (z1 * 1 + z2 * 2 + z3 * 3 + z4 * 4).astype(np.float32)

        ctx = np.column_stack([mr, vs, cvv, age, t24, hrs, amt, dis, flag_sum, risk_sum, tier])
        return ctx.astype(np.float32), (z1, z2, z3, z4, active)

    ctx_tr, masks_tr = extract(df_train)
    ctx_te, masks_te = extract(df_test)
    return ctx_tr, ctx_te, masks_tr, masks_te


# --------------------------------------------------------------------------- #
# model family (used for the context-average features)
# --------------------------------------------------------------------------- #
def assign_family(name: str) -> str:
    nl = name.lower()
    if nl.startswith("own:"):
        return "OWN"
    if nl.startswith("weni:"):
        return "BPE"
    if any(k in nl for k in ["megayak_5f_lm", "masaya_gpt2", "lm7_5fold", "gpt2_seed2026"]):
        return "LM"
    if "gpdvae" in nl:
        return "GPDVAE"
    if any(k in nl for k in ["realmlp", "rmlp", "tabm", "tabpfn", "gbn", "mlp"]):
        return "NEURAL"
    if any(k in nl for k in ["glm", "ebm", "gam", "slr"]):
        return "GLM_EBM"
    return "GBDT"


# --------------------------------------------------------------------------- #
# pool loading
# --------------------------------------------------------------------------- #
def _valid_pair(o, t) -> bool:
    if o is None or t is None:
        return False
    o = np.asarray(o).ravel()
    t = np.asarray(t).ravel()
    if len(o) != N_TRAIN or len(t) != N_TEST:
        return False
    if not np.isfinite(o).all() or not np.isfinite(t).all():
        return False
    return float(np.std(o)) >= 1e-12 and float(np.std(t)) >= 1e-12


def load_model_pool(artifacts: Path, train_ids: np.ndarray, test_ids: np.ndarray) -> dict:
    """Collect every usable (oof, test) pair from the public and own packs."""
    pub_root = artifacts / "public_oofs"
    own_dir = artifacts / "oof_and_preds"
    raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def add(name: str, o, t):
        if _valid_pair(o, t):
            raw[name] = (np.asarray(o, dtype=np.float32), np.asarray(t, dtype=np.float32))

    q17 = sorted(pub_root.rglob("rank1_q17_streams.npz"))
    if q17:
        with np.load(q17[0], allow_pickle=False) as z:
            for nm in [str(s) for s in z["stream_names"]]:
                ok, tk = f"oof_{nm}", f"test_{nm}"
                if ok in z.files and tk in z.files:
                    add(f"q17:{nm}", z[ok], z[tk])

    for man_p in sorted(pub_root.rglob("manifest.csv")):
        folder = man_p.parent
        if not ((folder / "oof.npy").exists() and (folder / "test.npy").exists()):
            continue
        man = pd.read_csv(man_p)
        if "name" not in man.columns:
            continue
        om = np.load(folder / "oof.npy", allow_pickle=False)
        tm = np.load(folder / "test.npy", allow_pickle=False)
        if om.ndim == 2 and om.shape[0] == N_TRAIN and tm.shape[0] == N_TEST:
            for j, nm in enumerate(man["name"]):
                if j < om.shape[1] and j < tm.shape[1]:
                    add(f"bank:{nm}", om[:, j], tm[:, j])
        del om, tm
        gc.collect()

    for o_p in sorted(pub_root.rglob("tabm_oof.npy")):
        t_p = o_p.with_name("tabm_test.npy")
        if t_p.exists():
            add("b33:tabm", np.load(o_p), np.load(t_p))

    for nm in ["bpe_cat_d3", "bpe_cat_d5", "bpe_glm", "bpe_lgb_l4",
               "realmlp_bpe", "realmlp_bpe_v2", "tabm_bpe"]:
        o_hits = sorted(pub_root.rglob(f"oof_weni_{nm}.npy"))
        t_hits = sorted(pub_root.rglob(f"test_weni_{nm}.npy"))
        if o_hits and t_hits:
            add(f"weni:{nm}", np.load(o_hits[0]), np.load(t_hits[0]))

    for o_p in sorted(pub_root.rglob("yekenot_tabm_pytabkit_oof_preds.csv")):
        t_p = o_p.with_name("yekenot_tabm_pytabkit_submission.csv")
        if t_p.exists():
            add("pin:yek_tabm", load_csv_aligned(o_p, train_ids), load_csv_aligned(t_p, test_ids))

    for o_p in sorted(pub_root.rglob("davutkursun_xgb_glm_bag_oof.csv")):
        t_p = o_p.with_name("davutkursun_xgb_glm_bag_test.csv")
        if t_p.exists():
            add("pin:davut_xgb_glm", load_csv_aligned(o_p, train_ids), load_csv_aligned(t_p, test_ids))

    for o_p in sorted(pub_root.rglob("oof_*.npy")):
        nm = o_p.stem[4:]
        if any(k.endswith(f":{nm}") for k in raw):
            continue
        t_p = o_p.with_name(f"test_{nm}.npy")
        if not t_p.exists():
            continue
        oa = np.load(o_p)
        ta = np.load(t_p)
        if oa.ndim == 1 and len(oa) == N_TRAIN and ta.ndim == 1 and len(ta) == N_TEST:
            add(f"extra:{nm}", oa, ta)

    if own_dir.exists():
        for o_p in sorted(own_dir.glob("oof_*.npy")):
            nm = o_p.stem[4:]
            if nm in SKIP_OWN or nm.startswith(("v56_", "v58_", "v59_")):
                continue
            t_p = own_dir / f"test_{nm}.npy"
            if t_p.exists():
                add(f"own:{nm}", np.load(o_p), np.load(t_p))
    return raw


def dedup_and_split(raw: dict, y: np.ndarray, folds: list, sub_size: int = 60_000):
    """Keep members with 5-fold AUC >= MIN_MODEL_AUC, drop near-copies."""
    sub_idx = np.linspace(0, N_TRAIN - 1, sub_size, dtype=np.int64)
    scored = []
    for name, (oa, ta) in raw.items():
        auc5 = float(np.mean([roc_auc_score(y[va], oa[va]) for _, va in folds]))
        if auc5 >= MIN_MODEL_AUC:
            scored.append((auc5, name, oa, ta))
    scored.sort(key=lambda x: -x[0])

    shared, own = [], []
    signatures = []
    dup = 0
    for auc5, name, oa, ta in scored:
        Lo, Lt, Po, Pt, Ro, Rt = per_fold_transform_pair(oa, ta, folds)
        sig = Po[sub_idx]
        sig = (sig - sig.mean()) / (sig.std() + 1e-8)
        if any(float(np.dot(sig, prev) / len(sig)) > DUP_CORR for prev in signatures):
            dup += 1
            continue
        signatures.append(sig)
        entry = (name, Lo, Lt, Po, Pt, Ro, Rt)
        (own if name.startswith("own:") else shared).append(entry)
    return shared, own, dup


def _stack(members):
    """Turn a member list into (names, L_o, L_t, P_o, P_t, R_o, R_t) arrays."""
    names = [m[0] for m in members]
    out = [names]
    for idx in (1, 2, 3, 4, 5, 6):
        out.append(np.column_stack([m[idx] for m in members]).astype(np.float32))
    return tuple(out)


# --------------------------------------------------------------------------- #
# learners
# --------------------------------------------------------------------------- #
def fit_active_l2(Xo, Xt, y, folds, active_tr, C=0.005, sample_w=None):
    """L2 logistic on the active manifold only -> (oof_raw, oof_aligned, test)."""
    oof_raw = np.zeros(len(y), dtype=np.float64)
    tst = np.zeros(len(Xt), dtype=np.float64)
    for tr, va in folds:
        tr_act = tr[active_tr[tr]]
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=350)
        if sample_w is not None:
            lr.fit(Xo[tr_act], y[tr_act], sample_weight=sample_w[tr_act])
        else:
            lr.fit(Xo[tr_act], y[tr_act])
        oof_raw[va] = lr.decision_function(Xo[va])
        tst += lr.decision_function(Xt) / float(len(folds))
    return oof_raw, align_per_fold(oof_raw, folds, fn=logit_rank), tst


def _eval_5f(oof_aligned, y, folds, masks_tr):
    o4 = apply_4tier(oof_aligned, masks_tr)
    return float(np.mean([roc_auc_score(y[va], o4[va]) for _, va in folds])), o4


def _scan(fit_fn, grid, y, folds, masks_tr, tag):
    """Pick the hyper-parameter with the best 5-fold mean AUC."""
    best = (-1.0, None, None, None, None)
    for param in grid:
        _, oal, tt = fit_fn(param)
        m5, _ = _eval_5f(oal, y, folds, masks_tr)
        print(f"  {tag}={param:<8} | 5f-mean={m5:.6f}")
        if m5 > best[0]:
            best = (m5, param, oal, tt, None)
    return best


def _context_poly_and_residual(X_main_o, X_main_t, X_Lo, X_Lt, use_names, ctx_tr, ctx_te,
                               y, folds, base_C, active_tr):
    """step59 steps 4.1/4.2: smooth context-poly logistic + fixed-round residual LGB."""
    import lightgbm as lgb

    fam_idx: dict[str, list[int]] = {}
    for i, nm in enumerate(use_names):
        fam_idx.setdefault(assign_family(nm), []).append(i)
    fams = [f for f in ["LM", "BPE", "NEURAL", "GLM_EBM", "GBDT", "GPDVAE", "OWN"]
            if len(fam_idx.get(f, [])) > 0]

    mu = ctx_tr.mean(axis=0)
    sd = ctx_tr.std(axis=0) + 1e-8
    C_tr = np.clip((ctx_tr - mu) / sd, -5.0, 5.0).astype(np.float32)
    C_te = np.clip((ctx_te - mu) / sd, -5.0, 5.0).astype(np.float32)

    oof_poly = np.zeros(N_TRAIN, dtype=np.float64)
    tst_poly = np.zeros(N_TEST, dtype=np.float64)
    oof_res = np.zeros(N_TRAIN, dtype=np.float64)
    tst_res = np.zeros(N_TEST, dtype=np.float64)

    def fam_stats(X_L):
        F = np.column_stack([X_L[:, fam_idx[f]].mean(axis=1) for f in fams]).astype(np.float32)
        return F, np.std(F, axis=1), np.max(F, axis=1) - np.min(F, axis=1)

    def build_poly(s1, s1_ref, F, f_std, f_rng, C_arr):
        s_z = ((s1 - s1_ref.mean()) / (s1_ref.std() + 1e-8)).astype(np.float32)
        inter = np.column_stack([
            s_z, s_z**2, np.clip(s_z, -4, 4)**3,
            f_std, f_rng,
            s_z * f_std, s_z * f_rng,
            s_z * C_arr[:, 0], s_z * C_arr[:, 1], s_z * C_arr[:, 2], s_z * C_arr[:, 9],
            C_arr[:, 0] * C_arr[:, 1],
            F, C_arr,
        ]).astype(np.float32)
        return inter

    for fold, (tr, va) in enumerate(folds):
        y_tr = y[tr]
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=99 + fold)
        s1_tr = np.zeros(len(tr), dtype=np.float64)
        for itr, iva in inner.split(np.zeros(len(tr)), y_tr):
            itr_act = itr[active_tr[tr[itr]]]
            lr_in = LogisticRegression(C=base_C, solver="lbfgs", tol=1e-3, max_iter=150)
            lr_in.fit(X_main_o[tr[itr_act]], y_tr[itr_act])
            s1_tr[iva] = lr_in.decision_function(X_main_o[tr[iva]])

        tr_act = active_tr[tr]
        lr_out = LogisticRegression(C=base_C, solver="lbfgs", tol=1e-4, max_iter=250)
        lr_out.fit(X_main_o[tr[tr_act]], y_tr[tr_act])
        s1_va = lr_out.decision_function(X_main_o[va])
        s1_te = lr_out.decision_function(X_main_t)

        F_tr, std_tr, rng_tr = fam_stats(X_Lo[tr])
        F_va, std_va, rng_va = fam_stats(X_Lo[va])
        F_te, std_te, rng_te = fam_stats(X_Lt)

        Z_tr = build_poly(s1_tr, s1_tr, F_tr, std_tr, rng_tr, C_tr[tr])
        Z_va = build_poly(s1_va, s1_tr, F_va, std_va, rng_va, C_tr[va])
        Z_te = build_poly(s1_te, s1_tr, F_te, std_te, rng_te, C_te)

        lr_p = LogisticRegression(C=0.02, solver="lbfgs", max_iter=300)
        lr_p.fit(Z_tr[tr_act], y_tr[tr_act])
        oof_poly[va] = lr_p.decision_function(Z_va)
        tst_poly += lr_p.decision_function(Z_te) / float(len(folds))

        dl_tr = lgb.Dataset(Z_tr[tr_act], label=y_tr[tr_act], init_score=s1_tr[tr_act])
        params = {
            "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
            "num_leaves": 6, "max_depth": 3, "min_child_samples": 500,
            "subsample": 0.75, "subsample_freq": 1, "colsample_bytree": 0.70,
            "reg_alpha": 20.0, "reg_lambda": 300.0, "learning_rate": 0.01,
            "n_jobs": -1, "verbose": -1, "seed": 590 + fold,
        }
        bst = lgb.train(params, dl_tr, num_boost_round=85)
        oof_res[va] = s1_va + bst.predict(Z_va, raw_score=True)
        tst_res += (s1_te + bst.predict(Z_te, raw_score=True)) / float(len(folds))

        del Z_tr, Z_va, Z_te, dl_tr, bst
        gc.collect()
    return oof_poly, tst_poly, oof_res, tst_res


def nested_direct_auc_blend(oof_list, tst_list, y, folds, masks_tr):
    """Powell on ROC-AUC over 4 folds, scored on the held-out fifth (fully nested)."""
    K = len(oof_list)
    Zo = np.column_stack([P64(o) for o in oof_list])
    Zt = np.column_stack([P64(t) for t in tst_list])
    for j in range(K):
        for _, va in folds:
            Zo[va, j] = P64(oof_list[j][va])

    oof_blend = np.zeros(len(y), dtype=np.float64)
    tst_blend = np.zeros(len(Zt), dtype=np.float64)
    all_w = []

    for tr, va in folds:
        y_tr, Z_tr = y[tr], Zo[tr]

        def neg_auc(raw_w):
            w = np.maximum(raw_w, 0.0)
            s = w.sum()
            if s < 1e-12:
                return 0.0
            return -roc_auc_score(y_tr, Z_tr @ (w / s))

        res = minimize(neg_auc, np.full(K, 1.0 / K), method="Powell",
                       bounds=[(0.0, 1.0)] * K, options={"maxiter": 60, "ftol": 1e-6})
        w = np.maximum(res.x, 0.0)
        w = w / (w.sum() + 1e-12)
        all_w.append(w)
        oof_blend[va] = logit_rank(Zo[va] @ w)
        tst_blend += (Zt @ w) / float(len(folds))

    m5, o4 = _eval_5f(oof_blend, y, folds, masks_tr)
    return oof_blend, tst_blend, m5, float(roc_auc_score(y, o4)), np.mean(all_w, axis=0)


# --------------------------------------------------------------------------- #
# the v59 run
# --------------------------------------------------------------------------- #
def run_v59(df_train, df_test, artifacts: Path, out_dir: Path):
    """Reproduce ``submission_v59_best_single_cv.csv`` (private AUC 0.94949)."""
    y = df_train["is_fraud"].to_numpy(dtype=np.int8)
    train_ids = df_train["id"].to_numpy(dtype=np.int64)
    test_ids = df_test["id"].to_numpy(dtype=np.int64)

    ctx_tr, ctx_te, masks_tr, masks_te = build_context(df_train, df_test)
    active_tr = masks_tr[4]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(N_TRAIN), y))

    raw = load_model_pool(artifacts, train_ids, test_ids)
    shared, own, dup = dedup_and_split(raw, y, folds)
    print(f"[pool] {len(raw)} pairs -> {len(shared)} public + {len(own)} own ({dup} near-dups)")
    del raw
    gc.collect()

    pub_names, pLo, pLt, pPo, pPt, pRo, pRt = _stack(shared)

    best_L = _scan(lambda C: fit_active_l2(pLo, pLt, y, folds, active_tr, C=C),
                    [0.001, 0.003, 0.01, 0.03], y, folds, masks_tr, "L2_L")
    best_P = _scan(lambda C: fit_active_l2(pPo, pPt, y, folds, active_tr, C=C),
                    [0.002, 0.006, 0.02], y, folds, masks_tr, "L2_P")
    best_R = _scan(lambda C: fit_active_l2(pRo, pRt, y, folds, active_tr, C=C),
                    [0.003, 0.01, 0.03, 0.1], y, folds, masks_tr, "L2_R")

    pTri_o = np.hstack([pLo, pPo, pRo])
    pTri_t = np.hstack([pLt, pPt, pRt])
    best_Tri = _scan(lambda C: fit_active_l2(pTri_o, pTri_t, y, folds, active_tr, C=C),
                     [0.0005, 0.0015, 0.004, 0.01], y, folds, masks_tr, "L2_Tri")

    X_main_o, X_main_t, X_Lo, X_Lt = pTri_o, pTri_t, pLo, pLt
    X_main_Po = pPo
    base_C = best_Tri[1]
    use_names = pub_names
    base_tri = best_Tri

    if own:
        own_names, oLo, oLt, oPo, oPt, oRo, oRt = _stack(own)
        keep = [i for i, nm in enumerate(own_names)
                if not any(b in nm for b in ["s12_4order", "mlp", "gam"])]
        if keep:
            tri_o = np.hstack([pTri_o, oLo[:, keep], oPo[:, keep], oRo[:, keep]])
            tri_t = np.hstack([pTri_t, oLt[:, keep], oPt[:, keep], oRt[:, keep]])
            _, oal, tt = fit_active_l2(tri_o, tri_t, y, folds, active_tr, C=base_C)
            m5_all, _ = _eval_5f(oal, y, folds, masks_tr)
            print(f"  own check: {(m5_all - best_Tri[0]) * 1e5:+.2f} pts")
            if m5_all > best_Tri[0]:
                X_main_o, X_main_t = tri_o, tri_t
                X_Lo = np.hstack([pLo, oLo[:, keep]])
                X_Lt = np.hstack([pLt, oLt[:, keep]])
                X_main_Po = np.hstack([pPo, oPo[:, keep]])
                use_names = pub_names + [own_names[i] for i in keep]
                base_tri = (m5_all, base_C, oal, tt, None)
            else:
                print("  [i] own models rejected")

    mean_P = np.mean(X_main_Po, axis=1)
    sw_tail = (0.20 + 0.80 * expit(1.8 * (mean_P - 0.50))).astype(np.float64)
    best_TW = _scan(lambda C: fit_active_l2(X_main_o, X_main_t, y, folds, active_tr, C=C, sample_w=sw_tail),
                     [0.001, 0.003, 0.008], y, folds, masks_tr, "L2_TW")

    oof_poly_raw, tst_poly, oof_res_raw, tst_res = _context_poly_and_residual(
        X_main_o, X_main_t, X_Lo, X_Lt, use_names, ctx_tr, ctx_te, y, folds, base_C, active_tr)
    oof_poly = align_per_fold(oof_poly_raw, folds, fn=logit_rank)
    oof_res = align_per_fold(oof_res_raw, folds, fn=logit_rank)

    names = ["L1_TriSpace_L2", "L1_LogitRank_L2", "L1_RawLogit_L2",
             "L1_TailWeighted_L2", "L2_Smooth_ContextPoly", "L2_Residual_MetaLGB"]
    cand_oofs = [base_tri[2], best_L[2], best_R[2], best_TW[2], oof_poly, oof_res]
    cand_tsts = [base_tri[3], best_L[3], best_R[3], best_TW[3], tst_poly, tst_res]

    oo_grand, tt_grand, m5_grand, af_grand, w_grand = nested_direct_auc_blend(
        cand_oofs, cand_tsts, y, folds, masks_tr)
    for nm, wv in zip(names, w_grand):
        print(f"    weight {nm:22s}: {wv * 100:5.2f}%")

    best_i, best_m5 = 0, -1.0
    for i, oo in enumerate(cand_oofs):
        m5, _ = _eval_5f(align_per_fold(oo, folds, fn=logit_rank), y, folds, masks_tr)
        if m5 > best_m5:
            best_i, best_m5 = i, m5

    out_dir.mkdir(parents=True, exist_ok=True)
    sub_best = apply_4tier(cand_tsts[best_i], masks_te)
    pd.DataFrame({"id": test_ids, "is_fraud": sub_best}).to_csv(
        out_dir / "submission_v59_best_single_cv.csv", index=False, float_format="%.10f")
    pd.DataFrame({"id": test_ids, "is_fraud": apply_4tier(tt_grand, masks_te)}).to_csv(
        out_dir / "submission_v59_grand_direct_auc_fortress.csv", index=False, float_format="%.10f")
    np.save(out_dir / "oof_v59_grand_fortress.npy", oo_grand.astype(np.float32))
    np.save(out_dir / "test_v59_grand_fortress.npy", tt_grand.astype(np.float32))

    for nm, tt in zip(names, cand_tsts):
        np.save(out_dir / f"test_v59_cand_{nm}.npy", np.asarray(tt, dtype=np.float64))

    info = {
        "best_single": names[best_i],
        "best_single_cv": best_m5,
        "grand_cv5": m5_grand,
        "grand_full": af_grand,
        "weights": dict(zip(names, w_grand.tolist())),
        "n_public": len(shared),
        "n_own": len(own),
    }
    return sub_best, info
