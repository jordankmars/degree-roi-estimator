"""Train, tune and evaluate program-level debt-to-earnings risk models, then fit app models.

Run from the project root:  .venv/bin/python src/train.py
Outputs: outputs/metrics.json, outputs/figures/*.png, models/bundle.joblib, data/processed/programs.parquet
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_recall_curve, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from figures import make_all  # noqa: E402
from features import (CRED_ORDER, FAMILIES, INST_CAT, INST_NUM_FEATS, PEER_NUM, PERM_GROUPS, RATIO_CUTOFF,
                      FeatureBuilder, PeerEncoder, family_of, load_programs, oof_peer_features)

ROOT = Path(__file__).resolve().parents[1]
RS = 42
T0 = time.time()
M = {}  # everything that goes into metrics.json


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ----------------------------------------------------------------------------------- helpers
PARAM_DIST = {"learning_rate": [0.04, 0.07, 0.1, 0.15], "max_iter": [150, 300, 500],
              "max_leaf_nodes": [15, 31], "min_samples_leaf": [20, 40, 80, 160],
              "l2_regularization": [0.0, 0.1, 1.0, 5.0], "max_features": [0.3, 0.5, 0.8]}


def hgb_reg(**p):
    return HistGradientBoostingRegressor(random_state=RS, early_stopping=False, **p)


def hgb_clf(**p):
    return HistGradientBoostingClassifier(random_state=RS, early_stopping=False, **p)


def linear(model):
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                     ("sc", StandardScaler()), ("m", model)])


def rmse(y, p, w=None):
    return float(np.sqrt(mean_squared_error(y, p, sample_weight=w)))


def group_bootstrap(groups, fn, n_boot=300, seed=RS):
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(pd.Series(groups))
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    pieces = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([pieces[i] for i in rng.integers(0, len(uniq), len(uniq))])
        try:
            stats.append(fn(idx))
        except ValueError:
            pass
    return np.percentile(np.array(stats), [2.5, 97.5], axis=0)


def reg_metrics(y, p, groups, w=None):
    lo_hi = group_bootstrap(groups, lambda i: (rmse(y[i], p[i]), r2_score(y[i], p[i])))
    out = {"rmse": rmse(y, p), "r2": float(r2_score(y, p)), "mae_ratio": float(mean_absolute_error(np.exp(y), np.exp(p))),
           "rmse_ci": lo_hi[:, 0].tolist(), "r2_ci": lo_hi[:, 1].tolist()}
    if w is not None:
        out["w_r2"] = float(r2_score(y, p, sample_weight=w))
    return out


def clf_metrics(y, p, groups, thr=None, w=None):
    lo_hi = group_bootstrap(groups, lambda i: (roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])))
    k = max(1, int(0.1 * len(y)))
    out = {"auc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)),
           "p_top10": float(y[np.argsort(-p)[:k]].mean()), "brier": float(brier_score_loss(y, p)),
           "auc_ci": lo_hi[:, 0].tolist(), "ap_ci": lo_hi[:, 1].tolist()}
    if w is not None:
        out["w_ap"] = float(average_precision_score(y, p, sample_weight=w))
    if thr is not None:
        yh = (p >= thr).astype(int)
        out.update(threshold=float(thr), precision=float(precision_score(y, yh)), recall=float(recall_score(y, yh)),
                   f1=float(f1_score(y, yh)), accuracy=float((yh == y).mean()), cm=confusion_matrix(y, yh).tolist())
    return out


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
    return float(th[np.argmax(f1)])


def tune(est, X, y, groups, scoring, n_iter):
    s = RandomizedSearchCV(est, PARAM_DIST, n_iter=n_iter, cv=GroupKFold(5), scoring=scoring, random_state=RS,
                           n_jobs=4, refit=False)
    s.fit(X, y, groups=groups)
    res = pd.DataFrame(s.cv_results_)
    return s.best_params_, float(s.best_score_), (float(res.mean_test_score.min()), float(res.mean_test_score.max()))


class Decomposed:
    """log R-hat = debt head - earnings head; P(risky) from a logistic calibrator on the margin."""

    def __init__(self, debt_model, earn_model, calibrator=None):
        self.debt, self.earn, self.cal = debt_model, earn_model, calibrator

    def log_debt(self, X):
        return self.debt.predict(X)

    def log_earn(self, X):
        return self.earn.predict(X)

    def log_ratio(self, X):
        return self.log_debt(X) - self.log_earn(X)

    def proba(self, X):
        m = (self.log_ratio(X) - np.log(RATIO_CUTOFF)).reshape(-1, 1)
        return self.cal.predict_proba(m)[:, 1]


def fit_all(lab, peer, fb, P):
    """Fit direct + decomposed HGB models on labelled rows `lab` (peer = their out-of-fold peer features)."""
    X = fb.transform(lab, peer)
    u, d, e = lab.USABLE.values, lab.HAS_DEBT.values, lab.HAS_EARN.values
    return dict(
        reg=hgb_reg(**P["reg"]).fit(X[u], lab.LOG_RATIO.values[u]),
        clf=hgb_clf(**P["clf"]).fit(X[u], lab.RISK.values[u].astype(int)),
        debt=hgb_reg(**P["debt"]).fit(X[d], lab.LOG_DEBT.values[d]),
        earn=hgb_reg(**P["earn"]).fit(X[e], lab.LOG_EARN.values[e]),
    )


def crossfit(lab, fb, P, n_splits=5):
    """Grouped cross-fitted predictions for every labelled row (peer features nested inside each fold)."""
    out = pd.DataFrame(index=lab.index, columns=["cf_reg", "cf_clf", "cf_debt", "cf_earn", "fold"] + PEER_NUM, dtype=float)
    fold_models = []
    for k, (fi, pi) in enumerate(GroupKFold(n_splits=n_splits).split(lab, groups=lab.GROUP)):
        sub, prd = lab.iloc[fi], lab.iloc[pi]
        models = fit_all(sub, oof_peer_features(sub), fb, P)
        enc = PeerEncoder().fit(sub)
        peer_p = enc.transform(prd)
        Xp = fb.transform(prd, peer_p)
        out.iloc[pi, out.columns.get_indexer(["cf_reg", "cf_clf", "cf_debt", "cf_earn", "fold"])] = np.column_stack([
            models["reg"].predict(Xp), models["clf"].predict_proba(Xp)[:, 1], models["debt"].predict(Xp),
            models["earn"].predict(Xp), np.full(len(pi), k)])
        out.iloc[pi, out.columns.get_indexer(PEER_NUM)] = peer_p[PEER_NUM].values
        fold_models.append(models)
        log(f"  crossfit fold {k + 1}/{n_splits}")
    return out, fold_models


# ----------------------------------------------------------------------------------- main
def flag_shap_share(final: dict, fb, progs: pd.DataFrame, n: int = 3000) -> dict:
    """Share of mean |SHAP| that each final model assigns to the retained HBCU and women-only flags."""
    smp = progs[progs.USABLE.astype(bool)].sample(n, random_state=0)
    X = fb.transform(smp, smp[PEER_NUM])
    out = {}
    for head in ("clf", "debt", "earn"):
        sv = np.asarray(shap.TreeExplainer(final[head]).shap_values(X))
        sv = sv[:, :, 1] if sv.ndim == 3 else sv
        a = pd.Series(np.abs(sv).mean(0), index=X.columns)
        a = a.groupby([c.split("=")[0] for c in X.columns]).sum()
        out[head] = {k: float(a.get(k, 0) / a.sum()) for k in ("HBCU", "WOMENONLY")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fos", default=str(ROOT.parent / "Most-Recent-Cohorts-Field-of-Study.csv"))
    ap.add_argument("--inst", default=str(ROOT / "data/raw/Most-Recent-Cohorts-Institution_11022026.zip"))
    ap.add_argument("--n-iter", type=int, default=16)
    args = ap.parse_args()
    figdir = ROOT / "outputs/figures"
    figdir.mkdir(parents=True, exist_ok=True)

    df = load_programs(args.fos, args.inst)
    lab = df[df.HAS_DEBT | df.HAS_EARN].copy()
    usable = df[df.USABLE]
    M["data"] = dict(rows=len(df), has_debt=int(df.HAS_DEBT.sum()), has_earn=int(df.HAS_EARN.sum()),
                     usable=int(df.USABLE.sum()), labelled=len(lab), groups_usable=int(usable.GROUP.nunique()),
                     risk_rate=float(usable.RISK.mean()), cutoff=RATIO_CUTOFF,
                     inst_match=float(df.REGION.notna().mean()), n_features_raw=len(PEER_NUM) + 3 + len(INST_NUM_FEATS) + 3 + len(INST_CAT))
    log("data", M["data"])

    # institution-level test split: 20% of OPEID6 groups among usable programs
    _, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RS).split(usable, groups=usable.GROUP))
    test_groups = set(usable.iloc[te].GROUP)
    tr_lab = lab[~lab.GROUP.isin(test_groups)].reset_index(drop=True)
    test = usable[usable.GROUP.isin(test_groups)].reset_index(drop=True)
    fb = FeatureBuilder().fit(df)
    peer_tr = oof_peer_features(tr_lab)
    enc_tr = PeerEncoder().fit(tr_lab)
    peer_te = enc_tr.transform(test)
    Xl = fb.transform(tr_lab, peer_tr)
    Xte = fb.transform(test, peer_te)
    cols = list(Xte.columns)
    u, d, e = tr_lab.USABLE.values, tr_lab.HAS_DEBT.values, tr_lab.HAS_EARN.values
    g = tr_lab.GROUP.values
    y_te_r, y_te_c, g_te = test.LOG_RATIO.values, test.RISK.values.astype(int), test.GROUP.values
    w_te = test.COMPLETERS.fillna(1).clip(1, test.COMPLETERS.quantile(0.99)).values
    M["split"] = dict(train_usable=int(u.sum()), train_debt_rows=int(d.sum()), train_earn_rows=int(e.sum()),
                      train_groups=int(tr_lab[u].GROUP.nunique()), test=len(test), test_groups=len(test_groups),
                      train_risk=float(tr_lab.RISK[u].mean()), test_risk=float(y_te_c.mean()), n_columns=len(cols))
    log("split", M["split"])

    # ---------------- tuning (grouped 5-fold CV on training institutions)
    P, M["tuning"] = {}, {}
    for name, est, X, y, sc in [
        ("clf", hgb_clf(), Xl[u], tr_lab.RISK.values[u].astype(int), "average_precision"),
        ("reg", hgb_reg(), Xl[u], tr_lab.LOG_RATIO.values[u], "neg_root_mean_squared_error"),
        ("debt", hgb_reg(), Xl[d], tr_lab.LOG_DEBT.values[d], "neg_root_mean_squared_error"),
        ("earn", hgb_reg(), Xl[e], tr_lab.LOG_EARN.values[e], "neg_root_mean_squared_error")]:
        gg = g[u] if name in ("clf", "reg") else (g[d] if name == "debt" else g[e])
        P[name], best, rng = tune(est, X, y, gg, sc, args.n_iter)
        M["tuning"][name] = dict(params=P[name], cv_best=best, cv_range=rng)
        log("tuned", name, P[name], round(best, 4))
    ridge = GridSearchCV(linear(Ridge()), {"m__alpha": [0.1, 1, 10, 100]}, cv=GroupKFold(5),
                         scoring="neg_root_mean_squared_error").fit(Xl[u], tr_lab.LOG_RATIO.values[u], groups=g[u])
    logit = GridSearchCV(linear(LogisticRegression(max_iter=4000)), {"m__C": [0.01, 0.1, 1.0]}, cv=GroupKFold(5),
                         scoring="average_precision").fit(Xl[u], tr_lab.RISK.values[u].astype(int), groups=g[u])
    M["tuning"]["ridge_alpha"], M["tuning"]["logit_C"] = ridge.best_params_["m__alpha"], logit.best_params_["m__C"]
    M["tuning"]["ridge_cv_rmse"], M["tuning"]["logit_cv_ap"] = float(-ridge.best_score_), float(logit.best_score_)

    # ---------------- out-of-fold predictions on training rows (threshold choice + decomposed calibration)
    log("training-set cross-fit")
    cf_tr, _ = crossfit(tr_lab, fb, P)
    margin_tr = (cf_tr.cf_debt - cf_tr.cf_earn - np.log(RATIO_CUTOFF)).values[u].reshape(-1, 1)
    cal = LogisticRegression().fit(margin_tr, tr_lab.RISK.values[u].astype(int))
    p_dec_oof = cal.predict_proba(margin_tr)[:, 1]
    p_clf_oof = cf_tr.cf_clf.values[u]
    y_tr_c = tr_lab.RISK.values[u].astype(int)
    oof = {"HGB direct": p_clf_oof, "HGB decomposed": p_dec_oof, "Ensemble": (p_clf_oof + p_dec_oof) / 2}
    thr = {k: best_f1_threshold(y_tr_c, v) for k, v in oof.items()}
    M["oof_train"] = {k: dict(ap=float(average_precision_score(y_tr_c, v)), auc=float(roc_auc_score(y_tr_c, v)),
                              f1_threshold=thr[k]) for k, v in oof.items()}
    M["oof_train"]["Ensemble"]["r2"] = float(r2_score(tr_lab.LOG_RATIO.values[u],
                                                      (cf_tr.cf_reg.values[u] + (cf_tr.cf_debt - cf_tr.cf_earn).values[u]) / 2))
    log("oof", M["oof_train"])

    # ---------------- final fit on all training institutions, evaluate once on held-out institutions
    mods = fit_all(tr_lab, peer_tr, fb, P)
    dec = Decomposed(mods["debt"], mods["earn"], cal)
    preds_r = {"Naive median": np.full(len(test), np.median(tr_lab.LOG_RATIO.values[u])),
               "Peer benchmark only": Xte["pe_ratio_fc"].values,
               "Ridge regression": ridge.best_estimator_.predict(Xte),
               "HGB direct": mods["reg"].predict(Xte),
               "HGB decomposed": dec.log_ratio(Xte)}
    preds_r["Ensemble"] = (preds_r["HGB direct"] + preds_r["HGB decomposed"]) / 2
    preds_c = {"Peer benchmark only": Xte["pe_risk_fc"].values,
               "Logistic regression": logit.best_estimator_.predict_proba(Xte)[:, 1],
               "HGB direct": mods["clf"].predict_proba(Xte)[:, 1],
               "HGB decomposed": dec.proba(Xte)}
    preds_c["Ensemble"] = (preds_c["HGB direct"] + preds_c["HGB decomposed"]) / 2
    M["test_reg"] = {k: reg_metrics(y_te_r, v, g_te, w_te) for k, v in preds_r.items()}
    M["test_clf"] = {"No skill": {"auc": 0.5, "ap": float(y_te_c.mean()), "p_top10": float(y_te_c.mean()),
                                  "brier": float(brier_score_loss(y_te_c, np.full(len(y_te_c), y_te_c.mean())))}}
    for k, v in preds_c.items():
        M["test_clf"][k] = clf_metrics(y_te_c, v, g_te, thr.get(k, 0.5), w_te)
    M["test_heads"] = {"log_debt_r2": float(r2_score(test.LOG_DEBT, dec.log_debt(Xte))),
                       "log_earn_r2": float(r2_score(test.LOG_EARN, dec.log_earn(Xte))),
                       "debt_mape": float(np.median(np.abs(np.exp(dec.log_debt(Xte)) / np.exp(test.LOG_DEBT) - 1))),
                       "earn_mape": float(np.median(np.abs(np.exp(dec.log_earn(Xte)) / np.exp(test.LOG_EARN) - 1)))}
    log("test reg", {k: round(v["r2"], 3) for k, v in M["test_reg"].items()})
    log("test clf", {k: round(v["ap"], 3) for k, v in M["test_clf"].items()})
    log("heads", M["test_heads"])

    # ---------------- ablations (direct HGB with tuned params)
    inst_cols = [c for c in cols if c.split("=")[0] in INST_NUM_FEATS + INST_CAT]
    prog_basic = [c for c in cols if c.split("=")[0] in ("CRED", "CIP2", "CONTROL", "log_completers", "DISTANCE", "MAIN")]
    variants = {"All features": cols,
                "No peer benchmark": [c for c in cols if c not in PEER_NUM],
                "No institution features": [c for c in cols if c not in inst_cols],
                "Program basics only": prog_basic}
    M["ablation"] = {}
    for name, cs in variants.items():
        r = hgb_reg(**P["reg"]).fit(Xl[u][cs], tr_lab.LOG_RATIO.values[u])
        c = hgb_clf(**P["clf"]).fit(Xl[u][cs], tr_lab.RISK.values[u].astype(int))
        pc = c.predict_proba(Xte[cs])[:, 1]
        M["ablation"][name] = dict(n_cols=len(cs), r2=float(r2_score(y_te_r, r.predict(Xte[cs]))),
                                   auc=float(roc_auc_score(y_te_c, pc)), ap=float(average_precision_score(y_te_c, pc)))
    # random row split (what a row-level split would report)
    us = usable.reset_index(drop=True)
    tr_i, te_i = next(KFold(5, shuffle=True, random_state=RS).split(us))
    a, b = us.iloc[tr_i].reset_index(drop=True), us.iloc[te_i].reset_index(drop=True)
    pa = pd.DataFrame(index=a.index, columns=PEER_NUM, dtype=float)
    for fi, pi in KFold(5, shuffle=True, random_state=RS).split(a):
        pa.iloc[pi] = PeerEncoder().fit(a.iloc[fi]).transform(a.iloc[pi])[PEER_NUM].values
    Xa, Xb = fb.transform(a, pa), fb.transform(b, PeerEncoder().fit(a).transform(b))
    r = hgb_reg(**P["reg"]).fit(Xa, a.LOG_RATIO)
    c = hgb_clf(**P["clf"]).fit(Xa, a.RISK.astype(int))
    dup_key = ["OPEID6", "CIP4", "CRED", "DEBT_ALL_STGP_EVAL_MDN", "EARN_MDN_1YR"]
    M["ablation"]["Random row split (leaky)"] = dict(
        r2=float(r2_score(b.LOG_RATIO, r.predict(Xb))), auc=float(roc_auc_score(b.RISK, c.predict_proba(Xb)[:, 1])),
        ap=float(average_precision_score(b.RISK, c.predict_proba(Xb)[:, 1])),
        test_rows_with_twin_in_train=float(b.set_index(dup_key).index.isin(a.set_index(dup_key).index).mean()))
    M["duplicates"] = dict(rows=int(us.duplicated(dup_key, keep=False).sum()),
                           share=float(us.duplicated(dup_key, keep=False).mean()))
    log("ablation", {k: (round(v["r2"], 3), round(v["ap"], 3)) for k, v in M["ablation"].items()})

    # ---------------- robustness: by credential and by program size
    pe, pr = preds_c["Ensemble"], preds_r["Ensemble"]
    by = {}
    for cred in CRED_ORDER:
        i = (test.CRED == cred).values
        if i.sum() < 30:
            continue
        row = dict(n=int(i.sum()), risk=float(y_te_c[i].mean()), pred=float(pe[i].mean()),
                   mae_log=float(np.abs(y_te_r[i] - pr[i]).mean()))
        if 0 < y_te_c[i].sum() < i.sum():
            row.update(auc=float(roc_auc_score(y_te_c[i], pe[i])), ap=float(average_precision_score(y_te_c[i], pe[i])))
        by[cred] = row
    M["by_credential"] = by
    terc = pd.qcut(test.COMPLETERS.rank(method="first"), 3, labels=["small", "medium", "large"])
    M["by_size"] = {str(t): dict(n=int((terc == t).sum()), r2=float(r2_score(y_te_r[terc == t], pr[terc == t])),
                                 ap=float(average_precision_score(y_te_c[terc == t], pe[terc == t])),
                                 median_completers=float(test.COMPLETERS[terc == t].median()))
                    for t in ["small", "medium", "large"]}
    # error analysis
    err = test.assign(p=pe, pred=pr, ae=np.abs(y_te_r - pr))
    t_ens = thr["Ensemble"]
    fp = err[(err.p >= t_ens) & (err.RISK == 0)].sort_values("p", ascending=False)
    fn = err[(err.p < t_ens) & (err.RISK == 1)].sort_values("RATIO", ascending=False)
    show = ["INSTNM", "CIPDESC", "CRED", "CONTROL", "DEBT_ALL_STGP_EVAL_MDN", "EARN_MDN_1YR", "RATIO", "p"]
    M["errors"] = dict(fp_by_cred=fp.CRED.value_counts().to_dict(), fn_by_cred=fn.CRED.value_counts().to_dict(),
                       fp_top=fp[show].head(8).round(3).to_dict("records"), fn_top=fn[show].head(8).round(3).to_dict("records"),
                       top_risk=err.sort_values("p", ascending=False)[show].head(10).round(3).to_dict("records"),
                       low_risk=err.sort_values("p")[show].head(5).round(3).to_dict("records"))
    # training fit vs test (overfitting check)
    M["train_fit"] = {"clf_ap_train": float(average_precision_score(tr_lab.RISK.values[u].astype(int), mods["clf"].predict_proba(Xl[u])[:, 1])),
                      "reg_r2_train": float(r2_score(tr_lab.LOG_RATIO.values[u], mods["reg"].predict(Xl[u])))}

    # ---------------- interpretation: SHAP families for risk, debt and earnings models
    fams = list(FAMILIES)
    shap_share = {}
    sv_store = {}
    for name, model in [("Risk (classifier)", mods["clf"]), ("Debt head", mods["debt"]), ("Earnings head", mods["earn"])]:
        sv = np.asarray(shap.TreeExplainer(model).shap_values(Xte))
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        sv_store[name] = sv
        fam = pd.Series(np.abs(sv).mean(0), index=cols).groupby([family_of(c) for c in cols]).sum()
        shap_share[name] = (fam / fam.sum()).reindex(fams).fillna(0).to_dict()
    M["shap_family"] = shap_share
    raw = [c.split("=")[0] for c in cols]
    top = pd.Series(np.abs(sv_store["Risk (classifier)"]).mean(0), index=cols).groupby(raw).sum()
    M["shap_top_raw_risk"] = (top / top.sum()).sort_values(ascending=False).head(12).round(4).to_dict()
    for nm in ("Debt head", "Earnings head"):
        t2 = pd.Series(np.abs(sv_store[nm]).mean(0), index=cols).groupby(raw).sum()
        M[f"shap_top_raw_{nm.split()[0].lower()}"] = (t2 / t2.sum()).sort_values(ascending=False).head(8).round(4).to_dict()
    # signed effects: mean SHAP of the one-hot credential columns when present
    svc = pd.DataFrame(sv_store["Risk (classifier)"], columns=cols)
    M["shap_signed_cred"] = {c.split("=")[1]: float(svc.loc[Xte[c] == 1, c].mean()) for c in cols if c.startswith("CRED=") and (Xte[c] == 1).sum() > 20}
    pf = pd.DataFrame({"x": Xte["PCTFLOAN"], "s": svc["PCTFLOAN"]}).dropna()
    M["pctfloan_effect"] = pf.groupby(pd.qcut(pf.x, 5))["s"].mean().round(3).astype(float).tolist()

    # grouped permutation on raw inputs (peer features recomputed from the shuffled CIP/credential)
    def predict_raw(frame):
        f = frame.copy()
        f["CIP2"] = f["CIP4"].str[:2]
        X = fb.transform(f, enc_tr.transform(f))
        p = (mods["clf"].predict_proba(X)[:, 1] + dec.proba(X)) / 2
        r = (mods["reg"].predict(X) + dec.log_ratio(X)) / 2
        return p, r
    base_p, base_r = predict_raw(test)
    base_ap, base_r2 = average_precision_score(y_te_c, base_p), r2_score(y_te_r, base_r)
    rng = np.random.default_rng(RS)
    perm = {}
    groups_perm = dict(PERM_GROUPS)
    groups_perm["Field + credential together"] = ["CIP4", "CRED"]
    for name, cs in groups_perm.items():
        drops_ap, drops_r2 = [], []
        for _ in range(3):
            f = test.copy()
            idx = rng.permutation(len(f))
            for c in cs:
                f[c] = test[c].values[idx]
            p, r = predict_raw(f)
            drops_ap.append(base_ap - average_precision_score(y_te_c, p))
            drops_r2.append(base_r2 - r2_score(y_te_r, r))
        perm[name] = dict(ap_drop=float(np.mean(drops_ap)), r2_drop=float(np.mean(drops_r2)))
    M["permutation"] = dict(base_ap=float(base_ap), base_r2=float(base_r2), drops=perm)
    log("shap", {k: {f: round(v, 3) for f, v in s.items()} for k, s in shap_share.items()})
    log("perm", {k: round(v["ap_drop"], 3) for k, v in perm.items()})

    # ---------------- test predictions (figures are drawn from these by src/figures.py)
    tp = test[["PROGRAM_ID", "GROUP", "CRED"]].reset_index(drop=True).copy()
    tp["y_risk"], tp["y_log_ratio"] = y_te_c, y_te_r
    for k, v in preds_c.items():
        tp[f"p_{k}"] = v
    for k, v in preds_r.items():
        tp[f"r_{k}"] = v
    tp.to_parquet(ROOT / "outputs/test_predictions.parquet", index=False)

    # ---------------- app models: cross-fitted predictions for every labelled row, final model for the rest
    log("app: cross-fit on all labelled programs")
    lab_all = lab.reset_index(drop=True)
    cf_all, fold_models = crossfit(lab_all, fb, P)
    u_all = lab_all.USABLE.values
    m_all = (cf_all.cf_debt - cf_all.cf_earn - np.log(RATIO_CUTOFF)).values[u_all].reshape(-1, 1)
    cal_all = LogisticRegression().fit(m_all, lab_all.RISK.values[u_all].astype(int))
    final = fit_all(lab_all, oof_peer_features(lab_all), fb, P)
    enc_all = PeerEncoder().fit(lab_all)
    unl = df[~(df.HAS_DEBT | df.HAS_EARN)].reset_index(drop=True)
    peer_unl = enc_all.transform(unl)
    Xu = fb.transform(unl, peer_unl)

    def pack(frame, peer, debt, earn, reg, clf, fold, source):
        ratio_dec = debt - earn
        p_dec = cal_all.predict_proba((ratio_dec - np.log(RATIO_CUTOFF)).reshape(-1, 1))[:, 1]
        out = frame.copy()
        for c in PEER_NUM:
            out[c] = np.asarray(peer[c], dtype=float)
        out["pred_debt"] = np.exp(debt)
        out["pred_earn"] = np.exp(earn)
        out["pred_ratio"] = np.exp((reg + ratio_dec) / 2)
        out["risk_prob"] = (clf + p_dec) / 2
        out["fold"] = fold
        out["pred_source"] = source
        return out
    a = pack(lab_all, cf_all, cf_all.cf_debt.values, cf_all.cf_earn.values, cf_all.cf_reg.values, cf_all.cf_clf.values,
             cf_all.fold.values.astype(int), "cross-fitted (program's institution held out)")
    b = pack(unl, peer_unl, final["debt"].predict(Xu), final["earn"].predict(Xu), final["reg"].predict(Xu),
             final["clf"].predict_proba(Xu)[:, 1], -1, "final model (outcomes not reported)")
    keep = (["PROGRAM_ID", "UNITID", "OPEID6", "GROUP", "INSTNM", "CIP4", "CIP2", "CIPDESC", "CRED", "CREDLEV", "CONTROL",
             "COMPLETERS", "DEBT_ALL_STGP_EVAL_MDN", "EARN_MDN_1YR", "EARN_MDN_5YR", "RATIO", "RISK", "HAS_DEBT", "HAS_EARN",
             "USABLE", "pred_debt", "pred_earn", "pred_ratio", "risk_prob", "fold", "pred_source"]
            + PEER_NUM + ["log_completers", "DISTANCE", "MAIN"] + INST_NUM_FEATS + INST_CAT + ["STABBR_NAME"])
    allp = pd.concat([a, b], ignore_index=True)
    allp["STABBR_NAME"] = allp["ST_FIPS"].map(FIPS).fillna("")
    allp = allp[[c for c in keep if c in allp.columns]]
    allp["CREDLEV"] = allp["CREDLEV"].astype("Int64")
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    allp.to_parquet(ROOT / "data/processed/programs.parquet", index=False)
    bundle = dict(feature_builder=fb, fold_models=fold_models, final=final, cal=cal_all, cutoff=RATIO_CUTOFF,
                  columns=cols, families=FAMILIES, metrics_summary=dict(
                      test_ap=M["test_clf"]["Ensemble"]["ap"], test_auc=M["test_clf"]["Ensemble"]["auc"],
                      test_r2=M["test_reg"]["Ensemble"]["r2"], test_n=len(test), test_groups=len(test_groups),
                      threshold=thr["Ensemble"], precision=M["test_clf"]["Ensemble"]["precision"],
                      recall=M["test_clf"]["Ensemble"]["recall"]))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT / "models/bundle.joblib", compress=3)
    M["app"] = dict(rows=len(allp), crossfit_rows=len(a), final_rows=len(b),
                    crossfit_r2=float(r2_score(lab_all.LOG_RATIO.values[u_all], np.log(a.pred_ratio.values[u_all]))),
                    crossfit_ap=float(average_precision_score(lab_all.RISK.values[u_all].astype(int), a.risk_prob.values[u_all])))
    M["demographic_flag_shap_share"] = flag_shap_share(final, fb, allp)
    with open(ROOT / "outputs/metrics.json", "w") as fh:
        json.dump(M, fh, indent=1, default=str)
    make_all(tp, M, figdir)
    log("done", M["app"])


FIPS = {1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL", 13: "GA", 15: "HI",
        16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI",
        27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC",
        38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT",
        50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY", 60: "AS", 64: "FM", 66: "GU", 68: "MH", 69: "MP",
        70: "PW", 72: "PR", 78: "VI"}


if __name__ == "__main__":
    main()
