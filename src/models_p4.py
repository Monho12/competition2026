"""Жижиг модтой LightGBM ансамбль (6 config), XGBoost, GAM (spline LR).

Config-уудыг урьдчилан (a priori) тогтоосон — CV эсвэл LB-ээр сонгоогүй тул
сонголтын өөдрөг байдал (selection optimism) үүсэхгүй.

Ажиллуулах (тус бүр ≤3 мин):
  python src/models_p4.py lgbs 0      # ... 5 хүртэл
  python src/models_p4.py xgb
  python src/models_p4.py gam
  python src/models_p4.py lgbs 0 confirm   # шинэ fold seed дээр
"""
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import train_lgb  # noqa: E402
from config import FOLDS, TARGET, load_data, seed_everything  # noqa: E402
from cv import FOLD_FILE, log_experiment, run_cv  # noqa: E402
from features import build  # noqa: E402

CONFIRM_FILE = FOLDS / "folds_confirm.csv"
N_SEEDS = 3  # fold бүрт 3 seed (олон seed-ийн дундаж)

_S = train_lgb.PARAMS_SMALL  # 6 навч, extra_trees, lr .03, mcs 200, λ30
LGB_SMALL = [
    dict(_S),                                                              # S0
    dict(_S, num_leaves=5, min_child_samples=300),                         # S1
    dict(_S, extra_trees=False),                                           # S2
    dict(_S, num_leaves=5, colsample_bytree=0.5, reg_lambda=50.0),         # S3
    dict(_S, learning_rate=0.02, subsample=0.8),                           # S4
    dict(_S, num_leaves=5, extra_trees=False, min_child_samples=100, reg_lambda=10.0),  # S5
]

XGB_PARAMS = dict(max_depth=2, learning_rate=0.03, min_child_weight=10, subsample=0.8,
                  colsample_bytree=0.7, reg_lambda=10.0, reg_alpha=1.0, n_estimators=8000,
                  tree_method="hist", eval_metric="auc", early_stopping_rounds=200, n_jobs=2)

GAM_PARAMS = dict(n_knots=6, degree=3, C=0.1)


def xgb_factory(params=XGB_PARAMS, n_seeds=N_SEEDS):
    """XGBoost — LGB-тэй ижил дотоод holdout early stopping, test оролцохгүй."""
    def fit_predict(X_tr, y_tr, X_va, X_te, seed):
        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_tr, test_size=train_lgb.INNER_HOLDOUT, stratify=y_tr, random_state=seed)
        p_va = p_te = 0.0
        for s in range(n_seeds):
            m = xgb.XGBClassifier(**params, random_state=seed + 7919 * s)
            m.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
            p_va = p_va + m.predict_proba(X_va)[:, 1] / n_seeds
            p_te = p_te + m.predict_proba(X_te)[:, 1] / n_seeds
        return p_va, p_te
    return fit_predict


def make_gam(p=GAM_PARAMS):
    """GAM ойролцоо: quantile → cubic spline (feature тус бүрт) → L2 LR.
    Quantile хил, spline knot бүгд fold-ын train хэсгээс сурна."""
    spl = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("q", QuantileTransformer(n_quantiles=200, output_distribution="uniform")),
                    ("spl", SplineTransformer(n_knots=p["n_knots"], degree=p["degree"],
                                              knots="uniform", extrapolation="linear")),
                    ("sc", StandardScaler())])
    prep = ColumnTransformer([("spl", spl, slice(None)),
                              ("miss", MissingIndicator(features="missing-only"), slice(None))])
    return Pipeline([("prep", prep), ("lr", LogisticRegression(C=p["C"], max_iter=5000))])


def gam_factory(p=GAM_PARAMS):
    def fit_predict(X_tr, y_tr, X_va, X_te, seed):
        m = make_gam(p).fit(X_tr, y_tr)
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
    return fit_predict


def main(kind, idx=None, confirm=False):
    seed_everything()
    tr, te = load_data()
    y = tr[TARGET].values
    X, Xt = build(tr), build(te)
    ff = CONFIRM_FILE if confirm else FOLD_FILE
    tag = "c_" if confirm else ""
    if kind == "lgbs":
        i = int(idx)
        name, params = f"{tag}p4_lgbs{i}", LGB_SMALL[i]
        fp = train_lgb.fit_predict_factory(params, n_seeds=N_SEEDS)
    elif kind == "xgb":
        name, params, fp = f"{tag}p4_xgb", XGB_PARAMS, xgb_factory()
    elif kind == "gam":
        name, params, fp = f"{tag}p4_gam", GAM_PARAMS, gam_factory()
    elif kind in ("lgb_base", "lr_base"):  # confirm fold дээрх жишиг загварууд
        import train_lr
        name = f"{tag}p4_{kind}"
        if kind == "lgb_base":
            params, fp = train_lgb.PARAMS, train_lgb.fit_predict_factory()
        else:
            params, fp = train_lr.PARAMS, train_lr.fit_predict_factory()
    res = run_cv(name, X, y, Xt, fp, fold_file=ff)
    log_experiment(name, f"Phase4 {kind} {idx or ''} {'(confirm folds)' if confirm else ''}",
                   "RAW9", {**params, "n_seeds": N_SEEDS} if kind != "gam" else params,
                   res["cv_mean"], res["cv_std"])


if __name__ == "__main__":
    a = sys.argv[1:]
    confirm = "confirm" in a
    a = [x for x in a if x != "confirm"]
    main(a[0], a[1] if len(a) > 1 else None, confirm)
