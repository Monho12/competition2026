"""Phase 4 (үргэлжлэл): CatBoost, monotone constraint, refit симуляци, Optuna.

  python src/p4_more.py cat [confirm]     # CatBoost (тэгш хэмтэй мод)
  python src/p4_more.py mono [confirm]    # S0 + fold доторх чиглэлтэй monotone constraint
  python src/p4_more.py refit <seed>      # fold-дундаж ба refit-ийн nested харьцуулалт (seed: 42/2024/7)
  python src/p4_more.py optuna <sec>      # seed A (42)-ийн 5 fold дээр тааруулна, sqlite-д үргэлжилнэ
  python src/p4_more.py tuned <i> [confirm|fresh]   # сонгосон тохиргоог үнэлэх
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent))
import models_p4  # noqa: E402
import train_lgb  # noqa: E402
from config import FOLDS, OOF, REPORTS, TARGET, load_data, seed_everything  # noqa: E402
from cv import FOLD_FILE, iter_folds, log_experiment, paired_compare, run_cv  # noqa: E402
from features import build  # noqa: E402

CONFIRM_FILE = FOLDS / "folds_confirm.csv"
FRESH_FILE = FOLDS / "folds_fresh_BC.csv"   # зөвхөн seed 2024, 7 (Optuna-д хэрэглээгүй)
INNER, ES = train_lgb.INNER_HOLDOUT, train_lgb.ES_ROUNDS
# OneDrive хавтас дээр sqlite түгжээ ажиллахгүй тул DB-г хэрэглэгчийн home-д хадгална;
# trial-уудын хүснэгт reports/optuna_trials.csv-д хуулагдана.
OPTUNA_DB = Path.home() / "optuna_lgb_small.db"

# ------------------------------------------------------------------ CatBoost
CAT_PARAMS = dict(depth=4, learning_rate=0.03, l2_leaf_reg=10, iterations=6000,
                  rsm=0.8, subsample=0.8, bootstrap_type="Bernoulli", eval_metric="AUC",
                  od_type="Iter", od_wait=200, thread_count=2, verbose=False)


def cat_factory(params=CAT_PARAMS):
    from catboost import CatBoostClassifier

    def fit_predict(X_tr, y_tr, X_va, X_te, seed):
        X_fit, X_es, y_fit, y_es = train_test_split(X_tr, y_tr, test_size=INNER,
                                                    stratify=y_tr, random_state=seed)
        m = CatBoostClassifier(**params, random_seed=seed)
        m.fit(X_fit, y_fit, eval_set=(X_es, y_es), use_best_model=True)
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
    return fit_predict


# ------------------------------------------------------- Monotone constraint
# Phase 1-д ойролцоогоор монотон харагдсан баганууд; ЧИГЛЭЛИЙГ fold бүрийн train
# хэсгийн Spearman корреляцаас тогтооно (valid/test оролцохгүй).
MONO_COLS = ["DISTRIBUTED_AMOUNT", "LOANS_FROM_BANK", "LOANS_FROM_BBSB", "BALANCE",
             "TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT"]
import os  # noqa: E402
if os.environ.get("MONO_COLS"):  # жишээ: MONO_COLS=DISTRIBUTED_AMOUNT,LOANS_FROM_BBSB
    MONO_COLS = os.environ["MONO_COLS"].split(",")


def mono_factory(params=models_p4.LGB_SMALL[0], n_seeds=3, log=None):
    def fit_predict(X_tr, y_tr, X_va, X_te, seed):
        cons = [int(np.sign(spearmanr(X_tr[c], y_tr, nan_policy="omit")[0])) if c in MONO_COLS
                else 0 for c in X_tr.columns]
        if log is not None:
            log.append(cons)
        p = dict(params, monotone_constraints=cons, monotone_constraints_method="advanced")
        return train_lgb.fit_predict_factory(p, n_seeds=n_seeds)(X_tr, y_tr, X_va, X_te, seed)
    return fit_predict


# ---------------------------------------------------------- Refit симуляци
def refit_sim(repeat_seed, params=models_p4.LGB_SMALL[2], scale=1.25):
    """Outer fold бүрийн train хэсэг дээр:
    (a) дотоод 5 fold-ын загваруудын дундаж (бидний одоогийн арга),
    (b) бүх outer-train дээр refit, модны тоо = дотоод best_iteration-ийн median × scale.
    Хоёуланг outer valid дээр үнэлнэ (test огт оролцохгүй)."""
    tr, _ = load_data()
    y = tr[TARGET].values
    X = build(tr)
    rows = []
    for s, k, otr, ova in iter_folds():
        if s != repeat_seed:
            continue
        Xo, yo = X.iloc[otr], y[otr]
        p_avg, iters = np.zeros(len(ova)), []
        inner = StratifiedKFold(5, shuffle=True, random_state=s * 100 + k)
        for j, (itr, _) in enumerate(inner.split(Xo, yo)):
            Xi, yi = Xo.iloc[itr], yo[itr]
            X_fit, X_es, y_fit, y_es = train_test_split(Xi, yi, test_size=INNER, stratify=yi,
                                                        random_state=j)
            m = lgb.LGBMClassifier(**params, random_state=j)
            m.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(ES, verbose=False)])
            iters.append(m.best_iteration_)
            p_avg += m.predict_proba(X.iloc[ova])[:, 1] / 5
        n_full = int(np.median(iters) * scale)
        m = lgb.LGBMClassifier(**dict(params, n_estimators=n_full), random_state=k)
        m.fit(Xo, yo)
        p_ref = m.predict_proba(X.iloc[ova])[:, 1]
        rows.append({"seed": s, "fold": k, "auc_avg": roc_auc_score(y[ova], p_avg),
                     "auc_refit": roc_auc_score(y[ova], p_ref), "n_full": n_full})
        print(rows[-1])
    out = REPORTS / "phase4_refit.csv"
    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[old.seed != repeat_seed], df])
    df.to_csv(out, index=False)
    d = df.auc_refit - df.auc_avg
    print(f"refit − fold-дундаж: {d.mean():+.5f} ± {d.std(ddof=1):.5f}, refit {int((d>0).sum())}/{len(d)} хожив")


# ------------------------------------------------------------------ Optuna
def optuna_run(budget_sec):
    """Seed A (42)-ийн 5 fold дээр л тааруулна. sqlite-д хадгалж, дуудлага бүрт үргэлжилнэ."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr, _ = load_data()
    y = tr[TARGET].values
    X = build(tr)
    folds_A = [(tr_, va) for s, k, tr_, va in iter_folds() if s == 42]

    def objective(trial):
        p = dict(objective="binary", verbose=-1, n_jobs=2, n_estimators=8000, subsample_freq=1,
                 learning_rate=trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                 num_leaves=trial.suggest_int("num_leaves", 3, 10),
                 max_depth=trial.suggest_int("max_depth", 2, 5),
                 min_child_samples=trial.suggest_int("min_child_samples", 50, 500, log=True),
                 subsample=trial.suggest_float("subsample", 0.6, 0.9),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 0.9),
                 reg_lambda=trial.suggest_float("reg_lambda", 1.0, 100.0, log=True),
                 reg_alpha=trial.suggest_float("reg_alpha", 0.01, 10.0, log=True),
                 extra_trees=trial.suggest_categorical("extra_trees", [True, False]))
        fp = train_lgb.fit_predict_factory(p)
        aucs = []
        for k, (tr_, va) in enumerate(folds_A):
            pv, _ = fp(X.iloc[tr_], y[tr_], X.iloc[va], X.iloc[:5], 42 * 100 + k)
            aucs.append(roc_auc_score(y[va], pv))
        return float(np.mean(aucs))

    st = optuna.create_study(direction="maximize", study_name="lgb_small_A",
                             storage=f"sqlite:///{OPTUNA_DB}",
                             load_if_exists=True,
                             sampler=optuna.samplers.TPESampler(seed=len(optuna.load_study(
                                 study_name="lgb_small_A",
                                 storage=f"sqlite:///{OPTUNA_DB}").trials)
                                 if OPTUNA_DB.exists() else 42))
    t0 = time.time()
    while time.time() - t0 < budget_sec:
        st.optimize(objective, n_trials=1)
    df = st.trials_dataframe().sort_values("value", ascending=False)
    print(f"нийт trial: {len(df)}; шилдэг 8:")
    cols = ["number", "value"] + [c for c in df.columns if c.startswith("params_")]
    print(df[cols].head(8).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    df.to_csv(REPORTS / "optuna_trials.csv", index=False)


def tuned_params(i):
    """reports/optuna_pick.json-д сонгож хадгалсан i дахь тохиргоо."""
    picks = json.loads((REPORTS / "optuna_pick.json").read_text())
    return dict(objective="binary", verbose=-1, n_jobs=2, n_estimators=8000, subsample_freq=1,
                **picks[int(i)])


def main():
    a = sys.argv[1:]
    kind = a[0]
    seed_everything()
    if kind == "refit":
        return refit_sim(int(a[1]))
    if kind == "optuna":
        return optuna_run(float(a[1]))
    mode = a[-1] if a[-1] in ("confirm", "fresh") else ""
    ff = {"confirm": CONFIRM_FILE, "fresh": FRESH_FILE}.get(mode, FOLD_FILE)
    tag = {"confirm": "c_", "fresh": "f_"}.get(mode, "")
    tr, te = load_data()
    y = tr[TARGET].values
    X, Xt = build(tr), build(te)
    if kind == "cat":
        name, params, fp = f"{tag}p4_cat", CAT_PARAMS, cat_factory()
    elif kind == "mono":
        log = []
        name, params, fp = f"{tag}p4_mono{len(MONO_COLS)}", {"mono_cols": MONO_COLS}, mono_factory(log=log)
    elif kind == "tuned":
        name, params = f"{tag}p4_tuned{a[1]}", tuned_params(a[1])
        fp = train_lgb.fit_predict_factory(params, n_seeds=3)
    elif kind == "s0":  # жишиг S0, fresh fold дээр харьцуулахад
        name, params = f"{tag}p4_lgbs0", models_p4.LGB_SMALL[0]
        fp = train_lgb.fit_predict_factory(params, n_seeds=3)
    res = run_cv(name, X, y, Xt, fp, fold_file=ff)
    if kind == "mono":
        print("  constraint чиглэл (fold бүрт ижил эсэх):", {str(c) for c in log})
    log_experiment(name, f"Phase4b {kind} {mode}", "RAW9", params, res["cv_mean"], res["cv_std"])


if __name__ == "__main__":
    main()
