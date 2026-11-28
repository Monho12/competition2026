"""Baseline (b): консерватив регуляризацитай LightGBM.

Early stopping-ийг valid fold дээр БИШ, train fold-ын дотоод 15% holdout дээр хийнэ —
ингэснээр OOF AUC өөдрөг (optimistic) болохгүй, test огт оролцохгүй.
Ажиллуулах: python src/train_lgb.py
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from config import TARGET, load_data, seed_everything  # noqa: E402
from cv import log_experiment, run_cv  # noqa: E402
from features import build  # noqa: E402

PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=15, max_depth=5,
              min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_alpha=1.0, reg_lambda=10.0, n_estimators=5000, verbose=-1, n_jobs=2)
# Жижиг мод: 6 навч, extra_trees, хүчтэй регуляризаци (нэмэгдэхүйц дохионд тохирно)
PARAMS_SMALL = dict(objective="binary", learning_rate=0.03, num_leaves=6, max_depth=3,
                    min_child_samples=200, subsample=0.7, subsample_freq=1,
                    colsample_bytree=0.7, extra_trees=True, reg_alpha=2.0, reg_lambda=30.0,
                    n_estimators=8000, verbose=-1, n_jobs=2)
ES_ROUNDS = 200
INNER_HOLDOUT = 0.15


def fit_predict_factory(params=PARAMS, rounds_log=None, n_seeds=1):
    """n_seeds > 1 бол fold бүрт өөр seed-тэй загваруудын магадлалыг дундажилна."""
    def fit_predict(X_tr, y_tr, X_va, X_te, seed):
        # Train fold-ийг дотор нь хувааж, early stopping-д зориулна
        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_tr, test_size=INNER_HOLDOUT, stratify=y_tr, random_state=seed)
        p_va, p_te = 0.0, 0.0
        for s in range(n_seeds):
            m = lgb.LGBMClassifier(**params, random_state=seed + 7919 * s)
            m.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
            if rounds_log is not None:
                rounds_log.append(m.best_iteration_)
            p_va = p_va + m.predict_proba(X_va)[:, 1] / n_seeds
            p_te = p_te + m.predict_proba(X_te)[:, 1] / n_seeds
        return p_va, p_te
    return fit_predict


def main():
    seed_everything()
    tr, te = load_data()
    y = tr[TARGET].values
    X, Xt = build(tr), build(te)
    rounds = []
    res = run_cv("lgb_base", X, y, Xt, fit_predict_factory(rounds_log=rounds))
    print(f"  best_iteration: median {int(np.median(rounds))}, "
          f"min {min(rounds)}, max {max(rounds)}")
    log_experiment("lgb_base", "Baseline (b): conservative LightGBM, inner-holdout ES",
                   "RAW9", {**PARAMS, "es": ES_ROUNDS, "inner_holdout": INNER_HOLDOUT},
                   res["cv_mean"], res["cv_std"])


if __name__ == "__main__":
    main()
