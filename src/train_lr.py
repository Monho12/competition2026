"""Baseline (a): регуляризацитай logistic regression — log1p + fold доторх quantile bin/WoE.

Ажиллуулах: python src/train_lr.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from config import TARGET, load_data, seed_everything  # noqa: E402
from cv import log_experiment, run_cv  # noqa: E402
from features import build  # noqa: E402


class QuantileWoE(BaseEstimator, TransformerMixin):
    """Багана бүрийг quantile bin-д хувааж, bin бүрийг WoE утгаар солино.

    Bin хил ба WoE-г ЗӨВХӨН fit() дээр өгсөн (train fold) өгөгдлөөс сурна.
    NaN нь тусдаа bin болно. Laplace (0.5) засвар хоосон bin-ээс хамгаална.
    """

    def __init__(self, n_bins=10, alpha=0.5):
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        P, N = y.sum(), len(y) - y.sum()
        self.edges_, self.woe_ = [], []
        for j in range(X.shape[1]):
            x = X[:, j]
            ok = ~np.isnan(x)
            edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, self.n_bins + 1))[1:-1])
            b = self._bin(x, edges)
            woe = np.zeros(len(edges) + 2)  # +1 сүүлийн bin, +1 NaN bin
            for i in range(len(woe)):
                m = b == i
                pos, neg = y[m].sum(), m.sum() - y[m].sum()
                woe[i] = np.log(((pos + self.alpha) / (P + self.alpha)) /
                                ((neg + self.alpha) / (N + self.alpha)))
            self.edges_.append(edges)
            self.woe_.append(woe)
        return self

    @staticmethod
    def _bin(x, edges):
        b = np.searchsorted(edges, x, side="right")
        b[np.isnan(x)] = len(edges) + 1
        return b

    def transform(self, X):
        X = np.asarray(X, float)
        return np.column_stack([self.woe_[j][self._bin(X[:, j], self.edges_[j])]
                                for j in range(X.shape[1])])


def slog1p(x):
    """Тэмдэгтэй log1p: сөрөг утга (ялгавар) ч зөв хувирна; эерэг утганд log1p-тэй ижил."""
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x))


PARAMS = {"C": 0.1, "penalty": "l2", "n_bins": 10, "inputs": "woe+log1p"}


def make_model(params=PARAMS):
    """WoE болон log1p→impute→scale хоёр замыг нийлүүлээд LR-д өгнө."""
    log_path = make_pipeline(FunctionTransformer(slog1p, feature_names_out="one-to-one"),
                             SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler())
    woe_path = make_pipeline(QuantileWoE(params["n_bins"]), StandardScaler())
    parts = []
    if "woe" in params["inputs"]:
        parts.append(("woe", woe_path, slice(None)))
    if "log1p" in params["inputs"]:
        parts.append(("log", log_path, slice(None)))
    return Pipeline([("prep", ColumnTransformer(parts)),
                     ("lr", LogisticRegression(C=params["C"], max_iter=5000))])


def fit_predict_factory(params=PARAMS):
    def fit_predict(X_tr, y_tr, X_va, X_te, seed):
        m = make_model(params).fit(X_tr, y_tr)
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
    return fit_predict


def main():
    seed_everything()
    tr, te = load_data()
    y = tr[TARGET].values
    X, Xt = build(tr), build(te)
    res = run_cv("lr_base", X, y, Xt, fit_predict_factory())
    log_experiment("lr_base", "Baseline (a): L2 LR, log1p + in-fold quantile WoE", "RAW9",
                   PARAMS, res["cv_mean"], res["cv_std"])
    # Жижиг ablation: WoE ганцаараа, log1p ганцаараа (зөвхөн тайлагнах зорилготой)
    for inp in ("woe", "log1p"):
        p = dict(PARAMS, inputs=inp)
        r = run_cv(f"lr_{inp}_only", X, y, Xt, fit_predict_factory(p))
        log_experiment(f"lr_{inp}_only", f"LR ablation: {inp} only", "RAW9", p,
                       r["cv_mean"], r["cv_std"])


if __name__ == "__main__":
    main()
