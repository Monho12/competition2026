"""CV fold-уудыг нэг удаа үүсгэж дискэнд хадгалах, дахин ашиглах, үнэлэх.

Санаа: бүх туршилт ЯГ ижил fold дээр ажиллавал хоёр хувилбарыг fold бүрээр
хосолж (paired) харьцуулж чадна.
"""
import csv
import datetime as dt
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from config import (CV_SEEDS, FOLDS, GLOBAL_SEED, ID_COL, N_FOLDS, OOF, PREDS, ROOT,
                    TARGET, feature_cols)

FOLD_FILE = FOLDS / "folds.csv"
EXP_FILE = ROOT / "experiments.csv"
EXP_COLS = ["id", "date", "description", "features", "params", "cv_mean", "cv_std",
            "public_score"]


def duplicate_groups(df: pd.DataFrame, cols: list) -> np.ndarray:
    """Feature-ууд нь яг ижил мөрүүдэд нэг бүлгийн дугаар өгнө."""
    h = pd.util.hash_pandas_object(df[cols], index=False)
    return pd.factorize(h)[0]


def make_folds(train: pd.DataFrame, overwrite: bool = False, seeds=CV_SEEDS,
               path=FOLD_FILE) -> pd.DataFrame:
    """Fold-уудыг үүсгээд folds/folds.csv-д хадгална.

    Давхардсан мөр байвал StratifiedGroupKFold ашиглана — ингэснээр нэг мөрийн
    хуулбарууд train ба valid талд зэрэг орохгүй.
    `seeds`/`path`-аар баталгаажуулалтын (огт ашиглаагүй) шинэ fold үүсгэж болно.
    """
    if path.exists() and not overwrite:
        return pd.read_csv(path)
    FOLDS.mkdir(parents=True, exist_ok=True)
    y = train[TARGET].values
    groups = duplicate_groups(train, feature_cols(train))
    has_dups = len(np.unique(groups)) < len(train)
    out = pd.DataFrame({"row": np.arange(len(train)), ID_COL: train[ID_COL].values,
                        "group": groups})
    for seed in seeds:
        fold = np.full(len(train), -1)
        if has_dups:
            splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
            splits = splitter.split(train, y, groups)
        else:
            splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
            splits = splitter.split(train, y)
        for k, (_, va) in enumerate(splits):
            fold[va] = k
        assert (fold >= 0).all()
        out[f"fold_s{seed}"] = fold
    out.to_csv(path, index=False)
    return out


def _seeds_in(f: pd.DataFrame) -> list:
    """Fold файлд байгаа seed-үүд (fold_s<seed> багануудаас)."""
    return [int(c[6:]) for c in f.columns if c.startswith("fold_s")]


def iter_folds(fold_file=FOLD_FILE):
    """(repeat_seed, fold, train_idx, valid_idx) — нийт 15 ширхэг."""
    f = pd.read_csv(fold_file)
    for seed in _seeds_in(f):
        col = f[f"fold_s{seed}"].values
        for k in range(N_FOLDS):
            yield seed, k, np.where(col != k)[0], np.where(col == k)[0]


def fold_aucs(y: np.ndarray, oof: dict, fold_file=FOLD_FILE) -> pd.DataFrame:
    """oof = {seed: давталт бүрийн OOF таамаг}; fold бүрийн AUC-г буцаана."""
    f = pd.read_csv(fold_file)
    rows = []
    for seed in _seeds_in(f):
        col = f[f"fold_s{seed}"].values
        for k in range(N_FOLDS):
            m = col == k
            rows.append({"seed": seed, "fold": k, "auc": roc_auc_score(y[m], oof[seed][m])})
    return pd.DataFrame(rows)


def paired_compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Хоёр хувилбарыг 15 fold-оор хосолж харьцуулна (b − a).

    Nadeau–Bengio засвартай t-тест: fold-ууд train өгөгдлөө хуваалцдаг тул энгийн
    t-тест хэт итгэлтэй гардаг; засвар нь дисперсийг (1/n + n_test/n_train)-ээр томруулна.
    """
    from scipy.stats import t as t_dist
    d = b["auc"].values - a["auc"].values
    n, var = len(d), d.var(ddof=1)
    ratio = 1.0 / (N_FOLDS - 1)  # n_test / n_train = 1/4
    t = d.mean() / np.sqrt((1.0 / n + ratio) * var) if var > 0 else 0.0
    p = 2 * t_dist.sf(abs(t), n - 1)
    return {"mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)),
            "b_wins": int((d > 0).sum()), "n": n, "nb_t": float(t), "nb_p": float(p)}


def run_cv(name, X, y, X_test, fit_predict, verbose=True, fold_file=FOLD_FILE):
    """Нэг туршилтыг 15 fold дээр ажиллуулна.

    fit_predict(X_tr, y_tr, X_va, X_te, seed) -> (pred_va, pred_te)
    Fit хийгдэх бүх алхам fit_predict дотор, зөвхөн X_tr дээр явагдана.
    Test таамаг = 15 fold загварын дундаж (test дээр early stopping хийхгүй).
    """
    t0 = time.time()
    seeds = _seeds_in(pd.read_csv(fold_file, nrows=1))
    oof = {s: np.full(len(y), np.nan) for s in seeds}
    test_pred = np.zeros(len(X_test))
    n = 0
    for seed, k, tr, va in iter_folds(fold_file):
        p_va, p_te = fit_predict(X.iloc[tr], y[tr], X.iloc[va], X_test, seed * 100 + k)
        oof[seed][va] = p_va
        test_pred += p_te
        n += 1
    test_pred /= n
    fa = fold_aucs(y, oof, fold_file)
    rep_auc = [roc_auc_score(y, oof[s]) for s in seeds]
    res = {"name": name, "cv_mean": float(fa.auc.mean()), "cv_std": float(fa.auc.std(ddof=1)),
           "oof_auc_per_repeat": rep_auc, "fold_aucs": fa, "oof": oof, "test": test_pred,
           "seconds": time.time() - t0}
    # Хадгалах: OOF (давталт бүрээр) ба test таамаг
    OOF.mkdir(exist_ok=True)
    PREDS.mkdir(exist_ok=True)
    pd.DataFrame({f"oof_s{s}": oof[s] for s in seeds}).to_csv(OOF / f"{name}.csv", index=False)
    pd.DataFrame({"pred": test_pred}).to_csv(PREDS / f"{name}.csv", index=False)
    fa.to_csv(OOF / f"{name}_folds.csv", index=False)
    if verbose:
        print(f"[{name}] CV AUC {res['cv_mean']:.5f} ± {res['cv_std']:.5f} "
              f"(15 fold); давталтын OOF AUC {np.round(rep_auc, 5).tolist()}; "
              f"{res['seconds']:.0f}s")
    return res


def bootstrap_public_noise(y, oof_pred, n_rows=5000, n_iter=2000, seed=GLOBAL_SEED):
    """Public LB-тэй ижил хэмжээний (≈5,000 мөр) санамсаргүй дээжийн AUC тархалт."""
    rng = np.random.default_rng(seed)
    aucs = np.array([roc_auc_score(y[i], oof_pred[i]) for i in
                     (rng.choice(len(y), n_rows, replace=False) for _ in range(n_iter))])
    return {"std": float(aucs.std()), "q025": float(np.quantile(aucs, .025)),
            "q975": float(np.quantile(aucs, .975))}


def log_experiment(exp_id, description, features, params, cv_mean, cv_std, public_score=""):
    """experiments.csv-д нэг мөр нэмнэ (ижил id байвал шинэчилнэ)."""
    rows = []
    if EXP_FILE.exists():
        with open(EXP_FILE, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["id"] != exp_id]
    rows.append({"id": exp_id, "date": dt.date.today().isoformat(), "description": description,
                 "features": features, "params": json.dumps(params, ensure_ascii=False),
                 "cv_mean": f"{cv_mean:.5f}", "cv_std": f"{cv_std:.5f}",
                 "public_score": public_score})
    with open(EXP_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXP_COLS)
        w.writeheader()
        w.writerows(rows)
