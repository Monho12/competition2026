"""Rank blend: тэнцүү жин, урьдчилан тогтоосон жин, nested CV-ээр олсон жин.

Fold бүрийн AUC-г тухайн fold-ын мөрүүд дээрх percentile rank-аар тооцно.
Nested: жинг бусад 4 fold-ын OOF дээр олж, 5 дахь fold дээр үнэлнэ (дүрэм №1).
Ажиллуулах: python src/blend.py           (үндсэн fold)
            python src/blend.py confirm   (шинэ seed-тэй fold, c_ угтвартай OOF)
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA, FOLDS, N_FOLDS, OOF, PREDS, REPORTS, TARGET  # noqa: E402
from cv import FOLD_FILE, _seeds_in, paired_compare  # noqa: E402

LGBS = [f"p4_lgbs{i}" for i in range(6)]
GRID_STEP = 0.1  # бүдүүн grid: жинг хэт нарийн тааруулж overfit хийхээс сэргийлнэ


def pct(x):
    """Percentile rank (0..1]. AUC зөвхөн эрэмбээс хамаарна."""
    return rankdata(x) / len(x)


def load_member(name, seeds, prefix):
    """OOF (давталт бүрээр) ба test таамаг. 'E6' = 6 жижиг LGBM-ийн магадлалын дундаж."""
    if name == "E6":
        parts = [load_member(n, seeds, prefix) for n in LGBS]
        return ({s: np.mean([p[0][s] for p in parts], 0) for s in seeds},
                np.mean([p[1] for p in parts], 0))
    o = pd.read_csv(OOF / f"{prefix}{name}.csv")
    t = pd.read_csv(PREDS / f"{prefix}{name}.csv")["pred"].values
    return {s: o[f"oof_s{s}"].values for s in seeds}, t


def simplex_grid(k, step=GRID_STEP):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            yield np.array(list(c) + [n - sum(c)]) / n


def best_weights(P, y):
    """P: (мөр × гишүүн) percentile rank. AUC хамгийн их байх жин (grid)."""
    best, bw = -1, None
    for w in simplex_grid(P.shape[1]):
        a = roc_auc_score(y, P @ w)
        if a > best:
            best, bw = a, w
    return bw


def fold_table(y, oofs, folds, seeds, weights=None, nested=False):
    """Fold бүрийн AUC. oofs: {гишүүн: {seed: вектор}}."""
    names = list(oofs)
    rows, used = [], []
    for s in seeds:
        col = folds[f"fold_s{s}"].values
        for k in range(N_FOLDS):
            va, trn = col == k, col != k
            if nested:
                Ptr = np.column_stack([pct(oofs[n][s][trn]) for n in names])
                w = best_weights(Ptr, y[trn])
                used.append(w)
            else:
                w = np.asarray(weights, float)
            Pva = np.column_stack([pct(oofs[n][s][va]) for n in names])
            rows.append({"seed": s, "fold": k, "auc": roc_auc_score(y[va], Pva @ w)})
    return pd.DataFrame(rows), (np.mean(used, 0) if used else None)


def main(confirm=False):
    prefix = "c_" if confirm else ""
    ff = FOLDS / "folds_confirm.csv" if confirm else FOLD_FILE
    folds = pd.read_csv(ff)
    seeds = _seeds_in(folds)
    y = pd.read_csv(DATA / "train.csv", usecols=[TARGET])[TARGET].values

    base_names = {"lgb_base": "p4_lgb_base" if confirm else "p3_lgb__base",
                  "lr_base": "p4_lr_base" if confirm else "p3_lr__base"}
    M = {"E6": load_member("E6", seeds, prefix), "xgb": load_member("p4_xgb", seeds, prefix),
         "gam": load_member("p4_gam", seeds, prefix),
         "lgb_base": load_member(base_names["lgb_base"], seeds, prefix if confirm else ""),
         "lr_base": load_member(base_names["lr_base"], seeds, prefix if confirm else "")}

    def oofs(names):
        return {n: M[n][0] for n in names}

    variants = {
        "lgb_base (жишиг)": (["lgb_base"], [1]),
        "E6: 6 жижиг LGBM дундаж": (["E6"], [1]),
        "xgb": (["xgb"], [1]),
        "gam": (["gam"], [1]),
        "rank: E6+xgb+gam тэнцүү": (["E6", "xgb", "gam"], [1 / 3] * 3),
        "rank: E6 .70 / xgb .15 / gam .15": (["E6", "xgb", "gam"], [.7, .15, .15]),
        "rank: E6+gam тэнцүү": (["E6", "gam"], [.5, .5]),
        "rank: nested жин {E6,xgb,gam,lr}": (["E6", "xgb", "gam", "lr_base"], "nested"),
    }
    res, lines = {}, []
    for label, (names, w) in variants.items():
        nested = w == "nested"
        fa, wmean = fold_table(y, oofs(names), folds, seeds, None if nested else w, nested)
        res[label] = (fa, names, wmean if nested else np.asarray(w, float))
    ref, e6 = res["lgb_base (жишиг)"][0], res["E6: 6 жижиг LGBM дундаж"][0]
    lines.append(f"# Blend үнэлгээ ({'ШИНЭ fold ' + str(seeds) if confirm else 'үндсэн fold'})\n")
    lines.append("| хувилбар | CV mean | CV std | vs lgb_base Δ (хожсон, NB p) | vs E6 Δ (хожсон, NB p) | жин |")
    lines.append("|---|---|---|---|---|---|")
    for label, (fa, names, w) in res.items():
        c1, c2 = paired_compare(ref, fa), paired_compare(e6, fa)
        lines.append(f"| {label} | {fa.auc.mean():.5f} | {fa.auc.std(ddof=1):.5f} | "
                     f"{c1['mean_diff']:+.5f} ({c1['b_wins']}/15, {c1['nb_p']:.3f}) | "
                     f"{c2['mean_diff']:+.5f} ({c2['b_wins']}/15, {c2['nb_p']:.3f}) | "
                     f"{dict(zip(names, np.round(w, 2)))} |")
    # Гишүүдийн хоорондын rank корреляц (олон янз байдал)
    s0 = seeds[0]
    keys = ["E6", "xgb", "gam", "lr_base", "lgb_base"]
    C = np.corrcoef([rankdata(M[k][0][s0]) for k in keys])
    lines.append("\nOOF rank корреляц:\n")
    lines.append("```\n" + pd.DataFrame(C, keys, keys).round(3).to_string() + "\n```")
    txt = "\n".join(lines)
    print(txt)
    (REPORTS / f"phase4_blend{'_confirm' if confirm else ''}.md").write_text(txt, encoding="utf-8")

    # Test таамаг: blend бүрийн percentile-rank нийлбэр (nested бол бүх OOF дээр дахин олсон жин)
    if not confirm:
        for label, (fa, names, w) in res.items():
            if label.startswith("rank:") or label.startswith("E6"):
                if label.startswith("rank: nested"):
                    P = np.column_stack([np.mean([pct(M[n][0][s]) for s in seeds], 0) for n in names])
                    w = best_weights(P, y)
                    print(f"  nested-ийн эцсийн жин (бүх OOF): {dict(zip(names, w))}")
                T = np.column_stack([pct(M[n][1]) for n in names])
                key = ("blend_" + "_".join(names) + "_" + "_".join(f"{x:.2f}" for x in w))
                pd.DataFrame({"pred": T @ w}).to_csv(PREDS / f"{key}.csv", index=False)
                print(f"  preds/{key}.csv")


if __name__ == "__main__":
    main("confirm" in sys.argv[1:])
