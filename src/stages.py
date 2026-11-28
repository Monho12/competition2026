"""3 шаттай, overfit-ээс хамгаалсан ажлын урсгал — хамгийн сүүлийн E6 загвар дээр суурилна.

Бүх шат ЯГ ижил fold (folds/folds.csv: 5 fold × seed 42/2024/7) дээр ажиллана.
Seed 42-ын давталт нь энгийн 5-fold StratifiedKFold; нэмэлт 2 давталт нь шуугианыг бууруулна.

  python src/stages.py 1                 # Stage 1: зангуу + train/OOF AUC оношилгоо
  python src/stages.py 2 A B_freq ...    # Stage 2: feature блокуудыг нэг нэгээр (нэр өгөхгүй бол бүгд)
  python src/stages.py 2 report          # Stage 2: хадгалсан үр дүнгийн хүснэгт
  python src/stages.py 3 mlp             # Stage 3: MLP (бүтцийн хувьд өөр загвар)
  python src/stages.py 3 blend           # Stage 3: rank blend (зангуу + шинэ загварууд)

Үлдээх дүрэм (хоёулаа хэвлэнэ):
  * Таны дүрэм: дундаж ашиг ≥ +0.0002
  * Манай дүрэм: 15 fold-оос ≥12-т хожих эсвэл Nadeau–Bengio p < 0.05 — хатуу дүрэм нь энэ.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import blend as B  # noqa: E402
import models_p4  # noqa: E402
import train_lgb  # noqa: E402
from config import DATA, ID_COL, OOF, REPORTS, TARGET, load_data, seed_everything  # noqa: E402
from cv import FOLD_FILE, _seeds_in, log_experiment, paired_compare, run_cv  # noqa: E402
from features import GROUPS, build  # noqa: E402

KEEP_USER = 0.0002  # таны босго
ANCHOR = "E6"       # хамгийн сүүлийн шилдэг (sub002) — хамгаалах зангуу


def cached_cv(name, X, y, Xt, fp):
    """Ижил нэртэй үр дүн байвал дахин сургахгүй (fold бүрийн AUC-г буцаана)."""
    p = OOF / f"{name}_folds.csv"
    if not p.exists():
        r = run_cv(name, X, y, Xt, fp)
        log_experiment(name, f"stages {name}", ",".join(X.columns), {}, r["cv_mean"], r["cv_std"])
    return pd.read_csv(p)


def verdict(base, new):
    """Хоёр дүрмээр шийдвэр гаргана."""
    c = paired_compare(base, new)
    user_keep = c["mean_diff"] >= KEEP_USER
    our_keep = c["b_wins"] >= 12 or (c["nb_p"] < 0.05 and c["mean_diff"] > 0)
    return c, user_keep, our_keep


# ============================================================== STAGE 1
def with_train_auc(fp, log):
    """Ямар ч fit_predict-ийг ороож, train fold дээрх AUC-г бүртгэнэ (overfit-ийн зөрүү)."""
    def wrapped(X_tr, y_tr, X_va, X_te, seed):
        aug = pd.concat([X_te, X_tr])
        p_va, p_aug = fp(X_tr, y_tr, X_va, aug, seed)
        n = len(X_te)
        log.append(roc_auc_score(y_tr, p_aug[n:]))
        return p_va, p_aug[:n]
    return wrapped


def stage1(tr, te, y):
    feats = [c for c in tr.columns if c not in (ID_COL, TARGET)]
    cats = tr[feats].select_dtypes(exclude="number").columns.tolist()
    low = [c for c in feats if tr[c].nunique() <= 10]
    print(f"Категори багана: {cats or 'АЛГА'}; ≤10 утгатай: {low or 'АЛГА'} — бүх 9 feature тоон, "
          "тиймээс CatBoost cat_features / XGB enable_categorical энд хамаарахгүй.\n")
    X, Xt = build(tr), build(te)
    models = {  # регуляризаци: lr 0.02–0.05, colsample 0.5–0.8, L1/L2, том min_child_samples
        "lgb_base (15 навч)": train_lgb.fit_predict_factory(),
        "lgb_small S0 (6 навч, extra_trees)": train_lgb.fit_predict_factory(models_p4.LGB_SMALL[0]),
        "lgb_small S3 (colsample 0.5, λ50)": train_lgb.fit_predict_factory(models_p4.LGB_SMALL[3]),
        "xgb depth2": models_p4.xgb_factory(n_seeds=1),
        "gam (spline LR)": models_p4.gam_factory(),
    }
    # Нэг дуудлагад багтахгүй тул загвар бүрийг тусад нь ажиллуулж reports/stage1_diag.csv-д нэмнэ
    diag = REPORTS / "stage1_diag.csv"
    done = pd.read_csv(diag) if diag.exists() else pd.DataFrame(columns=["model"])
    for i, (label, fp) in enumerate(models.items()):
        if label in set(done["model"]) or (IDX and str(i) not in IDX):
            continue
        log = []
        r = run_cv(f"s1_m{i}", X, y, Xt, with_train_auc(fp, log), verbose=False)
        done = pd.concat([done, pd.DataFrame([{
            "model": label, "train_AUC": np.mean(log), "OOF_AUC": r["cv_mean"],
            "gap": np.mean(log) - r["cv_mean"], "OOF_std": r["cv_std"]}])], ignore_index=True)
        done.to_csv(diag, index=False)
        print(f"  {label}: OK")
    df = done
    print(df.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    # Зангуунууд (хадгалсан OOF, ижил fold)
    folds = pd.read_csv(FOLD_FILE)
    seeds = _seeds_in(folds)
    e6, _ = B.fold_table(y, {"E6": B.load_member("E6", seeds, "")[0]}, folds, seeds, [1])
    e6.to_csv(OOF / "anchor_E6_folds.csv", index=False)
    lb = pd.read_csv(OOF / "p3_lgb__base_folds.csv")
    print(f"\nЗангуу E6 (sub002): OOF {e6.auc.mean():.5f} ± {e6.auc.std(ddof=1):.5f}"
          f" | lgb_base (sub001, public 0.78084): {lb.auc.mean():.5f}")
    print("gap их = train-д цээжилсэн; жижиг мод gap багатай байх ёстой.")


# ============================================================== STAGE 2
class Block:
    """Fold доторх feature блок: fit зөвхөн train fold дээр; анхны багануудыг ХЭВЭЭР үлдээнэ."""
    def fit(self, X, y):
        return self

    def fit_transform_train(self, X, y, seed):
        return self.fit(X, y).transform(X)


class MissingBlock(Block):
    """A: мөр бүрийн дутуу тоо + дутуу утгатай багана бүрийн туг."""
    def fit(self, X, y):
        self.cols_ = [c for c in X.columns if X[c].isna().any()]
        return self

    def transform(self, X):
        X = X.copy()
        X["n_missing"] = X[RAWC].isna().sum(1).astype(float)
        for c in self.cols_:
            X[f"isna_{c}"] = X[c].isna().astype(float)
        return X


FREQ_COLS = ["DISTRIBUTED_AMOUNT", "NUMBER_OF_ACTIVE_LOANS", "NUMBER_OF_PAID_LOANS",
             "LOANS_FROM_BANK", "LOANS_FROM_BBSB"]


class FreqBlock(Block):
    """B_freq: утга бүрийн давтамж. Анхдагч — зөвхөн train fold-оос.
    extra (test) өгвөл train+test тоолно — дүрэм №5-ийн ДАГУУ тусад нь тэмдэглэсэн ablation."""
    def __init__(self, extra=None):
        self.extra = extra

    def fit(self, X, y):
        base = pd.concat([X[FREQ_COLS], self.extra[FREQ_COLS]]) if self.extra is not None else X
        self.maps_ = {c: base[c].value_counts(normalize=True) for c in FREQ_COLS}
        return self

    def transform(self, X):
        X = X.copy()
        for c in FREQ_COLS:
            X[f"freq_{c}"] = X[c].map(self.maps_[c]).fillna(0.0).astype(float)
        return X


class GroupStatBlock(Block):
    """B_group: зээлийн хэмжээний quintile бүлэг доторх орлого/үлдэгдлийн mean, std, ялгавар."""
    VALS = ["INCOME_AMOUNT", "BALANCE"]

    def fit(self, X, y):
        a = X["DISTRIBUTED_AMOUNT"].values
        self.edges_ = np.unique(np.quantile(a, [.2, .4, .6, .8]))
        g = np.searchsorted(self.edges_, a, side="right")
        self.stats_ = {v: pd.DataFrame({"g": g, "x": X[v].values}).groupby("g").x.agg(["mean", "std"])
                       for v in self.VALS}
        return self

    def transform(self, X):
        X = X.copy()
        g = np.searchsorted(self.edges_, X["DISTRIBUTED_AMOUNT"].values, side="right")
        for v in self.VALS:
            m = self.stats_[v]["mean"].reindex(g).values
            s = self.stats_[v]["std"].reindex(g).values
            X[f"{v}_grp_mean"] = m
            X[f"{v}_minus_grp"] = X[v].values - m
            X[f"{v}_z_grp"] = (X[v].values - m) / s
        return X


class RatioBlock(Block):
    """B_ratio: шилдэг feature-уудын харьцаа/ялгавар (Phase 3-ын burden + amt_hist)."""
    def transform(self, X):
        df = X.rename(columns={})  # мөр доторх тооцоо, fit хэрэггүй
        extra = pd.concat([GROUPS["burden"](RAW_DF.loc[X.index]),
                           GROUPS["amt_hist"](RAW_DF.loc[X.index])], axis=1)
        return pd.concat([df, extra], axis=1).replace([np.inf, -np.inf], np.nan)


class TargetEncBlock(Block):
    """B_te: OOF target encoding, smoothing=10. Train fold-ын мөрүүдэд ДОТООД 5-fold-оор
    (nested) кодлох тул мөр өөрийн TARGET-ийг харахгүй; valid/test-д бүх train fold-ын mapping."""
    def __init__(self, cols=("DISTRIBUTED_AMOUNT", "NUMBER_OF_ACTIVE_LOANS"), smoothing=10):
        self.cols, self.m = list(cols), smoothing

    def _map(self, x, y):
        prior = y.mean()
        g = pd.DataFrame({"x": x, "y": y}).groupby("x").y.agg(["sum", "count"])
        return (g["sum"] + self.m * prior) / (g["count"] + self.m), prior

    def fit(self, X, y):
        self.maps_ = {c: self._map(X[c].values, y) for c in self.cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            mp, prior = self.maps_[c]
            X[f"te_{c}"] = X[c].map(mp).fillna(prior).astype(float)
        return X

    def fit_transform_train(self, X, y, seed):
        out = X.copy()
        for c in self.cols:
            enc = np.zeros(len(X))
            for itr, iva in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
                mp, prior = self._map(X[c].values[itr], y[itr])
                enc[iva] = X[c].iloc[iva].map(mp).fillna(prior).values
            out[f"te_{c}"] = enc
        self.fit(X, y)
        return out


def with_block(fp, make_block):
    def wrapped(X_tr, y_tr, X_va, X_te, seed):
        b = make_block()
        Xtr2 = b.fit_transform_train(X_tr, y_tr, seed)
        return fp(Xtr2, y_tr, b.transform(X_va), b.transform(X_te), seed)
    return wrapped


RAWC, RAW_DF = None, None
IDX = []  # Stage 1-д ажиллуулах загварын дугаар (хоосон бол бүгд)


def stage2(tr, te, y, names):
    global RAWC, RAW_DF
    X, Xt = build(tr), build(te)
    RAWC = list(X.columns)
    # RatioBlock-д анхны DataFrame хэрэгтэй (train ба test-ийн index давхцахгүйгээр)
    te_shift = te.copy()
    te_shift.index = te_shift.index + len(tr)
    RAW_DF = pd.concat([tr.drop(columns=[TARGET]), te_shift])
    Xt.index = te_shift.index
    blocks = {
        "A": lambda: MissingBlock(),
        "B_freq": lambda: FreqBlock(),
        "B_freq_traintest": lambda: FreqBlock(extra=Xt),   # ⚠ test-ийг unsupervised ашигласан ablation
        "B_group": lambda: GroupStatBlock(),
        "B_ratio": lambda: RatioBlock(),
        "B_te": lambda: TargetEncBlock(),
    }
    # Харьцуулах загвар: S0 (1 seed) — хурдан, E6-ийн гишүүн. Блок бүрийг ИЖИЛ загвартай харьцуулна.
    fp0 = train_lgb.fit_predict_factory(models_p4.LGB_SMALL[0])
    base = cached_cv("s2_base_S0", X, y, Xt, fp0)
    if names == ["report"]:
        names = [n for n in blocks if (OOF / f"s2_{n}_folds.csv").exists()]
    for n in names or list(blocks):
        fa = cached_cv(f"s2_{n}", X, y, Xt, with_block(fp0, blocks[n]))
        c, uk, ok = verdict(base, fa)
        print(f"{n:18s} {fa.auc.mean():.5f}  Δ {c['mean_diff']:+.5f}  {c['b_wins']:2d}/15  "
              f"NB p={c['nb_p']:.3f} | таны дүрэм: {'KEEP' if uk else 'drop'} | "
              f"манай дүрэм: {'KEEP' if ok else 'drop'}")
    print(f"(суурь S0 1 seed: {base.auc.mean():.5f})")


# ============================================================== STAGE 3
def mlp_factory(hidden=(32, 16), alpha=1e-3, max_epochs=150, patience=15):
    """MLP: median impute(+туг) → QuantileTransformer(normal) → StandardScaler → MLP (L2 = alpha).
    Early stopping-ийг train fold доторх 15% holdout-ийн AUC-аар гараар хийнэ (test оролцохгүй).
    sklearn MLP-д dropout байхгүй тул регуляризаци = L2 weight decay + жижиг сүлжээ + early stop."""
    def fp(X_tr, y_tr, X_va, X_te, seed):
        pre = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                        ("qt", QuantileTransformer(n_quantiles=500, output_distribution="normal",
                                                   random_state=seed)),
                        ("sc", StandardScaler())])
        A = pre.fit_transform(X_tr)
        A_fit, A_es, y_fit, y_es = train_test_split(A, y_tr, test_size=0.15, stratify=y_tr,
                                                    random_state=seed)
        m = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=1e-3,
                          batch_size=256, random_state=seed)
        best, best_m, bad = -1, None, 0
        rng = np.random.default_rng(seed)
        for ep in range(max_epochs):
            idx = rng.permutation(len(A_fit))
            m.partial_fit(A_fit[idx], y_fit[idx], classes=[0, 1])
            a = roc_auc_score(y_es, m.predict_proba(A_es)[:, 1])
            if a > best + 1e-5:
                best, best_m, bad = a, copy.deepcopy(m), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        return (best_m.predict_proba(pre.transform(X_va))[:, 1],
                best_m.predict_proba(pre.transform(X_te))[:, 1])
    return fp


def stage3(tr, te, y, what):
    X, Xt = build(tr), build(te)
    if what == "mlp":
        fa = cached_cv("s3_mlp", X, y, Xt, mlp_factory())
        e6 = pd.read_csv(OOF / "anchor_E6_folds.csv")
        c = paired_compare(e6, fa)
        print(f"MLP {fa.auc.mean():.5f} ± {fa.auc.std(ddof=1):.5f} | vs E6 Δ {c['mean_diff']:+.5f}")
        return
    folds = pd.read_csv(FOLD_FILE)
    seeds = _seeds_in(folds)
    M = {"E6": B.load_member("E6", seeds, ""), "lgb_base": B.load_member("p3_lgb__base", seeds, ""),
         "xgb": B.load_member("p4_xgb", seeds, ""), "gam": B.load_member("p4_gam", seeds, ""),
         "mlp": B.load_member("s3_mlp", seeds, "")}
    from scipy.stats import rankdata
    C = np.corrcoef([rankdata(M[k][0][42]) for k in M])
    print("OOF rank корреляц:\n" + pd.DataFrame(C, list(M), list(M)).round(3).to_string() + "\n")
    e6, _ = B.fold_table(y, {"E6": M["E6"][0]}, folds, seeds, [1])
    variants = {"E6 (зангуу)": (["E6"], [1]),
                "E6 .8 + mlp .2": (["E6", "mlp"], [.8, .2]),
                "E6 .5 + mlp .5": (["E6", "mlp"], [.5, .5]),
                "E6+lgb_base+mlp тэнцүү": (["E6", "lgb_base", "mlp"], [1 / 3] * 3),
                "NESTED 0.1-grid {E6,lgb_base,xgb,mlp}": (["E6", "lgb_base", "xgb", "mlp"], "nested")}
    for label, (names, w) in variants.items():
        nested = w == "nested"
        fa, wm = B.fold_table(y, {n: M[n][0] for n in names}, folds, seeds,
                              None if nested else w, nested)
        c, uk, ok = verdict(e6, fa)
        ww = dict(zip(names, np.round(wm if nested else w, 2)))
        print(f"{label:38s} {fa.auc.mean():.5f}  vs E6 Δ {c['mean_diff']:+.5f} {c['b_wins']:2d}/15 "
              f"NB p={c['nb_p']:.3f} | таны: {'KEEP' if uk else 'drop'} | манай: "
              f"{'KEEP' if ok else 'drop'} | жин {ww}")
    # Таны санал болгосон in-sample 0.05-grid жин — ӨӨДРӨГ, зөвхөн харьцуулахад
    names = ["E6", "lgb_base", "gam", "mlp"]
    P = np.column_stack([np.mean([B.pct(M[n][0][s]) for s in seeds], 0) for n in names])
    best, bw = -1, None
    for w in B.simplex_grid(4, 0.05):
        a = roc_auc_score(y, P @ w)
        if a > best:
            best, bw = a, w
    print(f"\n[ӨӨДРӨГ — in-sample 0.05 grid] жин {dict(zip(names, bw))}, OOF AUC {best:.5f} "
          f"(E6 ганцаараа ижил аргаар: {roc_auc_score(y, P[:, 0]):.5f})")
    pd.DataFrame({"pred": np.column_stack([B.pct(M[n][1]) for n in names]) @ bw}).to_csv(
        Path(DATA).parent / "preds" / "s3_insample_weights.csv", index=False)


def main():
    seed_everything()
    tr, te = load_data()
    y = tr[TARGET].values
    stage = sys.argv[1]
    if stage == "1":
        global IDX
        IDX = sys.argv[2:]
        stage1(tr, te, y)
    elif stage == "2":
        stage2(tr, te, y, sys.argv[2:])
    elif stage == "3":
        stage3(tr, te, y, sys.argv[2])


if __name__ == "__main__":
    main()
