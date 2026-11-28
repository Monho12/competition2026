"""Phase 1 — өгөгдлийн аудит. Ажиллуулах: python src/audit.py

Гаралт: reports/phase1_audit.md (тайлан), reports/phase1_audit.json (гол тоонууд).
Энэ скрипт ямар ч загвар сургаж test-д таамаг гаргахгүй; зөвхөн шалгана.
"""
import itertools
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from config import (GLOBAL_SEED, ID_COL, REPORTS, TARGET, feature_cols,  # noqa: E402
                    load_data, seed_everything)
from cv import make_folds  # noqa: E402

LINES, SUMMARY = [], {}


def P(s=""):
    """Дэлгэцэнд хэвлээд тайланд нэмнэ."""
    print(s)
    LINES.append(str(s))


def table(df: pd.DataFrame, floatfmt="{:.4f}"):
    """DataFrame-ийг markdown хүснэгт болгоно."""
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    cols = [str(c) for c in d.columns]
    P("| " + " | ".join(cols) + " |")
    P("|" + "---|" * len(cols))
    for _, r in d.iterrows():
        P("| " + " | ".join(str(v) for v in r.values) + " |")
    P()


def safe_auc(y, x):
    """NaN-гүй мөрүүд дээрх AUC; нэг ангилал л үлдвэл NaN."""
    m = ~pd.isna(x)
    if m.sum() < 10 or len(np.unique(y[m])) < 2:
        return np.nan
    return roc_auc_score(y[m], np.asarray(x)[m])


def split_types(df, cols):
    """Тоон ба категори багануудыг ялгана (≤10 утгатай тоон баганыг категори гэж бас харна)."""
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in cols if c not in num]
    low_card = [c for c in num if df[c].nunique() <= 10]
    return num, cat, low_card


def main():
    seed_everything()
    REPORTS.mkdir(exist_ok=True)
    tr, te = load_data()
    y = tr[TARGET].values

    # ---------------------------------------------------------------- 1. Бүтэц
    P("# Phase 1 — Өгөгдлийн аудит\n")
    P("## 1. Бүтэц (schema)\n")
    P(f"- train: {tr.shape}, test: {te.shape}")
    P(f"- train багана: {list(tr.columns)}")
    P(f"- test багана: {list(te.columns)}")
    extra = set(tr.columns) - set(te.columns) - {TARGET}
    P(f"- train-д байгаа ч test-д байхгүй (TARGET-аас бусад): {sorted(extra) or 'байхгүй'}")
    P(f"- TARGET утгууд: {tr[TARGET].value_counts().to_dict()}, default rate = {y.mean():.4f}")
    P(f"- ID давтагдашгүй эсэх: train {tr[ID_COL].is_unique}, test {te[ID_COL].is_unique}, "
      f"train∩test ID тоо = {len(set(tr[ID_COL]) & set(te[ID_COL]))}")
    feats = feature_cols(tr)
    num, cat, low_card = split_types(tr, feats)
    dt = pd.DataFrame({"column": feats, "dtype": [str(tr[c].dtype) for c in feats],
                       "n_unique_train": [tr[c].nunique() for c in feats],
                       "n_unique_test": [te[c].nunique() for c in feats]})
    table(dt)
    SUMMARY.update(n_train=len(tr), n_test=len(te), target_rate=float(y.mean()),
                   numeric=num, categorical=cat, low_card_numeric=low_card)

    # ---------------------------------------------------------- 2. Дутуу утга
    P("## 2. Дутуу утга (missingness) ба TARGET-тэй холбоо\n")
    rows = []
    for c in feats:
        miss = tr[c].isna().values
        rows.append({"column": c, "miss_train_%": 100 * miss.mean(),
                     "miss_test_%": 100 * te[c].isna().mean(),
                     "rate_if_missing": y[miss].mean() if miss.any() else np.nan,
                     "rate_if_present": y[~miss].mean(),
                     "auc_isnull": safe_auc(y, miss.astype(float)) if miss.any() else np.nan})
    mdf = pd.DataFrame(rows)
    table(mdf)
    P(f"- Нэг ч дутуу утгагүй мөр: train {100*tr[feats].notna().all(1).mean():.1f}%, "
      f"test {100*te[feats].notna().all(1).mean():.1f}%")
    # Дутуу утгын хэв маяг (аль баганууд хамт дутдаг)
    pat = tr[feats].isna().astype(int).astype(str).agg("".join, axis=1)
    vc = pat.value_counts().head(8)
    P("- Дутуу утгын хамгийн түгээмэл хэв маяг (1 = дутуу, баганын дарааллаар):")
    for p_, n_ in vc.items():
        P(f"  - `{p_}`: {n_} мөр, default rate {y[pat.values == p_].mean():.3f}")
    P()

    # ------------------------------------------------------ 3. Тоон багануудын хүрээ
    P("## 3. Тоон багануудын хүрээ, боломжгүй утга, дугуйлалт\n")
    rows = []
    for c in num:
        s, t = tr[c].dropna(), te[c].dropna()
        is_int = np.allclose(s, np.round(s)) if len(s) else False
        r = {"column": c, "min": s.min(), "p1": s.quantile(.01), "median": s.median(),
             "p99": s.quantile(.99), "max": s.max(), "%zero": 100 * (s == 0).mean(),
             "%neg": 100 * (s < 0).mean(), "integer": is_int,
             "test_min": t.min(), "test_max": t.max(),
             "%test_out_of_train_range": 100 * ((t < s.min()) | (t > s.max())).mean()}
        rows.append(r)
    table(pd.DataFrame(rows), "{:.4g}")

    # Дугуйлалт/квантлах артефакт: аль үржвэрт хуваагддаг, хэдэн оронтой бутархай
    P("Дугуйлалт (synthetic generator-ийн ул мөр байж болно):\n")
    rows = []
    for c in num:
        s = tr[c].dropna()
        r = {"column": c}
        if np.allclose(s, np.round(s)):
            for b in (10, 100, 1000, 10000):
                r[f"%div_{b}"] = 100 * (np.round(s) % b == 0).mean()
            r["decimals_mode"] = 0
        else:
            dec = s.astype(str).str.split(".").str[-1].str.len()
            r["decimals_mode"] = int(dec.mode().iloc[0])
        r["top_value_share_%"] = 100 * s.value_counts(normalize=True).iloc[0]
        rows.append(r)
    table(pd.DataFrame(rows), "{:.2f}")

    # ------------------------------------------------ 4. Баганын хоорондох детерминист холбоо
    P("## 4. Багана хоорондын детерминист холбоо (synthetic шалгалт)\n")
    found = []
    for a, b in itertools.permutations(num, 2):
        m = tr[a].notna() & tr[b].notna()
        if m.sum() < 100:
            continue
        va, vb = tr.loc[m, a].values, tr.loc[m, b].values
        if np.allclose(va, vb):
            found.append(f"`{a}` == `{b}` ({100*np.isclose(va, vb).mean():.2f}%)")
        # Тархалт нь давхцдаг баганууд дээр л тэнцэтгэл бишийг шалгана
        # (жишээ нь "зээлийн тоо ≤ орлого" гэх мэт утгагүй үр дүнг алгасна)
        elif np.quantile(va, .99) > np.quantile(vb, .01):
            share = (va <= vb + 1e-9).mean()
            if share >= 0.995 and (va < vb).mean() > 0.05:
                found.append(f"`{a}` ≤ `{b}` мөрийн {100*share:.2f}%-д "
                             f"(зөрчил {int((~(va <= vb + 1e-9)).sum())} мөр)")
    for a, b, c in itertools.permutations(num, 3):
        if a > b:
            continue
        m = tr[a].notna() & tr[b].notna() & tr[c].notna()
        if m.sum() < 100:
            continue
        va, vb, vc_ = (tr.loc[m, k].values for k in (a, b, c))
        for name, val in (("+", va + vb), ("×", va * vb)):
            share = np.isclose(vc_, val, rtol=1e-6, atol=1e-6).mean()
            if share > 0.95:
                found.append(f"`{c}` = `{a}` {name} `{b}` мөрийн {100*share:.2f}%-д")
    for f_ in found or ["Ил тод детерминист холбоо олдсонгүй."]:
        P(f"- {f_}")
    P()
    SUMMARY["deterministic_relations"] = found

    # ------------------------------------------------------------ 5. Категори
    P("## 5. Категори ба цөөн утгатай баганууд\n")
    for c in cat + low_card:
        g = tr.groupby(tr[c].astype(str))[TARGET].agg(["count", "mean"])
        g["test_count"] = te[c].astype(str).value_counts().reindex(g.index).fillna(0).astype(int)
        g = g.sort_values("count", ascending=False).head(20).reset_index()
        g.columns = [c, "train_n", "default_rate", "test_n"]
        P(f"**{c}** — cardinality train {tr[c].nunique()}, test {te[c].nunique()}; "
          f"test-д л байгаа түвшин: {sorted(set(te[c].dropna().astype(str)) - set(tr[c].dropna().astype(str)))[:10]}")
        table(g)

    # ---------------------------------------------------- 6. Train vs test тархалт
    P("## 6. Train ба test тархалтын ялгаа\n")
    rows = []
    for c in num:
        s, t = tr[c].dropna(), te[c].dropna()
        ks = ks_2samp(s, t)
        # PSI — train-ийн decile хил дээр
        edges = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
        if len(edges) > 2:
            ps = np.histogram(s, edges)[0] / len(s) + 1e-6
            pt = np.histogram(np.clip(t, edges[0], edges[-1]), edges)[0] / len(t) + 1e-6
            psi = float(((ps - pt) * np.log(ps / pt)).sum())
        else:
            psi = np.nan
        rows.append({"column": c, "mean_train": s.mean(), "mean_test": t.mean(),
                     "KS": ks.statistic, "KS_p": ks.pvalue, "PSI": psi})
    table(pd.DataFrame(rows), "{:.4g}")
    P("(PSI < 0.1 ≈ ялгаагүй, 0.1–0.25 дунд, > 0.25 их шилжилт.)\n")

    # ------------------------------------------------------------------ 7. ID
    P("## 7. ID шалгалт (feature болгохгүй, зөвхөн тайлагнана)\n")
    tid, sid = tr[ID_COL].values, te[ID_COL].values
    P(f"- train ID: {tid.min()}–{tid.max()}, эрэмбэлэгдсэн: {bool(np.all(np.diff(tid) > 0))}")
    P(f"- test ID: {sid.min()}–{sid.max()}, эрэмбэлэгдсэн: {bool(np.all(np.diff(sid) > 0))}")
    allid = np.sort(np.concatenate([tid, sid]))
    P(f"- Нийлүүлсэн ID-ийн алхам: {pd.Series(np.diff(allid)).value_counts().head(5).to_dict()}")
    auc_id = safe_auc(y, tid.astype(float))
    auc_row = safe_auc(y, np.arange(len(tr), dtype=float))
    P(f"- AUC(ID → TARGET) = {auc_id:.4f}; AUC(мөрийн дараалал → TARGET) = {auc_row:.4f}")
    dec = pd.qcut(tid, 10, labels=False, duplicates="drop")
    P(f"- ID decile тус бүрийн default rate: "
      f"{np.round(pd.Series(y).groupby(dec).mean().values, 3).tolist()}")
    is_test = np.r_[np.zeros(len(tr)), np.ones(len(te))]
    auc_split = safe_auc(is_test, np.r_[tid, sid].astype(float))
    P(f"- AUC(ID → train/test аль нь) = {auc_split:.4f} (0.5 бол санамсаргүй хуваалт)")
    P(f"- test ID-ийн хэдэн % нь train ID-ийн хүрээнд: "
      f"{100*((sid >= tid.min()) & (sid <= tid.max())).mean():.1f}%\n")
    SUMMARY.update(auc_id_target=auc_id, auc_row_target=auc_row, auc_id_split=auc_split)

    # ------------------------------------------------------------ 8. Давхардал
    P("## 8. Давхардал ба ойролцоо давхардал\n")
    key_tr = pd.util.hash_pandas_object(tr[feats], index=False).values
    key_te = pd.util.hash_pandas_object(te[feats], index=False).values
    vc_tr = pd.Series(key_tr).value_counts()
    dup_rows_tr = int(vc_tr[vc_tr > 1].sum())
    conflict = pd.DataFrame({"k": key_tr, "y": y}).groupby("k")["y"].nunique()
    P(f"- train дотор яг ижил feature-тэй мөр (бүлэгт орсон): {dup_rows_tr} "
      f"({vc_tr.gt(1).sum()} бүлэг); TARGET нь зөрчилдсөн бүлэг: {int((conflict > 1).sum())}")
    vc_te = pd.Series(key_te).value_counts()
    P(f"- test дотор давхардсан мөр: {int(vc_te[vc_te > 1].sum())}")
    in_tr = np.isin(key_te, key_tr)
    P(f"- test мөр яг train-д байгаа: {int(in_tr.sum())} ({100*in_tr.mean():.2f}%)")
    if in_tr.any():
        matched = np.isin(key_tr, key_te[in_tr])
        P(f"  - тэдгээр train мөрийн default rate: {y[matched].mean():.3f}")
    # Ойролцоо давхардал: quantile-rank орон зай дахь хамгийн ойрын хөрш
    num_nn = [c for c in num]
    X_all = pd.concat([tr[num_nn], te[num_nn]], ignore_index=True)
    ranks = X_all.rank(pct=True).fillna(-1).values  # NaN → тусгай утга
    Xtr, Xte = ranks[:len(tr)], ranks[len(tr):]
    nn = NearestNeighbors(n_neighbors=2).fit(Xtr)
    d_tt = nn.kneighbors(Xtr)[0][:, 1]
    d_te = nn.kneighbors(Xte, n_neighbors=1)[0][:, 0]
    P(f"- Хамгийн ойрын train хөрш хүртэлх зай (rank орон зай): "
      f"train→train median {np.median(d_tt):.4f}, test→train median {np.median(d_te):.4f}")
    P(f"- зай < 1e-3: train→train {100*(d_tt < 1e-3).mean():.2f}%, "
      f"test→train {100*(d_te < 1e-3).mean():.2f}%\n")
    P("(Анхаар: энэ rank-ийг зөвхөн аудитад train+test дээр тооцсон; загварт ашиглахгүй.)\n")
    SUMMARY.update(dup_rows_train=dup_rows_tr, test_exact_in_train=int(in_tr.sum()))

    # ------------------------------------------------- 9. Adversarial validation
    P("## 9. Adversarial validation (train vs test ангилагч, ID-гүй)\n")
    X = pd.concat([tr[feats], te[feats]], ignore_index=True)
    for c in cat:
        X[c] = X[c].astype("category")
    params = dict(objective="binary", learning_rate=0.05, num_leaves=15,
                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, n_estimators=300, verbose=-1,
                  random_state=GLOBAL_SEED)
    oof = np.zeros(len(X))
    imp = np.zeros(len(feats))
    for trn, val in StratifiedKFold(5, shuffle=True, random_state=GLOBAL_SEED).split(X, is_test):
        m = lgb.LGBMClassifier(**params).fit(X.iloc[trn], is_test[trn])
        oof[val] = m.predict_proba(X.iloc[val])[:, 1]
        imp += m.booster_.feature_importance("gain")
    adv_auc = roc_auc_score(is_test, oof)
    P(f"- Adversarial AUC = **{adv_auc:.4f}** (≈0.5 бол ижил тархалт; > 0.6 бол анхааруулга)")
    single = {c: safe_auc(is_test, X[c].cat.codes.astype(float) if c in cat else X[c].values)
              for c in feats}
    adf = pd.DataFrame({"column": feats, "gain_share": imp / imp.sum(),
                        "single_adv_auc": [max(v, 1 - v) if not pd.isna(v) else np.nan
                                           for v in single.values()]})
    table(adf.sort_values("gain_share", ascending=False))
    SUMMARY["adversarial_auc"] = adv_auc

    # ------------------------------------------------------ 10. Нэг feature-ийн AUC
    P("## 10. Нэг feature-ийн AUC (train дээр)\n")
    rows = []
    for c in num:
        a = safe_auc(y, tr[c].values)
        rows.append({"column": c, "auc_raw": a, "direction": "+" if a >= 0.5 else "−",
                     "auc_abs": max(a, 1 - a), "coverage_%": 100 * tr[c].notna().mean()})
    # Категори: out-of-fold target rate encoding-оор
    for c in cat:
        enc = np.zeros(len(tr))
        for trn, val in StratifiedKFold(5, shuffle=True, random_state=GLOBAL_SEED).split(tr, y):
            rate = pd.Series(y[trn]).groupby(tr[c].astype(str).values[trn]).mean()
            enc[val] = tr[c].astype(str).iloc[val].map(rate).fillna(y[trn].mean()).values
        a = safe_auc(y, enc)
        rows.append({"column": c, "auc_raw": a, "direction": "OOF-TE", "auc_abs": a,
                     "coverage_%": 100 * tr[c].notna().mean()})
    sdf = pd.DataFrame(rows).sort_values("auc_abs", ascending=False)
    table(sdf)
    SUMMARY["single_feature_auc"] = dict(zip(sdf["column"], sdf["auc_abs"].round(4)))

    # --------------------------------------------------------------- 11. Fold
    folds = make_folds(tr, overwrite=True)
    grouped = folds["group"].nunique() < len(folds)
    P("## 11. CV fold-ууд\n")
    P(f"- folds/folds.csv хадгалагдлаа: 5 fold × seed {[42, 2024, 7]}; "
      f"{'StratifiedGroupKFold (давхардлын бүлгээр)' if grouped else 'StratifiedKFold (давхардал алга)'}")
    for col in [c for c in folds.columns if c.startswith("fold_s")]:
        rates = pd.Series(y).groupby(folds[col]).mean().round(4).tolist()
        P(f"  - {col}: fold бүрийн default rate {rates}")

    (REPORTS / "phase1_audit.md").write_text("\n".join(LINES), encoding="utf-8")
    (REPORTS / "phase1_audit.json").write_text(
        json.dumps(SUMMARY, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("\n[OK] reports/phase1_audit.md, reports/phase1_audit.json бичигдлээ.")


if __name__ == "__main__":
    main()
