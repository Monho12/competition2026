"""Phase 1b — зээлийн домэйн логикоор нарийвчилсан шалгалт.
Ажиллуулах: python src/audit_deep.py  → reports/phase1_deep.md
Test-ийг зөвхөн тархалт/логик зөрчлийг харьцуулахад ашиглана, загварт биш.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from config import GLOBAL_SEED, REPORTS, TARGET, load_data, seed_everything  # noqa: E402

L = []


def P(s=""):
    print(s)
    L.append(str(s))


def rate(mask, y):
    """Нөхцөл хангасан мөрийн тоо, хувь, default rate."""
    n = int(mask.sum())
    return f"{n} мөр ({100*n/len(mask):.2f}%), default rate {y[mask].mean():.3f}" if n else "0 мөр"


# Богино нэрс (тайлан уншихад амар)
SHORT = {"BALANCE": "BAL", "DISTRIBUTED_AMOUNT": "AMT", "NUMBER_OF_ACTIVE_LOANS": "ACT",
         "NUMBER_OF_PAID_LOANS": "PAID", "LOANS_FROM_BANK": "BANK", "LOANS_FROM_BBSB": "NBFI",
         "TOTAL_DISBURSED_LOAN_AMOUNT": "TOT_DISB", "TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT": "ACT_DISB",
         "INCOME_AMOUNT": "INC"}


def main():
    seed_everything()
    tr, te = load_data()
    tr, te = tr.rename(columns=SHORT), te.rename(columns=SHORT)
    y = tr[TARGET].values
    P("# Phase 1b — Домэйн логикийн шалгалт\n")
    P("Богино нэр: " + ", ".join(f"{v}={k}" for k, v in SHORT.items()) + "\n")

    # --- 1. "Идэвхтэй зээлгүй" бүлэг: ACT=0, BAL=0, ACT_DISB=0 давхцаж байна уу?
    P("## 1. Идэвхтэй зээлгүй бүлэг\n")
    for d, name in ((tr, "train"), (te, "test")):
        ct = pd.crosstab(d["ACT"].eq(0), [d["BAL"].eq(0), d["ACT_DISB"].eq(0)])
        P(f"**{name}**: мөр = ACT==0, багана = (BAL==0, ACT_DISB==0)\n")
        P("```\n" + ct.to_string() + "\n```\n")
    P(f"- ACT==0: {rate(tr['ACT'].eq(0).values, y)}")
    P(f"- ACT>0: {rate(tr['ACT'].gt(0).values, y)}")
    P(f"- ACT>0 ба BAL==0 (зээлтэй ч өргүй): {rate((tr['ACT'].gt(0) & tr['BAL'].eq(0)).values, y)}")
    P(f"- ACT==0 ба BAL>0 (зээлгүй ч өртэй): {rate((tr['ACT'].eq(0) & tr['BAL'].gt(0)).values, y)}\n")

    # --- 2. Логик зөрчил ("боломжгүй" утга)
    P("## 2. Логик зөрчил\n")
    checks = {
        "BAL > ACT_DISB (идэвхтэй зээлийн олгосноос их үлдэгдэл)": lambda d: d.BAL > d.ACT_DISB,
        "BAL > TOT_DISB": lambda d: d.BAL > d.TOT_DISB,
        "ACT_DISB > TOT_DISB": lambda d: d.ACT_DISB > d.TOT_DISB,
        "AMT > TOT_DISB (энэ зээл нийт олголтоос их)": lambda d: d.AMT > d.TOT_DISB,
        "AMT > ACT_DISB": lambda d: d.AMT > d.ACT_DISB,
        "TOT_DISB == 0 ба (ACT+PAID) > 0": lambda d: (d.TOT_DISB == 0) & (d.ACT + d.PAID > 0),
        "BANK+NBFI == ACT+PAID": lambda d: d.BANK + d.NBFI == d.ACT + d.PAID,
        "BANK+NBFI < ACT+PAID": lambda d: d.BANK + d.NBFI < d.ACT + d.PAID,
        "BANK+NBFI > ACT+PAID": lambda d: d.BANK + d.NBFI > d.ACT + d.PAID,
        "PAID == 0 ба ACT == 0 (түүхгүй)": lambda d: (d.PAID == 0) & (d.ACT == 0),
        "BANK == 0 ба NBFI == 0": lambda d: (d.BANK == 0) & (d.NBFI == 0),
        "AMT > INC×12 (жилийн орлогоос их зээл)": lambda d: d.AMT > d.INC * 12,
    }
    rows = []
    for k, f in checks.items():
        mt, me = f(tr).values, f(te).values
        rows.append({"шалгалт": k, "train_n": int(mt.sum()), "test_n": int(me.sum()),
                     "default_rate": round(y[mt].mean(), 3) if mt.any() else ""})
    P(pd.DataFrame(rows).to_markdown(index=False) if hasattr(pd.DataFrame, "to_markdown") and _has_tabulate()
      else "```\n" + pd.DataFrame(rows).to_string(index=False) + "\n```")
    P()
    s = (tr.BANK + tr.NBFI) - (tr.ACT + tr.PAID)
    P(f"- (BANK+NBFI) − (ACT+PAID) тархалт: {s.describe().round(2).to_dict()}")
    P(f"- corr(BANK+NBFI, ACT+PAID) = {np.corrcoef(tr.BANK + tr.NBFI, tr.ACT + tr.PAID)[0,1]:.3f}\n")

    # --- 3. Feature бүрийн decile-ээр default rate (хэлбэр: монотон уу?)
    P("## 3. Decile тус бүрийн default rate (хэлбэр)\n")
    for c in SHORT.values():
        x = tr[c]
        b = pd.qcut(x.rank(method="first"), 10, labels=False)
        g = pd.Series(y).groupby(b.values).mean()
        lo = x.groupby(b.values).min()
        txt = "  ".join(f"{lo[i]:.3g}:{g[i]:.3f}" for i in g.index)
        miss = f" | NaN: {y[x.isna().values].mean():.3f}" if x.isna().any() else ""
        P(f"- **{c}** (decile-ийн доод хил:rate) {txt}{miss}")
    P()

    # --- 4. Квантлах артефакт: AMT-ийн бөөрөнхий утгууд ба TARGET
    P("## 4. Дугуйлалт / квантлах артефакт\n")
    amt = tr.AMT
    for b in (100_000, 500_000, 1_000_000):
        m = (amt % b == 0).values
        P(f"- AMT {b:,}-д хуваагддаг: {rate(m, y)}; бусад: {rate(~m, y)}")
    vc = amt.value_counts().head(10)
    P(f"- AMT-ийн хамгийн түгээмэл 10 утга (утга: тоо, rate): " + "; ".join(
        f"{v:,}: {n}, {y[(amt == v).values].mean():.3f}" for v, n in vc.items()))
    inc = tr.INC.dropna()
    P(f"- INC сүүлийн оронгийн тархалт (0–9, хувиар): "
      f"{(inc.astype(int) % 10).value_counts(normalize=True).sort_index().mul(100).round(1).tolist()}")
    P(f"- INC histogram (10 bin, тоо): {np.histogram(inc, 10)[0].tolist()}")
    for c in ("NBFI", "BANK", "PAID", "ACT"):
        vc = tr[c].value_counts().sort_index()
        tail = vc[vc.index >= tr[c].quantile(.98)]
        P(f"- {c} дээд 2%-ийн утга:тоо {dict(tail)}")
    P()

    # --- 5. Public LB-ийн хэмжээтэй дээжийн шуугиан
    P("## 5. Public-LB хэмжээний (≈5,000 мөр) дээжийн AUC шуугиан\n")
    rng = np.random.default_rng(GLOBAL_SEED)
    for c, sign in (("AMT", 1), ("BAL", -1)):
        score = sign * tr[c].values
        full = roc_auc_score(y, score)
        bs = [roc_auc_score(y[i], score[i]) for i in
              (rng.choice(len(y), 5000, replace=False) for _ in range(1000))]
        P(f"- зөвхөн {c} (бүх train AUC {full:.4f}): 5,000 мөрийн 1000 дээжийн AUC std = "
          f"{np.std(bs):.4f}, 95% хүрээ [{np.quantile(bs,.025):.4f}, {np.quantile(bs,.975):.4f}]")
    P("(Загварын OOF гарсны дараа Phase 2-т ижил тооцоог давтана.)\n")

    (REPORTS / "phase1_deep.md").write_text("\n".join(L), encoding="utf-8")
    print("[OK] reports/phase1_deep.md")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
