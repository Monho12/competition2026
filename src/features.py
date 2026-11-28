"""Feature үүсгэх функцүүд.

Дүрэм: энд байгаа функцүүд ЗӨВХӨН мөр доторх (row-wise) тооцоо хийнэ —
TARGET болон test-ийн статистик огт ашиглахгүй. Fit шаардлагатай алхам
(WoE, bin, scaler) нь загварын pipeline дотор, fold бүрийн train хэсэг дээр сурна.
"""
import numpy as np
import pandas as pd

# Анхны 9 feature (Phase 1-ийн аудитаар батлагдсан)
RAW = ["BALANCE", "DISTRIBUTED_AMOUNT", "NUMBER_OF_ACTIVE_LOANS", "NUMBER_OF_PAID_LOANS",
       "LOANS_FROM_BANK", "LOANS_FROM_BBSB", "TOTAL_DISBURSED_LOAN_AMOUNT",
       "TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT", "INCOME_AMOUNT"]


def _div(a, b):
    """Аюулгүй хуваах: хуваагч 0 эсвэл NaN бол NaN буцаана (inf гаргахгүй)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.full(len(a), np.nan)
    ok = (b != 0) & ~np.isnan(b) & ~np.isnan(a)
    out[ok] = a[ok] / b[ok]
    return out


def _base(df):
    """Богино нэртэй хувьсагчид (уншихад амар)."""
    return dict(bal=df.BALANCE.astype(float), amt=df.DISTRIBUTED_AMOUNT.astype(float),
                act=df.NUMBER_OF_ACTIVE_LOANS.astype(float), paid=df.NUMBER_OF_PAID_LOANS.astype(float),
                bank=df.LOANS_FROM_BANK.astype(float), nbfi=df.LOANS_FROM_BBSB.astype(float),
                tot=df.TOTAL_DISBURSED_LOAN_AMOUNT.astype(float),
                actd=df.TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT.astype(float),
                inc=df.INCOME_AMOUNT.astype(float))


def g_burden(df):
    """Ачааллын харьцаа: өр/орлого, зээл/орлого, үлдэгдэл/энэ зээл."""
    v = _base(df)
    return pd.DataFrame({"dti": _div(v["bal"], v["inc"]), "lti": _div(v["amt"], v["inc"]),
                         "bal_to_amt": _div(v["bal"], v["amt"])}, index=df.index)


def g_history(df):
    """Зээлийн түүх: төлсөн хувь, нийт зээлийн тоо, идэвхтэй зээлгүй туг."""
    v = _base(df)
    n = v["act"] + v["paid"]
    return pd.DataFrame({"repaid_share": _div(v["paid"], n), "n_loans": n,
                         "no_active": (v["act"] == 0).astype(float)}, index=df.index)


def g_bank(df):
    """Банк ба ББСБ: ББСБ-ийн эзлэх хувь, нийт, хоёулаа 0 туг."""
    v = _base(df)
    s = v["bank"] + v["nbfi"]
    return pd.DataFrame({"nbfi_share": _div(v["nbfi"], s), "bank_plus_nbfi": s,
                         "no_lender": (s == 0).astype(float)}, index=df.index)


def g_perloan(df):
    """Нэг зээлд ногдох дундаж: үлдэгдэл/идэвхтэй зээл, дундаж зээлийн хэмжээ."""
    v = _base(df)
    avg_loan = _div(v["tot"], v["act"] + v["paid"])
    return pd.DataFrame({"bal_per_active": _div(v["bal"], v["act"]),
                         "actd_per_active": _div(v["actd"], v["act"]),
                         "avg_loan_size": avg_loan,
                         "amt_to_avg_loan": _div(v["amt"], avg_loan)}, index=df.index)


def g_amt_hist(df):
    """Энэ зээл түүхтэйгээ харьцуулахад (Phase 1-ийн хамгийн хүчтэй таамаглал)."""
    v = _base(df)
    return pd.DataFrame({"amt_to_tot": _div(v["amt"], v["tot"]),
                         "amt_to_actd": _div(v["amt"], v["actd"]),
                         "amt_gt_tot": (v["amt"] > v["tot"]).astype(float),
                         "unpaid_share": _div(v["bal"], v["actd"]),
                         "closed_disb": v["tot"] - v["actd"]}, index=df.index)


def g_missing(df):
    """Дутуу утгын туг (модонд хэрэггүй ч LR-д нэмэлт мэдээлэл байж магадгүй)."""
    return pd.DataFrame({"inc_isna": df.INCOME_AMOUNT.isna().astype(float)}, index=df.index)


# Phase 1-д TARGET-гүйгээр (зөвхөн feature-ийн утга тоолж) олсон овоорлын утгууд
HEAP = {"LOANS_FROM_BBSB": (75, 77), "NUMBER_OF_PAID_LOANS": (198,), "LOANS_FROM_BANK": (28,)}


def g_synth(df):
    """Synthetic генераторын ул мөр: дээд утгын овоорол, бөөрөнхий дүн, логик зөрчил."""
    v = _base(df)
    out = {f"heap_{c}": df[c].isin(vals).astype(float) for c, vals in HEAP.items()}
    out.update({"amt_round_100k": (v["amt"] % 100_000 == 0).astype(float),
                "bal_gt_actd": (v["bal"] > v["actd"]).astype(float),
                "lender_minus_loans": (v["bank"] + v["nbfi"]) - (v["act"] + v["paid"])})
    return pd.DataFrame(out, index=df.index)


def g_user(df):
    """Хэрэглэгчийн санал болгосон аргын row-wise хэсэг (орлогын эрэмбэ нь InfoldIncomeRank-д)."""
    v = _base(df)
    n, s = v["act"] + v["paid"], v["bank"] + v["nbfi"]
    return pd.DataFrame({"n_loans": n, "n_lenders": s, "repaid_share": _div(v["paid"], n),
                         "nbfi_share": _div(v["nbfi"], s),
                         "amt_round_100k": (v["amt"] % 100_000 == 0).astype(float),
                         "amt_round_1m": (v["amt"] % 1_000_000 == 0).astype(float)},
                        index=df.index)


class InfoldIncomeRank:
    """"Бүлэг доторх орлогын эрэмбэ": ижил хэмжээний зээл авсан хүмүүсийн дунд
    энэ хүний орлого хэддүгээр хувьд байна вэ.

    Бүлгийн хил (AMT-ийн quintile) ба орлогын жишиг тархалтыг ЗӨВХӨН train fold-оос
    сурна — test эсвэл valid мөр огт оролцохгүй (дүрэм №1, №5).
    """

    def __init__(self, n_groups=5):
        self.n_groups = n_groups

    def fit(self, X):
        amt = X["DISTRIBUTED_AMOUNT"].values
        self.edges_ = np.unique(np.quantile(amt, np.linspace(0, 1, self.n_groups + 1))[1:-1])
        g = np.searchsorted(self.edges_, amt, side="right")
        inc = X["INCOME_AMOUNT"].values
        self.ref_ = {k: np.sort(inc[(g == k) & ~np.isnan(inc)]) for k in np.unique(g)}
        return self

    def transform(self, X):
        g = np.searchsorted(self.edges_, X["DISTRIBUTED_AMOUNT"].values, side="right")
        inc = X["INCOME_AMOUNT"].values
        out = np.full(len(X), np.nan)
        for k, ref in self.ref_.items():
            m = (g == k) & ~np.isnan(inc)
            if len(ref):
                out[m] = np.searchsorted(ref, inc[m], side="right") / len(ref)
        X = X.copy()
        X["inc_rank_in_amt_grp"] = out
        return X


def with_infold(fit_predict, make_transformer):
    """fit_predict-ийг ороож, fold бүрт transformer-ийг train хэсэг дээр fit хийнэ."""
    def wrapped(X_tr, y_tr, X_va, X_te, seed):
        t = make_transformer().fit(X_tr)
        return fit_predict(t.transform(X_tr), y_tr, t.transform(X_va), t.transform(X_te), seed)
    return wrapped


GROUPS = {"user": g_user, "burden": g_burden, "history": g_history, "bank": g_bank, "perloan": g_perloan,
          "amt_hist": g_amt_hist, "missing": g_missing, "synth": g_synth}


def build(df: pd.DataFrame, groups=()) -> pd.DataFrame:
    """RAW + сонгосон feature бүлгүүд."""
    out = df[RAW].astype(float).copy()
    for g in groups:
        out = pd.concat([out, GROUPS[g](df)], axis=1)
    return out.replace([np.inf, -np.inf], np.nan)
