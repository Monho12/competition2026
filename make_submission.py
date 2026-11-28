"""preds/<name>.csv-ээс илгээх файл үүсгэж, форматыг шалгаад subs/-д хадгална.

Ажиллуулах: python make_submission.py <pred_name> <sub_id>
жишээ: python make_submission.py lgb_base sub001
(Эцсийн хувилбарт энэ скрипт raw CSV-ээс бүх загварыг дахин сургадаг болно.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from config import DATA, ID_COL, N_TEST_ROWS, PREDS, SUBS, TARGET  # noqa: E402


def validate(sub: pd.DataFrame, test: pd.DataFrame) -> None:
    """Илгээх файлын шаардлагыг бүгдийг шалгана — алдаа гарвал зогсооно."""
    assert list(sub.columns) == [ID_COL, TARGET], f"header буруу: {list(sub.columns)}"
    assert len(sub) == N_TEST_ROWS, f"мөрийн тоо {len(sub)} ≠ {N_TEST_ROWS}"
    assert sub[ID_COL].is_unique, "давхардсан ID байна"
    assert set(sub[ID_COL]) == set(test[ID_COL]), "ID-ууд test-тэй таарахгүй"
    assert sub[TARGET].notna().all() and np.isfinite(sub[TARGET]).all(), "NaN/inf байна"
    assert sub[TARGET].nunique() > 1, "бүх таамаг ижил байна"


def main(pred_name: str, sub_id: str) -> Path:
    test = pd.read_csv(DATA / "test.csv", usecols=[ID_COL])
    sample = pd.read_csv(DATA / "sample_submission.csv")
    pred = pd.read_csv(PREDS / f"{pred_name}.csv")["pred"].values
    sub = pd.DataFrame({ID_COL: test[ID_COL].values, TARGET: pred})
    # sample_submission-ий ID дарааллыг дагана
    sub = sample[[ID_COL]].merge(sub, on=ID_COL, how="left")
    validate(sub, test)
    SUBS.mkdir(exist_ok=True)
    out = SUBS / f"{sub_id}_{pred_name}.csv"
    sub.to_csv(out, index=False, float_format="%.8f")
    print(f"[OK] {out} — {len(sub)} мөр, TARGET {sub[TARGET].min():.4f}–{sub[TARGET].max():.4f}")
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
