"""Төслийн нийтлэг тохиргоо: замууд, багана нэр, seed-үүд."""
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

# Төслийн үндсэн хавтас (src/-ийн нэг дээд түвшин)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FOLDS = ROOT / "folds"
OOF = ROOT / "oof"
PREDS = ROOT / "preds"
SUBS = ROOT / "subs"
REPORTS = ROOT / "reports"

ID_COL = "ID"
TARGET = "TARGET"

# Давтагдсан stratified K-fold: 5 fold × 3 давталт (seed бүр нэг давталт)
N_FOLDS = 5
CV_SEEDS = [42, 2024, 7]
GLOBAL_SEED = 42

N_TEST_ROWS = 15_000


def seed_everything(seed: int = GLOBAL_SEED) -> None:
    """Бүх санамсаргүй үүсгүүрийн seed-ийг тогтооно (давтагдах үр дүнгийн төлөө)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_data():
    """train, test-ийг уншина. Файл байхгүй бол ойлгомжтой алдаа өгнө."""
    tr_path, te_path = DATA / "train.csv", DATA / "test.csv"
    for p in (tr_path, te_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} олдсонгүй — data/ хавтаст хуулна уу.")
    train = pd.read_csv(tr_path)
    test = pd.read_csv(te_path)
    return train, test


def feature_cols(df: pd.DataFrame) -> list:
    """ID, TARGET-аас бусад багана (ID-г feature болгохгүй — дүрэм №4)."""
    return [c for c in df.columns if c not in (ID_COL, TARGET)]
