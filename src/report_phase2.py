"""Phase 2 тайлан: baseline-уудыг fold бүрээр хосолж харьцуулах, public-LB шуугиан.
Ажиллуулах: python src/report_phase2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from config import CV_SEEDS, DATA, OOF, PREDS, TARGET  # noqa: E402
from cv import bootstrap_public_noise, paired_compare  # noqa: E402

NAMES = ["lr_woe_only", "lr_log1p_only", "lr_base", "lgb_base"]


def main():
    y = pd.read_csv(DATA / "train.csv", usecols=[TARGET])[TARGET].values
    fa = {n: pd.read_csv(OOF / f"{n}_folds.csv") for n in NAMES}
    oof = {n: pd.read_csv(OOF / f"{n}.csv") for n in NAMES}

    print("## CV хүснэгт (15 fold)\n")
    print("| model | CV mean | CV std | min fold | max fold | 5k-дээжийн std |")
    print("|---|---|---|---|---|---|")
    for n in NAMES:
        a = fa[n].auc
        bs = bootstrap_public_noise(y, oof[n]["oof_s42"].values)
        print(f"| {n} | {a.mean():.5f} | {a.std(ddof=1):.5f} | {a.min():.4f} | {a.max():.4f} "
              f"| {bs['std']:.4f} [{bs['q025']:.4f}, {bs['q975']:.4f}] |")

    print("\n## Хосолсон харьцуулалт (b − a)\n")
    for a_, b_ in [("lr_base", "lgb_base"), ("lr_woe_only", "lr_base"),
                   ("lr_log1p_only", "lr_base")]:
        c = paired_compare(fa[a_], fa[b_])
        print(f"- {b_} − {a_}: {c['mean_diff']:+.5f} (std {c['std_diff']:.5f}), "
              f"{b_} {c['b_wins']}/15 fold-д хожив")

    # Хоёр загварын таамаг хэр ялгаатай вэ (ensemble-ийн боломж)
    r = np.corrcoef(rankdata(oof["lr_base"]["oof_s42"]), rankdata(oof["lgb_base"]["oof_s42"]))[0, 1]
    blend = np.mean([roc_auc_score(y, (rankdata(oof["lr_base"][f"oof_s{s}"]) +
                                       rankdata(oof["lgb_base"][f"oof_s{s}"])) / 2)
                     for s in CV_SEEDS])
    print(f"\n- LR ба LGB-ийн OOF rank корреляц: {r:.4f}")
    print(f"- Тэнцүү rank-average-ийн OOF AUC (давталтын дундаж): {blend:.5f} "
          f"(зөвхөн мэдээлэл; Phase 5-т зөв үнэлнэ)")
    p_lr = pd.read_csv(PREDS / "lr_base.csv").pred
    p_lgb = pd.read_csv(PREDS / "lgb_base.csv").pred
    print(f"- test дээрх LR–LGB rank корреляц: {np.corrcoef(rankdata(p_lr), rankdata(p_lgb))[0,1]:.4f}")
    print(f"- test таамгийн дундаж: LGB {p_lgb.mean():.4f}, LR {p_lr.mean():.4f} "
          f"(train default rate {y.mean():.4f})")


if __name__ == "__main__":
    main()
