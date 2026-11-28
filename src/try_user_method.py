"""Хэрэглэгчийн санал болгосон аргыг хэсэг хэсгээр нь, манай fold дээр шалгах.
  python src/try_user_method.py fe      # 7 feature (fold доторх орлогын эрэмбэтэй)
  python src/try_user_method.py small   # жижиг модтой LGB (1 seed), RAW ба RAW+user
  python src/try_user_method.py seeds   # жижиг мод, fold бүрт 3 seed дундаж
Бүх харьцуулалт lgb_base (p3_lgb__base)-тэй хосолсон, Nadeau–Bengio тесттэй.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import train_lgb  # noqa: E402
import train_lr  # noqa: E402
from config import OOF, TARGET, load_data, seed_everything  # noqa: E402
from cv import log_experiment, paired_compare, run_cv  # noqa: E402
from features import InfoldIncomeRank, build, with_infold  # noqa: E402


def report(name, res, base_name):
    b = pd.read_csv(OOF / f"{base_name}_folds.csv")
    c = paired_compare(b, res["fold_aucs"])
    print(f"  {name:34s} {res['cv_mean']:.5f} ± {res['cv_std']:.5f} | vs {base_name}: "
          f"Δ {c['mean_diff']:+.5f}, {c['b_wins']}/15, NB p={c['nb_p']:.3f}")
    return c


def run(name, X, y, Xt, fp, base_name, params):
    res = run_cv(name, X, y, Xt, fp, verbose=False)
    c = report(name, res, base_name)
    log_experiment(name, f"user-method test vs {base_name}", ",".join(X.columns[9:]) or "RAW9",
                   params, res["cv_mean"], res["cv_std"])
    return res, c


def main(stage):
    seed_everything()
    tr, te = load_data()
    y = tr[TARGET].values
    X0, Xt0 = build(tr), build(te)
    Xu, Xtu = build(tr, ["user"]), build(te, ["user"])
    rank = lambda: InfoldIncomeRank(5)  # noqa: E731
    if stage == "fe":
        print("[7 feature, base загвартай]")
        run("u_lgb_fe", Xu, y, Xtu, with_infold(train_lgb.fit_predict_factory(), rank),
            "p3_lgb__base", {"model": "lgb_base", "fe": "user7"})
        run("u_lr_fe", Xu, y, Xtu, with_infold(train_lr.fit_predict_factory(), rank),
            "p3_lr__base", {"model": "lr_base", "fe": "user7"})
    elif stage == "small":
        print("[жижиг мод, 1 seed]")
        rounds = []
        r1, _ = run("u_lgbsmall_raw", X0, y, Xt0,
                    train_lgb.fit_predict_factory(train_lgb.PARAMS_SMALL, rounds),
                    "p3_lgb__base", train_lgb.PARAMS_SMALL)
        print(f"    best_iteration median {int(np.median(rounds))} (min {min(rounds)}, max {max(rounds)})")
        r2 = run_cv("u_lgbsmall_fe", Xu, y, Xtu,
                    with_infold(train_lgb.fit_predict_factory(train_lgb.PARAMS_SMALL), rank),
                    verbose=False)
        report("u_lgbsmall_fe (vs жижиг RAW)", r2, "u_lgbsmall_raw")
        log_experiment("u_lgbsmall_fe", "small-tree LGB + user7 FE", "RAW9+user7",
                       train_lgb.PARAMS_SMALL, r2["cv_mean"], r2["cv_std"])
    elif stage == "seeds":
        print("[жижиг мод, fold бүрт 3 seed]")
        r, _ = run("u_lgbsmall_raw_3seed", X0, y, Xt0,
                   train_lgb.fit_predict_factory(train_lgb.PARAMS_SMALL, n_seeds=3),
                   "u_lgbsmall_raw", {**train_lgb.PARAMS_SMALL, "n_seeds": 3})


if __name__ == "__main__":
    main(sys.argv[1])
