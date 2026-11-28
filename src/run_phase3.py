"""Phase 3 — feature бүлгүүдийн ablation.

Үе шатууд (тус тусад нь ажиллуулна; үр дүн oof/p3_*-д кэшлэгдэнэ):
  python src/run_phase3.py single lgb     # RAW + нэг бүлэг vs RAW
  python src/run_phase3.py single lr
  python src/run_phase3.py greedy lgb     # ашигтай бүлгүүдийг дараалан нэмэх
  python src/run_phase3.py greedy lr
  python src/run_phase3.py confirm lgb    # эцсийн багцыг ШИНЭ fold seed дээр батлах
  python src/run_phase3.py confirm lr

Үлдээх дүрэм: 15 fold-оос ≥12-т хожих ЭСВЭЛ дундаж ашиг > fold AUC-ийн 1 std.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import train_lgb  # noqa: E402
import train_lr  # noqa: E402
from config import FOLDS, OOF, REPORTS, TARGET, load_data, seed_everything  # noqa: E402
from cv import FOLD_FILE, log_experiment, make_folds, paired_compare, run_cv  # noqa: E402
from features import GROUPS, build  # noqa: E402

CONFIRM_SEEDS = [101, 202, 303]  # хувилбар сонгоход ОГТ ашиглаагүй fold
CONFIRM_FILE = FOLDS / "folds_confirm.csv"
MODELS = {"lgb": train_lgb.fit_predict_factory, "lr": train_lr.fit_predict_factory}
STATE = REPORTS / "phase3_state.json"


def name_of(model, groups, tag=""):
    return f"p3{tag}_{model}__{'+'.join(groups) or 'base'}"


def evaluate(model, groups, tr, te, y, fold_file=FOLD_FILE, tag=""):
    """Кэштэй бол уншина, үгүй бол 15 fold сургана. Fold бүрийн AUC буцаана."""
    name = name_of(model, groups, tag)
    path = OOF / f"{name}_folds.csv"
    if not path.exists():
        res = run_cv(name, build(tr, groups), y, build(te, groups), MODELS[model](),
                     fold_file=fold_file)
        log_experiment(name, f"Phase3 {model} RAW+{groups}", "RAW9+" + "+".join(groups),
                       {"model": model, "fold_file": fold_file.name},
                       res["cv_mean"], res["cv_std"])
    return pd.read_csv(path)


def keep(cmp, base_folds):
    """Үлдээх шалгуур."""
    return cmp["b_wins"] >= 12 or cmp["mean_diff"] > base_folds.auc.std(ddof=1)


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(s):
    STATE.write_text(json.dumps(s, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def main(stage, model):
    seed_everything()
    tr, te = load_data()
    y = tr[TARGET].values
    st = load_state()
    base = evaluate(model, [], tr, te, y)

    if stage == "single":
        rows = []
        for g in GROUPS:
            fa = evaluate(model, [g], tr, te, y)
            c = paired_compare(base, fa)
            rows.append({"group": g, "cv_mean": fa.auc.mean(), "diff": c["mean_diff"],
                         "diff_std": c["std_diff"], "wins": c["b_wins"], "keep": keep(c, base)})
        df = pd.DataFrame(rows).sort_values("diff", ascending=False)
        print(f"\n[{model}] base CV {base.auc.mean():.5f} ± {base.auc.std(ddof=1):.5f}")
        print(df.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        st[f"single_{model}"] = df.to_dict("records")

    elif stage == "greedy":
        order = [r["group"] for r in st[f"single_{model}"] if r["diff"] > 0]
        cur, cur_fa, log = [], base, []
        for g in order:
            cand = cur + [g]
            fa = evaluate(model, cand, tr, te, y)
            c = paired_compare(cur_fa, fa)
            ok = keep(c, cur_fa)
            log.append({"add": g, "to": "+".join(cur) or "base", "cv_mean": fa.auc.mean(),
                        "diff": c["mean_diff"], "wins": c["b_wins"], "kept": ok})
            print(f"  + {g:9s} → {fa.auc.mean():.5f} (Δ {c['mean_diff']:+.5f}, "
                  f"{c['b_wins']}/15) {'KEEP' if ok else 'drop'}")
            if ok:
                cur, cur_fa = cand, fa
        # Leave-one-out: эцсийн багцаас нэг бүлгийг хасахад муудах уу?
        loo = []
        for g in cur if len(cur) > 1 else []:
            rest = [x for x in cur if x != g]
            fa = evaluate(model, rest, tr, te, y)
            c = paired_compare(fa, cur_fa)
            loo.append({"removed": g, "final_minus_without": c["mean_diff"], "final_wins": c["b_wins"]})
            print(f"  − {g:9s}: эцсийн багц {c['mean_diff']:+.5f}, {c['b_wins']}/15 хожив")
        print(f"[{model}] эцсийн багц: {cur}  CV {cur_fa.auc.mean():.5f} ± {cur_fa.auc.std(ddof=1):.5f}")
        st[f"greedy_{model}"] = {"final": cur, "log": log, "loo": loo}

    elif stage == "confirm":
        final = st[f"greedy_{model}"]["final"]
        tr_ = tr.copy()
        make_folds(tr_, overwrite=False, seeds=CONFIRM_SEEDS, path=CONFIRM_FILE)
        b = evaluate(model, [], tr, te, y, CONFIRM_FILE, tag="c")
        f = evaluate(model, final, tr, te, y, CONFIRM_FILE, tag="c")
        c = paired_compare(b, f)
        print(f"[{model}] ШИНЭ fold {CONFIRM_SEEDS}: base {b.auc.mean():.5f} → {final} "
              f"{f.auc.mean():.5f} (Δ {c['mean_diff']:+.5f} ± {c['std_diff']:.5f}, "
              f"{c['b_wins']}/15 хожив)")
        st[f"confirm_{model}"] = {"final": final, "base": b.auc.mean(), "final_cv": f.auc.mean(),
                                  "final_std": f.auc.std(ddof=1), **c}
    save_state(st)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
