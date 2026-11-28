# Credit default — Empasoft Kaggle competition

> Status: Phase 0 (setup) done. Sections below are filled in as phases complete.
> Төлөв: Phase 0 (бэлтгэл) дууссан. Үе шат бүр дуусах тусам доорх хэсгүүд нэмэгдэнэ.

## Монгол

**Зорилго.** Зээл бүрийн default болох магадлалыг таамаглах; үнэлгээ — ROC AUC.
Эцсийн сонголтыг зөвхөн train.csv дээрх давтагдсан stratified 5-fold × 3 CV-ээр хийнэ,
public LB-ээр биш.

**Бүтэц**

| Зам | Агуулга |
|---|---|
| `data/` | `train.csv`, `test.csv`, `sample_submission.csv` (git-д оруулахгүй) |
| `src/config.py` | замууд, seed-үүд, багана нэр |
| `src/cv.py` | fold үүсгэх/хадгалах, fold бүрийн AUC, хосолсон харьцуулалт |
| `src/audit.py` | Phase 1 өгөгдлийн аудит → `reports/phase1_audit.md` |
| `folds/` | нэг удаа үүсгэсэн fold индексүүд (бүх туршилт ижил fold ашиглана) |
| `oof/`, `preds/`, `subs/` | OOF таамаг, test таамаг, илгээх файлууд |
| `experiments.csv` | туршилт/илгээлт бүрийн бүртгэл |

**Орчин.** Python 3.10, `pip install -r requirements.txt`.

**Ажиллуулах (одоогоор).** `python src/audit.py`

## English

**Goal.** Predict P(default) per loan; metric ROC AUC. Final selection is driven only by
repeated stratified 5-fold × 3 CV on train.csv, not by the public leaderboard.

**Environment.** Python 3.10; `pip install -r requirements.txt` (versions pinned).
Developed on a 2-core / 3 GB Linux VM; the full audit runs in about a minute.

**Run (so far).** `python src/audit.py` → `reports/phase1_audit.md`, `folds/folds.csv`.

Method, final pipeline (`make_submission.py`) and runtime will be documented after Phase 6.
