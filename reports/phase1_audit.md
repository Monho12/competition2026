# Phase 1 — Өгөгдлийн аудит

## 1. Бүтэц (schema)

- train: (20000, 11), test: (15000, 10)
- train багана: ['ID', 'BALANCE', 'DISTRIBUTED_AMOUNT', 'NUMBER_OF_ACTIVE_LOANS', 'NUMBER_OF_PAID_LOANS', 'LOANS_FROM_BANK', 'LOANS_FROM_BBSB', 'TOTAL_DISBURSED_LOAN_AMOUNT', 'TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT', 'INCOME_AMOUNT', 'TARGET']
- test багана: ['ID', 'BALANCE', 'DISTRIBUTED_AMOUNT', 'NUMBER_OF_ACTIVE_LOANS', 'NUMBER_OF_PAID_LOANS', 'LOANS_FROM_BANK', 'LOANS_FROM_BBSB', 'TOTAL_DISBURSED_LOAN_AMOUNT', 'TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT', 'INCOME_AMOUNT']
- train-д байгаа ч test-д байхгүй (TARGET-аас бусад): байхгүй
- TARGET утгууд: {0: 17495, 1: 2505}, default rate = 0.1253
- ID давтагдашгүй эсэх: train True, test True, train∩test ID тоо = 0
| column | dtype | n_unique_train | n_unique_test |
|---|---|---|---|
| BALANCE | int64 | 16313 | 12252 |
| DISTRIBUTED_AMOUNT | int64 | 1189 | 1162 |
| NUMBER_OF_ACTIVE_LOANS | int64 | 34 | 33 |
| NUMBER_OF_PAID_LOANS | int64 | 171 | 167 |
| LOANS_FROM_BANK | int64 | 41 | 41 |
| LOANS_FROM_BBSB | int64 | 65 | 65 |
| TOTAL_DISBURSED_LOAN_AMOUNT | int64 | 16760 | 13088 |
| TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT | int64 | 12245 | 9745 |
| INCOME_AMOUNT | float64 | 17029 | 12771 |

## 2. Дутуу утга (missingness) ба TARGET-тэй холбоо

| column | miss_train_% | miss_test_% | rate_if_missing | rate_if_present | auc_isnull |
|---|---|---|---|---|---|
| BALANCE | 0.0000 | 0.0000 |  | 0.1253 |  |
| DISTRIBUTED_AMOUNT | 0.0000 | 0.0000 |  | 0.1253 |  |
| NUMBER_OF_ACTIVE_LOANS | 0.0000 | 0.0000 |  | 0.1253 |  |
| NUMBER_OF_PAID_LOANS | 0.0000 | 0.0000 |  | 0.1253 |  |
| LOANS_FROM_BANK | 0.0000 | 0.0000 |  | 0.1253 |  |
| LOANS_FROM_BBSB | 0.0000 | 0.0000 |  | 0.1253 |  |
| TOTAL_DISBURSED_LOAN_AMOUNT | 0.0000 | 0.0000 |  | 0.1253 |  |
| TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT | 0.0000 | 0.0000 |  | 0.1253 |  |
| INCOME_AMOUNT | 14.3900 | 14.4467 | 0.1345 | 0.1237 | 0.5061 |

- Нэг ч дутуу утгагүй мөр: train 85.6%, test 85.6%
- Дутуу утгын хамгийн түгээмэл хэв маяг (1 = дутуу, баганын дарааллаар):
  - `000000000`: 17122 мөр, default rate 0.124
  - `000000001`: 2878 мөр, default rate 0.134

## 3. Тоон багануудын хүрээ, боломжгүй утга, дугуйлалт

| column | min | p1 | median | p99 | max | %zero | %neg | integer | test_min | test_max | %test_out_of_train_range |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BALANCE | 0 | 0 | 5.573e+06 | 3.906e+07 | 1.146e+08 | 18.38 | 0 | True | 0 | 1.148e+08 | 0.006667 |
| DISTRIBUTED_AMOUNT | 1e+05 | 1e+05 | 1.5e+06 | 2.325e+07 | 3e+07 | 0 | 0 | True | 1e+05 | 3e+07 | 0 |
| NUMBER_OF_ACTIVE_LOANS | 0 | 0 | 2 | 14 | 42 | 18.36 | 0 | True | 0 | 42 | 0 |
| NUMBER_OF_PAID_LOANS | 0 | 1 | 17 | 166 | 198 | 0.93 | 0 | True | 0 | 198 | 0 |
| LOANS_FROM_BANK | 0 | 0 | 4 | 30 | 68 | 10.9 | 0 | True | 0 | 68 | 0 |
| LOANS_FROM_BBSB | 0 | 0 | 3 | 75 | 77 | 21.12 | 0 | True | 0 | 77 | 0 |
| TOTAL_DISBURSED_LOAN_AMOUNT | 0 | 3.65e+05 | 1.982e+07 | 1.324e+08 | 1.201e+09 | 0.02 | 0 | True | 0 | 1.201e+09 | 0.01333 |
| TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT | 0 | 0 | 7.248e+06 | 5.202e+07 | 5.799e+07 | 18.36 | 0 | True | 0 | 5.799e+07 | 0 |
| INCOME_AMOUNT | 4.285e+05 | 5.686e+05 | 1.629e+06 | 2.632e+06 | 2.671e+06 | 0 | 0 | True | 4.204e+05 | 2.671e+06 | 0.02338 |

Дугуйлалт (synthetic generator-ийн ул мөр байж болно):

| column | %div_10 | %div_100 | %div_1000 | %div_10000 | decimals_mode | top_value_share_% |
|---|---|---|---|---|---|---|
| BALANCE | 26.70 | 19.21 | 18.53 | 18.38 | 0 | 18.38 |
| DISTRIBUTED_AMOUNT | 100.00 | 100.00 | 100.00 | 100.00 | 0 | 7.09 |
| NUMBER_OF_ACTIVE_LOANS | 19.12 | 18.36 | 18.36 | 18.36 | 0 | 18.36 |
| NUMBER_OF_PAID_LOANS | 9.12 | 1.08 | 0.93 | 0.93 | 0 | 4.03 |
| LOANS_FROM_BANK | 13.81 | 10.90 | 10.90 | 10.90 | 0 | 13.25 |
| LOANS_FROM_BBSB | 24.19 | 21.12 | 21.12 | 21.12 | 0 | 21.12 |
| TOTAL_DISBURSED_LOAN_AMOUNT | 100.00 | 100.00 | 100.00 | 9.87 | 0 | 0.05 |
| TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT | 100.00 | 100.00 | 100.00 | 26.57 | 0 | 18.36 |
| INCOME_AMOUNT | 9.89 | 0.92 | 0.07 | 0.01 | 0 | 0.02 |

## 4. Багана хоорондын детерминист холбоо (synthetic шалгалт)

- `BALANCE` ≤ `TOTAL_DISBURSED_LOAN_AMOUNT` мөрийн 99.50%-д (зөрчил 100 мөр)
- `NUMBER_OF_ACTIVE_LOANS` ≤ `BALANCE` мөрийн 99.98%-д (зөрчил 4 мөр)
- `NUMBER_OF_ACTIVE_LOANS` ≤ `TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT` мөрийн 100.00%-д (зөрчил 0 мөр)
- `TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT` ≤ `TOTAL_DISBURSED_LOAN_AMOUNT` мөрийн 100.00%-д (зөрчил 0 мөр)

## 5. Категори ба цөөн утгатай баганууд

## 6. Train ба test тархалтын ялгаа

| column | mean_train | mean_test | KS | KS_p | PSI |
|---|---|---|---|---|---|
| BALANCE | 7.837e+06 | 7.784e+06 | 0.007433 | 0.7279 | 0.001238 |
| DISTRIBUTED_AMOUNT | 3.473e+06 | 3.455e+06 | 0.0064 | 0.8717 | 0.00144 |
| NUMBER_OF_ACTIVE_LOANS | 3.094 | 3.098 | 0.0055 | 0.9565 | 0.0004727 |
| NUMBER_OF_PAID_LOANS | 28.13 | 28.17 | 0.0076 | 0.7022 | 0.0007608 |
| LOANS_FROM_BANK | 5.864 | 5.898 | 0.00605 | 0.9104 | 0.0004803 |
| LOANS_FROM_BBSB | 8.271 | 8.361 | 0.0071 | 0.7778 | 0.0007265 |
| TOTAL_DISBURSED_LOAN_AMOUNT | 2.73e+07 | 2.779e+07 | 0.007233 | 0.7581 | 0.001285 |
| TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT | 1.006e+07 | 9.919e+06 | 0.01072 | 0.2765 | 0.001286 |
| INCOME_AMOUNT | 1.595e+06 | 1.589e+06 | 0.01343 | 0.1406 | 0.001682 |

(PSI < 0.1 ≈ ялгаагүй, 0.1–0.25 дунд, > 0.25 их шилжилт.)

## 7. ID шалгалт (feature болгохгүй, зөвхөн тайлагнана)

- train ID: 100001–134999, эрэмбэлэгдсэн: True
- test ID: 100005–135000, эрэмбэлэгдсэн: True
- Нийлүүлсэн ID-ийн алхам: {1: 34999}
- AUC(ID → TARGET) = 0.4985; AUC(мөрийн дараалал → TARGET) = 0.4985
- ID decile тус бүрийн default rate: [0.125, 0.126, 0.123, 0.13, 0.126, 0.124, 0.125, 0.12, 0.13, 0.123]
- AUC(ID → train/test аль нь) = 0.4977 (0.5 бол санамсаргүй хуваалт)
- test ID-ийн хэдэн % нь train ID-ийн хүрээнд: 100.0%

## 8. Давхардал ба ойролцоо давхардал

- train дотор яг ижил feature-тэй мөр (бүлэгт орсон): 0 (0 бүлэг); TARGET нь зөрчилдсөн бүлэг: 0
- test дотор давхардсан мөр: 0
- test мөр яг train-д байгаа: 0 (0.00%)
- Хамгийн ойрын train хөрш хүртэлх зай (rank орон зай): train→train median 0.1879, test→train median 0.1869
- зай < 1e-3: train→train 0.00%, test→train 0.00%

(Анхаар: энэ rank-ийг зөвхөн аудитад train+test дээр тооцсон; загварт ашиглахгүй.)

## 9. Adversarial validation (train vs test ангилагч, ID-гүй)

- Adversarial AUC = **0.4995** (≈0.5 бол ижил тархалт; > 0.6 бол анхааруулга)
| column | gain_share | single_adv_auc |
|---|---|---|
| INCOME_AMOUNT | 0.1806 | 0.5043 |
| DISTRIBUTED_AMOUNT | 0.1531 | 0.5006 |
| TOTAL_DISBURSED_LOAN_AMOUNT | 0.1406 | 0.5004 |
| NUMBER_OF_PAID_LOANS | 0.1212 | 0.5018 |
| TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT | 0.1136 | 0.5016 |
| BALANCE | 0.1089 | 0.5000 |
| LOANS_FROM_BBSB | 0.0700 | 0.5032 |
| LOANS_FROM_BANK | 0.0696 | 0.5006 |
| NUMBER_OF_ACTIVE_LOANS | 0.0423 | 0.5008 |

## 10. Нэг feature-ийн AUC (train дээр)

| column | auc_raw | direction | auc_abs | coverage_% |
|---|---|---|---|---|
| DISTRIBUTED_AMOUNT | 0.7281 | + | 0.7281 | 100.0000 |
| TOTAL_ACTIVE_LOANS_DISBURSED_AMOUNT | 0.3303 | − | 0.6697 | 100.0000 |
| BALANCE | 0.3311 | − | 0.6689 | 100.0000 |
| NUMBER_OF_ACTIVE_LOANS | 0.3513 | − | 0.6487 | 100.0000 |
| LOANS_FROM_BBSB | 0.6284 | + | 0.6284 | 100.0000 |
| LOANS_FROM_BANK | 0.6154 | + | 0.6154 | 100.0000 |
| NUMBER_OF_PAID_LOANS | 0.5625 | + | 0.5625 | 100.0000 |
| INCOME_AMOUNT | 0.5406 | + | 0.5406 | 85.6100 |
| TOTAL_DISBURSED_LOAN_AMOUNT | 0.5341 | + | 0.5341 | 100.0000 |

## 11. CV fold-ууд

- folds/folds.csv хадгалагдлаа: 5 fold × seed [42, 2024, 7]; StratifiedKFold (давхардал алга)
  - fold_s42: fold бүрийн default rate [0.1252, 0.1252, 0.1252, 0.1252, 0.1252]
  - fold_s2024: fold бүрийн default rate [0.1252, 0.1252, 0.1252, 0.1252, 0.1252]
  - fold_s7: fold бүрийн default rate [0.1252, 0.1252, 0.1252, 0.1252, 0.1252]