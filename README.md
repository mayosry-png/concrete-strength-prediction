# Concrete Compressive Strength Prediction

Predicting the compressive strength of a concrete mix from its ingredients and curing
age, on the real laboratory data from the UCI Concrete Compressive Strength dataset.

The question behind the project is one every contractor lives with: strength is only
measured at 28 days, long after the concrete is in the formwork. A model that estimates
strength from the mix design lets a quality-control engineer rank candidate mixes before
casting, and flag the batch whose measured result sits far from what that mix should
have delivered.

**Held-out result, on mix designs the model has never seen: RMSE 5.43 MPa, MAE 3.63 MPa,
R² 0.908.** For context, the average strength in the data is 35.3 MPa.

```
mix: cement 540, water 162, superplasticizer 2.5, coarse aggregate 1040, fine aggregate 676 kg/m3, 28 days
-> predicted 76.9 MPa
```

---

## Results

The same six models scored two ways. The difference between the two columns is the
whole story of this dataset (see [The split that decides the answer](#the-split-that-decides-the-answer)).

**Unseen mix designs** (80/20 split by mix design, every test mix new to the model):

| Model | CV RMSE (train) | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| `dummy_mean` (predict the average) | 15.76 ± 1.67 | 18.02 | 14.48 | -0.006 |
| `linear_raw` (8 raw inputs) | 10.41 ± 0.63 | 10.79 | 8.68 | 0.639 |
| `ridge_engineered` (+ ratios, log-age) | 7.10 ± 0.46 | 7.33 | 5.54 | 0.834 |
| `random_forest` | 5.47 ± 0.73 | 5.85 | 4.08 | 0.894 |
| `hist_gradient_boosting` | 5.42 ± 0.41 | 5.72 | 3.83 | 0.899 |
| **`gradient_boosting`** (selected) | **5.09 ± 0.34** | **5.43** | **3.63** | **0.908** |

**Random row split** (the usual way this dataset is reported, and optimistic):

| Model | CV RMSE (train) | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| `linear_raw` | 10.16 ± 0.77 | 11.19 | 8.90 | 0.580 |
| `ridge_engineered` | 6.84 ± 0.70 | 7.42 | 5.71 | 0.815 |
| `random_forest` | 5.42 ± 1.01 | 4.97 | 3.51 | 0.917 |
| `hist_gradient_boosting` | 5.30 ± 1.05 | 4.25 | 2.68 | 0.939 |
| **`gradient_boosting`** | **5.14 ± 1.06** | **4.30** | **2.76** | **0.938** |

Full numbers, including MAPE and per-model hyperparameters, are in
[`reports/results.md`](reports/results.md) and [`reports/metrics.json`](reports/metrics.json).

![Model comparison](reports/figures/05_model_comparison.png)

## The split that decides the answer

The raw file has 1030 records, and they are not 1030 independent experiments. After
removing 25 byte-identical duplicates there are 1005 records covering only **428 distinct
mix designs**, most of them tested at several curing ages (1, 3, 7, 14, 28, 56, 90, 180,
270, 365 days). The same seven component weights therefore appear in several rows.

A plain random train/test split puts the same mix on both sides. A flexible model then
partly recalls mixes instead of generalising, and the reported error is too good. The
gap is visible above: the gradient-boosting model scores 4.30 MPa RMSE on the random
split and 5.43 MPa on genuinely new mixes, more than a full MPa of optimism. A linear
model shows no gap at all, because a straight line has nothing to memorise.

Every number quoted in the summary and in this README comes from the grouped protocol.
Model selection used `GroupKFold` cross-validation grouped by mix design, on the training
rows only, so the test set never picked the model.

## Data

**Source:** UCI Machine Learning Repository, *Concrete Compressive Strength*, donated by
Prof. I-Cheng Yeh (Chung-Hua University, Taiwan), 2007. Original file
`data/raw/Concrete_Data.xls`, kept untouched in the repository.

| Column | Unit | Range in data |
|---|---|---|
| Cement | kg/m³ | 102 - 540 |
| Blast furnace slag | kg/m³ | 0 - 359 |
| Fly ash | kg/m³ | 0 - 200 |
| Water | kg/m³ | 122 - 247 |
| Superplasticizer | kg/m³ | 0 - 32 |
| Coarse aggregate | kg/m³ | 801 - 1145 |
| Fine aggregate | kg/m³ | 594 - 993 |
| Age | days | 1 - 365 |
| **Compressive strength** (target) | MPa | 2.3 - 82.6 |

1005 records after de-duplication, no missing values, 419 of them at the standard 28-day
test age.

![Strength distribution](reports/figures/01_target_distribution.png)

## Method

1. **Validate and clean** (`concrete_strength/data.py`). Column names normalised, every
   column checked against a plausible physical range, exact duplicates dropped, and each
   distinct mix design given a `mix_id` so the same mix can be followed across ages. If
   the file ever changes shape or a column is swapped, the pipeline stops instead of
   training on nonsense.
2. **Look at the data** (`notebooks/01_exploratory_analysis.ipynb`, executed with outputs).
   Distribution of the target, strength gain with age, Abrams' law, and the mix-structure
   problem that drives the validation design.
3. **Engineer features grounded in concrete practice** (`concrete_strength/features.py`):
   total binder, water/binder ratio, water/cement ratio, total aggregate,
   aggregate/binder ratio, paste fraction, superplasticizer per kg of binder, and
   `log(age)`. Water/binder correlates with strength at -0.61, against -0.27 for water on
   its own, and it is the single reason the linear model jumps from R² 0.64 to 0.83.
4. **Compare models** with `RandomizedSearchCV` and `GroupKFold(5)`: a mean baseline, a
   linear model on raw inputs, ridge on engineered features, random forest, gradient
   boosting and histogram gradient boosting. Feature construction lives inside the
   pipeline, so nothing is fitted on a validation fold.
5. **Evaluate once** on held-out mixes, then refit the winner on all rows for the saved
   artifact.

![Age and water/binder](reports/figures/03_age_and_water_binder.png)

## Error analysis

| Measured strength | Records | RMSE (MPa) | Mean bias (MPa) |
|---|---|---|---|
| under 30 MPa | 75 | 3.19 | +0.95 |
| 30-50 MPa | 86 | 4.49 | -0.76 |
| 50-70 MPa | 35 | 6.80 | +2.49 |
| 70 MPa and above | 10 | 14.04 | -10.90 |

74.8% of held-out predictions land within 5 MPa of the measured value, 94.2% within
10 MPa, and 76.7% within 15%. The worst single miss is a 28-day mix measured at
81.75 MPa and predicted at 53.62 MPa.

The pattern is the one you would expect from an ensemble averaged over trees: the model
is reliable in the middle of the range and compresses the top. It does not trust a mix
to reach 80 MPa, so high-strength concrete is exactly where it should not be used
without a trial mix. That matters, because high-strength mixes are the ones with the
most money riding on them.

![Predicted vs measured](reports/figures/06_parity_and_residuals.png)

The model relies on cement, age, slag and water, in that order. Both aggregates together
move the held-out error by less than 1 MPa, which is an honest property of this dataset
(the aggregate weights are nearly constant across mixes) rather than a modelling choice.

![Permutation importance](reports/figures/08_permutation_importance.png)

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make data      # validate the raw file, de-duplicate, write data/processed/concrete_clean.csv
make train     # both splits, model selection, saved model   (~3 min on one core)
make figures   # all figures plus reports/results.md
make test      # 13 tests on the data, features, splits and metrics
```

The stages are separate scripts, so each can be re-run alone:

```bash
python scripts/01_prepare_data.py
python scripts/02_train.py --strategy random
python scripts/02_train.py --strategy grouped
python scripts/03_finalize_model.py
python scripts/04_make_figures.py
```

Predict a mix from the command line:

```bash
python -m concrete_strength.predict \
  --cement 540 --water 162 --superplasticizer 2.5 \
  --coarse 1040 --fine 676 --age 28
```

```
Mix: cement 540, slag 0, fly ash 0, water 162, superplasticizer 2.5, coarse 1040, fine 676 kg/m3; water/binder 0.300
Predicted compressive strength at 28 days: 76.9 MPa
```

Two sanity checks against the source data, using the shipped model (which is refit on all
1005 rows, so these are in-sample):

| Mix | Measured | Predicted |
|---|---|---|
| cement 540, water 162, SP 2.5, coarse 1040, fine 676, 28 d | 79.99 MPa | 76.9 MPa |
| cement 332.5, slag 142.5, water 228, coarse 932, fine 594, 270 d | 40.27 MPa | 40.5 MPa |

## Repository layout

```
concrete-strength-ml/
├── concrete_strength/            # importable package
│   ├── config.py                 # paths, column names, constants
│   ├── data.py                   # load, validate, de-duplicate, mix_id
│   ├── features.py               # engineered features + sklearn transformer
│   ├── modeling.py               # splits, model zoo, tuning, metrics
│   ├── plots.py                  # every figure
│   └── predict.py                # command-line prediction
├── scripts/                      # pipeline stages, run in order
│   ├── 01_prepare_data.py
│   ├── 02_train.py               # --strategy random | grouped
│   ├── 03_finalize_model.py
│   └── 04_make_figures.py
├── notebooks/01_exploratory_analysis.ipynb
├── data/raw/                     # original UCI files, untouched
├── data/processed/               # clean CSV used by the pipeline
├── models/                       # saved pipeline (regenerate with `make train`)
├── reports/                      # metrics.json, results.md, figures/
├── tests/                        # pytest: data, features, splits, metrics
├── Makefile
└── requirements.txt
```

## Limitations

- **Lab data, one source.** 1005 specimens from one laboratory. Cement type and
  composition, aggregate grading and absorption, admixture chemistry and curing
  conditions are not in the data. Two mixes with identical weights can still differ.
- **Not an acceptance test.** Concrete is accepted on tested specimens, not on a
  prediction. A typical error of 5.4 MPa (about 11% MAPE) is enough to rank mixes, not to
  sign off a pour.
- **Weakest where it matters most.** Above 70 MPa measured strength the average miss is
  10.9 MPa, and the model never predicts the extreme mixes correctly.
- **Ages are discrete.** The model interpolates between 1, 3, 7, 14, 28, 56, 90, 180, 270
  and 365 days. Predictions between those ages lean on the log-age shape.
- **Extrapolation is unsupported.** Mixes outside the ranges in the table above (high
  volume fly ash, lightweight aggregate, fibres) are outside what the data can speak to.

## What I would do next

- Add prediction intervals (quantile regression or conformal prediction) so a mix comes
  with a range, not a single number. On a site, "34 to 45 MPa" is more useful than "39.6".
- Track batching: compare predicted against measured strength per delivery and flag the
  batches whose gap grows over time, which is how a real QC loop would use a model like this.
- Try a small neural network on the same grouped protocol for a fair comparison against
  the published ANN results on this dataset, which mostly report random-split scores.

## Licence and citation

Code: MIT, see [LICENSE](LICENSE).

The dataset is not covered by that licence. Reuse is unlimited provided the copyright
notice is retained and the original work is cited:

> I-Cheng Yeh, "Modeling of strength of high performance concrete using artificial neural
> networks", *Cement and Concrete Research*, Vol. 28, No. 12, pp. 1797-1808 (1998).

## 🇪🇬 شرح بالعربي

<div dir="rtl">

<p>مقاومة الخرسانة لا تُعرف إلا عند 28 يوم، بعد ما تكون الخرسانة في الشدة. المشروع ده يقدّر مقاومة الضغط عند 28 يوم من مكونات الخلطة وعمر المعالجة، عشان مهندس الجودة يرتّب الخلطات المرشّحة قبل الصب، ويكشف الدفعة اللي نتيجتها بعيدة عن اللي المفروض تطلع من الخلطة دي.</p>

<p>البيانات حقيقية: مجموعة UCI لمقاومة الضغط (Yeh)، 1005 نتيجة على 428 خلطة. التحقق على خلطات جديدة النموذج ما شافهاش، مش على صفوف عشوائية: <strong>RMSE 5.43 MPa وR² 0.908</strong>، ومتوسط المقاومة في البيانات 35.3 MPa.</p>

<p>النقطة الأمينة: نفس النموذج يسجّل 4.30 MPa على تقسيم عشوائي و5.43 MPa على خلطات جديدة. الفرق ده هو التسريب، والرقمين مكتوبين جنب بعض في الـREADME. كل رقم في المستودع خارج من سكريبت وتقرير، ومفيش رقم مكتوب بالإيد.</p>

</div>
