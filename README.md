# F1 Race Winner Prediction

Predicting the winner of each Formula 1 race from information available **before** the race starts, with a leakage-safe pipeline, season-based evaluation, and honest comparison against simple rule-based baselines.

> **Headline result:** the selected machine learning model clearly beats random selection but does **not** beat the simple "pick the pole-position driver" rule on the test seasons. The project documents why, with confidence intervals at race level.

> **Data note:** the dataset is **synthetic**. It does not contain real Formula 1 results, so all findings describe this dataset only.

## Project Overview

| | |
|---|---|
| **Task** | For each race, rank the 20 drivers and predict the winner |
| **Target** | `winner` (about 5% of records are winners) |
| **Data** | 8,000 driver records: 400 races × 20 drivers, seasons 2018–2034, 112 drivers, 10 constructors, 24 circuits |
| **Primary metric** | Race-level Top-1 accuracy (is the top-ranked driver the actual winner?) |
| **Other metrics** | Top-3 accuracy, MRR, PR-AUC, bootstrap confidence intervals, race-level log-likelihood |
| **Split** | Chronological by season: train 2018–2029 (288 races), validation 2030–2031 (48 races), test 2032–2034 (64 races) |

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_eda.ipynb          # data understanding, cleaning, data dictionary, exploratory analysis
│   └── 02_modelling.ipynb    # features, models, evaluation, interpretation, follow-up analysis
├── dataset/
│   ├── synthetic_f1_ultimate_analytics_dataset.csv   # raw input of 01_eda
│   └── clean_f1_dataset.csv                          # written by 01_eda, read by 02_modelling
└── model/                                            # artifacts written by 02_modelling
```

## Methodology

1. **Exploratory analysis (`01_eda`).** Structure and quality checks, logical consistency checks between columns, missing-value indicators, and a data dictionary that classifies all 61 columns as pre-race, race-day condition, post-race, or target. Only pre-race information is allowed as model input.
2. **Leakage-safe features (`02_modelling`).** 19 pre-race columns plus 13 historical features (previous wins, podium rate, average points, recent form of drivers and constructors). Historical features use only earlier races, and a test verifies this.
3. **Models.** Logistic Regression, Decision Tree, Random Forest and XGBoost, tuned with randomized search on chronological expanding-window folds, plus a class-weight sensitivity experiment.
4. **Selection.** Best candidate chosen on validation Top-1 (PR-AUC and F1 as tie-breakers), then refitted on training + validation and evaluated once on the test seasons.
5. **Reference baselines.** Pole position, highest prior driver win rate, highest constructor recent points, and the random expectation, all scored with the same race-level metrics.
6. **Uncertainty.** Bootstrap over races for confidence intervals and a paired bootstrap for model-versus-baseline differences.
7. **Diagnostics.** Probability calibration (raw and race-normalised), signed coefficients, feature-group permutation importance, and error analysis by season and by whether the winner started on pole.
8. **Follow-up analysis.** Rolling-origin cross-validation on training + validation seasons only, with a grid-only baseline and cumulative feature stages, to examine why the model does not beat the pole rule.

## Results

### Test seasons 2032–2034 (64 races)

| Method | Top-1 | 95% CI | Top-3 | MRR |
|---|---|---|---|---|
| **Logistic Regression (selected model)** | **18.8%** | 9.4–28.1% | 53.1% | 0.428 |
| Pole position rule | 34.4% | 23.4–46.9% | 65.6% | 0.552 |
| Highest prior driver win rate | 23.4% | 12.5–34.4% | 31.3% | 0.354 |
| Highest constructor recent points | 21.9% | 12.5–32.8% | 51.6% | 0.419 |
| Random (expected) | 5.0% | – | 15.0% | 0.180 |

Paired bootstrap, Top-1: the model is **15.6 percentage points below the pole-position rule** (95% CI −28.1 to −3.1), so it is reliably worse on this test set. Against the prior-win-rate and constructor-form rules the differences are not distinguishable from zero.

### Cross-validated follow-up (192 races, seasons 2024–2031)

| Candidate | Top-1 | 95% CI | Difference to pole rule |
|---|---|---|---|
| Pole position rule | 31.8% | 25.5–38.5% | – |
| Grid position only (Logistic Regression) | 31.8% | 25.5–38.5% | 0.0 pp |
| Full model (all 32 features) | 32.8% | 26.0–39.6% | +1.0 pp (CI −5.7 to +7.8) |

### Key takeaways

- Grid position carries most of the usable signal in this dataset. A grid-only model reproduces the pole rule exactly, and none of the added feature groups gives a Top-1 gain that the data can distinguish from zero.
- The validation advantage that led to selecting the model (Top-1 41.7% over 48 races) did not carry over to the test seasons. The follow-up is consistent with that advantage being specific to the validation window rather than a stable one.
- Accuracy is misleading here: always predicting "not a winner" is correct for 95% of records, so ranking metrics at race level are used instead.
- Raw probabilities are not calibrated because of class weighting; race-normalised probabilities should be used when they must be read as win chances.

## Limitations

- **Synthetic data.** Findings do not transfer to real Formula 1. Some patterns, such as drivers younger than 18 and no wins from the back of the grid, are artefacts of the data generation.
- **Small samples.** Validation and test contain 48 and 64 races, so confidence intervals are wide and small differences cannot be resolved.
- **Single chronological split** for the main evaluation; the follow-up uses rolling-origin folds but only re-evaluates Logistic Regression.
- **Threshold transfer.** The classification threshold was selected before the final refit, so binary metrics may be slightly miscalibrated; ranking metrics are unaffected.
- **Test seasons are no longer untouched.** An earlier version of the modelling notebook was evaluated on the test seasons before the follow-up analysis was added. Any further iteration should be judged by cross-validation, and a new test evaluation should be reported as exploratory.

## Next Steps

1. Test a circuit-neutral qualifying feature (gap to the fastest qualifier in the same race), because raw qualifying times mostly reflect the circuit.
2. Evaluate race-level ranking models such as conditional logit or learning-to-rank.
3. Select models with rolling-origin cross-validation over more seasons.
4. Repeat the pipeline on real Formula 1 data, after checking the provider's licence.

## How to Run

Developed with Python 3.14 in Jupyter. The notebooks use relative paths (`../dataset`, `../model`), so launch them from the `notebooks/` directory.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd notebooks
jupyter lab
```

1. Place the raw dataset in `dataset/`.
2. Run `01_eda.ipynb` from top to bottom. It writes `dataset/clean_f1_dataset.csv`.
3. Run `02_modelling.ipynb` from top to bottom. It writes its artifacts to `model/`.

Random seeds are fixed (`RANDOM_STATE = 42`), but results can differ slightly across library versions and platforms.

### Artifacts written to `model/`

- `f1_race_winner_model.pkl`: final fitted pipeline. Pickle files depend on the library versions used to create them and should only be loaded from trusted sources.
- `f1_test_predictions.csv`, `f1_test_race_analysis.csv`: per-driver predictions and per-race analysis on the test seasons
- `f1_baseline_validation_results.csv`, `f1_model_comparison.csv`, `f1_hyperparameter_tuning_results.csv`: validation, comparison and tuning results
- `f1_test_vs_naive_baselines.csv`, `f1_test_topk_confidence_intervals.csv`, `f1_test_paired_comparison.csv`: test comparison with confidence intervals
- `f1_feature_group_importance.csv`: feature-group permutation importance
- `f1_followup_cv_summary.csv`, `f1_followup_cv_by_fold.csv`: cross-validated follow-up analysis
- `f1_classification_threshold.txt`, `f1_run_config.json`: selected threshold and run configuration

## Data

The dataset is synthetic.

- **Source and licence:** [add the dataset source and its licence here]

## Author

[Your name] · [link to portfolio or LinkedIn]

## Licence

[Add a licence for the code, for example MIT]
