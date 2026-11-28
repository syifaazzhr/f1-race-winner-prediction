# F1 Race Winner Prediction

A machine learning project that explores whether a Formula 1 race winner can be identified using information available **before the race starts**. The project covers exploratory data analysis, leakage-aware feature engineering, model comparison, chronological evaluation, baseline benchmarking, model interpretation, and error analysis.

> **Main finding:** Logistic Regression was selected using validation performance, but it did not outperform the simple pole-position rule on the test seasons. The analysis also indicates that grid position contains most of the reliable predictive signal in this synthetic dataset.

> **Important data note:** The dataset is synthetic, not real Formula 1 data. The results and conclusions in this repository apply only to this dataset and should not be interpreted as real-world F1 findings.

## Project Objectives

- Understand the structure, quality, and patterns in the dataset.
- Identify which variables are available before a race and exclude information that would cause target leakage.
- Build historical driver and constructor features using past races only.
- Compare machine learning models using a chronological evaluation strategy.
- Benchmark model predictions against simple race-winner selection rules.
- Interpret model behaviour and investigate where its predictions fail.

## Dataset Overview

| Item | Description |
|---|---|
| Dataset | Synthetic Formula 1 dataset |
| Records | 8,000 driver-race records |
| Race coverage | 400 races across seasons 2018–2034 |
| Race entries | 20 drivers per race |
| Target | `winner` (`1` = race winner, `0` = non-winner) |
| Target distribution | 400 winners (5%) and 7,600 non-winners (95%) |
| Dataset columns | 61 original columns |

The dataset contains driver, constructor, grid, qualifying, circuit, temporal, race-condition, and race-outcome information. The EDA notebook documents the columns and assesses whether they are available at prediction time.

**Data provenance and licence:** The dataset filename is `synthetic_f1_ultimate_analytics_dataset.csv`. Add the dataset creator/source and licence here before publishing the repository.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── EDA.ipynb
│   └── Modelling.ipynb
├── dataset/
│   ├── synthetic_f1_ultimate_analytics_dataset.csv
│   └── clean_f1_dataset.csv
└── model/
    └── # generated model and evaluation artifacts
```

The exact notebook filenames can be adjusted to match the names used in the repository. The modelling notebook expects the cleaned dataset at `dataset/clean_f1_dataset.csv`.

## Project Workflow

### 1. Exploratory Data Analysis

The EDA notebook examines:

- Dataset dimensions, target distribution, missing values, and duplicate records.
- Data consistency and logical relationships between race-result columns.
- Column definitions and whether each variable is available before, during, or after a race.
- Driver, constructor, qualifying, grid-position, and circuit patterns.
- The stability of the grid-position relationship across seasons.

The checks found that the dataset is highly imbalanced: only 5% of driver-race records are winners. The EDA also found that `grid_position` and `qualifying_position` contain identical values, so both are not needed as separate model inputs.

### 2. Data Cleaning and Feature Engineering

The EDA notebook validates and prepares the data, then saves the cleaned dataset for modelling.

The modelling notebook creates historical driver and constructor features, including previous race counts, wins, win and podium rates, average points, and recent form over the last five races. Historical values are shifted so that a race's outcome is never used to construct features for that same race.

Only intended pre-race information is used as model input. Post-race outcomes and in-race statistics are excluded to reduce target leakage. Numerical and categorical preprocessing is performed inside a scikit-learn pipeline.

### 3. Chronological Data Split

The data is split by season rather than randomly, so the model is evaluated on later seasons than those used for training.

| Split | Seasons | Races | Purpose |
|---|---:|---:|---|
| Training | 2018–2029 | 288 | Fit candidate models |
| Validation | 2030–2031 | 48 | Compare and select the model; select classification threshold |
| Test | 2032–2034 | 64 | Evaluate the selected model on later seasons |

Expanding-window cross-validation is used for hyperparameter search while preserving chronological order.

### 4. Model Development and Selection

Four classification algorithms are compared:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Baseline configurations and tuned versions are evaluated. Randomized hyperparameter search uses chronological folds. A class-weight sensitivity experiment is also conducted because the winner class represents only 5% of the records.

The selected candidate is chosen using validation race-level Top-1 Accuracy, with PR-AUC and F1-Score as supporting criteria. The selected model is **Logistic Regression with balanced class weights (baseline configuration)**. The classification threshold is separately selected on validation data by maximizing F1-Score; the selected threshold is **0.857**.

The model is then refitted using the combined training and validation data. The test seasons are not used to fit the final pipeline.

### 5. Evaluation Strategy

The main task is to rank the 20 drivers in each race, so race-level ranking metrics are central to the evaluation.

- **Top-1 Accuracy:** proportion of races in which the actual winner is ranked first.
- **Top-3 and Top-5 Accuracy:** proportion of races in which the actual winner appears in the top three or top five.
- **Mean Reciprocal Rank (MRR):** rewards ranking the actual winner closer to first place.
- **PR-AUC:** evaluates performance on the imbalanced winner class.
- **Bootstrap confidence intervals:** quantify uncertainty across test races.
- **Paired bootstrap comparisons:** compare the model and baselines on the same resampled races.

Record-level accuracy is not treated as the main measure of success: a classifier that always predicts `Non-Winner` would already achieve 95% accuracy because of the class imbalance.

### 6. Baseline Comparison

The selected model is compared with simple reference methods:

- Pole position: select the driver starting from grid position 1.
- Highest prior driver win rate.
- Highest recent constructor points.
- Random selection (expected performance).

A useful machine learning model should be assessed against these simple rules, particularly the pole-position baseline.

## Results

### Test Performance — Seasons 2032–2034

The final model was evaluated on 64 test races.

| Method | Top-1 Accuracy | 95% CI | Top-3 Accuracy | MRR |
|---|---:|---:|---:|---:|
| **Logistic Regression (selected model)** | **18.75%** | 9.38–28.12% | **53.12%** | **0.4282** |
| Pole-position rule | 34.38% | 23.44–46.88% | 65.62% | 0.5517 |
| Highest prior driver win rate | 23.44% | 12.50–34.38% | 31.25% | 0.3538 |
| Highest recent constructor points | 21.88% | 12.50–32.81% | 51.56% | 0.4193 |
| Random expectation | 5.00% | — | 15.00% | 0.1799 |

The model correctly identified **12 of 64 race winners**. Its Top-1 Accuracy was 15.62 percentage points lower than the pole-position rule. The paired bootstrap 95% confidence interval for this difference was −28.12 to −3.12 percentage points, indicating that the pole-position rule performed better on this test set.

The model performed better than random selection and had a higher Top-3 Accuracy than the prior-driver-win-rate baseline. However, it did not establish an advantage over the pole-position rule.

### Follow-up: Rolling-Origin Cross-Validation and Feature Ablation

A follow-up analysis uses four rolling-origin folds across 192 races in seasons 2024–2031. It uses training and validation seasons only; the test seasons are not included in this analysis.

| Candidate | Top-1 Accuracy | 95% CI | Difference vs. pole rule |
|---|---:|---:|---:|
| Pole-position rule | 31.8% | 25.5–38.5% | — |
| Grid-position-only Logistic Regression | 31.8% | 25.5–38.5% | 0.0 pp |
| Full Logistic Regression model | 32.8% | 26.0–39.6% | +1.0 pp (95% CI −5.7 to +7.8) |

The grid-only model reproduces the pole-position rule. Adding the other feature groups does not produce a Top-1 improvement that can be distinguished from zero in this follow-up analysis. This supports the finding that grid position carries most of the usable predictive signal in the current dataset.

### Additional Model Diagnostics

- **Threshold selection:** the validation F1-Score increased to 0.4194 at a threshold of 0.857. This threshold is for binary Winner/Non-Winner classification; it is not used to rank drivers within a race.
- **Winner ranking:** the median predicted rank of the actual winner was 3.0, and 48 of 64 actual winners (75%) appeared in the model's top five.
- **Feature coefficients:** driver and constructor identity columns accounted for 95% of the top 20 features by absolute coefficient. `grid_position` was the strongest numerical feature in that coefficient ranking.
- **Feature-group permutation:** Grid Position had the largest mean drop in validation Top-1 Accuracy (0.3257), followed by Driver Identity (0.1931) and Technical Information (0.1792).
- **Probability evaluation:** raw probabilities performed worse than the constant-prevalence reference on Brier score and log loss. Race-normalized probabilities performed better on those comparisons, and the race-level NLL (2.2464) was lower than the uniform-guess reference (2.9957).

## Key Findings

1. **Grid position is the strongest signal.** The grid-only model matches the pole-position rule, while the additional feature groups do not show a reliably distinguishable Top-1 improvement in the rolling-origin follow-up.
2. **Validation performance did not generalize to the test seasons.** The selected Logistic Regression achieved 41.67% validation Top-1 Accuracy, but only 18.75% on the test set.
3. **The pole-position rule remains the stronger test benchmark.** It achieved 34.38% Top-1 Accuracy compared with 18.75% for the selected model.
4. **Top-k ranking provides additional context.** Although the model selected the correct winner in 12 races, the actual winner appeared in its top five in 48 races.
5. **Class imbalance makes ordinary accuracy misleading.** Ranking metrics and winner-class metrics are more informative for this task.
6. **Identity features require caution.** The model's reliance on driver and constructor identity may limit its ability to generalize to unseen drivers or teams.

## Limitations

- **Synthetic dataset:** results describe the dataset's generated patterns and cannot be generalized to real Formula 1 races.
- **Limited number of races:** the validation set contains 48 races and the test set 64 races; estimates therefore have substantial uncertainty.
- **Chronological evaluation:** the main result is based on one train/validation/test split. The rolling-origin follow-up provides additional evidence but re-evaluates Logistic Regression only.
- **Threshold transfer:** the threshold was selected before refitting the final model on training plus validation data. The probability distribution may shift after refitting, so threshold-based classification metrics should be interpreted cautiously. Ranking metrics are unaffected.
- **Probability calibration:** class weighting affects raw probability estimates. Raw probabilities should not automatically be interpreted as actual win chances; race-normalized probabilities are more suitable for comparing drivers within a race in this analysis.
- **Identity features:** driver and constructor one-hot features can encode patterns tied to particular identities and may not transfer to new drivers or teams.
- **Independent driver scoring:** the classifiers score each driver independently rather than modelling the competition among drivers in a race directly.
- **Test-set history:** an earlier version of the modelling notebook had already been evaluated on the test seasons before the follow-up analysis was added. The follow-up itself uses training and validation seasons only. Further model iterations should be judged using cross-validation, and any new test evaluation should be labelled exploratory.

## Next Steps

1. Create circuit-neutral qualifying features, such as each driver's time gap to the fastest qualifier in the same race.
2. Evaluate race-level ranking approaches, such as conditional logistic regression or learning-to-rank methods.
3. Compare models using rolling-origin cross-validation over more evaluation windows.
4. Repeat the workflow using real Formula 1 data, after checking the data provider's licence and permitted use.
5. Further assess and calibrate race-normalized win probabilities if probability estimates are part of the intended output.

## Model and Evaluation Artifacts

The modelling notebook saves the following files to `model/`:

- `f1_race_winner_model.pkl` — fitted final pipeline. Only load pickle files from trusted sources and compatible library versions.
- `f1_test_predictions.csv` and `f1_test_race_analysis.csv` — driver-level predictions and race-level analysis.
- `f1_baseline_validation_results.csv`, `f1_model_comparison.csv`, and `f1_hyperparameter_tuning_results.csv` — validation, candidate comparison, and tuning results.
- `f1_test_vs_naive_baselines.csv`, `f1_test_topk_confidence_intervals.csv`, and `f1_test_paired_comparison.csv` — test baseline comparisons and uncertainty estimates.
- `f1_feature_group_importance.csv` — feature-group permutation importance.
- `f1_followup_cv_summary.csv` and `f1_followup_cv_by_fold.csv` — rolling-origin follow-up results.
- `f1_classification_threshold.txt` and `f1_run_config.json` — selected threshold and run configuration.

## Author

**[Your Name]**  
[GitHub] · [LinkedIn] · [Portfolio]

## Licence

[Specify the licence for this repository. For example, MIT.]
