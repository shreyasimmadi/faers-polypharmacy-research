# FIRE UMD — Full FAERS Stage 5 & 6 Results (year-stratified 70/10/20)

Data source: quarterly FDA FAERS ASCII extracts, 2020 Q1 through 2026 Q2 inclusive.
Population: one latest-version FAERS case with at least five distinct reported medication names (trimmed and uppercased), after case-level deduplication.
Outcome: a case is positive if the retained OUTC record has hospitalization (HO) or death (DE).

## Audit / reconciliation
Rebuilding directly from the newly uploaded source archives gives 1,598,293 unique cases, seven more than the earlier 1,598,286 figure. The earlier processing differences have not been fully traced; we preserve all seven rather than quietly discarding them.
The cohort uses the quarter containing the retained version to assign a report year. The reported source years cover 2020–2026, with only Q1–Q2 in 2026.
Every year has 70% train, 10% validation and 20% test, outcome-stratified. Random seed=42. Each case ID occurs exactly once.
Training: 1,118,799; validation: 159,832; testing: 319,662.

## Files
- full_cohort_case_level_with_splits.csv.gz: 1,598,293 case-level records with split labels.
- train_dataset.csv.gz, validation_dataset.csv.gz, test_dataset.csv.gz: explicit disjoint case-level partitions.
- yearly_split_assignments.csv.gz: caseid, year, outcome and split.
- yearly_split_audit.csv: per-year counts and prevalence.
- stage5_univariate_tests.csv: chi-square/Mann–Whitney U statistics and effect sizes for 3 outcomes.
- stage5_adjusted_logistic_regressions.csv: full-cohort adjusted odds ratios and 95% CIs for 3 outcomes.
- stage6_model_metrics.csv: held-out metrics at thresholds 0.50 and validation-selected ~80% recall.
- stage6_confusion_matrices.csv: test TP, TN, FP, FN.
- stage6_test_performance_by_year.csv: year-specific test set performance.
- stage6_bootstrap_95ci.csv: 100-resample percentile test-case 95% intervals for ROC-AUC and average precision.
- stage6_test_predictions.csv.gz: three out-of-sample predicted probabilities for testing records.
- stage6_random_forest_feature_importance.csv: predictive feature importances only.
- stage6_roc_curves.png / stage6_precision_recall_curves.png: test-set discrimination charts.
- FIRE_Yearly_70_10_20_Stages_5_6_Report.docx: summary methods, results, limitations and handoff.

## Machine-learning methods
Logistic regression: sklearn LogisticRegression, solver=lbfgs, max_iter=300; StandardScaler fit to training only.
Random forest: 70 trees, max_depth=12, min_samples_leaf=40, max_features=sqrt, random_state=42.
Histogram gradient boosting: 120 iterations, max_leaf_nodes=20, min_samples_leaf=100, learning_rate=.08, l2_regularization=1.0, random_state=42.
Predictors: age, missing age indicator, medication count, suspect medication count, sex indicators, year indicators.
Age was filled using the training median (61 years); logistic numeric feature scaling fit on training only.
Test set not used to select thresholds.

## Caveats
This is a retrospective, report-level case classification task, NOT clinical adverse-event incidence or causal inference.
FAERS is susceptible to reporting bias, missing data and unknown medication timing; suspect drug roles may be assigned after the adverse event.
The within-year split tests randomly held-out reports from years also seen during training, NOT performance on future-year data.
