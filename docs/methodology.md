# Quantitative methods

## Cohort and labels

The team used 26 quarterly FAERS ASCII archives. The primary cohort retained one report version per case and required at least five distinct trimmed, uppercased reported medication names. The combined positive label indicates a recorded hospitalization or death code. A negative label indicates neither code was recorded.

## Features and splits

The original ledger assigned cases to training, validation and testing within each reporting year using the combined outcome for stratification. The approximate allocation was 70/10/20. The feature scripts use demographic and count features alongside medication identities and common pairs. Training data determined the medication vocabulary, pair rankings and age imputation.

## Model selection and evaluation

Validation average precision guided model selection. The selected LightGBM fit used 1,600 trees. The team selected an operating threshold using validation F1 and evaluated it on held-out cases. A separate later-period evaluation and additional sensitivity analyses are documented in the team handoff.

## Statistical analysis

The team used chi-square and Mann–Whitney U tests for unadjusted comparisons and logistic regression for adjusted associations. The medication count association was reported as an odds ratio of 1.0176 with a 95% confidence interval of 1.0171–1.0181 for the combined outcome.

## Source records

The figures above come from the final team handoff and poster. The Drive folder contains the original scripts, metrics and earlier reports. The earlier chronological baseline used a different protocol and should be labeled separately in future documentation.
