# Polypharmacy and reported serious outcomes

A University of Maryland FIRE Computing & Society study combining qualitative literature synthesis with machine learning and statistical analysis of FDA Adverse Event Reporting System (FAERS) reports.

## Research question

Can medication identities and report characteristics distinguish FAERS reports with recorded hospitalization or death? The study also examines themes from published research on polypharmacy.

## Findings

The primary cohort contained 1,598,293 deduplicated reports from 2020 Q1 through 2026 Q2 with at least five distinct reported medication names. Cases were split within each year into approximately 70% training, 10% validation and 20% testing.

| LightGBM metric | Held-out result |
| --- | --- |
| Reports | 319,662 |
| ROC-AUC | 0.829 |
| Average precision | 0.770 |
| Precision | 64.0% |
| Recall | 80.5% |
| F1 | 0.713 |

The operating threshold was selected using validation F1. A separate later-period evaluation and sensitivity analyses are documented in the results and team handoff.

## Repository guide

| Folder | Contents |
| --- | --- |
| [qualitative](qualitative/README.md) | Study screening, coding workbook and written synthesis |
| [quantitative](quantitative/README.md) | Python scripts, feature specifications, models and results |
| [publications](publications/) | Final paper and poster |
| [docs](docs/methodology.md) | Methods, reproduction notes and source index |
| [archive](archive/) | Earlier analyses and team handoffs |

## Quantitative workflow

The scripts connect medication records to the case ledger, build sparse features, select features using training data and compare classifiers. The analysis includes logistic regression, tree ensembles and LightGBM. Results include feature ablation, statistical tests and evaluation tables.

See [reproduction notes](docs/reproduction.md) for dependencies, required FAERS archives and commands. Some intermediate evaluation files are unavailable, and full training has not been rerun during repository organization.

## Limitations

FAERS is a spontaneous reporting system with incomplete and selective reporting. The outcome indicates a recorded hospitalization or death code. These results cannot establish causality or estimate absolute patient risk.

## Research team

Mihith Sudheer, SreeKrishna Sanka, Shreyas Immadi and Christian Tat. Faculty advisor Dr. Kramarczuk.

The original coding workbook retains its research disclosure. Team materials have no assigned license.
