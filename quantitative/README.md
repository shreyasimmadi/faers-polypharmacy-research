# Quantitative analysis

The primary analysis compares classifiers using a year-stratified FAERS case ledger. Follow-up analyses examine changes to the cohort and outcome definitions.

## Repository guide

| Location | Contents |
| --- | --- |
| [src](src/) | Feature construction, model design, training and prediction |
| [src/followup](src/followup/) | Follow-up fits and audits |
| [configs](configs/) | Primary feature specification |
| [data](data/README.md) | Case ledger and split assignments |
| [models](models/) | Saved models and matching specifications |
| [results/primary](results/primary/) | Model metrics, ablation results and statistical tests |
| [results/followup](results/followup/) | Follow-up tables and figures |

## Workflow

1. Build medication identities from the quarterly FAERS archives.
2. Select features using training cases and construct model matrices.
3. Compare classifiers using validation average precision.
4. Evaluate held-out reports and examine thresholds and sensitivity analyses.

See the [reproduction notes](../docs/reproduction.md) for commands and required inputs. Full training requires the original quarterly archives and substantial compute. Some intermediate evaluation files were not supplied.

The saved Python model uses [features.json](configs/features.json). Follow-up models have their own matching feature specifications.

For a runnable scoring example and the JSONL input schema, see [Scoring example reports](../docs/reproduction.md#scoring-example-reports).

See [saved-model evaluation](../docs/reproduction.md#evaluate-the-saved-lightgbm-model) for generating case-level test predictions, comparing metrics and running the follow-up audit.
