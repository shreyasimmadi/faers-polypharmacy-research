# Reproduction notes

Use a separate copy of the repository because the scripts write outputs. Full training has not been rerun as part of organizing this repository.

## Inputs

Install dependencies with `python -m pip install -r quantitative/requirements.txt`. Obtain the 26 quarterly [FDA FAERS ASCII archives](https://fis.fda.gov/extensions/FPD-QDE-FAERs/FPD-QDE-FAERs.html) for 2020 Q1 through 2026 Q2 and place them in `upload/`. Keep the supplied ledger and split assignments in `quantitative/data/`.

## Primary workflow

Run these commands from the repository root.

```bash
python quantitative/src/build_features.py
FAERS_MODELS=LightGBM python quantitative/src/train.py
python quantitative/src/refine.py
```

Training can require substantial memory and time. The training scripts produce model files and intermediate arrays. Some evaluation outputs were supplied by the team and their complete generation pipeline is not included here. Compare any new outputs against the supplied tables.

## Follow-up workflow

Install the dependencies listed in `quantitative/src/followup/requirements.txt` as needed. After building the feature matrices, run `python quantitative/src/followup/deletion_check.py`. Run `python quantitative/src/followup/refit.py` with each of `clean`, `ingredient`, `hospitalization` and `death` as its argument. The timing audit and saved-model verification scripts are also in that folder.

The follow-up audit expects `work/held_out_predictions.csv.gz`, which is not included. Some intermediate files and complete generation steps were not supplied. Refer to the original handoff in `archive/handoff/` for context.

## Interpretation

Follow-up cohorts and targets differ. Compare sample sizes, outcomes and splits before interpreting differences in scores. Load serialized models only from a trusted source.

## Scoring example reports

The saved primary LightGBM model can score a JSONL file of FAERS-style reports. The [example input](../quantitative/examples/prediction_input.jsonl) contains two synthetic records for demonstrating the file format. They do not represent actual patients or medication recommendations.

After installing the dependencies listed above, run from the repository root.

```bash
python quantitative/src/predict.py quantitative/examples/prediction_input.jsonl
```

Each line must be a separate JSON object with the following fields.

| Field | Format |
| --- | --- |
| `caseid` | Report identifier, returned with the score |
| `year` | Numeric report year |
| `age_years` | Age in years as a number, or `null` if missing |
| `sex_clean` | `Female` or `Male` for the corresponding indicator, or another value for neither |
| `medications` | Array of objects with a `drugname` string and an optional `prod_ai` ingredient string |

Each report needs at least five distinct nonempty reported medication names after trimming and uppercasing. The script uses the normalized ingredient when supplied and otherwise uses the reported name to match the saved feature vocabulary. Identities outside that vocabulary do not set a model feature, but distinct reported names still count toward the five-name requirement.

The command prints CSV with the report ID, model score, validation-selected threshold and a Boolean indicating whether the score meets that threshold. The default model is `LightGBM` and the default threshold setting is `F1`. The saved primary model is in `quantitative/models/`.

Scores describe the model's classification of recorded hospitalization or death in FAERS reports. They cannot establish causality or estimate an individual patient's risk. Use synthetic or appropriately de-identified inputs and avoid committing sensitive records.
