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
