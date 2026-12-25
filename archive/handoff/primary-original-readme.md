# FIRE LightGBM source and fitted model

Open results/train.py for the LightGBM classifier and validation loop. results/refine.py extends the initial 360-tree fit and selects the final iteration count using validation average precision. The primary model selected 1,600 trees. results/build_features.py joins the archived case ledger to quarterly medication records, and results/design.py constructs the model inputs.

## Use the saved model
From the unzipped directory, install the pinned dependencies and score a JSON Lines file:
```bash
python -m pip install -r results/requirements.txt
python results/predict.py reports.jsonl --model LightGBM --setting F1
```
Each line contains caseid, year, age_years (nullable), sex_clean (Female, Male or Unknown), and medications. Each medication is an object with drugname and optionally prod_ai. The eligible report must list at least five distinct reported names. The prediction is a score for recorded hospitalization or death in FAERS. The F1 cutoff is read from results/model_metrics.csv.

## Reproduce the primary fit
Use a separate extracted copy to preserve the supplied trained weights. Put all 26 original quarterly FAERS ZIP archives in upload/ beneath the extracted directory. The original case ledger and split assignments are included in previous/. From the extracted directory, run the following in macOS or Linux:
```bash
python results/build_features.py
FAERS_MODELS=LightGBM python results/train.py
python results/refine.py
```
These commands reuse the original within-year train, validation and test assignments. The full six-model evaluation pipeline and figures are available in the separate FIRE_FAERS_Trained_Models.zip package.
