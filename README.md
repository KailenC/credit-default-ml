# Credit Default ML Project

The submission notebook compares four model families for next-month credit-card
default, then audits and explains a fixed financial-only random forest.

## Run the notebook

1. Install the dependencies with `python -m pip install -r requirements.txt`.
   On Windows, the basic audit can use `python -m pip install jupyterlab numpy pandas scikit-learn==1.9.1`.
2. Run `jupyter lab` from the repository root.
3. Open [model_improvement.ipynb](notebooks/model_improvement.ipynb) and run all cells.

The notebook uses the checked-in training and validation splits. It runs
five-fold training cross-validation, compares validation metrics, reports
subgroup error rates at the existing audit cutoff, and shows which financial
features matter most to that same model. See [the fairness audit](FAIRNESS_AUDIT.md)
for the audit results and their limitations.

Kailen's [modeling notebook](notebooks/models_and_interp.ipynb) uses the
original dataset at `data/train.csv` and contains the model comparisons and tuning workflow.

## Rebuild the splits

If you have the original dataset, place it at `data/train.csv` and run
`python -m src.preprocess --input data/train.csv`. Preprocessing removes
duplicates and writes stratified train, validation, and test splits. The
notebook leaves the test split reserved for final evaluation.

Run the audit checks with `python -m unittest discover -s tests -v`.
