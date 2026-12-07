# Credit Default ML Project

The notebook trains one random forest to predict next-month credit-card default
and audits its validation predictions across demographic groups.

## Run the notebook

1. Install the dependencies with `python -m pip install -r requirements.txt`.
2. Run `jupyter lab` from the repository root.
3. Open [model_improvement.ipynb](notebooks/model_improvement.ipynb) and run all cells.

The notebook uses the checked-in training and validation splits. It keeps the
existing model settings and cutoff fixed and reports overall error rates,
subgroup counts, and gaps. See [the fairness audit](FAIRNESS_AUDIT.md) for
the results and their limitations.

## Rebuild the splits

If you have the original dataset, place it at `data/train.csv` and run
`python -m src.preprocess --input data/train.csv`. Preprocessing removes
duplicates and writes stratified train, validation, and test splits. The
notebook leaves the test split reserved for final evaluation.

Run the audit checks with `python -m unittest discover -s tests -v`.
