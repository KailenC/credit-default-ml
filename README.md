# Credit Default ML Project

The submission notebook compares four model families for next-month credit-card
default. It then audits and explains the same financial-only random forest.

## Run the notebook

From the repository root, install the submission notebook's dependencies and start JupyterLab:

```sh
python -m pip install jupyterlab numpy pandas scikit-learn==1.9.1
python -m jupyterlab
```

Open [model_improvement.ipynb](notebooks/model_improvement.ipynb) and run all cells.
The checked-in splits are sufficient. The notebook runs five-fold training
cross-validation, compares validation metrics, and reports subgroup error rates
and permutation importance. See [the fairness audit](FAIRNESS_AUDIT.md) for
the results and limitations.

Kailen's [modeling notebook](notebooks/models_and_interp.ipynb) uses the
original dataset at `data/train.csv` and contains the model comparisons and tuning workflow.

## Rebuild the splits

The checked-in splits came from `05_credit_card_default_train.csv` using seed
`42` and contain 3,497 training, 750 validation, and 750 test records. To rebuild
them, place the original CSV at `data/train.csv` and run
`python -m src.preprocess --input data/train.csv`. This removes duplicates and
writes stratified splits. The submission notebook leaves the test split reserved
for final evaluation.

Run the audit checks with `python -m unittest discover -s tests -v`.

## Report

[Read the Report](REPORT.md)
