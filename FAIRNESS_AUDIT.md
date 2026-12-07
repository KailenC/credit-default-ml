# Fairness audit

The project audits a fixed random forest on 750 validation records, including
166 actual defaults and 584 non-defaults. The model uses financial features.
The audit uses sex, education, marital status, age bands, and sex-by-age groups.
A predicted probability at or above 0.483365 flags a record as a likely default.

At that cutoff, the model caught 68.7% of actual defaults, missed 52 of them,
and incorrectly flagged 126 non-defaulters (21.6%). The largest eligible
group gap was **33.7 percentage points** in missed-default rates. The
comparison was between customers with sex code 2 aged 30–39 (12 of 27 actual
defaults missed) and customers with the same code under 30 (3 of 28 missed).

Run [the notebook](notebooks/model_improvement.ipynb) to reproduce the results.
The false-positive rate counts false flags among actual non-defaulters. The
false-negative rate counts missed cases among actual defaulters. A group
qualifies for gap comparisons with at least 30 records, including 10 defaults
and 10 non-defaults. Small groups stay visible in the rate table. The 95%
Wilson intervals describe each individual group rate.

These are exploratory validation results. The cutoff comes from an earlier
training experiment, and the test split remains reserved for final evaluation.
Subgroup counts, unverified demographic codes, and possible proxy effects
limit what the observed gaps can establish.

[Earlier calibration, reweighting, and policy details](https://github.com/KailenC/credit-default-ml/blob/f93d695c694ffdccffed6c35a55f11677a1529e7/FAIRNESS_AUDIT.md)
