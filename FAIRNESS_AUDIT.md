# Fairness audit

The audit evaluates a financial-only random forest on 750 validation records
(166 defaults and 584 non-defaults). It uses the earlier training-selected
cutoff of approximately 0.483365. The notebook's model comparison uses a common
0.50 cutoff for threshold-based metrics, so the comparison table and audit can
report different recall values for the same model.

At the audit cutoff, the model caught **68.7%** of defaults and wrongly flagged
**21.6%** of non-defaulters (126 of 584). The largest eligible gap was **33.7
percentage points** in missed-default rates. The model missed 12 of 27 defaults
among customers with sex code 2 aged 30–39, versus 3 of 28 among customers with
the same code under 30.

Run [the submission notebook](notebooks/model_improvement.ipynb) to reproduce
the audit by sex, education, marital status, age band, and sex-by-age group.
Gap comparisons require at least 30 records per group, including 10 defaults
and 10 non-defaults. Smaller groups still appear in the table. The 95% Wilson
intervals describe individual group rates.

These are exploratory validation results. Subgroup counts, unverified
demographic codes, and possible proxy effects limit their interpretation. The
test split remains reserved for final evaluation.

[Earlier calibration, reweighting, and policy details](https://github.com/KailenC/credit-default-ml/blob/f93d695c694ffdccffed6c35a55f11677a1529e7/FAIRNESS_AUDIT.md)
