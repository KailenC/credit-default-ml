"""Fixed random-forest baseline for the validation audit."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.config import SEED
from src.preprocess import build_preprocessor

# Reuse the previously reported cutoff for this baseline.
DEFAULT_CUTOFF = 0.4833645477624719


def build_model():
    return Pipeline([
        ('preprocess', build_preprocessor()),
        ('model', RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            class_weight='balanced',
            random_state=SEED,
            n_jobs=1,
        )),
    ])
