"""Trains and explains the electricity theft model.

    python -m fraud_balance.Fraud_Detection
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path(__file__).resolve().parent.parent / "data" / "households.csv"
NUMERIC = [
    "voltage_v", "current_a", "active_power_kw", "reactive_power_kvar", "load_demand_kwh",
    "occupancy_level", "deviation_neighborhood_ratio", "load_spike_flag", "zero_consumption_flag",
]
CATEGORICAL = ["household_type", "appliance_usage_category"]
FEATURES = NUMERIC + CATEGORICAL
LABELS = {
    "current_a": "Current drawn", "active_power_kw": "Peak power", "reactive_power_kvar": "Reactive power",
    "load_demand_kwh": "Metered energy per day", "occupancy_level": "People in the home",
    "deviation_neighborhood_ratio": "Use compared with similar homes", "voltage_v": "Voltage",
    "load_spike_flag": "Sudden spike", "zero_consumption_flag": "Almost no metered use",
    "household_type": "Type of home", "appliance_usage_category": "Appliance use",
}


def build_model():
    return make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL), remainder="passthrough"
        ),
        RandomForestClassifier(
            n_estimators=200, min_samples_leaf=8, class_weight="balanced_subsample",
            random_state=42, n_jobs=1,
        ),
    )


def best_threshold(actual, probability):
    """The cut-off with the best balance of precision and recall (F1)."""
    options = np.arange(0.1, 0.9, 0.02)
    return float(options[np.argmax([f1_score(actual, probability >= t) for t in options])])


class FraudModel:
    """Trains in a few seconds, so it is never saved. Saved scikit-learn models
    often stop loading when the library is upgraded."""

    def __init__(self, data):
        x, y = data[FEATURES], data["fraudulent"]
        x_rest, x_test, y_rest, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
        x_train, x_check, y_train, y_check = train_test_split(
            x_rest, y_rest, test_size=0.2, stratify=y_rest, random_state=42)
        self.model = build_model().fit(x_train, y_train)
        # Chosen on separate homes, so the test score stays honest.
        self.threshold = best_threshold(y_check, self.model.predict_proba(x_check)[:, 1])

        probability = self.model.predict_proba(x_test)[:, 1]
        flagged = probability >= self.threshold
        self.metrics = {
            "roc_auc": roc_auc_score(y_test, probability),
            "pr_auc": average_precision_score(y_test, probability),
            "precision": precision_score(y_test, flagged),
            "recall": recall_score(y_test, flagged),
            "f1": f1_score(y_test, flagged),
            "theft_rate": float(y_test.mean()),
        }
        honest = data[data["fraudulent"] == 0]
        self.typical = {**honest[NUMERIC].median(), **honest[CATEGORICAL].mode().iloc[0]}

    def check(self, reading):
        """Probability of theft, and which readings raised it the most."""
        row = pd.DataFrame([{**self.typical, **reading}])[FEATURES]
        # The same reading again, with one value at a time made typical.
        trials = pd.concat([row] * (len(FEATURES) + 1), ignore_index=True)
        for index, name in enumerate(FEATURES, start=1):
            trials.loc[index, name] = self.typical[name]
        scores = self.model.predict_proba(trials)[:, 1]
        effects = sorted(zip(FEATURES, scores[0] - scores[1:]), key=lambda item: -item[1])
        return {
            "probability": round(float(scores[0]), 3),
            "flagged": bool(scores[0] >= self.threshold),
            "threshold": round(self.threshold, 2),
            "reasons": [
                {"feature": LABELS[name], "effect": round(float(effect), 3)}
                for name, effect in effects[:3] if effect > 0.02
            ],
        }


@lru_cache(maxsize=1)
def get_model():
    return FraudModel(pd.read_csv(DATA))


if __name__ == "__main__":
    model = get_model()
    print({name: round(float(value), 3) for name, value in model.metrics.items()}, "threshold", round(model.threshold, 2))
