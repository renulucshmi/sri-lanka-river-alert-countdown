"""Shared code for notebooks 04 and 05 and for the app, so they all calculate in the same way.

Main model:   Explainable Boosting Machine (EBM) -> chance of an alert within 12 hours
Second model: Random Survival Forest             -> how the chance grows over the next 48 hours
"""
import numpy as np
import pandas as pd

WARN = 12      # hours ahead

# +1: a higher value can never lower the risk.  -1: a higher value can never raise it.
DIRECTION = {"gap_to_alert": -1, "rise_1h": 1, "rise_3h": 1, "rise_6h": 1, "rise_12h": 1,
             "rain_3h": 1, "rain_12h": 1, "rain_24h": 1, "rain_72h": 1, "basin_rain_12h": 1}
FEATURES = list(DIRECTION)


class SmallForest:
    """A light copy of a trained Survival Forest, for the app.

    It keeps only what is needed to predict: the splits of each tree and the survival curve in each leaf.
    So the app does not need the scikit-survival package, which is hard to install on some computers.
    """

    def __init__(self, forest):
        self.unique_times_ = np.asarray(forest.unique_times_)
        self.trees = [(t.tree_.feature.copy(), t.tree_.threshold.copy(), t.tree_.children_left.copy(),
                       t.tree_.children_right.copy(), t.tree_.value[:, :, 1].astype(np.float32))
                      for t in forest.estimators_]

    def predict_survival_function(self, X, return_array=True):
        X = np.asarray(X, dtype=np.float32)
        rows = np.arange(len(X))
        total = np.zeros((len(X), len(self.unique_times_)))
        for feature, threshold, left, right, curve in self.trees:
            node = np.zeros(len(X), dtype=int)               # every row starts at the top of the tree
            while True:
                inside = left[node] != -1                    # rows that have not reached a leaf yet
                if not inside.any():
                    break
                go_left = X[rows, feature[node]] <= threshold[node]
                node = np.where(inside, np.where(go_left, left[node], right[node]), node)
            total += curve[node]
        return total / len(self.trees)                       # average of all trees


def table(X):
    """Make sure the columns are in the right order."""
    return X[FEATURES] if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=FEATURES)


def chance_by_hour(forest, X, hours):
    """Survival Forest: chance that the alert level is reached by each of these hours."""
    curves = forest.predict_survival_function(table(X), return_array=True)
    at = np.searchsorted(forest.unique_times_, hours, side="right") - 1
    return 1 - np.where(at < 0, 1.0, curves[:, np.maximum(at, 0)])


def one_chance(model, X):
    """Chance of an alert within 12 hours from any of the models."""
    if hasattr(model, "predict_survival_function"):
        return chance_by_hour(model, X, np.array([WARN]))[:, 0]
    return model.predict_proba(table(X))[:, 1]


def hours_if_alert(forest, X):
    """If an alert does come within 48 hours, about how many hours are left?
    This is the hour when half of the 48-hour chance has been used up."""
    hours = np.arange(1, 49)
    c = chance_by_hour(forest, X, hours)
    return hours[np.argmax(c >= c[:, [-1]] / 2, axis=1)]


def pushes(ebm, X):
    """EBM: how much each feature pushes this row's score (log-odds). Pushes + intercept = the score."""
    order = [ebm.term_names_.index(f) for f in FEATURES]
    return np.asarray(ebm.eval_terms(table(X)))[:, order]
