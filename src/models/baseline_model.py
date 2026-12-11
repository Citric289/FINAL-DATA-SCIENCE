import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class BaselineModel(BaseEstimator, ClassifierMixin):
    """The baseline model: says they'll leave if they called support `cutoff` or more times.

    predict_proba gives the churn rate from training on each side of the rule,
    just so I can put this thing on the ROC plot too.
    """

    def __init__(self, cutoff: int = 5):
        self.cutoff = cutoff

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaselineModel":
        """Figure out how often people leave on each side of the rule."""
        lots_of_calls = (X["Support Calls"] >= self.cutoff).to_numpy()
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.p_lots_, self.p_few_ = y[lots_of_calls].mean(), y[~lots_of_calls].mean()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Chance of [staying, leaving] for each person."""
        lots_of_calls = (X["Support Calls"] >= self.cutoff).to_numpy()
        p_leave = np.where(lots_of_calls, self.p_lots_, self.p_few_)
        return np.column_stack([1 - p_leave, p_leave])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """1 if they called support enough times, otherwise 0."""
        return (X["Support Calls"] >= self.cutoff).astype(int).to_numpy()


def train_baseline_model(X_train: pd.DataFrame, y_train: pd.Series) -> BaselineModel:
    """Train the baseline model."""
    return BaselineModel().fit(X_train, y_train)
