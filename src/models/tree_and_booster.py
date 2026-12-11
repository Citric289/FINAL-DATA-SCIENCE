"""The tree, the booster, and writing the file I send to Kaggle."""
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

from src.helpers.odds_and_ends import LUCKY_NUMBER


def train_tree(X_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:
    """Train a tree that isn't allowed to get too deep."""
    model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=LUCKY_NUMBER)
    return model.fit(X_train, y_train)


def train_booster(X_train: pd.DataFrame, y_train: pd.Series) -> GradientBoostingClassifier:
    """Train the booster (did best on the Kaggle leaderboard)."""
    model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.3,
                                       max_depth=3, random_state=LUCKY_NUMBER)
    return model.fit(X_train, y_train)


def write_submission_file(model, X_train: pd.DataFrame, y_train: pd.Series,
                          X_check: pd.DataFrame, y_check: pd.Series,
                          X_test: pd.DataFrame, ids: pd.Series, file_path: str) -> None:
    """Retrain a fresh copy of the model on ALL my labeled data (train + check),
    guess the churn chance for the test people, and save the csv for Kaggle."""
    final = clone(model).fit(pd.concat([X_train, X_check]), pd.concat([y_train, y_check]))
    probs = final.predict_proba(X_test)[:, 1]
    pd.DataFrame({"CustomerID": ids, "Churn": probs}).to_csv(file_path, index=False)
