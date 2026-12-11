import pandas as pd
from sklearn.model_selection import train_test_split

from src.helpers.odds_and_ends import LUCKY_NUMBER


def split_it(X: pd.DataFrame, y: pd.Series, check_size: float = 0.3):
    """Split 70% for training and 30% for checking my work (same churn mix in both).

    Gives back X_train, X_check, y_train, y_check.
    """
    return train_test_split(X, y, test_size=check_size, random_state=LUCKY_NUMBER, stratify=y)
