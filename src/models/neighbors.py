import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler

from src.helpers.odds_and_ends import LUCKY_NUMBER

KS_TO_TRY = (1, 5, 11, 21, 31, 51, 75, 101, 151, 201)


def train_neighbors(X_train: pd.DataFrame, y_train: pd.Series, k: int) -> Pipeline:
    """Train the nearest-neighbors model. Scale everything first or the big numbers win."""
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    return model.fit(X_train, y_train)


def try_ks(X_train: pd.DataFrame, y_train: pd.Series,
           X_check: pd.DataFrame, y_check: pd.Series,
           ks=KS_TO_TRY, how_many: int = 20000) -> dict:
    """Try a bunch of k values and give back {k: AUC on the checking data}.

    This is slow so each k only gets scored on a random chunk of `how_many` rows
    from the checking data. The model I end up picking still gets scored on all of it.
    """
    chunk = X_check.sample(n=min(how_many, len(X_check)), random_state=LUCKY_NUMBER).index
    scores = {}
    for k in ks:
        probs = train_neighbors(X_train, y_train, k).predict_proba(X_check.loc[chunk])[:, 1]
        scores[k] = roc_auc_score(y_check.loc[chunk], probs)
    return scores
