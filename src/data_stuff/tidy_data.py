import pandas as pd

from src.data_stuff.grab_data import grab_csv


def tidy_up(df: pd.DataFrame) -> pd.DataFrame:
    """Clean up the train or test data and add the date columns.

    - "none" support calls become 0
    - days_late: how many days between the due date and when they paid
    - paid_day / due_day: which day of the year each date falls on
    - drop "Customer Status" since it basically gives away the answer
    Nothing here depends on other rows so it's fine to do before splitting.
    """
    df = df.copy()
    df["Support Calls"] = pd.to_numeric(df["Support Calls"].replace("none", 0))
    due = pd.to_datetime("2024-" + df["Last Due Date"])
    paid = pd.to_datetime("2024-" + df["Last Payment Date"])
    df["days_late"] = (paid - due).dt.days
    df["paid_day"] = paid.dt.dayofyear
    df["due_day"] = due.dt.dayofyear
    return df.drop(columns=["Customer Status"], errors="ignore")


def patch_holes(X_train: pd.DataFrame, *others: pd.DataFrame) -> list[pd.DataFrame]:
    """Fill blanks with the median from the training data only, so nothing sneaks in from the other sets."""
    medians = X_train.median()
    return [d.fillna(medians) for d in (X_train, *others)]


if __name__ == "__main__":
    print(tidy_up(grab_csv("data/kaggle_stuff/train.csv")).head())
