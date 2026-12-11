"""Pick the columns the models get to see and turn the word columns into numbers."""
import pandas as pd

NUMBER_COLS = ["Age", "Tenure", "Usage Frequency", "Support Calls", "Total Spend",
               "Last Interaction", "days_late", "paid_day", "due_day"]
WORD_COLS = ["Gender", "Contract Length"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Give back just the columns the models use.

    I skipped "Subscription Type" and the raw "Payment Delay" (see the readme).
    """
    return pd.get_dummies(df[NUMBER_COLS + WORD_COLS], columns=WORD_COLS, dtype=float)
