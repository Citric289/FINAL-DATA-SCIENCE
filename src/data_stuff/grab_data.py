from pathlib import Path

import pandas as pd


def grab_csv(file_path: str) -> pd.DataFrame:
    """Read a csv file."""
    return pd.read_csv(file_path)


def stash_csv(df: pd.DataFrame, file_path: str) -> None:
    """Save a dataframe as a csv (makes the folder if it isn't there yet)."""
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False)


if __name__ == "__main__":
    df = grab_csv("data/kaggle_stuff/train.csv")
    print(df.head())
