from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_first_look(df: pd.DataFrame, file_path: str) -> None:
    """Bar charts of how often people leave, by contract length and by support calls."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df.groupby("Contract Length")["Churn"].mean().plot.bar(
        ax=axes[0], title="How often people leave, by contract length")
    df.groupby("Support Calls")["Churn"].mean().plot.bar(
        ax=axes[1], title="How often people leave, by support calls")
    for ax in axes:
        ax.set_ylabel("Churn rate")
    fig.tight_layout()
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    from src.data_stuff.grab_data import grab_csv
    from src.data_stuff.tidy_data import tidy_up

    plot_first_look(tidy_up(grab_csv("data/kaggle_stuff/train.csv")),
                    "pics_and_scores/first_look_churn.png")
