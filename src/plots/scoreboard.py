"""Scores, mistake charts, ROC squiggles, and the plot for picking k."""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)


def plot_oops_charts(y_true: pd.Series, guesses: dict, out_dir: Path) -> None:
    """One "where did it get things wrong" chart per model. `guesses` is {model name: its guesses}."""
    for name, guess in guesses.items():
        ConfusionMatrixDisplay.from_predictions(y_true, guess)
        plt.title(f"Where it messed up: {name}")
        slug = re.sub(r"\W+", "_", name).strip("_").lower()
        plt.savefig(out_dir / f"oops_{slug}.png", dpi=150, bbox_inches="tight")
        plt.close()


def plot_who_did_best(y_true: pd.Series, guesses: dict, probs: dict,
                      out_dir: Path) -> pd.DataFrame:
    """Score every model (accuracy, precision, recall, specificity, F1, AUC),
    save the scores as a csv plus a bar chart, and hand back the table."""
    rows = {}
    for name, guess in guesses.items():
        tn, fp, fn, tp = confusion_matrix(y_true, guess).ravel()
        rows[name] = {"accuracy": accuracy_score(y_true, guess),
                      "precision": precision_score(y_true, guess),
                      "recall": recall_score(y_true, guess),
                      "specificity": tn / (tn + fp),
                      "f1": f1_score(y_true, guess),
                      "auc": roc_auc_score(y_true, probs[name])}
    table = pd.DataFrame(rows).T.round(4)
    table.to_csv(out_dir / "scores.csv")
    table.T.plot.bar(figsize=(10, 5), title="How each model did on the checking data")
    plt.ylabel("Score")
    plt.xticks(rotation=0)
    plt.savefig(out_dir / "who_did_best.png", dpi=150, bbox_inches="tight")
    plt.close()
    return table


def add_roc_squiggle(y_true: pd.Series, prob, label: str) -> float:
    """Add one model's ROC line to the plot I'm working on (AUC goes in the label). Gives back the AUC."""
    fpr, tpr, _ = roc_curve(y_true, prob)
    auc = roc_auc_score(y_true, prob)
    plt.plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})")
    return auc


def save_roc_squiggles(path: Path) -> None:
    """Add the diagonal line, labels and legend to the ROC plot, then save it."""
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves on the checking data")
    plt.legend()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_picking_k(scores: dict, out_path: Path) -> None:
    """Plot AUC for each k so I can see which one wins."""
    plt.figure()
    plt.plot(list(scores), list(scores.values()), marker="o")
    plt.xlabel("k")
    plt.ylabel("AUC on the checking data")
    plt.title("Nearest neighbors: which k is best?")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
