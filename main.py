from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # just save the plots, don't pop up windows
import matplotlib.pyplot as plt  # noqa: E402

from src.data_stuff.grab_data import grab_csv, stash_csv
from src.data_stuff.split_it import split_it
from src.data_stuff.tidy_data import patch_holes, tidy_up
from src.features.make_features import make_features
from src.helpers.odds_and_ends import LUCKY_NUMBER, pick_lucky_number
from src.models.baseline_model import train_baseline_model
from src.models.neighbors import train_neighbors, try_ks
from src.models.tree_and_booster import train_booster, train_tree, write_submission_file
from src.plots.first_look import plot_first_look
from src.plots.scoreboard import (
    add_roc_squiggle,
    plot_oops_charts,
    plot_picking_k,
    plot_who_did_best,
    save_roc_squiggles,
)

OUTPUT_FOLDER = Path("pics_and_scores")
SPLITS_FOLDER = Path("data/my_splits")


def main() -> None:
    pick_lucky_number(LUCKY_NUMBER)
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    print("---Grabbing the data...")
    raw_train = grab_csv("data/kaggle_stuff/train.csv")
    raw_test = grab_csv("data/kaggle_stuff/test.csv")
    print(f"Train is {raw_train.shape}, test is {raw_test.shape}")

    print("---Tidying up...")
    tidy_train = tidy_up(raw_train)
    tidy_test = tidy_up(raw_test)

    print("---Taking a first look (plots)...")
    plot_first_look(tidy_train, OUTPUT_FOLDER / "first_look_churn.png")

    print("---Making features and splitting 70/30...")
    X, y = make_features(tidy_train), tidy_train["Churn"]
    X_test = make_features(tidy_test)
    X_train, X_check, y_train, y_check = split_it(X, y)
    X_train, X_check, X_test = patch_holes(X_train, X_check, X_test)
    stash_csv(X_train.assign(Churn=y_train), SPLITS_FOLDER / "my_train_chunk.csv")
    stash_csv(X_check.assign(Churn=y_check), SPLITS_FOLDER / "my_checking_chunk.csv")

    print("---Figuring out the best k for nearest neighbors...")
    k_scores = try_ks(X_train, y_train, X_check, y_check)
    best_k = max(k_scores, key=k_scores.get)
    plot_picking_k(k_scores, OUTPUT_FOLDER / "picking_k.png")
    print(f"Best k = {best_k} (AUC {k_scores[best_k]:.4f})")

    print("---Training the models...")
    models = {
        "Baseline": train_baseline_model(X_train, y_train),
        f"{best_k} Neighbors": train_neighbors(X_train, y_train, best_k),
        "Tree": train_tree(X_train, y_train),
        "Booster": train_booster(X_train, y_train),
    }

    print("---Seeing how they did on the checking data...")
    guesses = {name: m.predict(X_check) for name, m in models.items()}
    probs = {name: m.predict_proba(X_check)[:, 1] for name, m in models.items()}

    plot_oops_charts(y_check, guesses, OUTPUT_FOLDER)
    table = plot_who_did_best(y_check, guesses, probs, OUTPUT_FOLDER)
    print(table.to_string())

    plt.figure()
    for name in models:
        add_roc_squiggle(y_check, probs[name], name)
    save_roc_squiggles(OUTPUT_FOLDER / "roc_squiggles.png")

    winner = table["auc"].idxmax()
    print(f"---Writing the Kaggle file (winner: {winner})...")
    write_submission_file(models[winner], X_train, y_train, X_check, y_check, X_test,
                          raw_test["CustomerID"], OUTPUT_FOLDER / "submission.csv")

    print("All done!")


if __name__ == "__main__":
    main()
