# Who's Gonna Leave? (Customer Churn)

This is my final project for the Kaggle contest where you guess how likely each customer is to quit. I would describe it as me trying four different ways to answer the same question and seeing which one is least wrong. I tried a baseline model, nearest neighbors, a tree, and a booster, and I checked all of them against data I held back.

## Where stuff is

```
.
├── main.py                  # run this and it does everything
├── requirements.txt         # what you need to install
├── data/
│   ├── my_splits/           # the train/checking chunks main.py saves
│   └── kaggle_stuff/        # train.csv, test.csv, sample_submission.csv from Kaggle
├── notebooks/
│   └── messing_around.ipynb # where I poked at things first, not part of the real pipeline
├── pics_and_scores/         # plots, the scores table, and the file I sent to Kaggle
└── src/
    ├── data_stuff/
    │   ├── grab_data.py     # read and save csv files
    │   ├── tidy_data.py     # cleaning, date columns, filling blanks
    │   └── split_it.py      # 70/30 split
    ├── features/
    │   └── make_features.py # picks columns and turns words into numbers
    ├── models/
    │   ├── baseline_model.py    # the "know nothing" rule
    │   ├── neighbors.py         # nearest neighbors + trying different k's
    │   └── tree_and_booster.py  # the tree, the booster, and the Kaggle file
    ├── helpers/
    │   └── odds_and_ends.py # the lucky number (123)
    └── plots/
        ├── first_look.py    # first plot I made of the data
        └── scoreboard.py    # scores, oops charts, ROC lines
```

main.py pulls in everything from src/ and runs it in order, telling you what it's doing. The notebook isn't used by it.

## How to run it

I used Python 3.14. From the project folder:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Give it a few minutes, nearest neighbors and the booster are the slow parts. Plots get saved into pics_and_scores/ instead of popping up. The lucky number is 123 so you get the same results I did.

## What I did

I started by cleaning. "none" in Support Calls turns into 0, and I worked out how many days late each payment was (days_late) and which day of the year the due and paid dates fell on (due_day, paid_day). I dropped Customer Status because it basically gives away the answer, and using it felt like cheating.

The features I kept are Age, Tenure, Usage Frequency, Support Calls, Total Spend, Last Interaction, the three date columns, and Gender and Contract Length turned into 0/1 columns. Blanks get filled with medians from the training chunk only, so nothing leaks over from the checking data. Then I split 70% for training and 30% for checking, with the same churn mix in both.

For the models, the baseline says someone will leave if they called support 5 or more times. That's it. Nearest neighbors gets scaled features, and I tried k from 1 to 201 and kept the best AUC (scored on 20,000 checking rows so it doesn't take forever). The tree uses max_depth=8 and min_samples_leaf=50. The booster has 100 trees, a learning rate of 0.3, and depth 3.

However, the Kaggle file doesn't come from the models as they were trained. Whichever model has the best AUC gets retrained on train + checking, and that one guesses the churn chance for test.csv.

## How they did

Look at pics_and_scores/scores.csv for the real numbers from the latest run. I'd rather not copy them here and have them go out of date.

## What's in pics_and_scores/

- oops_<model>.png: where each model got things wrong
- scores.csv and who_did_best.png: accuracy, precision, recall, specificity, F1, AUC
- roc_squiggles.png: all the models' ROC lines together
- picking_k.png: AUC for each k
- first_look_churn.png: how often people leave by contract length and support calls
- submission.csv: the file for Kaggle
