"""Select tree parameters on the chronological validation period."""
from argparse import ArgumentParser
from itertools import product

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from decision_tree import combined_training, save_tree
from load_data import ROOT, add_data_arguments
from preprocess import FEATURES, prepare_splits


def tune_tree(splits, summary):
    train, validation = splits["train"], splits["validation"]
    results = []
    for depth, leaf in product([3, 5, 8, 12], [20, 100, 300]):
        params = {"max_depth": depth, "min_samples_leaf": leaf, "class_weight": "balanced", "random_state": 42}
        model = DecisionTreeClassifier(**params)
        model.fit(train[FEATURES], train.label)
        score = f1_score(validation.label, model.predict(validation[FEATURES]), labels=[0, 1, 2],
                         average="macro", zero_division=0)
        results.append({"max_depth": depth, "min_samples_leaf": leaf, "validation_macro_f1": score})
    table = pd.DataFrame(results).sort_values(
        ["validation_macro_f1", "max_depth", "min_samples_leaf"], ascending=[False, True, False]
    ).reset_index(drop=True)
    table.to_csv(ROOT / "result_csv" / "tuning_results.csv", index=False)
    best = table.iloc[0]
    params = {"max_depth": int(best.max_depth), "min_samples_leaf": int(best.min_samples_leaf),
              "class_weight": "balanced", "random_state": 42}
    final = DecisionTreeClassifier(**params)
    full_train = combined_training(splits)
    final.fit(full_train[FEATURES], full_train.label)
    save_tree(final, "tuned_tree", params, summary)
    return params


if __name__ == "__main__":
    parser = ArgumentParser()
    add_data_arguments(parser)
    splits, summary = prepare_splits(parser.parse_args())
    print(tune_tree(splits, summary))
