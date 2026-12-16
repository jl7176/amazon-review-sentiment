from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import f1_score

from amazon_review_sentiment.preprocess import combine_text


def main():

    REPORT_DIR = Path("reports")
    FIGURE_DIR = REPORT_DIR / "figures"

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(
        "data/samples/reviews.parquet",
        filters=[("split", "in", ["train", "validation"])]
    )

    df["text"] = [
        combine_text(h, b)
        for h, b in zip(
            df["review_headline"],
            df["review_body"]
        )
    ]

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"]

    X_val = val_df["text"]
    y_val = val_df["label"]

    selected_model = joblib.load(
        "models/logistic_regression_tuned.joblib"
    )

    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(train_df))

    results = []

    for fraction in fractions:

        n_train = int(len(train_df) * fraction)

        subset = train_df.iloc[
            np.sort(indices[:n_train])
        ]

        X_train = subset["text"]
        y_train = subset["label"]

        assert set(y_train.unique()) == {0, 1, 2}

        model = clone(selected_model)

        start = time.perf_counter()

        model.fit(X_train, y_train)

        fit_seconds = time.perf_counter() - start

        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)

        train_f1 = f1_score(
            y_train,
            train_predictions,
            average="macro",
            zero_division=0
        )

        val_f1 = f1_score(
            y_val,
            val_predictions,
            average="macro",
            zero_division=0
        )

        results.append({
            "train_fraction": fraction,
            "n_train": n_train,
            "train_macro_f1": train_f1,
            "validation_macro_f1": val_f1,
            "fit_seconds": fit_seconds
        })

        print(
            f"Fraction={fraction:.0%}, "
            f"N={n_train}, "
            f"Train F1={train_f1:.4f}, "
            f"Validation F1={val_f1:.4f}",
            flush=True
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "learning_curve.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        results_df["n_train"],
        results_df["train_macro_f1"],
        marker="o",
        label="Training Macro F1"
    )

    plt.plot(
        results_df["n_train"],
        results_df["validation_macro_f1"],
        marker="o",
        label="Validation Macro F1"
    )

    plt.xlabel("Number of Training Reviews")
    plt.ylabel("Macro F1")
    plt.title("Learning Curve of Tuned Logistic Regression")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "learning_curve.png",
        dpi=150
    )

    plt.close()

    print("\nLearning curve results:")
    print(results_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
