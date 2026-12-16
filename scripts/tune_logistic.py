from pathlib import Path
import time

import joblib
import mlflow
import numpy as np
import pandas as pd

from amazon_review_sentiment.train import (
    build_models,
    compute_metrics
)

from amazon_review_sentiment.preprocess import combine_text


def main():

    df = pd.read_parquet(
        "data/samples/reviews.parquet"
    )

    df["text"] = [
        combine_text(h, b)
        for h, b in zip(
            df["review_headline"],
            df["review_body"]
        )
    ]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]

    X_train = train_df["text"]
    y_train = train_df["label"]

    X_val = val_df["text"]
    y_val = val_df["label"]

    settings = [
        (0.5, "balanced"),
        (1.0, "balanced"),
        (2.0, "balanced"),
        (5.0, "balanced"),
        (1.0, None)
    ]

    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(
        "amazon-review-sentiment-tuning"
    )

    results = []
    best_model = None
    best_score = -1

    for C, weight in settings:

        model = build_models()["logistic_regression"]

        model.set_params(
            tfidf__dtype=np.float64,
            classifier__C=C,
            classifier__class_weight=weight
        )

        run_name = f"C={C}_weight={weight}"

        with mlflow.start_run(run_name=run_name):

            start = time.perf_counter()

            model.fit(X_train, y_train)

            fit_seconds = time.perf_counter() - start

            predictions = model.predict(X_val)
            probabilities = model.predict_proba(X_val)

            metrics = compute_metrics(
                y_val,
                predictions,
                probabilities
            )

            mlflow.log_params({
                "model": "logistic_regression",
                "C": C,
                "class_weight": str(weight),
                "n_train": len(y_train),
                "n_validation": len(y_val)
            })

            mlflow.log_metrics(metrics)
            mlflow.log_metric("fit_seconds", fit_seconds)

            results.append({
                "C": C,
                "class_weight": str(weight),
                **metrics,
                "fit_seconds": fit_seconds
            })

            if metrics["macro_f1"] > best_score:
                best_score = metrics["macro_f1"]
                best_model = model

            print(
                f"C={C}, weight={weight}, "
                f"Macro F1={metrics['macro_f1']:.4f}",
                flush=True
            )

    results_df = pd.DataFrame(results).sort_values(
        "macro_f1",
        ascending=False
    )

    Path("reports").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    results_df.to_csv(
        "reports/logistic_tuning.csv",
        index=False
    )

    joblib.dump(
        best_model,
        "models/logistic_regression_tuned.joblib"
    )

    print("\nHyperparameter tuning results:")
    print(results_df.round(4).to_string(index=False))

    print("\nBest configuration:")
    print(results_df.iloc[0])


if __name__ == "__main__":
    main()
