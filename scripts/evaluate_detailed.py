from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import classification_report

from amazon_review_sentiment.preprocess import combine_text
from amazon_review_sentiment.train import compute_metrics


def main():

    REPORT_DIR = Path("reports")
    REPORT_DIR.mkdir(exist_ok=True)

    df = pd.read_parquet(
        "data/samples/reviews.parquet",
        filters=[("split", "=", "test")]
    ).reset_index(drop=True)

    texts = [
        combine_text(h, b)
        for h, b in zip(
            df["review_headline"],
            df["review_body"]
        )
    ]

    model = joblib.load(
        "models/logistic_regression_tuned.joblib"
    )

    assert list(model.classes_) == [0, 1, 2]

    y = df["label"].to_numpy(dtype=int)

    predictions = model.predict(texts)
    probabilities = model.predict_proba(texts)

    # Per-class performance
    report = classification_report(
        y,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            "Negative",
            "Neutral",
            "Positive"
        ],
        output_dict=True,
        zero_division=0
    )

    class_results = pd.DataFrame(report).T.loc[
        ["Negative", "Neutral", "Positive"]
    ]

    class_results.index.name = "sentiment"

    class_results.to_csv(
        REPORT_DIR / "test_class_performance.csv"
    )

    print("\nPer-class performance:")
    print(class_results.round(4))

    # Category-level performance
    results = []

    for category in sorted(
        df["product_category"].unique()
    ):

        mask = (
            df["product_category"] == category
        ).to_numpy(dtype=bool)

        if set(y[mask]) != {0, 1, 2}:
            raise ValueError(
                f"Missing sentiment class in {category}"
            )

        metrics = compute_metrics(
            y[mask],
            predictions[mask],
            probabilities[mask]
        )

        results.append({
            "product_category": category,
            "n_reviews": int(mask.sum()),
            **metrics
        })

    category_results = pd.DataFrame(results)

    category_results = category_results.sort_values(
        "macro_f1",
        ascending=False
    )

    category_results.to_csv(
        REPORT_DIR / "test_category_performance.csv",
        index=False
    )

    print("\nCategory-level performance:")
    print(
        category_results.round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
