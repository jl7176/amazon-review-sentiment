from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

from amazon_review_sentiment.preprocess import combine_text


def metrics_from_cm(cm):

    tp = np.diagonal(cm, axis1=-2, axis2=-1)

    actual = cm.sum(axis=-1)
    predicted = cm.sum(axis=-2)

    accuracy = tp.sum(axis=-1) / cm.sum(axis=(-2, -1))

    recalls = np.divide(
        tp,
        actual,
        out=np.zeros_like(tp, dtype=float),
        where=actual != 0
    )

    balanced_accuracy = recalls.mean(axis=-1)

    f1 = np.divide(
        2 * tp,
        actual + predicted,
        out=np.zeros_like(tp, dtype=float),
        where=(actual + predicted) != 0
    )

    macro_f1 = f1.mean(axis=-1)

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1
    }


def main():

    REPORT_DIR = Path("reports")
    FIGURE_DIR = REPORT_DIR / "figures"

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(
        "data/samples/reviews.parquet",
        filters=[("split", "=", "test")]
    )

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

    y = df["label"].to_numpy(dtype=int)

    predictions = model.predict(texts)

    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1, 2]
    )

    n = cm.sum()

    rng = np.random.default_rng(42)

    n_bootstrap = 2000

    bootstrap_cm = rng.multinomial(
        n,
        cm.ravel() / n,
        size=n_bootstrap
    ).reshape(-1, 3, 3)

    point_estimates = metrics_from_cm(cm)

    bootstrap_metrics = metrics_from_cm(
        bootstrap_cm
    )

    results = []

    for metric, values in bootstrap_metrics.items():

        lower, upper = np.percentile(
            values,
            [2.5, 97.5]
        )

        results.append({
            "metric": metric,
            "point_estimate": float(
                point_estimates[metric]
            ),
            "bootstrap_mean": values.mean(),
            "standard_error": values.std(ddof=1),
            "ci_lower": lower,
            "ci_upper": upper,
            "n_bootstrap": n_bootstrap
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "bootstrap_confidence_intervals.csv",
        index=False
    )

    pd.DataFrame(bootstrap_metrics).to_csv(
        REPORT_DIR / "bootstrap_distribution.csv",
        index=False
    )

    values = bootstrap_metrics["macro_f1"]

    lower, upper = np.percentile(
        values,
        [2.5, 97.5]
    )

    plt.figure(figsize=(9, 5))

    plt.hist(
        values,
        bins=35,
        color="steelblue",
        edgecolor="white"
    )

    plt.axvline(
        point_estimates["macro_f1"],
        color="black",
        linestyle="--",
        label="Point estimate"
    )

    plt.axvline(
        lower,
        color="red",
        linestyle="--",
        label="95% CI"
    )

    plt.axvline(
        upper,
        color="red",
        linestyle="--"
    )

    plt.xlabel("Bootstrap Macro F1")
    plt.ylabel("Frequency")
    plt.title("Bootstrap Distribution of Test Macro F1")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "bootstrap_macro_f1.png",
        dpi=150
    )

    plt.close()

    print("\nConfusion matrix:")
    print(cm)

    print("\nBootstrap confidence intervals:")
    print(results_df.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
