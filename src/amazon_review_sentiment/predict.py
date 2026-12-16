import argparse
import json

import joblib

from amazon_review_sentiment.preprocess import combine_text

LABELS = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


def predict_sentiment(model, headline, body):

    text = combine_text(headline, body)

    if not text:
        raise ValueError("Review text is empty")

    prediction = model.predict([text])[0]

    probabilities = model.predict_proba([text])[0]

    return {
        "sentiment": LABELS[int(prediction)],
        "probabilities": {
            LABELS[int(label)]: float(prob)
            for label, prob in zip(model.classes_, probabilities)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--headline", default="")

    parser.add_argument("--body", required=True)

    parser.add_argument("--model", default="models/logistic_regression_tuned.joblib")

    args = parser.parse_args()

    model = joblib.load(args.model)

    result = predict_sentiment(model, args.headline, args.body)

    print(json.dumps(result, indent=2))
