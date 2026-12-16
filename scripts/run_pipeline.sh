#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

export MPLBACKEND=Agg
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p reports

echo "Step 1: Exploratory data analysis"

uv run --locked python \
    -m amazon_review_sentiment.eda

echo "Step 2: Generate sample and temporal split"

uv run --locked python \
    -m amazon_review_sentiment.sample

echo "Step 3: Train classical models"

uv run --locked python \
    -m amazon_review_sentiment.train

echo "Step 4: Hyperparameter tuning"

uv run --locked python \
    scripts/tune_logistic.py

echo "Step 5: Evaluate selected model"

uv run --locked python \
    -m amazon_review_sentiment.evaluate \
    --model logistic_regression_tuned

uv run --locked python \
    scripts/evaluate_detailed.py

echo "Step 6: Statistical analysis"

uv run --locked python \
    scripts/learning_curve.py

uv run --locked python \
    scripts/bootstrap_evaluation.py

echo "Step 7: Run automated tests"

uv run --locked pytest tests/ -v \
    --cov=src/amazon_review_sentiment \
    --cov-report=term-missing \
    --cov-report=xml \
    | tee reports/test_results.txt

echo "***** Pipeline completed *****"
