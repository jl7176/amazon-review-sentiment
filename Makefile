.PHONY: setup download ingest eda sample train tune evaluate test lint format mlflow pipeline

export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)
export MPLBACKEND := Agg

MODEL ?= logistic_regression_tuned

setup:
	uv sync --locked

download:
	bash scripts/download_data.sh

ingest:
	uv run --locked python -m amazon_review_sentiment.ingest

eda:
	uv run --locked python -m amazon_review_sentiment.eda

sample:
	uv run --locked python -m amazon_review_sentiment.sample

train:
	uv run --locked python -m amazon_review_sentiment.train

tune:
	uv run --locked python scripts/tune_logistic.py

evaluate:
	uv run --locked python -m amazon_review_sentiment.evaluate --model $(MODEL)

test:
	uv run --locked pytest tests/ -v --cov=src/amazon_review_sentiment --cov-report=term-missing --cov-report=xml

lint:
	uv run --locked ruff check .

format:
	uv run --locked ruff format .

mlflow:
	uv run --locked mlflow ui --backend-store-uri sqlite:///mlflow.db

pipeline:
	bash scripts/run_pipeline.sh
