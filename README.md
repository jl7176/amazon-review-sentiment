# Amazon Review Sentiment Classification

[![Python CI](https://github.com/jl7176/amazon-review-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/jl7176/amazon-review-sentiment/actions/workflows/ci.yml)

**Columbia University — STAT 5293 Final Project**

**Option 2: End-to-End Machine Learning Pipeline**

## 1. Project Overview

This project develops an end-to-end machine learning pipeline
for multi-class sentiment classification of Amazon customer reviews.

The pipeline integrates large-scale data engineering, exploratory
data analysis, deterministic sampling, temporal data splitting,
text preprocessing, model training, hyperparameter optimization,
statistical evaluation, experiment tracking, automated testing,
and continuous integration.

The objective is to classify customer reviews into three sentiment
categories: negative, neutral, and positive.

## 2. Dataset

The project uses four assigned Amazon review categories.

| Product Category | Number of Reviews |
|---|---:|
| Automotive | 3,514,942 |
| Camera | 1,801,974 |
| Digital Video Download | 4,057,147 |
| Musical Instruments | 904,765 |
| **Total** | **10,278,828** |

- Review period: November 1998 to August 2015.
- Cloud storage: Amazon S3.
- Query engine: Amazon Athena.
- Data format: Apache Parquet.
- Athena table: `dsoaws.amazon_reviews_final_parquet`.

Sentiment labels are derived from star ratings:

| Star Rating | Label | Sentiment |
|---|---:|---|
| 1–2 | 0 | Negative |
| 3 | 1 | Neutral |
| 4–5 | 2 | Positive |

Approximately 79.5% of the original reviews are positive,
indicating substantial class imbalance.

![Category distribution](reports/figures/category_distribution.png)

![Sentiment distribution](reports/figures/sentiment_distribution.png)

## 3. Pipeline Architecture

```mermaid
flowchart TD
    A[Amazon Review Data] --> B[Amazon S3]
    B --> C[Amazon Athena and Parquet]
    C --> D[Exploratory Data Analysis]
    C --> E[Deterministic Hash Sampling]
    E --> F[Temporal Data Split]
    F --> G[Text Preprocessing]
    G --> H[TF-IDF Feature Extraction]
    H --> I[Baseline Model Training]
    I --> J[Hyperparameter Optimization]
    J --> K[Final Model Selection]
    K --> L[Test Set Evaluation]
    L --> M[Statistical Analysis]
    K --> N[Model Inference]
    I --> O[MLflow Experiment Tracking]
    J --> O
    L --> P[Reports and Figures]
    M --> P
    Q[GitHub Actions] --> R[Linting and Formatting]
    Q --> S[Automated Testing]
    S --> T[Coverage Report]
```

## 4. Data Preparation

A deterministic hash-based sampling method is used to obtain
approximately 1% of the original dataset.

Duplicate review IDs and invalid or empty review records are
handled during data preparation.

The resulting dataset contains 102,682 reviews.

A temporal split is used instead of a random split to evaluate
generalization to future customer reviews.

| Dataset | Time Period | Reviews |
|---|---|---:|
| Training | Before 2014 | 32,200 |
| Validation | 2014 | 34,554 |
| Test | 2015 onward | 35,928 |
| **Total** | | **102,682** |

Text preprocessing includes:

- HTML tag removal.
- URL removal.
- Whitespace normalization.
- Preservation of negation words.
- Combination of review headlines and review bodies.

![Temporal split](reports/figures/temporal_split.png)

## 5. Model Development

Four baseline models are evaluated using the validation dataset:

- Dummy Classifier.
- Multinomial Naive Bayes.
- Logistic Regression.
- LightGBM with dimensionality reduction.

TF-IDF is used for text representation in the classical
machine learning models.

### Baseline Model Comparison

| Model | Validation Macro F1 |
|---|---:|
| Dummy Classifier | 0.2972 |
| Multinomial Naive Bayes | 0.4520 |
| LightGBM | 0.6393 |
| Logistic Regression | 0.7352 |
| **Tuned Logistic Regression** | **0.7461** |

Macro F1 is used as the primary model selection metric because
the sentiment classes are imbalanced.

Logistic Regression is selected for further optimization.

![Model comparison](reports/figures/validation_model_comparison.png)

### Hyperparameter Optimization

The regularization parameter and class weighting are evaluated
using the validation dataset.

The selected configuration is:

- Regularization parameter: C = 5.
- Class weighting: balanced.
- Text representation: TF-IDF.

The tuned model improves validation Macro F1 from 0.7352
to 0.7461.

![Regularization](reports/figures/logistic_regularization.png)

### Experiment Tracking

MLflow is used to record model training experiments, parameters,
and evaluation metrics.

Exported experiment results are available in:

- `reports/mlflow_experiments.csv`
- `reports/model_comparison.csv`
- `reports/logistic_tuning.csv`
- `reports/model_sizes.csv`

## 6. Final Model Evaluation

The selected model is evaluated on the held-out temporal test set
containing 35,928 reviews.

| Metric | Test Result |
|---|---:|
| Accuracy | 0.9070 |
| Balanced Accuracy | 0.7927 |
| Macro F1 | 0.7809 |
| Weighted F1 | 0.9093 |
| Log Loss | 0.2623 |
| Quadratic Weighted Kappa | 0.8219 |
| ROC AUC | 0.9590 |

### Performance by Sentiment Class

| Sentiment | F1 Score |
|---|---:|
| Negative | 0.8028 |
| Neutral | 0.5832 |
| Positive | 0.9567 |

Neutral reviews remain the most challenging sentiment category.

![Confusion matrix](reports/figures/logistic_regression_tuned_confusion.png)

### Performance by Product Category

| Product Category | Test Macro F1 |
|---|---:|
| Automotive | 0.7638 |
| Camera | 0.7645 |
| Digital Video Download | 0.7952 |
| Musical Instruments | 0.7800 |

![Category performance](reports/figures/test_category_performance.png)

## 7. Statistical Analysis

### Learning Curve

Learning curves are constructed using different proportions
of the training dataset.

The validation Macro F1 generally improves as the training
sample size increases. A substantial gap between training
and validation performance suggests potential overfitting,
although temporal distribution differences may also contribute.

![Learning curve](reports/figures/learning_curve.png)

### Bootstrap Confidence Interval

A bootstrap analysis with 2,000 resamples based on the test
confusion matrix is used to estimate the uncertainty of
the final model's Macro F1.

| Statistic | Result |
|---|---:|
| Test Macro F1 | 0.7809 |
| 95% CI Lower Bound | 0.7744 |
| 95% CI Upper Bound | 0.7877 |

The interval measures test-set sampling uncertainty for the
fixed trained model under an independent-review assumption.

![Bootstrap distribution](reports/figures/bootstrap_macro_f1.png)

## 8. Repository Structure

```text
amazon-review-sentiment/
├── .github/workflows/     # Continuous integration
├── configs/              # Configuration files
├── examples/             # Reference examples
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_evaluation.ipynb
│   └── ML_Pipeline.ipynb # Original reference notebook
├── reference/            # Original reference materials
├── reports/              # Experiment results and statistics
│   └── figures/          # Evaluation and EDA visualizations
├── scripts/
│   ├── bootstrap_evaluation.py
│   ├── download_data.sh
│   ├── evaluate_detailed.py
│   ├── learning_curve.py
│   ├── run_pipeline.sh
│   └── tune_logistic.py
├── src/
│   └── amazon_review_sentiment/
│       ├── connect.py
│       ├── eda.py
│       ├── evaluate.py
│       ├── ingest.py
│       ├── predict.py
│       ├── preprocess.py
│       ├── sample.py
│       └── train.py
├── tests/
│   ├── integration/
│   └── unit/
├── Makefile
├── pyproject.toml
├── uv.lock
└── README.md
```

The repository also retains legacy and reference code from
the original course materials.

Raw datasets, sampled datasets, trained model artifacts,
and the local MLflow database are not committed to GitHub.

## 9. Environment Setup

The project was developed using AWS SageMaker with Python 3.13.

Main technologies:

- Amazon S3 and Amazon Athena.
- AWS SDK for Python and AWS SDK for pandas.
- pandas and NumPy.
- scikit-learn and LightGBM.
- MLflow.
- Matplotlib and Seaborn.
- pytest and pytest-cov.
- Ruff and uv.
- GitHub Actions.

### Install Dependencies

```bash
git clone https://github.com/jl7176/amazon-review-sentiment.git
cd amazon-review-sentiment

uv python install 3.13
uv sync --locked

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

The `uv.lock` file is included to support reproducible
dependency installation.

## 10. Running the Pipeline

Before running the data-dependent stages, configure valid
AWS credentials and access to the required S3 data and
Athena table.

The pipeline assumes that the source dataset has already
been uploaded, converted to Parquet, and registered in Athena.

AWS connection settings are defined in
`src/amazon_review_sentiment/connect.py`.

### Automated Pipeline

```bash
make pipeline
```

The automated script integrates:

1. Exploratory data analysis.
2. Hash sampling and temporal splitting.
3. Baseline model training.
4. Hyperparameter optimization.
5. Final model evaluation.
6. Learning curve and bootstrap analysis.
7. Automated testing and coverage reporting.

### Individual Stages

```bash
make eda
make sample
make train
make tune
make evaluate
make test
```

### MLflow

```bash
make mlflow
```

The local MLflow database becomes available after running
the corresponding model training experiments.

Some supplementary reports and visualizations are generated
through the project notebooks.

## 11. Model Inference

After generating the trained model artifact, predictions
can be made using the command-line interface.

```bash
uv run python -m amazon_review_sentiment.predict \
    --headline "Excellent product" \
    --body "Great quality, works perfectly and I highly recommend it."
```

The output contains the predicted sentiment and probability
estimates for all three sentiment classes.

The default prediction model is:

```text
models/logistic_regression_tuned.joblib
```

Example positive, negative, and neutral reviews were
successfully evaluated using the trained model.

## 12. Testing and Continuous Integration

The project includes:

- 19 unit tests.
- 2 integration tests.
- Ruff linting and formatting checks.
- Automated coverage reporting.
- GitHub Actions continuous integration.

Run the checks locally:

```bash
make lint
make test
uv run ruff format --check .
```

| Testing Metric | Result |
|---|---:|
| Unit Tests Passed | 19/19 |
| Integration Tests Passed | 2/2 |
| Total Tests Passed | 21/21 |
| Preprocessing Coverage | 100% |
| Overall Coverage | 8% |
| GitHub Actions CI | Passed |

GitHub Actions runs on Ubuntu with Python 3.13 and checks
dependency installation, code quality, automated tests,
and coverage generation.

The CI workflow does not require access to the original
AWS dataset or trained model artifacts.

## 13. Reports and Reproducibility

The main analysis notebooks are:

1. `notebooks/01_eda.ipynb`
2. `notebooks/02_data_preparation.ipynb`
3. `notebooks/03_model_evaluation.ipynb`

Detailed experimental results are provided in `reports/`,
including dataset statistics, model comparisons,
hyperparameter tuning, test metrics, learning curves,
bootstrap confidence intervals, and test results.

The generated figures are available in `reports/figures/`.

## 14. Limitations

- Star ratings are proxy sentiment labels rather than
  manually annotated textual sentiment.
- The dataset contains substantial class imbalance.
- Neutral sentiment is more difficult to classify.
- Temporal distribution shifts may affect generalization.
- Model training uses an approximately 1% sample rather
  than the complete dataset.
- Overall automated test coverage remains limited to 8%.
- CI compatibility is validated on Ubuntu, not macOS.
- The individual pipeline stages have been executed,
  while the consolidated one-command pipeline has only
  been statically validated.
- Full reproduction requires access to the appropriate
  AWS data resources.

## 15. Acknowledgments

This project is adapted from the Amazon Reviews machine
learning pipeline and reference code provided in STAT 5293
at Columbia University.

The original reference materials are retained in `reference/`,
`examples/`, and the original pipeline notebook.

The project extends the reference implementation with
assigned-category data engineering, temporal data preparation,
model optimization, detailed statistical evaluation,
experiment reporting, pipeline automation, and CI configuration.

