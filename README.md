# amazon-review-sentiment
STAT 5293 Final Project - End-to-End Machine Learning Pipeline


## Reference Repository

# Amazon Reviews ML pipeline — extracted source (without Docker)

Source: ML_pipeline.docx. All 110 standalone monospaced blocks are preserved in reference/all_blocks.txt in source order. The index maps each block to its destination. Named files retain the original paths; EDA blocks 30–39 are combined in order. Unnamed Python and SQL examples are in examples/. Two Python snippets embedded in shell commands are also extracted separately. Non-code examples and outputs are kept separately. No Docker material is included.

commands.sh is a reference collection, NOT a script to execute end-to-end: it includes alternatives, placeholders, AWS downloads, Git operations and commands for different operating systems. Run only relevant blocks. The original write-up does not provide a complete pyproject.toml, uv.lock or notebook files; these are not invented here. No code fixes or dependency changes were made. A trailing newline is added to files.

## Python syntax checks (AST only)

- PASS: examples/check_gpu.py
- PASS: examples/polars_eda.py
- PASS: examples/read_config.py
- PASS: examples/sample_sizes.py
- PASS: examples/verify_environment.py
- PASS: src/amazon_review_sentiment/api.py
- PASS: src/amazon_review_sentiment/eda.py
- PASS: src/amazon_review_sentiment/evaluate.py
- PASS: src/amazon_review_sentiment/ingest.py
- PASS: src/amazon_review_sentiment/predict.py
- PASS: src/amazon_review_sentiment/preprocess.py
- PASS: src/amazon_review_sentiment/sample.py
- PASS: src/amazon_review_sentiment/train.py
- PASS: src/amazon_review_sentiment/train_online.py
- PASS: src/amazon_review_sentiment/train_transformer.py
- PASS: tests/integration/test_ingestion.py
- PASS: tests/integration/test_s3.py
- PASS: tests/integration/test_training.py
- PASS: tests/unit/test_model.py
- PASS: tests/unit/test_preprocess.py

No runtime tests, AWS calls or training were performed.
