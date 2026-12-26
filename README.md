# transaction-risk-demo

A small Python example for learning binary classification and model evaluation using synthetic transactions. It generates fictional records, trains logistic regression, and reports performance on a held-out test set.

The data generator uses an invented relationship between several normalized risk factors and binary labels. It does not use real customer or payment records. The output is for learning and testing, not a measure of fraud-detection performance in production.

## Run the demo

Python 3.10+ is required. There are no runtime dependencies.

```bash
python -m pip install .
transaction-risk-demo --seed 42 --samples 1500
```

Change the threshold to see how the confusion counts, precision and recall change:

```bash
transaction-risk-demo --threshold 0.3
```

The report also includes average precision, which summarizes ranking performance across thresholds. Undefined values are returned as JSON null. The same seed and sample count reproduce the same input data and split. The threshold is chosen by the person running the demo, not optimized on the test set.

## Tests

```bash
python -m unittest discover -s tests -v
```

This project is a standalone synthetic exercise. It contains no private research material, real datasets, or unpublished study results.
