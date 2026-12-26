"""Small, dependency-free binary classification example on invented data."""

from dataclasses import dataclass
import math
import random
from collections.abc import Sequence


@dataclass(frozen=True)
class Transaction:
    features: tuple[float, ...]
    label: int


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def make_transactions(count: int, seed: int) -> list[Transaction]:
    """Generate independent records, not customer histories or real transactions."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        amount = rng.random()
        distance = rng.random()
        new_device = float(rng.random() < 0.18)
        online = float(rng.random() < 0.45)
        # Invented signal with probabilistic labels; all feature ranges are 0–1.
        risk = sigmoid(-4.4 + 1.5 * amount + 1.7 * distance + 1.9 * new_device + 0.6 * online)
        label = int(rng.random() < risk)
        rows.append(Transaction((amount, distance, new_device, online), label))
    return rows


def train(rows: Sequence[Transaction], epochs: int = 400, rate: float = 0.5) -> tuple[float, ...]:
    """Fit a basic logistic regression by batch gradient descent."""
    if not rows or epochs < 1 or rate <= 0:
        raise ValueError("training requires data, positive epochs and learning rate")
    dims = len(rows[0].features)
    if any(len(row.features) != dims or row.label not in (0, 1) for row in rows):
        raise ValueError("inconsistent training rows")
    weights = [0.0] * (dims + 1)
    for _ in range(epochs):
        gradients = [0.0] * len(weights)
        for row in rows:
            values = (1.0, *row.features)
            prediction = sigmoid(sum(w * v for w, v in zip(weights, values)))
            residual = prediction - row.label
            for i, value in enumerate(values):
                gradients[i] += residual * value
        for i in range(len(weights)):
            weights[i] -= rate * gradients[i] / len(rows)
    return tuple(weights)


def predict(weights: Sequence[float], row: Transaction) -> float:
    values = (1.0, *row.features)
    if len(weights) != len(values):
        raise ValueError("feature count does not match model")
    return sigmoid(sum(w * v for w, v in zip(weights, values)))


def metrics(labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> dict:
    """Return confusion counts, precision/recall, and tied-score average precision."""
    if not labels or len(labels) != len(scores) or any(y not in (0, 1) for y in labels):
        raise ValueError("labels and scores must be nonempty and aligned")
    if not 0 <= threshold <= 1 or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("scores and threshold must be in [0, 1]")
    tp = fp = tn = fn = 0
    for label, score in zip(labels, scores):
        if score >= threshold:
            tp += label
            fp += 1 - label
        else:
            tn += 1 - label
            fn += label
    # Average precision integrates precision over increments in recall, not
    # trapezoidal interpolation. Equal scores enter together.
    positives = sum(labels)
    ap = 0.0
    ranked = sorted(zip(scores, labels), reverse=True)
    seen = hits = cursor = 0
    while cursor < len(ranked):
        score = ranked[cursor][0]
        group_positive = group_count = 0
        while cursor < len(ranked) and ranked[cursor][0] == score:
            group_count += 1
            group_positive += ranked[cursor][1]
            cursor += 1
        seen += group_count
        hits += group_positive
        if positives:
            ap += (group_positive / positives) * (hits / seen)
    return {
        "threshold": threshold, "true_positive": tp, "false_positive": fp,
        "true_negative": tn, "false_negative": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "average_precision": ap if positives else None,
        "positive_rate": positives / len(labels),
    }


def run_demo(samples: int = 1500, seed: int = 42, threshold: float = 0.5) -> dict:
    if samples < 100:
        raise ValueError("use at least 100 synthetic samples")
    rows = make_transactions(samples, seed)
    split = int(samples * 0.8)
    train_rows, test_rows = rows[:split], rows[split:]
    weights = train(train_rows)
    labels = [row.label for row in test_rows]
    scores = [predict(weights, row) for row in test_rows]
    return {
        "data": "synthetic",
        "seed": seed,
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "model": "logistic_regression",
        "metrics": metrics(labels, scores, threshold),
    }
