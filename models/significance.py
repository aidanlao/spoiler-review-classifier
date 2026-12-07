"""
Two checks on the final models, used in the "Which model wins" paragraph of the report:

1. Average precision (area under the precision-recall curve) for every model. Unlike F1,
   it does not depend on the 0.5 threshold: it only measures how well the model ranks
   real spoilers above non-spoilers.
2. A bootstrap over test BOOKS for the F1 difference between each network and logistic
   regression. We draw the test books with replacement 5,000 times, keeping all reviews of
   each drawn book (the split is by book, so books are the independent units), and take
   the middle 95% of the differences. If that interval includes 0, the gap could be chance.

Run from the repo root, after the training scripts:
    python models/significance.py

Reads models/output/{validation,test}_predictions.csv and saves
models/output/results_significance.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

OUT = Path(__file__).resolve().parent / "output"
LABEL = "has_spoiler"
MODELS = ["logreg", "ffn", "cnn", "logreg_masked", "ffn_masked", "cnn_masked"]
COMPARISONS = [("ffn", "logreg"), ("cnn", "logreg"),
               ("ffn_masked", "logreg_masked"), ("cnn_masked", "logreg_masked")]
N_BOOTSTRAP = 5000
SEED = 42


def average_precisions(split: str) -> dict:
    d = pd.read_csv(OUT / f"{split}_predictions.csv")
    return {m: average_precision_score(d[LABEL], d[f"prob_{m}"]) for m in MODELS}


def per_book_counts(d: pd.DataFrame, model: str) -> np.ndarray:
    """True positives, false positives and false negatives of one model, summed per book."""
    y, p = d[LABEL], d[f"pred_{model}"]
    counts = pd.DataFrame({"book_id": d["book_id"],
                           "tp": (y == 1) & (p == 1),
                           "fp": (y == 0) & (p == 1),
                           "fn": (y == 1) & (p == 0)})
    return counts.groupby("book_id")[["tp", "fp", "fn"]].sum().to_numpy()


def f1_from_counts(c: np.ndarray) -> np.ndarray:
    """c has columns tp, fp, fn (one row per bootstrap sample). F1 = 2TP / (2TP + FP + FN)."""
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return 2 * tp / (2 * tp + fp + fn)


def bootstrap_f1_difference(d: pd.DataFrame, model: str, reference: str) -> dict:
    a, b = per_book_counts(d, model), per_book_counts(d, reference)
    n_books = len(a)
    rng = np.random.default_rng(SEED)
    # weights[i, j] = how many times book j was drawn in bootstrap sample i
    draws = rng.integers(0, n_books, size=(N_BOOTSTRAP, n_books))
    weights = np.stack([np.bincount(row, minlength=n_books) for row in draws])
    diff = f1_from_counts(weights @ a) - f1_from_counts(weights @ b)
    observed = f1_from_counts(a.sum(0)) - f1_from_counts(b.sum(0))
    low, high = np.percentile(diff, [2.5, 97.5])
    return {"observed_difference": observed, "ci_95": [low, high],
            "share_model_better": float((diff > 0).mean()), "n_books": n_books}


def main():
    results = {"average_precision": {s: average_precisions(s) for s in ["validation", "test"]}}
    test = pd.read_csv(OUT / "test_predictions.csv")
    results["bootstrap_test_f1_difference"] = {
        f"{m}_minus_{r}": bootstrap_f1_difference(test, m, r) for m, r in COMPARISONS}
    results["settings"] = {"n_bootstrap": N_BOOTSTRAP, "seed": SEED, "unit": "book_id"}

    print("Average precision (test):")
    for m, ap in results["average_precision"]["test"].items():
        print(f"  {m:15s} {ap:.3f}")
    print(f"\nTest F1 difference, 95% bootstrap interval over books ({N_BOOTSTRAP} samples):")
    for name, r in results["bootstrap_test_f1_difference"].items():
        low, high = r["ci_95"]
        print(f"  {name:30s} {r['observed_difference']:+.3f}  [{low:+.3f}, {high:+.3f}]"
              f"  model better in {r['share_model_better']:.0%} of samples")

    with open(OUT / "results_significance.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("\nSaved results_significance.json")


if __name__ == "__main__":
    main()
