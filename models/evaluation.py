"""
Evaluation helpers shared by every model.

Use from another script:
    from evaluation import evaluate, top_weighted_terms

Or run on its own after training, from the repo root:
    python models/evaluation.py

Running it reads the files that train_logreg.py saves in models/output/:
    {split}_predictions.csv  - one row per review with the true label and each model's prediction
    logreg.joblib            - the fitted TF-IDF vectorizer and logistic regression model
and saves:
    confusion_matrices_{split}.png - one confusion matrix per model, side by side
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, PrecisionRecallDisplay

OUT = Path(__file__).resolve().parent / "output"
LABEL_COLUMN = "has_spoiler"

def safe_divide(numerator, denominator) -> float:
    # e.g. the baseline never predicts a spoiler, so TP + FP = 0 and precision would be 0/0
    return float(numerator / denominator) if denominator > 0 else 0.0

def evaluate(y_true, y_pred) -> dict:
    """
    Score any model's predictions. Spoiler (1) is the positive class.

    confusion_matrix with labels=[0, 1] returns [[TN, FP], [FN, TP]]:
    rows are the true label, columns the prediction.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Of the reviews we flagged as spoilers, how many really were
    precision = safe_divide(tp, tp + fp)
    # Of the real spoilers, how many we caught
    recall = safe_divide(tp, tp + fn)
    # Harmonic mean of precision and recall
    f1 = safe_divide(2 * precision * recall, precision + recall)
    accuracy = safe_divide(tp + tn, tp + tn + fp + fn)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }

# Small examples to check evaluate()
_perfect = evaluate([0, 0, 1, 1], [0, 0, 1, 1])
assert np.isclose(_perfect["f1"], 1) and np.isclose(_perfect["accuracy"], 1)
_never_spoiler = evaluate([0, 0, 1, 1], [0, 0, 0, 0])
assert _never_spoiler["precision"] == 0 and _never_spoiler["recall"] == 0 and _never_spoiler["f1"] == 0
_half = evaluate([0, 0, 1, 1], [0, 1, 1, 0])  # TP=1, FP=1, FN=1
assert np.isclose(_half["precision"], 0.5) and np.isclose(_half["recall"], 0.5) and np.isclose(_half["f1"], 0.5)
_mixed = evaluate([1, 1, 1, 0], [1, 1, 0, 1])  # TP=2, FP=1, FN=1 -> P=R=2/3
assert np.isclose(_mixed["f1"], 2 / 3)
assert _mixed["confusion_matrix"] == [[0, 1], [1, 2]]

def top_weighted_terms(model, vectorizer, n: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Words with the strongest weights in a linear model (e.g. logistic regression).
    Positive weights push toward spoiler, negative toward non-spoiler.
    """
    terms = pd.DataFrame({
        "term": vectorizer.get_feature_names_out(),
        "weight": model.coef_[0],
    })
    spoiler = terms.nlargest(n, "weight").reset_index(drop=True)
    non_spoiler = terms.nsmallest(n, "weight").reset_index(drop=True)
    return spoiler, non_spoiler

def format_scores(name: str, s: dict) -> str:
    return (f"{name:10s} acc={s['accuracy']:.3f} P={s['precision']:.3f} R={s['recall']:.3f} "
            f"F1={s['f1']:.3f} CM={s['confusion_matrix']}")

def plot_confusion_matrices(y_true, predictions: dict, title: str, save_path: Path):
    """
    One confusion matrix per model

    predictions maps a model name to its 0/1 predictions, e.g.
        {"Baseline": preds["pred_baseline"], "Logistic regression": preds["pred_logreg"]}
    Rows are the true label, columns the prediction.
    """
    fig, ax = plt.subplots(figsize=(5, 4.5))
    name, y_pred = next(iter(predictions.items()))

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    s = evaluate(y_true, y_pred)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())

        # Write each count in its cell; white text on dark cells, black on light ones
    for row in range(2):
        for col in range(2):
            color = "white" if matrix[row, col] > matrix.max() / 2 else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color, fontsize=14)
    ax.set(title=f"{name}\nP={s['precision']:.2f}  R={s['recall']:.2f}  F1={s['f1']:.2f}",
            xlabel="Predicted", ylabel="Actual",
            xticks=[0, 1], yticks=[0, 1],
            xticklabels=["No spoiler", "Spoiler"],
            yticklabels=["No spoiler", "Spoiler"])

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

# Readable names for the prediction columns saved by train_logreg.py
MODEL_NAMES = {"pred_baseline": "Majority", "pred_logreg": "LogReg", "pred_ffn": "FFN", "pred_cnn": "CNN",
               "pred_logreg_masked": "LogReg (masked)", "pred_ffn_masked": "FFN (masked)", "pred_cnn_masked": "CNN (masked)"}

def main():
    for split in ("validation", "test"):
        preds = pd.read_csv(OUT / f"{split}_predictions.csv")
        pred_cols = [c for c in preds.columns if c.startswith("pred_")]
        print(f"== {split}")
        for col in pred_cols:
            print(format_scores(col.removeprefix("pred_"), evaluate(preds[LABEL_COLUMN], preds[col])))
        
        # Results table for validation and test, plus a bar chart comparing P, R and F1 across all models. 
        scores = pd.DataFrame({MODEL_NAMES.get(c, c): evaluate(preds[LABEL_COLUMN], preds[c]) for c in pred_cols}).T
        scores[["precision", "recall", "f1"]].astype(float).plot.bar(figsize=(8, 4), ylim=(0, 1), title=f"Scores ({split} set)")
        plt.tight_layout()
        plt.savefig(OUT / f"scores_{split}.png", dpi=150)
        plt.close()
        
        # Precision-recall curves and PR-AUC from the prob_<model> columns. 
        fig, ax = plt.subplots(figsize=(6, 5))
        for col in pred_cols:
            prob = "prob_" + col.removeprefix("pred_")
            if prob in preds:
                PrecisionRecallDisplay.from_predictions(preds[LABEL_COLUMN], preds[prob], name=MODEL_NAMES.get(col, col), ax=ax)
        ax.set_title(f"Precision-recall curves ({split} set)")
        fig.tight_layout()
        fig.savefig(OUT / f"pr_curves_{split}.png", dpi=150)
        plt.close(fig)

        for col in pred_cols:
            save_path = OUT / f"confusion_matrix_{split}_{col.removeprefix('pred_')}.png"
            plot_confusion_matrices(
                preds[LABEL_COLUMN],
                {MODEL_NAMES.get(col, col): preds[col]},
                title=f"Confusion matrices ({split} set)",
                save_path=save_path,
            )
            print(f"Saved {save_path.name}")
        
        # Error rate by review length (short / medium / long), split into false positives and false negatives. 
        words = preds["review_text"].fillna("").str.split().str.len()
        length = pd.qcut(words, 3, labels=["short", "medium", "long"])
        print(f"\nLength groups ({split}, words):", words.groupby(length).agg(["min", "max"]).values.tolist())
        y = preds[LABEL_COLUMN]
        for col in pred_cols:
            p = preds[col]
            by_length = pd.DataFrame({
                "reviews": y.groupby(length).size(),
                "FP rate": ((p == 1) & (y == 0)).groupby(length).sum() / (y == 0).groupby(length).sum(),
                "FN rate": ((p == 0) & (y == 1)).groupby(length).sum() / (y == 1).groupby(length).sum(),
            })
            print(f"\n{MODEL_NAMES.get(col, col)} errors by length ({split}):\n", by_length.round(3))
       
        # Where models disagree: CNN right and LogReg wrong, and the reverse
        cnn_right = preds["pred_cnn"] == y
        logreg_right = preds["pred_logreg"] == y
        print(f"\nCNN right, LogReg wrong ({split}): {(cnn_right & ~logreg_right).sum()}")
        print(f"LogReg right, CNN wrong ({split}): {(logreg_right & ~cnn_right).sum()}")
        disagree = preds.loc[cnn_right != logreg_right, ["review_id", LABEL_COLUMN, "pred_logreg", "pred_cnn", "review_text"]]
        disagree.to_csv(OUT / f"disagreements_{split}.csv", index=False)

    # Top LogReg terms before vs. after masking (do names drop out?). 
    for name in ("logreg", "logreg_masked"):
        saved = joblib.load(OUT / f"{name}.joblib")
        spoiler, non_spoiler = top_weighted_terms(saved["model"], saved["vectorizer"])
        print(f"\nTop spoiler terms ({name}):\n", spoiler.round(3).to_string(index=False))
        print(f"\nTop non-spoiler terms ({name}):\n", non_spoiler.round(3).to_string(index=False))

if __name__ == "__main__":
    main()