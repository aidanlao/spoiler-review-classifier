"""
Shared by train_logreg.py, train_ffn.py and train_cnn.py: loading the original or masked
splits, the neural training loop, and saving predictions in one shared file per split.
"""
import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluation import evaluate as score   # precision/recall/F1; evaluate() below is the PyTorch one

SEED = 42
EXTRA_SEEDS = [43, 44, 45, 46]   # only to measure how much results move between runs
ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUT = ROOT / "models" / "output"
SPLIT_FILES = {"train": "training", "validation": "validation", "test": "testing"}
KEEP = ["review_id", "book_id", "review_text", "has_spoiler"]


def suffix(masked: bool) -> str:
    """Added to model names: pred_cnn vs pred_cnn_masked."""
    return "_masked" if masked else ""


def load_data(masked: bool) -> dict:
    """
    {"train": df, "validation": df, "test": df}. Column "text" is what the models read:
    review_text, or review_text_masked from the *_masked.csv files if masked=True.
    The masked files must hold exactly the same reviews as the original splits.
    """
    data = {}
    for name, stem in SPLIT_FILES.items():
        original = pd.read_csv(DATASET / f"{stem}_goodreads_reviews.csv")
        original["review_text"] = original["review_text"].fillna("").astype(str)
        d = original[KEEP].copy()
        d["text"] = d["review_text"]
        if masked:
            path = DATASET / f"{stem}_goodreads_reviews_masked.csv"
            if not path.exists():
                raise SystemExit(f"{path.name} not found - run the masking script first")
            m = pd.read_csv(path)
            assert m["review_id"].is_unique and set(m["review_id"]) == set(d["review_id"]), \
                f"{path.name} does not contain exactly the reviews of the {name} split"
            m = m.set_index("review_id").loc[d["review_id"]]
            assert (m["has_spoiler"].values == d["has_spoiler"].values).all(), f"labels differ in {path.name}"
            d["text"] = m["review_text_masked"].fillna("").astype(str).values
        data[name] = d
    books = [set(d["book_id"]) for d in data.values()]
    assert not (books[0] & books[1] or books[0] & books[2] or books[1] & books[2]), "book in more than one split"
    return data


def save_predictions(split: str, d: pd.DataFrame, columns: dict):
    """
    Add/replace columns (e.g. {"pred_cnn": ..., "prob_cnn": ...}) in {split}_predictions.csv.
    Other models' columns are kept, so the scripts can run in any order.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{split}_predictions.csv"
    if path.exists():
        preds = pd.read_csv(path)
        assert list(preds["review_id"]) == list(d["review_id"]), f"{path.name} has different reviews - delete it and rerun"
    else:
        preds = d[KEEP].copy()
    for name, values in columns.items():
        preds[name] = values
    preds.to_csv(path, index=False)


def save_json(name: str, obj: dict):
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=2)


# ---------------------------------------------------------------------------
# Neural training (used by the feed-forward network and the CNN).
# Same structure as Assignment 4: set_seed, train_one_epoch, evaluate, an epoch loop that
# tracks training and validation loss, and a training vs validation loss plot.
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def make_loaders(datasets: dict, batch_size: int) -> dict:
    """One DataLoader per split; only training is shuffled."""
    return {name: DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"), num_workers=0, pin_memory=False)
            for name, ds in datasets.items()}


def make_criterion(y_train, device, weighted: bool = True):
    """
    Binary cross-entropy on the logit. A missed spoiler costs (#non-spoilers / #spoilers) ~ 4
    times as much as a false alarm, since only ~20% of the reviews are spoilers.
    """
    ratio = (y_train == 0).sum() / (y_train == 1).sum() if weighted else 1.0
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, dtype=torch.float32, device=device))


# Train the network for one epoch
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += ((out >= 0) == (y == 1)).sum().item()   # logit >= 0 means P(spoiler) >= 0.5
        n += len(y)
    return total_loss / n, correct / n


# Evaluate the model on the validation or test set
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Returns loss, accuracy and P(spoiler) for each review, in the order of the dataset."""
    model.eval()
    total_loss, correct, n, probs = 0.0, 0, 0, []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += criterion(out, y).item() * len(y)
        correct += ((out >= 0) == (y == 1)).sum().item()
        n += len(y)
        probs.append(torch.sigmoid(out).cpu().numpy())
    return total_loss / n, correct / n, np.concatenate(probs)


def run_training(model, loaders, criterion, optimizer, device, epochs, patience):
    """
    Train for up to `epochs` epochs. Early stopping: keep the weights of the epoch with the best
    validation spoiler F1 and stop after `patience` epochs without improvement.
    """
    y_val = loaders["validation"].dataset.y.numpy()
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_f1, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
        va_loss, va_acc, va_probs = evaluate(model, loaders["validation"], criterion, device)
        va_f1 = score(y_val, (va_probs >= 0.5).astype(int))["f1"]
        for key, value in zip(history, (tr_loss, va_loss, tr_acc, va_acc, va_f1)):
            history[key].append(value)
        if va_f1 > best_f1:
            best_f1, best_epoch, best_state = va_f1, epoch, copy.deepcopy(model.state_dict())
        elif best_f1 > 0 and epoch - best_epoch >= patience:  # don't give up while it still predicts no spoilers at all
            break
    model.load_state_dict(best_state)
    return best_epoch, history


def plot_losses(history, best_epoch, title, save_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train_loss"], label="Training loss", marker="o")
    plt.plot(epochs, history["val_loss"], label="Validation loss", marker="x")
    plt.axvline(best_epoch, color="red", linestyle="--", label=f"Best validation F1 (epoch {best_epoch})")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Weighted BCE loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_ablation(name, masked, label, data, train_one, extra_info):
    """
    Retrain the already tuned setting with one thing changed (label says what), over 5 seeds.
    Validation only; saved as results_{name}_{label}.json and kept out of the prediction files.
    """
    col = name + suffix(masked)
    best = json.load(open(OUT / f"results_{col}.json"))["best"]
    y = data["validation"]["has_spoiler"].values
    scores = [score(y, (train_one(best, s)[2]["validation"] >= 0.5).astype(int)) for s in [SEED] + EXTRA_SEEDS]
    f1 = [s["f1"] for s in scores]
    res = {"model": col, "ablation": label, "params": best, **extra_info, "val_f1": f1,
           **{f"mean_{k}": float(np.mean([s[k] for s in scores])) for k in ("precision", "recall", "f1")},
           "std_f1": float(np.std(f1))}
    save_json(f"results_{col}_{label}.json", res)
    print({k: res[k] for k in ("model", "ablation", "mean_precision", "mean_recall", "mean_f1", "std_f1")}, flush=True)


def run_experiment(name, data, masked, grid, train_one, extra_info):
    """
    Tune on validation, then save predictions of the best setting (SEED) and repeat it with
    EXTRA_SEEDS to report mean and standard deviation. The seed whose predictions are saved is
    fixed in advance, not picked by score. The test set is never used to choose anything.

    train_one(params, seed) -> (best_epoch, history, {split: probabilities})
    """
    y = {s: data[s]["has_spoiler"].values for s in ("validation", "test")}
    rows, runs = [], {}
    for i, params in enumerate(grid):
        epoch, history, probs = train_one(params, SEED)
        s = score(y["validation"], (probs["validation"] >= 0.5).astype(int))
        rows.append({**params, "best_epoch": epoch, **{k: s[k] for k in ("accuracy", "precision", "recall", "f1")}})
        runs[i] = (epoch, history, probs)
        print(f"  {params} epoch={epoch} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f}", flush=True)
    best_i = max(range(len(rows)), key=lambda i: rows[i]["f1"])
    epoch, history, probs = runs[best_i]

    seed_scores = {s: [] for s in y}
    for seed in [SEED] + EXTRA_SEEDS:
        p = probs if seed == SEED else train_one(grid[best_i], seed)[2]
        for s in y:
            seed_scores[s].append(score(y[s], (p[s] >= 0.5).astype(int))["f1"])

    col = name + suffix(masked)
    results = {"model": col, "grid": rows, "best": grid[best_i], "best_epoch": epoch, "history": history, **extra_info,
               "seed_f1": {s: {"values": v, "mean": float(np.mean(v)), "std": float(np.std(v))} for s, v in seed_scores.items()}}
    for s in y:
        pred = (probs[s] >= 0.5).astype(int)
        save_predictions(s, data[s], {f"pred_{col}": pred, f"prob_{col}": probs[s]})
        results[s] = score(y[s], pred)
        print(f"{col} {s}: P={results[s]['precision']:.3f} R={results[s]['recall']:.3f} F1={results[s]['f1']:.3f} "
              f"(5 seeds: {results['seed_f1'][s]['mean']:.3f} +/- {results['seed_f1'][s]['std']:.3f})", flush=True)
    save_json(f"results_{col}.json", results)
    plot_losses(history, epoch, f"Training vs validation loss ({col})", OUT / f"loss_curve_{col}.png")
