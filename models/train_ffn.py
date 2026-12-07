"""
Feed-forward network on TF-IDF features.

Run from the repo root:
    python models/train_ffn.py            # original text
    python models/train_ffn.py --masked   # masked names/places
    python models/train_ffn.py --unweighted   # ablation, after the normal run (validation only)

Adds pred_ffn/prob_ffn (or pred_ffn_masked/prob_ffn_masked) to {validation,test}_predictions.csv
and saves results_ffn[_masked].json and loss_curve_ffn[_masked].png. Uses the same TF-IDF settings as train_logreg.py.
Organized like Assignment 4:
1) data  2) model  3) loss & optimizer  4-5) training (loop in common.py)  6) plot  7) evaluate.
"""
import argparse
import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import Dataset

from common import (evaluate, load_data, make_criterion, make_loaders, run_ablation, run_experiment,
                    run_training, set_seed)
from train_logreg import TFIDF_PARAMS

BATCH_SIZE, EPOCHS, PATIENCE = 64, 30, 5
# hidden2=0 means one hidden layer
GRID = [dict(hidden1=h1, hidden2=h2, dropout=d, lr=lr, weight_decay=wd) for (h1, h2), d, lr, wd in itertools.product(
    [(64, 0), (128, 64)], [0.3, 0.5], [1e-3, 1e-4], [0.0, 1e-5])]


# ---------------------------------------------------------------------------
# 1) DATA
# ---------------------------------------------------------------------------
class TfidfDataset(Dataset):
    """Each review's TF-IDF row and its 0/1 label. Only the requested row is made dense."""
    def __init__(self, X, labels):
        self.X = X
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        row = torch.zeros(self.X.shape[1])
        start, end = self.X.indptr[i], self.X.indptr[i + 1]
        row[torch.from_numpy(self.X.indices[start:end]).long()] = torch.from_numpy(self.X.data[start:end]).float()
        return row, self.y[i]


# ---------------------------------------------------------------------------
# 2) MODEL
# ---------------------------------------------------------------------------
class FeedForwardNet(nn.Module):
    """TF-IDF -> fully connected, ReLU, dropout (once or twice) -> fully connected with one logit."""
    def __init__(self, input_size, hidden1, hidden2, dropout):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2) if hidden2 else None
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden2 or hidden1, 1)

    def forward(self, x):
        x = self.dropout(F.relu(self.fc1(x)))
        if self.fc2 is not None:
            x = self.dropout(F.relu(self.fc2(x)))
        out = self.out(x)
        return out.squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masked", action="store_true")
    ap.add_argument("--unweighted", action="store_true", help="ablation: no spoiler class weight")
    args = ap.parse_args()
    device = torch.device("cpu")   # small enough for the CPU

    # 1) Data. The vectorizer is fit on TRAINING only
    data = load_data(args.masked)
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X = {"train": vec.fit_transform(data["train"]["text"])}
    X.update({s: vec.transform(data[s]["text"]) for s in ("validation", "test")})
    y = {s: d["has_spoiler"].values for s, d in data.items()}
    datasets = {s: TfidfDataset(X[s], y[s]) for s in X}
    info = {"vocab_size": len(vec.vocabulary_)}

    def train_one(p, seed):
        set_seed(seed)
        loaders = make_loaders(datasets, BATCH_SIZE)
        model = FeedForwardNet(len(vec.vocabulary_), p["hidden1"], p["hidden2"], p["dropout"]).to(device)
        # 3) Loss & optimizer
        criterion = make_criterion(y["train"], device, weighted=not args.unweighted)
        optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        # 4-5) Training
        epoch, history = run_training(model, loaders, criterion, optimizer, device, EPOCHS, PATIENCE)
        # 7) Predictions of the best epoch
        return epoch, history, {s: evaluate(model, loaders[s], criterion, device)[2] for s in ("validation", "test")}

    if args.unweighted:
        run_ablation("ffn", args.masked, "unweighted", data, train_one, info)
    else:
        run_experiment("ffn", data, args.masked, GRID, train_one, info)


if __name__ == "__main__":
    main()
