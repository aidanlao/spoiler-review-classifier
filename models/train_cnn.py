"""
Convolutional network over learned word embeddings (after Kim, 2014).

Run from the repo root:
    python models/train_cnn.py            # original text
    python models/train_cnn.py --masked   # masked names/places
    python models/train_cnn.py --max-len 256   # ablations, after the normal run (validation only)
    python models/train_cnn.py --unweighted

Adds pred_cnn/prob_cnn (or ..._masked) to {validation,test}_predictions.csv and saves
results_cnn[_masked].json and loss_curve_cnn[_masked].png. Organized like Assignment 4:
1) data  2) model  3) loss & optimizer  4-5) training (loop in common.py)  6) plot  7) evaluate.
"""
import argparse
import itertools
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from common import (evaluate, get_device, load_data, make_criterion, make_loaders, run_ablation,
                    run_experiment, run_training, set_seed)

BATCH_SIZE, EPOCHS, PATIENCE = 64, 20, 4
MAX_VOCAB, MIN_COUNT = 20000, 2
# Median spoiler review is ~300 words; 1000 tokens keeps all of 95% of them (see results json)
MAX_LEN = 1000
PAD, UNK = 0, 1
GRID = [dict(emb=e, filters=f, dropout=d, lr=lr) for e, f, d, lr in itertools.product(
    [100, 200], [50, 100], [0.3, 0.5], [1e-3, 3e-4])]

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


# ---------------------------------------------------------------------------
# 1) DATA
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """Lowercased words; keeps contractions (don't) and the maskedperson/maskedlocation placeholders whole."""
    return TOKEN.findall(text.lower().replace("\u2019", "'"))


class ReviewDataset(Dataset):
    """Each review as max_len word ids (cut if longer, padded if shorter) and its 0/1 label."""
    def __init__(self, docs, labels, stoi, max_len):
        self.x = torch.full((len(docs), max_len), PAD, dtype=torch.long)
        for i, doc in enumerate(docs):
            ids = [stoi.get(w, UNK) for w in doc[:max_len]]
            self.x[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


# ---------------------------------------------------------------------------
# 2) MODEL
# ---------------------------------------------------------------------------
class SpoilerCNN(nn.Module):
    """
    Embedding -> Conv1d (3, 4 and 5 words, side by side) -> ReLU -> max pooling over the review
    -> concatenate -> dropout -> fully connected layer with one logit.

    Assignment 4's CNN slides 2D filters over pixels and stacks its layers; for text the filters
    are 1D, slide over words, and run in parallel because each one looks for phrases of one length.
    """
    def __init__(self, vocab_size, emb, filters, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.conv3 = nn.Conv1d(emb, filters, kernel_size=3)
        self.conv4 = nn.Conv1d(emb, filters, kernel_size=4)
        self.conv5 = nn.Conv1d(emb, filters, kernel_size=5)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(3 * filters, 1)

    def forward(self, x):
        x = self.dropout(self.embedding(x))       # (batch, words, emb)
        x = x.transpose(1, 2)                     # Conv1d expects (batch, channels, words)
        x3 = F.relu(self.conv3(x)).amax(dim=2)    # strongest response anywhere in the review
        x4 = F.relu(self.conv4(x)).amax(dim=2)
        x5 = F.relu(self.conv5(x)).amax(dim=2)
        x = torch.cat([x3, x4, x5], dim=1)        # (batch, 3 * filters)
        out = self.fc(self.dropout(x))
        return out.squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masked", action="store_true")
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--unweighted", action="store_true", help="ablation: no spoiler class weight")
    args = ap.parse_args()
    device = get_device()
    print("Device:", device)

    # 1) Data. The vocabulary comes from TRAINING only, like the TF-IDF vectorizer
    data = load_data(args.masked)
    tokens = {s: [tokenize(t) for t in d["text"]] for s, d in data.items()}
    y = {s: d["has_spoiler"].values for s, d in data.items()}
    counts = Counter(w for doc in tokens["train"] for w in doc)
    words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= MIN_COUNT][:MAX_VOCAB]
    stoi = {w: i + 2 for i, w in enumerate(words)}
    datasets = {s: ReviewDataset(tokens[s], y[s], stoi, args.max_len) for s in tokens}

    lengths = np.array([len(doc) for doc in tokens["train"]])
    info = {"vocab_size": len(words) + 2, "max_len": args.max_len,
            "truncated_share": float((lengths > args.max_len).mean()),
            "truncated_share_spoilers": float((lengths[y["train"] == 1] > args.max_len).mean()),
            "unk_share": {s: float((ds.x == UNK).sum() / (ds.x != PAD).sum()) for s, ds in datasets.items()}}
    print(info, flush=True)

    def train_one(p, seed):
        set_seed(seed)
        loaders = make_loaders(datasets, BATCH_SIZE)
        model = SpoilerCNN(len(words) + 2, p["emb"], p["filters"], p["dropout"]).to(device)
        # 3) Loss & optimizer
        criterion = make_criterion(y["train"], device, weighted=not args.unweighted)
        optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"])
        # 4-5) Training
        epoch, history = run_training(model, loaders, criterion, optimizer, device, EPOCHS, PATIENCE)
        # 7) Predictions of the best epoch
        return epoch, history, {s: evaluate(model, loaders[s], criterion, device)[2] for s in ("validation", "test")}

    changes = [f"maxlen{args.max_len}"] * (args.max_len != MAX_LEN) + ["unweighted"] * args.unweighted
    if changes:
        run_ablation("cnn", args.masked, "_".join(changes), data, train_one, info)
    else:
        run_experiment("cnn", data, args.masked, GRID, train_one, info)


if __name__ == "__main__":
    main()
