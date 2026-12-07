"""
Replaces people and places in every review with one-word placeholders, using spaCy NER.

    PERSON       -> maskedperson
    GPE, LOC     -> maskedlocation

The placeholders are single lowercase words on purpose: our TF-IDF lowercases and drops
punctuation, so "[PERSON]" would turn into the ordinary word "person".

Run from the repo root, after create_dataset.py:
    python -m spacy download en_core_web_sm    # once
    python dataset/mask_names.py

Reads  dataset/{training,validation,testing}_goodreads_reviews.csv
Writes dataset/{training,validation,testing}_goodreads_reviews_masked.csv
       (same rows and columns, plus review_text_masked) and dataset/masking_stats.json.
No resampling or re-splitting: every review stays in the split it was in.
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import spacy

DATASET = Path(__file__).resolve().parent
SPLITS = ["training", "validation", "testing"]
PLACEHOLDER = {"PERSON": "maskedperson", "GPE": "maskedlocation", "LOC": "maskedlocation"}
SPACY_MODEL = "en_core_web_sm"


def mask(doc) -> tuple[str, Counter]:
    """Rebuild the text with each PERSON/GPE/LOC entity swapped for its placeholder."""
    out, last, counts = [], 0, Counter()
    for ent in doc.ents:
        if ent.label_ in PLACEHOLDER:
            out.append(doc.text[last:ent.start_char])
            out.append(PLACEHOLDER[ent.label_])
            last = ent.end_char
            counts[ent.label_] += 1
    out.append(doc.text[last:])
    return "".join(out), counts


def main():
    # Only the NER component is needed; turning the rest off makes this several times faster
    nlp = spacy.load(SPACY_MODEL, disable=["parser", "lemmatizer", "attribute_ruler", "tagger"])
    stats = {"spacy_model": SPACY_MODEL, "placeholders": PLACEHOLDER, "splits": {}}
    example = None

    for split in SPLITS:
        df = pd.read_csv(DATASET / f"{split}_goodreads_reviews.csv")
        texts = df["review_text"].fillna("").astype(str).tolist()

        masked, per_review = [], []
        for doc in nlp.pipe(texts, batch_size=64):
            text, counts = mask(doc)
            masked.append(text)
            per_review.append(counts)
        df["review_text_masked"] = masked
        df.to_csv(DATASET / f"{split}_goodreads_reviews_masked.csv", index=False)

        # Statistics for the report
        n_masked = pd.Series([sum(c.values()) for c in per_review])
        total = sum(per_review, Counter())
        spoiler = df["has_spoiler"].values == 1
        stats["splits"][split] = {
            "reviews": len(df),
            "entities_replaced": {k: int(v) for k, v in total.items()},
            "entities_replaced_total": int(n_masked.sum()),
            "share_reviews_with_replacement": float((n_masked > 0).mean()),
            "share_with_replacement_spoiler": float((n_masked[spoiler] > 0).mean()),
            "share_with_replacement_non_spoiler": float((n_masked[~spoiler] > 0).mean()),
            "mean_replacements_spoiler": float(n_masked[spoiler].mean()),
            "mean_replacements_non_spoiler": float(n_masked[~spoiler].mean()),
        }
        print(split, json.dumps(stats["splits"][split]), flush=True)

        # One short before/after example from training, for the report
        if example is None:
            for orig, new, n in zip(texts, masked, n_masked):
                if 2 <= n <= 4 and len(orig) < 300:
                    example = {"before": orig, "after": new}
                    break

    stats["example"] = example
    with open(DATASET / "masking_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("Example:", json.dumps(example, indent=2))


if __name__ == "__main__":
    main()
