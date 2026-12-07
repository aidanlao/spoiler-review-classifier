# spoiler-review-classifier


## Name and place masking

Replaces people (`maskedperson`) and places (`maskedlocation`) in every review using spaCy,
keeping the same splits. Writes `dataset/*_goodreads_reviews_masked.csv` and
`dataset/masking_stats.json` (~1.5 min):

    python -m spacy download en_core_web_sm   # once
    python dataset/mask_names.py

## Models

Run from the repo root, after the dataset splits exist:

    python models/train_logreg.py   # majority baseline + logistic regression
    python models/train_ffn.py      # feed-forward network on TF-IDF (~3 min)
    python models/train_cnn.py      # CNN over word embeddings (about 1-2 h)
    python models/evaluation.py     # scores and confusion matrices
    python models/significance.py   # average precision + bootstrap test of F1 gaps

Add `--masked` to any training script to train on `review_text_masked` from
`dataset/{training,validation,testing}_goodreads_reviews_masked.csv`. Results are saved as
separate columns (e.g. `pred_cnn_masked`, `prob_cnn_masked`) in the same
`models/output/{validation,test}_predictions.csv`, so the scripts can run in any order.
Tuning grids and seed-to-seed spread are in `models/output/results*.json`.
