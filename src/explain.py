#!/usr/bin/env python3
"""
explain.py — Feature-level contribution breakdown for the Fake Review pipeline.

Why no SHAP?
  SHAP on a sparse TF-IDF + dense numeric ColumnTransformer requires
  shap.LinearExplainer, which struggles with the mixed-sparsity pipeline
  and adds a heavy dependency. Instead we use the analytic solution that
  IS exact for Logistic Regression:

      contribution_i = coef_i * (x_i - baseline_i)

  where baseline is the training-set mean of that feature. This gives
  additive, signed contributions that sum to (log-odds - baseline log-odds),
  which is equivalent to SHAP values for linear models.

Usage (standalone):
    python src/explain.py --text "Amazing product!! FREE SAMPLE best ever!!"

Usage (from code):
    from explain import explain_prediction
    result = explain_prediction(pipe, "Some review text", top_n=10)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from clean_text import clean_text
from features import extract_numeric_features

# ── Numeric feature names (must match train.py ColumnTransformer order) ──────
NUMERIC_COLS = [
    "sentiment",
    "exclamation_count",
    "all_caps_tokens",
    "repeated_phrases",
    "char_length",
    "unique_word_ratio",
]

NUMERIC_DISPLAY = {
    "sentiment":         "Sentiment polarity",
    "exclamation_count": "Exclamation marks",
    "all_caps_tokens":   "ALL CAPS tokens",
    "repeated_phrases":  "Repeated fake phrases",
    "char_length":       "Review length",
    "unique_word_ratio": "Vocabulary diversity",
}


def _build_input_row(text: str) -> pd.DataFrame:
    """Build the exact DataFrame shape that the pipeline expects."""
    cleaned = clean_text(text)
    base = pd.DataFrame([{"text": text, "text_clean": cleaned}])
    num  = extract_numeric_features([text])
    return pd.concat([base.reset_index(drop=True), num.reset_index(drop=True)], axis=1)


def explain_prediction(
    pipe: Any,
    text: str,
    top_n: int = 10,
) -> dict:
    """
    Returns a dict with:
      - label          : "FAKE" or "REAL"
      - fake_prob      : float 0-1
      - top_features   : list of dicts {name, contribution, direction}
      - numeric_detail : per-numeric-signal dict {name, raw_value, contribution}
    """
    X = _build_input_row(text)

    # ── raw probability ──────────────────────────────────────────────────────
    fake_prob = float(pipe.predict_proba(X)[0, 1])
    label     = "FAKE" if fake_prob >= 0.5 else "REAL"

    # ── pull internals out of the pipeline ──────────────────────────────────
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]

    coef      = clf.coef_[0]          # shape: (n_features,)
    intercept = float(clf.intercept_[0])

    # The ColumnTransformer stacks [tfidf_features | numeric_features]
    tfidf_transformer = pre.named_transformers_["tfidf"]
    num_transformer   = pre.named_transformers_["num"]

    n_tfidf = len(tfidf_transformer.vocabulary_)
    n_num   = len(NUMERIC_COLS)

    coef_tfidf = coef[:n_tfidf]
    coef_num   = coef[n_tfidf : n_tfidf + n_num]

    # ── transform the input through each sub-transformer ───────────────────
    X_tfidf = tfidf_transformer.transform(X["text_clean"]).toarray()[0]  # dense
    X_num   = num_transformer.transform(X[NUMERIC_COLS])[0]              # already dense after StandardScaler

    # ── contributions = coef * x  (linear model: x is already mean-centred
    #    by StandardScaler for numerics; for TF-IDF baseline is zero-vector)
    contrib_tfidf = coef_tfidf * X_tfidf
    contrib_num   = coef_num   * X_num

    # ── top TF-IDF tokens ───────────────────────────────────────────────────
    vocab_inv = {v: k for k, v in tfidf_transformer.vocabulary_.items()}
    tfidf_items = [
        {"name": vocab_inv[i], "contribution": float(contrib_tfidf[i]), "source": "text"}
        for i in np.argsort(np.abs(contrib_tfidf))[::-1][:top_n]
        if X_tfidf[i] > 0
    ]

    # ── numeric contributions ───────────────────────────────────────────────
    num_raw = extract_numeric_features([text]).iloc[0]
    numeric_detail = []
    for i, col in enumerate(NUMERIC_COLS):
        numeric_detail.append({
            "name":         NUMERIC_DISPLAY[col],
            "raw_value":    float(num_raw[col]),
            "contribution": float(contrib_num[i]),
            "direction":    "fake" if contrib_num[i] > 0 else "real",
        })

    # ── combined top-N across both sources ──────────────────────────────────
    all_items = tfidf_items + [
        {"name": d["name"], "contribution": d["contribution"], "source": "numeric"}
        for d in numeric_detail
    ]
    top_features = sorted(all_items, key=lambda x: abs(x["contribution"]), reverse=True)[:top_n]
    for f in top_features:
        f["direction"] = "fake" if f["contribution"] > 0 else "real"

    return {
        "label":          label,
        "fake_prob":      fake_prob,
        "top_features":   top_features,
        "numeric_detail": numeric_detail,
        "log_odds":       float(np.dot(coef, np.concatenate([X_tfidf, X_num])) + intercept),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Explain a single review prediction.")
    ap.add_argument("--text", required=True, help="Review text to explain")
    ap.add_argument("--model", default="outputs/pipeline.joblib")
    ap.add_argument("--top-n", type=int, default=10)
    args = ap.parse_args()

    pipe   = joblib.load(args.model)
    result = explain_prediction(pipe, args.text, top_n=args.top_n)

    print(f"\nVerdict : {result['label']}  (fake prob = {result['fake_prob']:.1%})")
    print(f"Log-odds: {result['log_odds']:+.3f}\n")
    print("Top contributing features:")
    for f in result["top_features"]:
        bar   = "▲" if f["direction"] == "fake" else "▼"
        arrow = "→ FAKE" if f["direction"] == "fake" else "→ REAL"
        print(f"  {bar} {f['name']:<35} {f['contribution']:+.4f}  {arrow}")

    print("\nNumeric signal breakdown:")
    for d in result["numeric_detail"]:
        print(f"  {d['name']:<35} raw={d['raw_value']:.3f}  contrib={d['contribution']:+.4f}")


if __name__ == "__main__":
    main()
